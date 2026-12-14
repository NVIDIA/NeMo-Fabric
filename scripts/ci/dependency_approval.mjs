// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { appendFileSync, readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

export const teamSlug = "nemo-fabric-dep-approvers";
export const statusContext = "Dependency approval";

export function requiresApproval(pr, timeline) {
  const matches = (team) => team?.slug?.toLowerCase() === teamSlug;
  // Remember requests after review fulfillment or manual removal.
  return (
    pr.requested_teams.some(matches) ||
    timeline.some(
      (event) =>
        event.event === "review_requested" && matches(event.requested_team),
    )
  );
}

export function isSignoff(comment) {
  return (
    comment.author?.__typename === "User" &&
    comment.lastEditedAt === null &&
    (!comment.editor || comment.editor.login === comment.author.login) &&
    /^Approved for dependencies$/i.test(comment.body?.trim() ?? "")
  );
}

export async function evaluate(pr, timeline, comments, isMember) {
  if (!requiresApproval(pr, timeline)) {
    return {
      state: "success",
      description: "Dependency approver team was not requested.",
    };
  }
  for (const comment of comments) {
    if (!isSignoff(comment)) continue;
    if (await isMember(comment.author.login)) {
      return {
        state: "success",
        description: "Explicit dependency approval verified.",
      };
    }
  }
  return {
    state: "failure",
    description:
      "A dependency approver must comment: Approved for dependencies",
  };
}

async function pages(api, path) {
  const items = [];
  for (let page = 1; ; page++) {
    const separator = path.includes("?") ? "&" : "?";
    const batch = await api(`${path}${separator}per_page=100&page=${page}`);
    items.push(...batch);
    if (batch.length < 100) return items;
  }
}

// GraphQL exposes body-edit provenance; REST's author is unchanged by edits.
async function readSignoffs(api, repo, number, kind) {
  const [owner, name] = repo.split("/");
  const comments = [];
  let cursor = null;
  do {
    const result = await api("/graphql", {
      method: "POST",
      body: {
        query: `query($owner: String!, $name: String!, $number: Int!, $cursor: String) {
          repository(owner: $owner, name: $name) {
            pullRequest(number: $number) {
              ${kind === "reviews" ? "reviews: latestOpinionatedReviews" : "comments"}(first: 100, after: $cursor) {
                nodes { body author { login __typename } lastEditedAt editor { login } ${kind === "reviews" ? "state" : ""} }
                pageInfo { hasNextPage endCursor }
              }
            }
          }
        }`,
        variables: { owner, name, number, cursor },
      },
    });
    if (result.errors?.length)
      throw new Error("Cannot verify comment edit history.");
    const connection = result.data?.repository?.pullRequest?.[kind];
    if (!connection) throw new Error("Missing comment edit history.");
    comments.push(...connection.nodes);
    cursor = connection.pageInfo.hasNextPage
      ? connection.pageInfo.endCursor
      : null;
  } while (cursor);
  return comments;
}

export function pullRequestNumber(event) {
  const value =
    event.pull_request?.number ??
    event.issue?.number ??
    event.inputs?.pull_request_number;
  const number = Number(value);
  if (!/^[1-9]\d*$/.test(String(value)) || !Number.isSafeInteger(number))
    throw new Error("Missing or invalid pull request number.");
  return number;
}

export async function run(event, api, membershipApi) {
  const repo = event.repository.full_name;
  const number = pullRequestNumber(event);
  const root = `/repos/${repo}`;
  const pr = await api(`${root}/pulls/${number}`);
  if (pr.state !== "open") return;
  const status = (result) =>
    api(`${root}/statuses/${pr.head.sha}`, {
      method: "POST",
      body: { ...result, context: statusContext },
    });
  await status({
    state: "pending",
    description: "Checking dependency sign-off.",
  });
  try {
    const timeline = await pages(api, `${root}/issues/${number}/timeline`);
    const isMember = async (login) => {
      if (!membershipApi)
        throw new Error(
          "Configure DEPENDENCY_APPROVAL_TOKEN with organization Members read permission.",
        );
      const membership = await membershipApi(
        `/orgs/${repo.split("/")[0]}/teams/${teamSlug}/memberships/${encodeURIComponent(login)}`,
      );
      return membership?.state === "active";
    };
    let result;
    if (!requiresApproval(pr, timeline)) {
      result = await evaluate(pr, timeline, [], null);
    } else {
      const comments = await readSignoffs(api, repo, number, "comments");
      result = await evaluate(pr, timeline, comments, isMember);
      // A verified standalone comment remains sufficient during review API outages.
      if (result.state !== "success") {
        const reviews = await readSignoffs(api, repo, number, "reviews");
        // A later request for changes must supersede an older approval.
        const signoffs = reviews.filter(
          (review) => review.state === "APPROVED" && isSignoff(review),
        );
        if (signoffs.length) {
          const files = await pages(api, `${root}/pulls/${number}/files`);
          if (files.length !== pr.changed_files)
            throw new Error("Cannot verify complete pull request file list.");
          // Review grants require the trusted notification configuration, including
          // dismissal and edit notifications. The merge ref inherits the default
          // branch workflow only when the PR leaves that file unchanged.
          const notification =
            ".github/workflows/dependency-approval-review.yml";
          if (
            pr.base.ref === event.repository.default_branch &&
            !files.some(
              (file) =>
                file.filename === notification ||
                file.previous_filename === notification,
            )
          ) {
            result = await evaluate(pr, timeline, signoffs, isMember);
          } else {
            result = {
              state: "failure",
              description:
                "Review notification workflow differs; use a standalone approval comment.",
            };
          }
        }
      }
    }
    await status(result);
  } catch (error) {
    await status({
      state: "failure",
      description:
        "Dependency approval could not be verified. See workflow logs.",
    });
    throw error;
  }
}

export async function plan(event, api, all = false) {
  const root = `/repos/${event.repository.full_name}`;
  const open = await pages(api, `${root}/pulls?state=open`);
  let targets;
  if (all) {
    targets = open;
  } else if (event.workflow_run) {
    if (event.workflow_run.event !== "pull_request_review")
      throw new Error("Unexpected notification event.");
    if (event.workflow_run.pull_requests?.length) {
      const numbers = new Set(
        event.workflow_run.pull_requests.map((pr) => pr.number),
      );
      targets = open.filter((pr) => numbers.has(pr.number));
    } else {
      targets = open.filter(
        (pr) => pr.head.sha === event.workflow_run.head_sha,
      );
    }
  } else {
    const pr = await api(`${root}/pulls/${pullRequestNumber(event)}`);
    targets = pr.state === "open" ? [pr] : [];
  }
  const heads = [...new Map(targets.map((pr) => [pr.head.sha, pr])).values()];
  // Additional runs each plan one head, keeping every matrix within GitHub's limit.
  for (const pr of heads.slice(256)) {
    await api(`${root}/actions/workflows/dependency-approval.yml/dispatches`, {
      method: "POST",
      body: {
        ref: event.repository.default_branch,
        inputs: { pull_request_number: String(pr.number) },
      },
    });
  }
  return { include: heads.slice(0, 256).map((pr) => ({ head: pr.head.sha })) };
}

export async function checkHead(event, head, api, membershipApi) {
  const root = `/repos/${event.repository.full_name}`;
  const path = `${root}/statuses/${head}`;
  const publish = async (result) => {
    const current = await api(`${root}/commits/${head}/status?per_page=100`);
    const previous = current.statuses.find(
      (status) => status.context === statusContext,
    );
    if (
      previous?.state === result.state &&
      previous?.description === result.description
    )
      return;
    await api(path, {
      method: "POST",
      body: { ...result, context: statusContext },
    });
  };
  try {
    const prs = await pages(api, `${root}/pulls?state=open`);
    const errors = [];
    const decisions = [];
    const evaluated = [];
    for (const pr of prs.filter((candidate) => candidate.head.sha === head)) {
      let decision;
      // Keep individual PR decisions local. Only the aggregate is published,
      // under the commit's shared workflow lock.
      const capture = async (requestPath, options) => {
        if (
          options?.method === "POST" &&
          requestPath.startsWith(`${root}/statuses/`)
        ) {
          if (requestPath !== path)
            throw new Error("PR head changed during evaluation.");
          if (options.body.state !== "pending") decision = options.body;
          return {};
        }
        return api(requestPath, options);
      };
      try {
        await run(
          { repository: event.repository, pull_request: { number: pr.number } },
          capture,
          membershipApi,
        );
      } catch (error) {
        errors.push(error);
      }
      if (decision) {
        decisions.push(decision);
        evaluated.push(pr.number);
      }
    }
    if (errors.length)
      throw new AggregateError(
        errors,
        "Some dependency approval checks could not be reconciled.",
      );
    const current = await pages(api, `${root}/pulls?state=open`);
    const peers = current
      .filter((pr) => pr.head.sha === head)
      .map((pr) => pr.number);
    if (
      !decisions.length ||
      peers.sort((a, b) => a - b).join(",") !==
        evaluated.sort((a, b) => a - b).join(",")
    )
      throw new Error("Open PRs changed during evaluation; recheck this head.");
    await publish(
      decisions.find((decision) => decision.state !== "success") ?? {
        state: "success",
        description:
          "Dependency approval verified for all open PRs on this head.",
      },
    );
  } catch (error) {
    await publish({
      state: "failure",
      description:
        "Dependency approval could not be verified. See workflow logs.",
    });
    throw error;
  }
}

function client(token, allowMissing = false) {
  return async (path, { method = "GET", body } = {}) => {
    const response = await fetch(`https://api.github.com${path}`, {
      method,
      headers: {
        Authorization: `Bearer ${token}`,
        Accept: "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
      },
      ...(body ? { body: JSON.stringify(body) } : {}),
      signal: AbortSignal.timeout(30_000),
    });
    if (allowMissing && response.status === 404) return null;
    if (!response.ok)
      throw new Error(`GitHub API ${method} ${path}: ${response.status}`);
    return response.json();
  };
}

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(process.argv[1]).href
) {
  const event = JSON.parse(readFileSync(process.env.GITHUB_EVENT_PATH, "utf8"));
  const api = client(process.env.GH_TOKEN);
  if (process.argv.includes("--plan")) {
    const matrix = await plan(
      event,
      api,
      ["schedule", "push"].includes(process.env.GITHUB_EVENT_NAME) ||
        event.inputs?.pull_request_number === "all",
    );
    appendFileSync(
      process.env.GITHUB_OUTPUT,
      `matrix=${JSON.stringify(matrix)}\nhas_targets=${matrix.include.length > 0}\n`,
    );
  } else {
    const head = process.env.DEPENDENCY_APPROVAL_HEAD;
    if (!/^[0-9a-f]{40}$/i.test(head ?? ""))
      throw new Error("Invalid dependency approval head.");
    await checkHead(
      event,
      head,
      api,
      process.env.DEPENDENCY_APPROVAL_TOKEN
        ? client(process.env.DEPENDENCY_APPROVAL_TOKEN, true)
        : null,
    );
  }
}

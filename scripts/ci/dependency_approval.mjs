// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { readFileSync } from "node:fs";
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
    comment.body?.trim() === "Approved for dependencies"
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
    const batch = await api(`${path}?per_page=100&page=${page}`);
    items.push(...batch);
    if (batch.length < 100) return items;
  }
}

// GraphQL exposes body-edit provenance; REST's author is unchanged by edits.
async function readComments(api, repo, number) {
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
              comments(first: 100, after: $cursor) {
                nodes { body author { login __typename } lastEditedAt editor { login } }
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
    const connection = result.data?.repository?.pullRequest?.comments;
    if (!connection) throw new Error("Missing comment edit history.");
    comments.push(...connection.nodes);
    cursor = connection.pageInfo.hasNextPage
      ? connection.pageInfo.endCursor
      : null;
  } while (cursor);
  return comments;
}

export async function run(event, api, membershipApi) {
  const repo = event.repository.full_name;
  const number = event.pull_request?.number ?? event.issue.number;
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
    // Commit statuses are shared by PRs with the same head. A success must
    // therefore satisfy every open PR using that head, not just this event's PR.
    const associated = await pages(api, `${root}/commits/${pr.head.sha}/pulls`);
    const numbers = new Set([
      number,
      ...associated
        .filter(
          (other) => other.state === "open" && other.head.sha === pr.head.sha,
        )
        .map((other) => other.number),
    ]);
    let result = {
      state: "success",
      description: "Dependency sign-off requirements satisfied.",
    };
    for (const candidate of numbers) {
      const current =
        candidate === number ? pr : await api(`${root}/pulls/${candidate}`);
      if (current.state !== "open" || current.head.sha !== pr.head.sha)
        continue;
      const timeline = await pages(api, `${root}/issues/${candidate}/timeline`);
      if (!requiresApproval(current, timeline)) continue;
      const comments = await readComments(api, repo, candidate);
      result = await evaluate(current, timeline, comments, async (login) => {
        if (!membershipApi)
          throw new Error(
            "Configure DEPENDENCY_APPROVAL_TOKEN with organization Members read permission.",
          );
        const membership = await membershipApi(
          `/orgs/${repo.split("/")[0]}/teams/${teamSlug}/memberships/${encodeURIComponent(login)}`,
        );
        return membership?.state === "active";
      });
      if (result.state !== "success") {
        result.description = `Dependency approver must comment on PR #${candidate}: Approved for dependencies`;
        break;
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
  await run(
    event,
    client(process.env.GH_TOKEN),
    process.env.DEPENDENCY_APPROVAL_TOKEN
      ? client(process.env.DEPENDENCY_APPROVAL_TOKEN, true)
      : null,
  );
}

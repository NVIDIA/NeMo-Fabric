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
    comment.user?.type === "User" &&
    comment.body?.trim() === "Approved for dependencies"
  );
}

export async function evaluate(pr, timeline, comments, reviews, isMember) {
  if (!requiresApproval(pr, timeline)) {
    return {
      state: "success",
      description: "Dependency approver team was not requested.",
    };
  }
  for (const comment of [...comments, ...reviews]) {
    if (comment.state?.toUpperCase() === "DISMISSED" || !isSignoff(comment))
      continue;
    if (await isMember(comment.user.login)) {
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
    const timeline = await pages(api, `${root}/issues/${number}/timeline`);
    let result;
    if (!requiresApproval(pr, timeline)) {
      result = await evaluate(pr, timeline, [], [], null);
    } else {
      const comments = await pages(api, `${root}/issues/${number}/comments`);
      const reviews = await pages(api, `${root}/pulls/${number}/reviews`);
      result = await evaluate(
        pr,
        timeline,
        comments,
        reviews,
        async (login) => {
          if (!membershipApi)
            throw new Error(
              "Configure DEPENDENCY_APPROVAL_TOKEN with organization Members read permission.",
            );
          const membership = await membershipApi(
            `/orgs/${repo.split("/")[0]}/teams/${teamSlug}/memberships/${encodeURIComponent(login)}`,
          );
          return membership?.state === "active";
        },
      );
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

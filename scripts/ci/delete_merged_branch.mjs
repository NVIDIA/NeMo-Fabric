// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";

export const repository = "NVIDIA/NeMo-Fabric";
export const remote = `https://github.com/${repository}.git`;
// The topic prefixes documented in AGENTS.md. Other long-lived branches stay.
const topicPrefixes = [
  "chore/",
  "feat/",
  "fix/",
  "docs/",
  "test/",
  "refactor/",
];

export function candidate(event) {
  const repo = event.repository;
  const pr = event.pull_request;
  if (
    event.action !== "closed" ||
    pr?.merged !== true ||
    repo?.full_name !== repository ||
    !Number.isSafeInteger(repo.id) ||
    repo.id <= 0 ||
    pr.head?.repo?.id !== repo.id ||
    pr.head?.repo?.full_name !== repository ||
    pr.base?.repo?.id !== repo.id ||
    pr.base?.repo?.full_name !== repository
  )
    return null;

  const branch = pr.head.ref;
  if (
    typeof branch !== "string" ||
    branch === "main" ||
    branch === repo.default_branch ||
    branch === "release" ||
    branch.startsWith("release/") ||
    branch === pr.base.ref ||
    !topicPrefixes.some((prefix) => branch.startsWith(prefix)) ||
    !/^[0-9a-f]{40}$/.test(pr.head.sha)
  )
    return null;
  return { branch, sha: pr.head.sha };
}

function command(executable, args) {
  const result = spawnSync(executable, args, {
    encoding: "utf8",
    timeout: 60_000,
    env: { ...process.env, GIT_TERMINAL_PROMPT: "0" },
  });
  if (result.error || result.status !== 0) {
    // Do not expose credentials or retry deletion without its lease.
    throw new Error(
      `${executable} operation failed; no unguarded deletion attempted`,
    );
  }
  return result.stdout;
}

function request(path) {
  return JSON.parse(
    command("gh", ["api", "--hostname", "github.com", "--method", "GET", path]),
  );
}

export function cleanup(
  event,
  {
    eventName = process.env.GITHUB_EVENT_NAME,
    runningRepository = process.env.GITHUB_REPOSITORY,
    api = request,
    git = (args) => command("git", args),
  } = {},
) {
  if (eventName !== "pull_request_target" || runningRepository !== repository) {
    return "Skipped: not an upstream pull_request_target event";
  }
  const target = candidate(event);
  if (!target) return "Skipped: not a merged upstream topic branch";

  // Recheck the current default branch rather than only the event's snapshot.
  const currentRepository = api(`repos/${repository}`);
  if (!candidate({ ...event, repository: currentRepository })) {
    return "Skipped: branch is now exempt";
  }
  const ref = `refs/heads/${target.branch}`;
  git(["check-ref-format", ref]);
  const tip = git(["ls-remote", "--refs", remote, ref]).trim();
  if (!tip) return "Skipped: branch is already absent";
  const [sha, foundRef] = tip.split(/\s+/);
  if (sha !== target.sha || foundRef !== ref) {
    return "Skipped: branch advanced since the merged PR";
  }
  // Query immediately before deletion, including stacked PRs targeting this
  // branch. PR activity and a Git push cannot be checked atomically.
  for (const selector of [
    { head: `NVIDIA:${target.branch}` },
    { base: target.branch },
  ]) {
    const query = new URLSearchParams({
      state: "open",
      ...selector,
      per_page: "1",
    });
    const open = api(`repos/${repository}/pulls?${query}`);
    if (!Array.isArray(open))
      throw new Error("Could not verify other open PRs");
    if (open.length) return "Skipped: branch still has an open PR";
  }
  // The lease also protects commits pushed between ls-remote and deletion.
  // The remote is fixed to upstream; no PR-controlled URL or shell command.
  git([
    "-c",
    "credential.helper=",
    "-c",
    "credential.helper=!gh auth git-credential",
    "push",
    `--force-with-lease=${ref}:${target.sha}`,
    remote,
    `:${ref}`,
  ]);
  return `Deleted upstream topic branch ${JSON.stringify(target.branch)}`;
}

if (
  process.argv[1] &&
  resolve(process.argv[1]) === fileURLToPath(import.meta.url)
) {
  try {
    console.log(
      cleanup(JSON.parse(readFileSync(process.env.GITHUB_EVENT_PATH, "utf8"))),
    );
  } catch (error) {
    console.error(error.message);
    process.exitCode = 1;
  }
}

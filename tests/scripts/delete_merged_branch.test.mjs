// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { mock, test } from "node:test";

import {
  candidate,
  cleanup,
  remote,
  repository,
} from "../../scripts/ci/delete_merged_branch.mjs";

function event(branch = "chore/delete-merged-upstream-branches") {
  const repo = { id: 1234, full_name: repository, default_branch: "main" };
  return {
    action: "closed",
    repository: { ...repo },
    pull_request: {
      merged: true,
      head: { repo: { ...repo }, ref: branch, sha: "1".repeat(40) },
      base: { repo: { ...repo }, ref: "main" },
    },
  };
}

function options(payload, overrides = {}) {
  return {
    eventName: "pull_request_target",
    runningRepository: repository,
    api: mock.fn((path) =>
      path.includes("/pulls?") ? [] : payload.repository,
    ),
    git: mock.fn((args) =>
      args[0] === "ls-remote"
        ? `${payload.pull_request.head.sha}\trefs/heads/${payload.pull_request.head.ref}\n`
        : "",
    ),
    ...overrides,
  };
}

test("accepts each documented upstream topic prefix", () => {
  for (const prefix of ["chore", "feat", "fix", "docs", "test", "refactor"]) {
    assert.equal(candidate(event(`${prefix}/topic`)).branch, `${prefix}/topic`);
  }
});

test("never deletes main, release lines, the default branch, or non-topic branches", () => {
  for (const name of [
    "main",
    "release",
    "release/0.7",
    "release/0.7.1",
    "release/next",
    "releases/0.7",
    "docs-website",
    "main-merge-release/0.7",
  ]) {
    const payload = event(name);
    const opts = options(payload);
    cleanup(payload, opts);
    assert.equal(opts.git.mock.callCount(), 0, name);
    assert.equal(opts.api.mock.callCount(), 0, name);
  }
  const payload = event("feat/development");
  payload.repository.default_branch = "feat/development";
  assert.equal(candidate(payload), null);
});

test("rejects forks, deleted source repos, unmerged closures and incomplete identities", () => {
  const changes = [
    (p) => {
      p.action = "opened";
    },
    (p) => {
      p.pull_request.merged = false;
    },
    (p) => {
      p.pull_request.head.repo = null;
    },
    (p) => {
      p.pull_request.head.repo.id = 5678;
    },
    (p) => {
      p.pull_request.head.repo.full_name = "contributor/NeMo-Fabric";
    },
    (p) => {
      delete p.repository.id;
      delete p.pull_request.head.repo.id;
    },
    (p) => {
      p.pull_request.base.repo.full_name = "contributor/NeMo-Fabric";
    },
    (p) => {
      p.pull_request.head.sha = "not-a-commit";
    },
    (p) => {
      p.pull_request.base.ref = p.pull_request.head.ref;
    },
  ];
  for (const change of changes) {
    const payload = event();
    change(payload);
    const opts = options(payload);
    cleanup(payload, opts);
    assert.equal(opts.git.mock.callCount(), 0);
    assert.equal(opts.api.mock.callCount(), 0);
  }
});

test("does not mutate refs in a fork's copy of the workflow or an ordinary PR run", () => {
  for (const override of [
    { runningRepository: "contributor/NeMo-Fabric" },
    { eventName: "pull_request" },
  ]) {
    const payload = event();
    const opts = options(payload, override);
    cleanup(payload, opts);
    assert.equal(opts.git.mock.callCount(), 0);
    assert.equal(opts.api.mock.callCount(), 0);
  }
});

test("preserves a newly selected default branch and branches used by other open PRs", () => {
  const payload = event();
  const current = options(payload, {
    api: () => ({
      ...payload.repository,
      default_branch: payload.pull_request.head.ref,
    }),
  });
  assert.match(cleanup(payload, current), /now exempt/);
  assert.equal(current.git.mock.callCount(), 0);
  for (const role of ["head", "base"]) {
    const open = options(payload, {
      api: (path) => {
        if (!path.includes("/pulls?")) return payload.repository;
        const query = new URLSearchParams(path.split("?")[1]);
        return query.has(role) ? [{ number: 2 }] : [];
      },
    });
    assert.match(cleanup(payload, open), /open PR/);
    assert.ok(
      open.git.mock.calls.every((call) => !call.arguments[0].includes("push")),
    );
  }
});

test("observes a PR opened during the remote-ref lookup before deleting", () => {
  const payload = event();
  let opened = false;
  const opts = options(payload);
  const readGit = opts.git;
  opts.git = mock.fn((args) => {
    if (args[0] === "ls-remote") opened = true;
    return readGit(args);
  });
  opts.api = (path) =>
    path.includes("/pulls?")
      ? opened
        ? [{ number: 2 }]
        : []
      : payload.repository;
  assert.match(cleanup(payload, opts), /open PR/);
  assert.ok(
    opts.git.mock.calls.every((call) => !call.arguments[0].includes("push")),
  );
});

test("skips absent and advanced branches; API failures never lead to a deletion", () => {
  const payload = event();
  for (const tip of [
    "",
    `${"2".repeat(40)}\trefs/heads/${payload.pull_request.head.ref}\n`,
  ]) {
    const opts = options(payload, {
      git: mock.fn((args) => (args[0] === "ls-remote" ? tip : "")),
    });
    assert.match(cleanup(payload, opts), /Skipped/);
    assert.ok(
      opts.git.mock.calls.every((call) => !call.arguments[0].includes("push")),
    );
  }
  const opts = options(payload, {
    api: () => {
      throw new Error("API unavailable");
    },
  });
  assert.throws(() => cleanup(payload, opts), /API unavailable/);
  assert.equal(opts.git.mock.callCount(), 0);
});

for (const race of [false, true]) {
  test(`real Git deletion ${race ? "preserves a racing commit" : "removes only the merged topic and tolerates retries"}`, () => {
    const root = mkdtempSync(join(tmpdir(), "fabric-branch-cleanup-"));
    const bare = join(root, "remote.git");
    const work = join(root, "work");
    const run = (cwd, args) =>
      execFileSync("git", ["-C", cwd, ...args], {
        encoding: "utf8",
        stdio: ["ignore", "pipe", "pipe"],
      }).trim();
    try {
      execFileSync("git", ["init", "--bare", "--initial-branch=main", bare], {
        stdio: "ignore",
      });
      execFileSync("git", ["init", "--initial-branch=main", work], {
        stdio: "ignore",
      });
      const commit = [
        "-c",
        "user.name=Branch Test",
        "-c",
        "user.email=test@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "--allow-empty",
        "-m",
      ];
      run(work, [...commit, "topic"]);
      const sha = run(work, ["rev-parse", "HEAD"]);
      const payload = event();
      const branch = payload.pull_request.head.ref;
      payload.pull_request.head.sha = sha;
      run(work, ["push", bare, `HEAD:refs/heads/${branch}`]);
      run(work, [...commit, "later work"]);
      const later = run(work, ["rev-parse", "HEAD"]);
      run(work, [
        "push",
        bare,
        "HEAD:refs/heads/main",
        "HEAD:refs/heads/release/0.7",
      ]);
      const opts = options(payload, {
        git: (args) => {
          if (race && args.includes("push"))
            run(bare, ["update-ref", `refs/heads/${branch}`, later]);
          return run(
            work,
            args.map((arg) => (arg === remote ? bare : arg)),
          );
        },
      });
      if (race) {
        assert.throws(() => cleanup(payload, opts));
        assert.equal(run(bare, ["rev-parse", `refs/heads/${branch}`]), later);
      } else {
        assert.match(cleanup(payload, opts), /Deleted/);
        assert.equal(run(bare, ["for-each-ref", `refs/heads/${branch}`]), "");
        assert.match(cleanup(payload, opts), /already absent/);
      }
      assert.equal(run(bare, ["rev-parse", "refs/heads/main"]), later);
      assert.equal(run(bare, ["rev-parse", "refs/heads/release/0.7"]), later);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });
}

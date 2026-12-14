// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  evaluate,
  isSignoff,
  pullRequestNumber,
  checkHead,
  plan,
  requiresApproval,
  run,
  teamSlug,
} from "../../scripts/ci/dependency_approval.mjs";

const requested = { requested_teams: [{ slug: teamSlug }] };
const unrequested = { requested_teams: [] };
const signoff = {
  body: "Approved for dependencies",
  author: { login: "approver", __typename: "User" },
  lastEditedAt: null,
  editor: null,
};
const history = [
  { event: "review_requested", requested_team: { slug: teamSlug } },
];

test("requests survive fulfillment and removal", () => {
  assert.equal(requiresApproval(requested, []), true);
  assert.equal(requiresApproval(unrequested, history), true);
  assert.equal(requiresApproval(unrequested, []), false);
});

test("only explicit correctly spelled human sign-off counts", () => {
  assert.equal(isSignoff(signoff), true);
  for (const body of [
    "Approved for Dependencies",
    "APPROVED FOR DEPENDENCIES",
    "approved for dependencies",
    "  ApPrOvEd FoR DePeNdEnCiEs\n",
  ]) {
    assert.equal(isSignoff({ ...signoff, body }), true);
  }
  for (const body of [
    "Approved for depenencies",
    "LGTM",
    "> Approved for dependencies",
    "Not Approved for dependencies",
    "Approved for dependencies later",
  ]) {
    assert.equal(isSignoff({ ...signoff, body }), false);
  }
  assert.equal(isSignoff({ ...signoff, author: { __typename: "Bot" } }), false);
});

test("edited or unverifiable sign-offs cannot impersonate an approver", async () => {
  for (const patch of [
    { lastEditedAt: "2026-12-11T20:00:00Z", editor: { login: "writer" } },
    { lastEditedAt: "2026-12-11T20:00:00Z", editor: { login: "approver" } },
    { lastEditedAt: undefined },
    { editor: { login: "writer" } },
  ]) {
    assert.equal(
      (
        await evaluate(requested, [], [{ ...signoff, ...patch }], async () => {
          throw new Error("must not check membership");
        })
      ).state,
      "failure",
    );
  }
  // Non-body activity must not revoke a valid sign-off.
  assert.equal(
    isSignoff({ ...signoff, updatedAt: "2026-12-11T20:00:00Z" }),
    true,
  );
});

test("requires active team membership and bypasses lookup for unrelated PRs", async () => {
  assert.equal(
    (await evaluate(requested, [], [signoff], async () => false)).state,
    "failure",
  );
  assert.equal(
    (await evaluate(requested, [], [signoff], async () => true)).state,
    "success",
  );
  assert.equal(
    (await evaluate(unrequested, history, [signoff], async () => true)).state,
    "success",
  );
  assert.equal((await evaluate(unrequested, [], [], null)).state, "success");
});

async function simulate({
  comments = [],
  reviews = [],
  membership = null,
  graphqlErrors = false,
  paginate = false,
  event = { issue: { number: 42 } },
  notification = "trusted",
  statuses = [],
  check = run,
  lookupError = false,
  baseBranch = "main",
  fileCount,
  sharedHead = false,
  peerBaseBranch = baseBranch,
  reverse = false,
  headMoved = false,
  cohortChanged = false,
  cohortClosed = false,
} = {}) {
  const cursors = [];
  const reviewCursors = [];
  const lookups = [];
  let cohortReads = 0;
  const notificationPath = ".github/workflows/dependency-approval-review.yml";
  const files =
    notification === "trusted"
      ? []
      : [
          {
            filename:
              notification === "renamed"
                ? ".github/workflows/renamed.yml"
                : notificationPath,
            previous_filename:
              notification === "renamed" ? notificationPath : undefined,
            status: notification === "missing" ? "removed" : "modified",
          },
        ];
  const pullRequest = {
    ...unrequested,
    state: "open",
    base: { ref: baseBranch },
    changed_files: fileCount ?? files.length,
  };
  const api = async (path, options) => {
    if (/\/pulls\/(42|43)\/files\?/.test(path)) {
      if (notification === "unavailable")
        throw new Error("PR files unavailable");
      return files;
    }
    if (path === "/graphql") {
      const kind = options.body.query.includes("latestOpinionatedReviews(")
        ? "reviews"
        : "comments";
      (kind === "reviews" ? reviewCursors : cursors).push(
        options.body.variables.cursor,
      );
      if (graphqlErrors === true || graphqlErrors === kind)
        return { errors: [{ message: "forbidden" }] };
      const firstPage = paginate && options.body.variables.cursor === null;
      return {
        data: {
          repository: {
            pullRequest: {
              [kind]: {
                nodes: firstPage ? [] : kind === "reviews" ? reviews : comments,
                pageInfo: {
                  hasNextPage: firstPage,
                  endCursor: firstPage ? "next" : null,
                },
              },
            },
          },
        },
      };
    }
    if (options?.method === "POST") {
      statuses.push({ path, ...options.body });
      return {};
    }
    if (path.includes("/commits/") && path.includes("/status?")) {
      const head = path.split("/commits/")[1].split("/")[0];
      const previous = [...statuses]
        .reverse()
        .find((status) => status.path.endsWith(`/statuses/${head}`));
      return { statuses: previous ? [previous] : [] };
    }
    if (path.includes("/pulls?state=open&")) {
      cohortReads++;
      if (cohortClosed && cohortReads > 1) return [];
      const prs = [
        { number: 42, head: { sha: "latest-head" } },
        {
          number: 43,
          head: { sha: sharedHead ? "latest-head" : "second-head" },
        },
      ];
      if (cohortChanged && cohortReads === 1) return [prs[0]];
      return reverse ? prs.reverse() : prs;
    }
    if (path.endsWith("/pulls/43")) {
      lookups.push(43);
      return {
        ...pullRequest,
        base: { ref: peerBaseBranch },
        head: { sha: sharedHead ? "latest-head" : "second-head" },
      };
    }
    if (path.endsWith("/pulls/42")) {
      lookups.push(42);
      if (lookupError) throw new Error("PR lookup unavailable");
      return {
        ...pullRequest,
        state: cohortClosed ? "closed" : "open",
        head: { sha: headMoved ? "moved-head" : "latest-head" },
      };
    }
    if (/\/issues\/(42|43)\/timeline\?/.test(path)) return history;
    throw new Error(`Unexpected path ${path}`);
  };
  let error;
  try {
    const args = [
      {
        repository: { full_name: "NVIDIA/NeMo-Fabric", default_branch: "main" },
        ...event,
      },
      ...(check === checkHead ? ["latest-head"] : []),
      api,
      membership,
    ];
    await check(...args);
  } catch (caught) {
    error = caught;
  }
  return { statuses, cursors, reviewCursors, lookups, error };
}

test("comment events publish a status on the current PR head", async () => {
  const { statuses, error } = await simulate({
    comments: [signoff],
    membership: async () => ({ state: "active" }),
  });
  assert.equal(error, undefined);
  assert.deepEqual(
    statuses.map((s) => s.state),
    ["pending", "success"],
  );
  assert.ok(statuses.every((s) => s.path.endsWith("/statuses/latest-head")));
});

test("a new peer or an empty cohort cannot inherit an evaluated success", async () => {
  for (const changes of [
    { cohortChanged: true, sharedHead: true },
    { cohortClosed: true },
  ]) {
    const result = await simulate({
      ...changes,
      check: checkHead,
      comments: [signoff],
      membership: async () => ({ state: "active" }),
    });
    assert.match(result.error.message, /Open PRs changed/);
    assert.equal(result.statuses.at(-1).state, "failure");
  }
});

test("deleted sign-off and inactive members fail", async () => {
  assert.equal((await simulate()).statuses.at(-1).state, "failure");
  assert.equal(
    (
      await simulate({
        comments: [signoff],
        membership: async () => ({ state: "pending" }),
      })
    ).statuses.at(-1).state,
    "failure",
  );
});

test("missing membership credentials, API errors and GraphQL errors fail closed", async () => {
  for (const options of [
    { comments: [signoff] },
    {
      comments: [signoff],
      membership: async () => {
        throw new Error("forbidden");
      },
    },
    { graphqlErrors: true },
    { graphqlErrors: "reviews" },
  ]) {
    const { statuses, error } = await simulate(options);
    assert.ok(error);
    assert.equal(statuses.at(-1).state, "failure");
  }
});

test("checks comments beyond the first GraphQL page", async () => {
  const { statuses, cursors, error } = await simulate({
    comments: [signoff],
    membership: async () => ({ state: "active" }),
    paginate: true,
  });
  assert.equal(error, undefined);
  assert.deepEqual(cursors, [null, "next"]);
  assert.equal(statuses.at(-1).state, "success");
});

test("accepts an unedited approval review from an active dependency approver", async () => {
  const { statuses, error } = await simulate({
    reviews: [
      { ...signoff, body: "Approved for Dependencies", state: "APPROVED" },
    ],
    membership: async () => ({ state: "active" }),
  });
  assert.equal(error, undefined);
  assert.equal(statuses.at(-1).state, "success");
});

test("rejects dismissed, pending, non-approval, edited, and non-member reviews", async () => {
  for (const patch of [
    { state: "DISMISSED" },
    { state: "PENDING" },
    { state: "COMMENTED" },
    { state: "CHANGES_REQUESTED" },
    { lastEditedAt: "2026-12-14T20:00:00Z" },
    { editor: { login: "writer" } },
    { body: "Not Approved for dependencies" },
    { author: { login: "bot", __typename: "Bot" } },
  ]) {
    const { statuses, error } = await simulate({
      reviews: [{ ...signoff, state: "APPROVED", ...patch }],
      membership: async () => {
        throw new Error("must not check membership");
      },
    });
    assert.equal(error, undefined);
    assert.equal(statuses.at(-1).state, "failure");
  }
  const { statuses } = await simulate({
    reviews: [{ ...signoff, state: "APPROVED" }],
    membership: async () => ({ state: "pending" }),
  });
  assert.equal(statuses.at(-1).state, "failure");
});

test("manual rechecks read the latest PR state", async () => {
  for (const event of [{ inputs: { pull_request_number: "42" } }]) {
    const { statuses, error } = await simulate({
      event,
      reviews: [{ ...signoff, state: "APPROVED" }],
      membership: async () => ({ state: "active" }),
    });
    assert.equal(error, undefined);
    assert.equal(statuses.at(-1).state, "success");
    assert.ok(statuses.every((s) => s.path.endsWith("/statuses/latest-head")));
  }
  for (const value of ["", "0", "-1", "42; echo test", "9007199254740992"]) {
    assert.throws(() =>
      pullRequestNumber({ inputs: { pull_request_number: value } }),
    );
  }
  assert.throws(() =>
    pullRequestNumber({ workflow_run: { event: "push", display_title: "42" } }),
  );
});

test("paginates reviews and retains an independent comment after review dismissal", async () => {
  const { statuses, reviewCursors, error } = await simulate({
    reviews: [{ ...signoff, state: "APPROVED" }],
    membership: async () => ({ state: "active" }),
    paginate: true,
  });
  assert.equal(error, undefined);
  assert.deepEqual(reviewCursors, [null, "next"]);
  assert.equal(statuses.at(-1).state, "success");
  const retained = await simulate({
    comments: [signoff],
    reviews: [{ ...signoff, state: "DISMISSED" }],
    membership: async () => ({ state: "active" }),
  });
  assert.equal(retained.statuses.at(-1).state, "success");
});

test("verified comments remain sufficient when review reads or notifications are unavailable", async () => {
  for (const options of [
    { graphqlErrors: "reviews" },
    { notification: "modified" },
    { notification: "missing" },
  ]) {
    const result = await simulate({
      ...options,
      comments: [signoff],
      membership: async () => ({ state: "active" }),
    });
    assert.equal(result.error, undefined);
    assert.equal(result.statuses.at(-1).state, "success");
    assert.deepEqual(result.reviewCursors, []);
  }
});

test("review-only grants must retain the default-branch notification workflow", async () => {
  for (const notification of [
    "modified",
    "missing",
    "renamed",
    "unavailable",
  ]) {
    const result = await simulate({
      notification,
      reviews: [{ ...signoff, state: "APPROVED" }],
      membership: async () => {
        throw new Error(
          "must not check membership with unverified notifications",
        );
      },
    });
    assert.equal(result.statuses.at(-1).state, "failure");
    if (notification !== "unavailable") {
      assert.equal(result.error, undefined);
      assert.match(
        result.statuses.at(-1).description,
        /standalone approval comment/,
      );
    } else {
      assert.match(result.error.message, /PR files unavailable/);
    }
  }
});

test("review-only grants reject incomplete file lists and non-default bases", async () => {
  for (const options of [{ fileCount: 3001 }, { baseBranch: "release" }]) {
    const result = await simulate({
      ...options,
      reviews: [{ ...signoff, state: "APPROVED" }],
      membership: async () => {
        throw new Error("must not check unverified review membership");
      },
    });
    assert.equal(result.statuses.at(-1).state, "failure");
    if (options.fileCount)
      assert.match(result.error.message, /complete pull request file list/);
    else assert.equal(result.error, undefined);
  }
});

test("reconciliation replaces review success after a missed dismissal or edit event", async () => {
  for (const patch of [
    { state: "DISMISSED" },
    { state: "CHANGES_REQUESTED" },
    { lastEditedAt: "2026-12-14T20:00:00Z" },
  ]) {
    const statuses = [];
    await simulate({
      statuses,
      reviews: [{ ...signoff, state: "APPROVED" }],
      membership: async () => ({ state: "active" }),
    });
    assert.equal(statuses.at(-1).state, "success");
    const result = await simulate({
      statuses,
      check: checkHead,
      reviews: [{ ...signoff, state: "APPROVED", ...patch }],
      membership: async () => ({ state: "active" }),
    });
    assert.equal(result.error, undefined);
    for (const sha of ["latest-head"]) {
      assert.equal(
        statuses
          .filter((status) => status.path.endsWith(`/statuses/${sha}`))
          .at(-1).state,
        "failure",
      );
    }
  }
});

test("head evaluation continues after a peer lookup error and recovers on the next pass", async () => {
  const options = {
    check: checkHead,
    sharedHead: true,
    comments: [signoff],
    membership: async () => ({ state: "active" }),
  };
  const first = await simulate({ ...options, lookupError: true });
  assert.ok(first.error instanceof AggregateError);
  assert.equal(first.error.errors.length, 1);
  assert.deepEqual(first.lookups, [42, 43]);
  assert.equal(first.statuses.at(-1).state, "failure");
  const recovered = await simulate(options);
  assert.equal(recovered.error, undefined);
  assert.equal(
    recovered.statuses.filter((status) => status.state === "success").length,
    1,
  );
});

test("a shared head fails if any open PR is ineligible, regardless of order", async () => {
  for (const reverse of [false, true]) {
    const result = await simulate({
      check: checkHead,
      sharedHead: true,
      reverse,
      peerBaseBranch: "release",
      reviews: [{ ...signoff, state: "APPROVED" }],
      membership: async () => ({ state: "active" }),
    });
    assert.equal(result.error, undefined);
    assert.deepEqual(
      result.statuses.map((status) => status.state),
      ["failure"],
    );
  }
});

test("unchanged head decisions do not consume the status history", async () => {
  const statuses = [];
  const options = {
    check: checkHead,
    statuses,
    comments: [signoff],
    membership: async () => ({ state: "active" }),
  };
  for (let i = 0; i < 600; i++) {
    const result = await simulate(options);
    assert.equal(result.error, undefined);
  }
  assert.equal(statuses.length, 1);
  assert.equal(statuses[0].state, "success");
  const withdrawn = await simulate({ ...options, comments: [] });
  assert.equal(withdrawn.error, undefined);
  assert.equal(statuses.length, 2);
  assert.equal(statuses.at(-1).state, "failure");
});

test("bulk plans dispatch all overflow heads without exceeding 256 matrix jobs", async () => {
  const open = Array.from({ length: 260 }, (_, index) => ({
    number: index + 1,
    head: { sha: `head-${index + 1}` },
  }));
  const dispatched = [];
  const api = async (path, options) => {
    if (path.includes("/pulls?state=open&")) {
      const page = Number(
        new URL(`https://api.github.com${path}`).searchParams.get("page"),
      );
      return open.slice((page - 1) * 100, page * 100);
    }
    assert.equal(
      path,
      "/repos/NVIDIA/NeMo-Fabric/actions/workflows/dependency-approval.yml/dispatches",
    );
    assert.equal(options.method, "POST");
    assert.equal(options.body.ref, "main");
    dispatched.push(Number(options.body.inputs.pull_request_number));
    return {};
  };
  const matrix = await plan(
    { repository: { full_name: "NVIDIA/NeMo-Fabric", default_branch: "main" } },
    api,
    true,
  );
  assert.equal(matrix.include.length, 256);
  assert.deepEqual(dispatched, [257, 258, 259, 260]);
  assert.equal(
    new Set([
      ...matrix.include.map((entry) => entry.head),
      ...dispatched.map((number) => `head-${number}`),
    ]).size,
    260,
  );
});

test("a moved head is not published under the previous head's lock", async () => {
  const result = await simulate({
    check: checkHead,
    headMoved: true,
    comments: [signoff],
    membership: async () => ({ state: "active" }),
  });
  assert.ok(result.error);
  assert.ok(
    result.statuses.every((status) =>
      status.path.endsWith("/statuses/latest-head"),
    ),
  );
  assert.equal(result.statuses.at(-1).state, "failure");
});

test("bulk and targeted plans use identical head keys without reading approval data", async () => {
  const event = {
    repository: { full_name: "NVIDIA/NeMo-Fabric" },
    issue: { number: 42 },
  };
  const open = [
    { number: 42, head: { sha: "shared" } },
    { number: 43, head: { sha: "shared" } },
    { number: 44, head: { sha: "other" } },
  ];
  const api = async (path) => {
    if (path.includes("/pulls?state=open&")) return open;
    if (path.endsWith("/pulls/42")) return { ...open[0], state: "open" };
    throw new Error(`Unexpected planning read ${path}`);
  };
  const bulk = await plan(event, api, true);
  assert.deepEqual(bulk.include, [{ head: "shared" }, { head: "other" }]);
  assert.deepEqual((await plan(event, api)).include, [bulk.include[0]]);
  // A modified display title cannot redirect the notification to PR 44.
  const notification = {
    repository: event.repository,
    workflow_run: {
      event: "pull_request_review",
      head_sha: "shared",
      display_title: "44",
      pull_requests: [],
    },
  };
  assert.deepEqual((await plan(notification, api)).include, [bulk.include[0]]);
  notification.workflow_run.pull_requests = [{ number: 43 }];
  assert.deepEqual((await plan(notification, api)).include, [bulk.include[0]]);
});

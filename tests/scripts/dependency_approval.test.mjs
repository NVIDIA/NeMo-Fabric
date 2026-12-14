// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  evaluate,
  isSignoff,
  pullRequestNumber,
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
} = {}) {
  const statuses = [];
  const cursors = [];
  const reviewCursors = [];
  const api = async (path, options) => {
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
    if (path.endsWith("/pulls/42"))
      return { ...unrequested, state: "open", head: { sha: "latest-head" } };
    if (path.includes("/issues/42/timeline?")) return history;
    throw new Error(`Unexpected path ${path}`);
  };
  let error;
  try {
    await run(
      {
        repository: { full_name: "NVIDIA/NeMo-Fabric" },
        ...event,
      },
      api,
      membership,
    );
  } catch (caught) {
    error = caught;
  }
  return { statuses, cursors, reviewCursors, error };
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
    {
      comments: [signoff],
      graphqlErrors: "reviews",
      membership: async () => ({ state: "active" }),
    },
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

test("review notifications and manual rechecks read the latest PR state", async () => {
  for (const event of [
    {
      workflow_run: {
        event: "pull_request_review",
        display_title: "42",
        pull_requests: [],
      },
    },
    { inputs: { pull_request_number: "42" } },
  ]) {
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

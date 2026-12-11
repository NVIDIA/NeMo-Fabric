// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import test from "node:test";
import {
  evaluate,
  isSignoff,
  requiresApproval,
  run,
  teamSlug,
} from "../../scripts/ci/dependency_approval.mjs";

const requested = { requested_teams: [{ slug: teamSlug }] };
const unrequested = { requested_teams: [] };
const signoff = {
  body: "Approved for dependencies",
  user: { login: "approver", type: "User" },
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
    "Approved for depenencies",
    "LGTM",
    "> Approved for dependencies",
    "Not Approved for dependencies",
    "Approved for dependencies later",
  ]) {
    assert.equal(isSignoff({ ...signoff, body }), false);
  }
  assert.equal(isSignoff({ ...signoff, user: { type: "Bot" } }), false);
});

test("ordinary approval does not satisfy the gate", async () => {
  assert.equal(
    (
      await evaluate(
        requested,
        [],
        [],
        [{ ...signoff, body: "LGTM", state: "APPROVED" }],
        async () => true,
      )
    ).state,
    "failure",
  );
});

test("requires active membership and ignores dismissed reviews", async () => {
  assert.equal(
    (await evaluate(requested, [], [signoff], [], async () => false)).state,
    "failure",
  );
  assert.equal(
    (await evaluate(requested, [], [signoff], [], async () => true)).state,
    "success",
  );
  assert.equal(
    (
      await evaluate(
        unrequested,
        history,
        [],
        [{ ...signoff, state: "COMMENTED" }],
        async () => true,
      )
    ).state,
    "success",
  );
  assert.equal(
    (
      await evaluate(
        requested,
        [],
        [],
        [{ ...signoff, state: "DISMISSED" }],
        async () => true,
      )
    ).state,
    "failure",
  );
  assert.equal(
    (await evaluate(unrequested, [], [], [], null)).state,
    "success",
  );
});

async function simulate(comments, membership) {
  const statuses = [];
  const api = async (path, options) => {
    if (options?.method === "POST") {
      statuses.push({ path, ...options.body });
      return {};
    }
    if (path.endsWith("/pulls/42"))
      return { ...unrequested, state: "open", head: { sha: "latest-head" } };
    if (path.includes("/timeline?")) return history;
    if (path.includes("/comments?")) return comments;
    if (path.includes("/reviews?")) return [];
    throw new Error(`Unexpected path ${path}`);
  };
  try {
    await run(
      {
        repository: { full_name: "NVIDIA/NeMo-Fabric" },
        issue: { number: 42 },
      },
      api,
      membership,
    );
  } catch (error) {
    assert.match(error.message, /forbidden|Configure/);
  }
  return statuses;
}

test("comment events publish on the current head", async () => {
  const statuses = await simulate([signoff], async () => ({ state: "active" }));
  assert.deepEqual(
    statuses.map((s) => s.state),
    ["pending", "success"],
  );
  assert.ok(statuses.every((s) => s.path.endsWith("/statuses/latest-head")));
});

test("deleted approval, missing credentials and API failures block", async () => {
  assert.equal((await simulate([], null)).at(-1).state, "failure");
  assert.equal((await simulate([signoff], null)).at(-1).state, "failure");
  assert.equal(
    (
      await simulate([signoff], async () => {
        throw new Error("forbidden");
      })
    ).at(-1).state,
    "failure",
  );
});

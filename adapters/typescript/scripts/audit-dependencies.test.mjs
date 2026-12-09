// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { test } from "node:test";

import { checkAudit } from "./audit-dependencies.mjs";

const report = {
  metadata: {
    vulnerabilities: { low: 10, moderate: 0, high: 0, critical: 0 },
  },
  vulnerabilities: {},
};

test("allows an audit report without high- or critical-severity findings", () => {
  assert.equal(checkAudit(report).high, 0);
});

test("rejects a high-severity package", () => {
  const changed = structuredClone(report);
  changed.metadata.vulnerabilities.high = 1;
  changed.vulnerabilities.other = { name: "other", severity: "high" };
  assert.throws(() => checkAudit(changed));
});

test("rejects a critical-severity package", () => {
  const changed = structuredClone(report);
  changed.metadata.vulnerabilities.critical = 1;
  changed.vulnerabilities.other = { name: "other", severity: "critical" };
  assert.throws(() => checkAudit(changed));
});

test("rejects a severe finding omitted from the summary counts", () => {
  const changed = structuredClone(report);
  changed.vulnerabilities.other = { name: "other", severity: "high" };
  assert.throws(() => checkAudit(changed));
});

const advisory = {
  name: "zod",
  severity: "high",
  url: "https://github.com/advisories/GHSA-mrhx-c7xc-m3w5",
  range: "<4.6.6",
};
const zodPath = "node_modules/@factory/droid-sdk/node_modules/zod";
const exceptionLock = {
  packages: {
    [zodPath]: { version: "3.25.76" },
    "node_modules/zod": { version: "4.1.8" },
    "node_modules/@factory/droid-sdk": { version: "0.9.1" },
    "node_modules/@opencode/core": { version: "2.0.23" },
    "node_modules/@opencode/plugin": { version: "2.0.23" },
  },
};
function exceptionReport() {
  const findings = {
    zod: { name: "zod", severity: "high", nodes: [zodPath], via: [advisory] },
    "@factory/droid-sdk": {
      name: "@factory/droid-sdk", severity: "high",
      nodes: ["node_modules/@factory/droid-sdk"], via: ["zod", "uuid"],
    },
    uuid: { name: "uuid", severity: "moderate", via: [] },
    "@opencode/core": {
      name: "@opencode/core", severity: "high",
      nodes: ["node_modules/@opencode/core"], via: ["@opencode/plugin", "zod"],
    },
    "@opencode/plugin": {
      name: "@opencode/plugin", severity: "high",
      nodes: ["node_modules/@opencode/plugin"], via: ["@opencode/core"],
    },
  };
  return structuredClone({
    vulnerabilities: findings,
    metadata: { vulnerabilities: { high: 4, critical: 0, moderate: 1, low: 0 } },
  });
}

test("allows only the known Zod advisory and propagated SDK findings, including cycles", () => {
  assert.equal(checkAudit(exceptionReport(), exceptionLock).high, 4);
});

test("allows removal of a patched dependency from the audit report", () => {
  const changed = exceptionReport();
  delete changed.vulnerabilities["@factory/droid-sdk"];
  changed.metadata.vulnerabilities.high--;
  assert.equal(checkAudit(changed, exceptionLock).high, 3);
});

for (const [description, mutate] of [
  ["a second high advisory on Zod", (r) => r.vulnerabilities.zod.via.push({ ...advisory, url: "https://github.com/advisories/OTHER" })],
  ["a new high advisory on an approved parent", (r) => r.vulnerabilities["@opencode/core"].via.push({ ...advisory })],
  ["a changed advisory range", (r) => { r.vulnerabilities.zod.via[0].range = "*"; }],
  ["an additional Zod install path", (r) => r.vulnerabilities.zod.nodes.push("node_modules/other/node_modules/zod")],
  ["the patched OpenCode Zod install path", (r) => r.vulnerabilities.zod.nodes.push("node_modules/zod")],
  ["an additional SDK install path", (r) => r.vulnerabilities["@factory/droid-sdk"].nodes.push("other")],
  ["a critical finding", (r) => { r.vulnerabilities.zod.severity = "critical"; r.metadata.vulnerabilities.high--; r.metadata.vulnerabilities.critical++; }],
  ["an unrelated high package", (r) => { r.vulnerabilities.other = { name: "other", severity: "high", nodes: ["node_modules/other"], via: ["zod"] }; r.metadata.vulnerabilities.high++; }],
  ["an unresolved dependency reference", (r) => r.vulnerabilities["@factory/droid-sdk"].via.push("missing")],
  ["a cycle without an approved cause", (r) => { r.vulnerabilities["@opencode/core"].via = ["@opencode/plugin"]; }],
  ["a missing Zod advisory", (r) => { r.vulnerabilities.zod.via = []; }],
  ["an audit service error", (r) => { r.error = { code: "E503" }; }],
  ["an inconsistent high count", (r) => { r.metadata.vulnerabilities.high--; }],
]) {
  test(`rejects ${description}`, () => {
    const changed = exceptionReport();
    mutate(changed);
    assert.throws(() => checkAudit(changed, exceptionLock));
  });
}

for (const path of [zodPath, "node_modules/@factory/droid-sdk"]) {
  test(`rejects a changed or missing locked version at ${path}`, () => {
    const changed = structuredClone(exceptionLock);
    changed.packages[path].version = "99.0.0";
    assert.throws(() => checkAudit(exceptionReport(), changed));
    delete changed.packages[path];
    assert.throws(() => checkAudit(exceptionReport(), changed));
  });
}

const picomatchAdvisory = {
  name: "picomatch",
  severity: "high",
  url: "https://github.com/advisories/GHSA-fc5q-39xc-vjpf",
  range: "<=4.0.7",
};

function picomatchFixture(scope) {
  const packages =
    scope === "contract"
      ? {
          picomatch: ["node_modules/picomatch", "4.0.5", [picomatchAdvisory]],
          fdir: ["node_modules/fdir", "6.5.0", ["picomatch"]],
          tinyglobby: [
            "node_modules/tinyglobby",
            "0.2.17",
            ["fdir", "picomatch"],
          ],
          "json-schema-to-typescript": [
            "node_modules/json-schema-to-typescript",
            "15.0.4",
            ["tinyglobby"],
          ],
        }
      : {
          picomatch: ["node_modules/picomatch", "4.0.7", [picomatchAdvisory]],
          fdir: [
            "node_modules/tinyglobby/node_modules/fdir",
            "6.5.0",
            ["picomatch"],
          ],
          tinyglobby: [
            "node_modules/tinyglobby",
            "0.2.17",
            ["fdir", "picomatch"],
          ],
          "@parcel/watcher": [
            "node_modules/@parcel/watcher",
            "2.6.0",
            ["picomatch"],
          ],
          "node-gyp": ["node_modules/node-gyp", "12.4.0", ["tinyglobby"]],
          "@npmcli/run-script": [
            "node_modules/@npmcli/run-script",
            "10.0.4",
            ["node-gyp"],
          ],
        };
  const audit = structuredClone(report);
  const lock = { packages: {} };
  for (const [name, [path, version, via]] of Object.entries(packages)) {
    audit.vulnerabilities[name] = structuredClone({
      name,
      severity: "high",
      nodes: [path],
      via,
    });
    lock.packages[path] = { version };
    audit.metadata.vulnerabilities.high++;
  }
  return { audit, lock };
}

for (const scope of ["contract", "adapters"]) {
  test(`${scope}: allows the exact picomatch advisory and known parent findings`, () => {
    const { audit, lock } = picomatchFixture(scope);
    assert.equal(
      checkAudit(audit, lock, scope).high,
      scope === "contract" ? 4 : 6,
    );
  });

  for (const [description, mutate] of [
    [
      "a second high advisory",
      (r) =>
        r.vulnerabilities.picomatch.via.push({
          ...picomatchAdvisory,
          url: "https://github.com/advisories/OTHER",
        }),
    ],
    [
      "a changed advisory range",
      (r) => {
        r.vulnerabilities.picomatch.via[0].range = "*";
      },
    ],
    [
      "a changed advisory package",
      (r) => {
        r.vulnerabilities.picomatch.via[0].name = "other";
      },
    ],
    [
      "a new high advisory on a parent",
      (r) => r.vulnerabilities.tinyglobby.via.push({ ...picomatchAdvisory }),
    ],
    [
      "an additional picomatch path",
      (r) =>
        r.vulnerabilities.picomatch.nodes.push(
          "node_modules/other/node_modules/picomatch",
        ),
    ],
    [
      "an additional parent path",
      (r) =>
        r.vulnerabilities.tinyglobby.nodes.push(
          "node_modules/other/node_modules/tinyglobby",
        ),
    ],
    [
      "a critical finding",
      (r) => {
        r.vulnerabilities.picomatch.severity = "critical";
        r.metadata.vulnerabilities.high--;
        r.metadata.vulnerabilities.critical++;
      },
    ],
    [
      "an unrelated high package",
      (r) => {
        r.vulnerabilities.other = {
          name: "other",
          severity: "high",
          nodes: ["node_modules/other"],
          via: ["picomatch"],
        };
        r.metadata.vulnerabilities.high++;
      },
    ],
    [
      "a parent cycle without the advisory",
      (r) => {
        r.vulnerabilities.fdir.via = ["tinyglobby"];
        r.vulnerabilities.tinyglobby.via = ["fdir"];
      },
    ],
    [
      "a missing root finding",
      (r) => {
        delete r.vulnerabilities.picomatch;
        r.metadata.vulnerabilities.high--;
      },
    ],
    [
      "an audit service error",
      (r) => {
        r.error = { code: "E503" };
      },
    ],
    [
      "an inconsistent high count",
      (r) => {
        r.metadata.vulnerabilities.high--;
      },
    ],
  ]) {
    test(`${scope}: rejects ${description}`, () => {
      const { audit, lock } = picomatchFixture(scope);
      mutate(audit);
      assert.throws(() => checkAudit(audit, lock, scope));
    });
  }

  test(`${scope}: rejects changed or missing locked versions for every excepted package`, () => {
    const { audit, lock } = picomatchFixture(scope);
    for (const path of Object.keys(lock.packages)) {
      const changed = structuredClone(lock);
      changed.packages[path].version = "99.0.0";
      assert.throws(() => checkAudit(audit, changed, scope), path);
      delete changed.packages[path];
      assert.throws(() => checkAudit(audit, changed, scope), path);
    }
  });
}

test("allows both existing Zod and picomatch exceptions in the adapter scope", () => {
  const { audit, lock } = picomatchFixture("adapters");
  const zod = exceptionReport();
  Object.assign(audit.vulnerabilities, zod.vulnerabilities);
  Object.assign(lock.packages, exceptionLock.packages);
  audit.metadata.vulnerabilities.high += zod.metadata.vulnerabilities.high;
  assert.equal(checkAudit(audit, lock).high, 10);
});

test("keeps the Zod exception out of the contract scope", () => {
  assert.throws(() => checkAudit(exceptionReport(), exceptionLock, "contract"));
});

test("rejects a lockfile from the other TypeScript scope", () => {
  const contract = picomatchFixture("contract");
  const adapters = picomatchFixture("adapters");
  assert.throws(() => checkAudit(contract.audit, adapters.lock, "contract"));
  assert.throws(() => checkAudit(adapters.audit, contract.lock, "adapters"));
});

const tarNow = Date.parse("2026-12-02T12:00:00Z");
const tarDeadline = Date.parse("2026-12-10T00:00:00Z");
const tarAdvisory = {
  name: "tar",
  severity: "high",
  url: "https://github.com/advisories/GHSA-mhqm-9wj8-w7r4",
  range: "<8.0.0",
};

function tarFixture() {
  const audit = structuredClone(report);
  const lock = { packages: {} };
  for (const [name, version, via] of [
    [
      "tar",
      "7.5.24",
      [
        tarAdvisory,
        {
          ...tarAdvisory,
          url: "https://github.com/advisories/GHSA-7c32-79xj-j3jp",
          range: "<8.0.2",
        },
        {
          ...tarAdvisory,
          url: "https://github.com/advisories/GHSA-p96f-8xj2-g85p",
          range: ">=7.0.0 <8.0.0",
          severity: "moderate",
        },
      ],
    ],
    ["pacote", "21.5.1", ["tar"]],
    ["node-gyp", "12.4.0", ["tar"]],
    ["@opencode/util", "2.0.23", ["pacote"]],
  ]) {
    const path = `node_modules/${name}`;
    audit.vulnerabilities[name] = structuredClone({
      name,
      severity: "high",
      nodes: [path],
      via,
    });
    lock.packages[path] = { version, dev: true };
    audit.metadata.vulnerabilities.high++;
  }
  return { audit, lock };
}

test("tar: allows the enumerated advisories and exact development parent paths before expiry", () => {
  const { audit, lock } = tarFixture();
  assert.equal(checkAudit(audit, lock, "adapters", tarNow).high, 4);
  assert.equal(checkAudit(audit, lock, "adapters", tarDeadline - 1).high, 4);
});

for (const id of [
  "GHSA-xm6h-2993-3ch9",
  "GHSA-9hmx-4f52-v64x",
  "GHSA-9239-v992-p74f",
  "GHSA-5qxq-cgm8-6j7r",
  "GHSA-343g-5v7x-x325",
]) {
  test(`tar: allows reviewed ${id} only with the approved range and severity`, () => {
    const { audit, lock } = tarFixture();
    const cause = {
      ...tarAdvisory,
      url: `https://github.com/advisories/${id}`,
    };
    audit.vulnerabilities.tar.via.push(cause);
    assert.equal(checkAudit(audit, lock, "adapters", tarNow).high, 4);
    assert.throws(
      () => checkAudit(audit, lock, "adapters", tarDeadline),
      /expired/,
    );
    cause.range = "*";
    assert.throws(() => checkAudit(audit, lock, "adapters", tarNow));
    cause.range = "<8.0.0";
    cause.severity = "moderate";
    assert.throws(() => checkAudit(audit, lock, "adapters", tarNow));
    cause.severity = "critical";
    assert.throws(() => checkAudit(audit, lock, "adapters", tarNow));
  });
}

for (const now of [tarDeadline, tarDeadline + 1, NaN]) {
  test(`tar: rejects an expired exception or invalid clock (${now})`, () => {
    const { audit, lock } = tarFixture();
    assert.throws(() => checkAudit(audit, lock, "adapters", now), /expired/);
  });
}

test("tar: removing all affected findings needs no exception after expiry", () => {
  assert.equal(checkAudit(report, {}, "adapters", tarDeadline).high, 0);
});

test("tar: never extends the contract audit policy", () => {
  const { audit, lock } = tarFixture();
  assert.throws(() => checkAudit(audit, lock, "contract", tarNow));
});

for (const [description, mutate] of [
  [
    "a new high advisory",
    (r) =>
      r.vulnerabilities.tar.via.push({
        ...tarAdvisory,
        url: "https://github.com/advisories/OTHER",
      }),
  ],
  [
    "a new moderate advisory on tar",
    (r) =>
      r.vulnerabilities.tar.via.push({
        ...tarAdvisory,
        severity: "moderate",
        url: "https://github.com/advisories/OTHER",
      }),
  ],
  [
    "a changed advisory range",
    (r) => {
      r.vulnerabilities.tar.via[0].range = "*";
    },
  ],
  [
    "a changed advisory name",
    (r) => {
      r.vulnerabilities.tar.via[0].name = "other";
    },
  ],
  [
    "a changed moderate advisory severity",
    (r) => {
      r.vulnerabilities.tar.via[2].severity = "high";
    },
  ],
  [
    "a new advisory on an approved parent",
    (r) => r.vulnerabilities.pacote.via.push(tarAdvisory),
  ],
  [
    "an unknown dependency reference",
    (r) => r.vulnerabilities.pacote.via.push("missing"),
  ],
  [
    "a parent cycle without tar",
    (r) => {
      r.vulnerabilities.pacote.via = ["@opencode/util"];
    },
  ],
  [
    "a missing advisory root",
    (r) => {
      delete r.vulnerabilities.tar;
      r.metadata.vulnerabilities.high--;
    },
  ],
  [
    "a missing root advisory",
    (r) => {
      r.vulnerabilities.tar.via = [];
    },
  ],
  [
    "an unrelated high finding",
    (r) => {
      r.vulnerabilities.other = {
        name: "other",
        severity: "high",
        nodes: ["node_modules/other"],
        via: ["tar"],
      };
      r.metadata.vulnerabilities.high++;
    },
  ],
  [
    "a critical root finding",
    (r) => {
      r.vulnerabilities.tar.severity = "critical";
      r.metadata.vulnerabilities.high--;
      r.metadata.vulnerabilities.critical++;
    },
  ],
  [
    "a critical advisory hidden under a high finding",
    (r) => {
      r.vulnerabilities.tar.via[0].severity = "critical";
    },
  ],
  [
    "an audit error",
    (r) => {
      r.error = { code: "E503" };
    },
  ],
  [
    "an inconsistent high count",
    (r) => {
      r.metadata.vulnerabilities.high--;
    },
  ],
]) {
  test(`tar: rejects ${description}`, () => {
    const { audit, lock } = tarFixture();
    mutate(audit);
    assert.throws(() => checkAudit(audit, lock, "adapters", tarNow));
  });
}

test("tar: rejects changed versions, missing entries, non-dev entries and additional paths for every package", () => {
  const { audit, lock } = tarFixture();
  for (const [path, entry] of Object.entries(lock.packages)) {
    for (const replacement of [
      undefined,
      { ...entry, version: "99.0.0" },
      { ...entry, dev: false },
      { version: entry.version },
    ]) {
      const changed = structuredClone(lock);
      changed.packages[path] = replacement;
      assert.throws(() => checkAudit(audit, changed, "adapters", tarNow), path);
    }
    const changed = structuredClone(audit);
    const name = path.slice("node_modules/".length);
    changed.vulnerabilities[name].nodes.push(`node_modules/other/${path}`);
    assert.throws(() => checkAudit(changed, lock, "adapters", tarNow), path);
  }
});

test("tar: coexists with existing Zod and picomatch exceptions, including the shared node-gyp parent", () => {
  const tar = tarFixture();
  const picomatch = picomatchFixture("adapters");
  const audit = exceptionReport();
  Object.assign(
    audit.vulnerabilities,
    picomatch.audit.vulnerabilities,
    tar.audit.vulnerabilities,
  );
  audit.vulnerabilities["node-gyp"].via.push("tinyglobby");
  audit.vulnerabilities["@opencode/core"].via.push("@opencode/util");
  audit.metadata.vulnerabilities.high = Object.values(
    audit.vulnerabilities,
  ).filter((v) => v.severity === "high").length;
  const lock = {
    packages: {
      ...exceptionLock.packages,
      ...picomatch.lock.packages,
      ...tar.lock.packages,
    },
  };
  assert.equal(checkAudit(audit, lock, "adapters", tarNow).high, 13);
  assert.throws(
    () => checkAudit(audit, lock, "adapters", tarDeadline),
    /expired/,
  );
});

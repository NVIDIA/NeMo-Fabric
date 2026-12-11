// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { join } from "node:path";

// Temporary CI exception; removal and exposure assessment: NVIDIA/NeMo-Fabric#485.
// Only this advisory and these installed versions are excepted. Never force Zod 4
// into SDKs that require Zod 3. Compatible copies are patched separately.
const zodAdvisory = "https://github.com/advisories/GHSA-mrhx-c7xc-m3w5";
const zodPackages = {
  "@factory/droid-sdk": { "node_modules/@factory/droid-sdk": "0.9.1" },
  "@qwen-code/sdk": { "node_modules/@qwen-code/sdk": "0.1.16" },
  "gitlab-ai-provider": { "node_modules/gitlab-ai-provider": "6.18.0" },
  zod: {
    "node_modules/@factory/droid-sdk/node_modules/zod": "3.25.76",
    "node_modules/@qwen-code/sdk/node_modules/zod": "3.25.76",
    "node_modules/gitlab-ai-provider/node_modules/zod": "3.25.76",
  },
};
for (const name of [
  "core",
  "plugin",
  "plugin-browser",
  "sdk",
  "server",
  "simulation",
]) {
  zodPackages[`@opencode/${name}`] = {
    [`node_modules/@opencode/${name}`]: "2.0.23",
  };
}

// Temporary repository CI exception for GHSA-fc5q-39xc-vjpf (no patch as of
// 2026-11-17). Maintainers: review by 2026-11-24 and remove after a compatible
// upstream fix passes clean installs, adapter tests and both audit gates.
// This does not establish that affected code is unreachable or approve consumers.
const picomatchAdvisory = "https://github.com/advisories/GHSA-fc5q-39xc-vjpf";
const picomatchPackages = {
  contract: {
    picomatch: { "node_modules/picomatch": "4.0.5" },
    fdir: { "node_modules/fdir": "6.5.0" },
    tinyglobby: { "node_modules/tinyglobby": "0.2.17" },
    "json-schema-to-typescript": {
      "node_modules/json-schema-to-typescript": "15.0.4",
    },
  },
  adapters: {
    picomatch: { "node_modules/picomatch": "4.0.7" },
    fdir: { "node_modules/tinyglobby/node_modules/fdir": "6.5.0" },
    tinyglobby: { "node_modules/tinyglobby": "0.2.17" },
    "@parcel/watcher": { "node_modules/@parcel/watcher": "2.6.0" },
    "node-gyp": { "node_modules/node-gyp": "12.4.0" },
    "@npmcli/run-script": { "node_modules/@npmcli/run-script": "10.0.4" },
  },
};

// Temporary repository-only risk acceptance: NVIDIA/NeMo-Fabric#735.
// Owner: AnuradhaKaruppiah. Review by 2027-01-09 for 0.9; hard expiry below.
// tar 8 breaks pacote/node-gyp's stream API. This does not approve runtime
// consumers or release images. Keep IDs, ranges, severities and dev paths exact.
const tarExpires = "2027-01-10T00:00:00Z";
const tarAdvisories = {
  "GHSA-25mm-r35j-6hgm": [">=7.5.22 <8.0.0", "high"],
  "GHSA-mhqm-9wj8-w7r4": ["<8.0.0", "high"],
  "GHSA-jmj2-9c5q-vw73": [">=7.5.5 <8.0.0", "high"],
  "GHSA-hqgx-p3r3-2cfg": ["<8.0.0", "high"],
  "GHSA-gvrf-jx37-rjv5": ["<8.0.0", "high"],
  "GHSA-6wwr-g865-f46r": [">=7.5.22 <8.0.0", "high"],
  "GHSA-4pf9-5fpx-xmr6": [">=7.5.5 <8.0.0", "high"],
  "GHSA-3wwj-8j6r-q339": [">=7.5.5 <8.0.0", "high"],
  "GHSA-98v3-7xjr-fg83": [">=7.5.22 <8.0.0", "high"],
  "GHSA-wpwg-r92p-fjjh": ["<8.0.0", "high"],
  "GHSA-rgjp-p5j7-w36x": [">=7.5.0 <8.0.0", "high"],
  "GHSA-qv2w-fc3h-pm27": ["<8.0.0", "high"],
  "GHSA-p96f-8xj2-g85p": [">=7.0.0 <8.0.0", "moderate"],
  "GHSA-mpg7-vg3p-wc3m": ["<8.0.0", "high"],
  "GHSA-ffhw-4r4q-5cwv": ["<8.0.0", "high"],
  "GHSA-7c32-79xj-j3jp": ["<8.0.2", "high"],
  "GHSA-72fp-85cc-g945": [">=7.5.22 <8.0.0", "high"],
  "GHSA-xm6h-2993-3ch9": ["<8.0.0", "high"],
  "GHSA-9hmx-4f52-v64x": ["<8.0.0", "high"],
  "GHSA-9239-v992-p74f": ["<8.0.0", "high"],
  "GHSA-5qxq-cgm8-6j7r": ["<8.0.0", "high"],
  "GHSA-343g-5v7x-x325": ["<8.0.0", "high"],
};
const tarPackages = {
  tar: { "node_modules/tar": "7.5.24" },
  pacote: { "node_modules/pacote": "21.5.1" },
  "node-gyp": { "node_modules/node-gyp": "12.4.0" },
  "@opencode/util": { "node_modules/@opencode/util": "2.0.23" },
};

function matchesAdvisory(exception, cause) {
  if (cause.name !== exception.root) return false;
  if (exception.root !== "tar") {
    return cause.url === exception.advisory && cause.range === exception.range;
  }
  return Object.entries(tarAdvisories).some(
    ([id, [range, severity]]) =>
      cause.url === `https://github.com/advisories/${id}` &&
      cause.range === range &&
      cause.severity === severity,
  );
}

export function checkAudit(
  report,
  lockfile = {},
  scope = "adapters",
  now = Date.now(),
) {
  if (!Object.hasOwn(picomatchPackages, scope)) {
    throw new Error(`Unknown audit scope: ${scope}`);
  }
  const exceptions = [
    {
      root: "picomatch",
      advisory: picomatchAdvisory,
      range: "<=4.0.7",
      packages: picomatchPackages[scope],
    },
  ];
  if (scope === "adapters") {
    exceptions.push({
      root: "zod",
      advisory: zodAdvisory,
      range: "<4.6.6",
      packages: zodPackages,
    });
    exceptions.push({ root: "tar", packages: tarPackages });
  }
  if (
    report.error ||
    !report.vulnerabilities ||
    !report.metadata?.vulnerabilities
  ) {
    throw new Error("npm audit did not return a complete vulnerability report");
  }
  const severe = Object.entries(report.vulnerabilities).filter(
    ([, finding]) =>
      finding.severity === "high" || finding.severity === "critical",
  );
  if (
    report.metadata.vulnerabilities.critical !== 0 ||
    report.metadata.vulnerabilities.high !== severe.length ||
    severe.some(([, finding]) => finding.severity === "critical")
  ) {
    throw new Error(
      "Unexpected high/critical audit counts or critical finding",
    );
  }
  const severeNames = new Set(severe.map(([name]) => name));
  // npm reports parent-package metavulnerabilities, including cyclic OpenCode
  // dependencies. Each severe package must trace to its approved advisory cause.
  function reachesRoot(name, root, visiting = new Set()) {
    if (name === root) return true;
    if (visiting.has(name)) return false;
    const next = new Set(visiting).add(name);
    return report.vulnerabilities[name].via.some(
      (cause) =>
        typeof cause === "string" &&
        severeNames.has(cause) &&
        reachesRoot(cause, root, next),
    );
  }
  for (const [name, finding] of severe) {
    const exception = exceptions.find(
      (entry) =>
        Object.hasOwn(entry.packages, name) && reachesRoot(name, entry.root),
    );
    const allowedNodes = exception?.packages[name];
    if (
      finding.name !== name ||
      !allowedNodes ||
      !Array.isArray(finding.nodes) ||
      finding.nodes.length === 0 ||
      !Array.isArray(finding.via) ||
      finding.via.length === 0 ||
      finding.nodes.some(
        (path) =>
          !Object.hasOwn(allowedNodes, path) ||
          lockfile.packages?.[path]?.version !== allowedNodes[path] ||
          (exception.root === "tar" && lockfile.packages[path].dev !== true),
      )
    ) {
      throw new Error(`Unapproved audit package, path or version: ${name}`);
    }
    if (
      exception.root === "tar" &&
      (!Number.isFinite(now) || now >= Date.parse(tarExpires))
    ) {
      throw new Error(
        `Temporary tar audit exception expired (${tarExpires}); see #735`,
      );
    }
    for (const cause of finding.via) {
      if (typeof cause === "string") {
        if (!report.vulnerabilities[cause] || name === exception.root) {
          throw new Error(`Unrecognized audit dependency: ${name} -> ${cause}`);
        }
      } else if (
        cause.severity === "critical" ||
        ((cause.severity === "high" || exception.root === "tar") &&
          (name !== exception.root || !matchesAdvisory(exception, cause)))
      ) {
        throw new Error(
          `Advisory outside the temporary audit exception: ${name}`,
        );
      }
    }
    if (
      !reachesRoot(name, exception.root) ||
      (name === exception.root &&
        !finding.via.some(
          (cause) =>
            cause.severity === "high" && matchesAdvisory(exception, cause),
        ))
    ) {
      throw new Error(
        `High-severity finding has no approved advisory cause: ${name}`,
      );
    }
  }
  return report.metadata.vulnerabilities;
}

export function auditDependencies(packageRoot, scope) {
  const npmCli = process.env.npm_execpath;
  const audit = spawnSync(
    npmCli ? process.execPath : "npm",
    npmCli ? [npmCli, "audit", "--json"] : ["audit", "--json"],
    { cwd: packageRoot, encoding: "utf8", maxBuffer: 16 * 1024 * 1024 },
  );
  if (audit.error) throw audit.error;
  if ((audit.status !== 0 && audit.status !== 1) || audit.signal !== null) {
    throw new Error(
      `npm audit exited unexpectedly: status ${audit.status}, signal ${audit.signal}`,
    );
  }
  let report;
  try {
    report = JSON.parse(audit.stdout);
  } catch {
    throw new Error("npm audit failed without valid JSON output");
  }
  const lockfile = JSON.parse(
    readFileSync(join(packageRoot, "package-lock.json"), "utf8"),
  );
  const counts = checkAudit(report, lockfile, scope);
  const exceptionNames =
    scope === "adapters"
      ? "Zod (#485), picomatch and tar (#735, expires 2027-01-10 UTC)"
      : "picomatch";
  console.log(
    `npm audit: ${counts.high} high covered by temporary ${exceptionNames} CI exceptions (picomatch review 2026-11-24); ` +
      `${counts.critical} critical; ` +
      `${counts.moderate} moderate and ${counts.low} low findings remain.`,
  );
}

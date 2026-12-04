// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { mkdtemp, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";

import pacote from "pacote";
import * as tar from "tar";

test("the resolved tar supports pacote package extraction", async () => {
  const root = await mkdtemp(join(tmpdir(), "fabric-pacote-"));
  try {
    const fixture = join(root, "package");
    await mkdir(fixture);
    const manifest = { name: "fabric-extraction-fixture", version: "1.0.0" };
    await writeFile(join(fixture, "package.json"), JSON.stringify(manifest));
    const archive = join(root, "fixture.tgz");
    await tar.c({ cwd: root, file: archive, gzip: true }, ["package"]);

    const destination = join(root, "extracted");
    await pacote.extract(archive, destination, { cache: join(root, "cache") });
    assert.deepEqual(
      JSON.parse(await readFile(join(destination, "package.json"), "utf8")),
      manifest,
    );
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

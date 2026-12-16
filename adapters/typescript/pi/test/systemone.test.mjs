// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { copyFile, mkdtemp, readFile, realpath, rm, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";

import { PiSdkSessionFactory } from "../dist/pi-sdk.js";

const [major, minor] = process.versions.node.split(".").map(Number);
const skip = major > 22 || (major === 22 && minor >= 19) ? false : "Pi requires Node >=22.19";

for (const scenario of [
  { name: "allows a read", tool: "read", probability: 0.95, allowed: true },
  { name: "blocks a write", tool: "write", probability: 0.05, allowed: false },
  { name: "blocks on provider failure", tool: "write", status: 503, allowed: false },
  { name: "blocks an invalid probability", tool: "write", probability: 1.5, allowed: false },
  { name: "blocks when credentials are missing", tool: "write", missingKey: true, allowed: false },
  { name: "blocks credentials over loopback HTTP", tool: "read", apiKey: "mock-real-key", blockedBeforeRequest: true, allowed: false },
  { name: "blocks credentials over remote HTTP", tool: "read", apiKey: "mock-real-key", baseUrl: "http://model.example/v1", blockedBeforeRequest: true, allowed: false },
  { name: "blocks unsupported endpoint protocols", tool: "read", baseUrl: "ftp://model.example/v1", blockedBeforeRequest: true, allowed: false },
  { name: "blocks malformed endpoints", tool: "read", baseUrl: "invalid endpoint", blockedBeforeRequest: true, allowed: false },
]) {
  test(`System One guard through real Pi SDK ${scenario.name}`, { skip, timeout: 30_000 }, async () => {
    const workspace = await realpath(await mkdtemp(join(tmpdir(), "fabric-pi-systemone-")));
    const saved = Object.fromEntries(["SYSTEMONE_API_KEY", "SYSTEMONE_BASE_URL", "SYSTEMONE_MODEL"].map(name => [name, process.env[name]]));
    const decisionRequests = [];
    const chatRequests = [];
    const server = createServer(async (request, response) => {
      const chunks = [];
      for await (const chunk of request) chunks.push(chunk);
      const body = JSON.parse(Buffer.concat(chunks).toString("utf8"));
      if (request.url === "/v1/systemone") {
        decisionRequests.push({ body, authorization: request.headers.authorization });
        response.writeHead(scenario.status ?? 200, { "content-type": "application/json" });
        response.end(JSON.stringify(scenario.status ? { error: { message: "mock unavailable" } } : {
          model: body.model,
          answers: { allowed: { type: "noul", noul: scenario.probability } },
          usage: { input_tokens: 80, output_tokens: 1 },
        }));
        return;
      }
      assert.equal(request.url, "/v1/chat/completions");
      chatRequests.push(body);
      const first = chatRequests.length === 1;
      const args = scenario.tool === "read" ? { path: "README.md" } : { path: "blocked.txt", content: "must not be written" };
      const frame = value => `data: ${JSON.stringify({
        id: `chat-${chatRequests.length}`, object: "chat.completion.chunk", created: 0,
        model: "gpt-4.1-mini", ...value,
      })}\n\n`;
      response.writeHead(200, { "content-type": "text/event-stream" });
      response.end(frame({
        choices: [{
          index: 0, delta: first ? {
            role: "assistant", tool_calls: [{
              index: 0, id: "guarded-call", type: "function",
              function: { name: scenario.tool, arguments: JSON.stringify(args) }
            }],
          } : { role: "assistant", content: "Finished the guarded turn." }, finish_reason: first ? "tool_calls" : "stop"
        }]
      })
        + frame({ choices: [], usage: { prompt_tokens: 20, completion_tokens: 5, total_tokens: 25 } })
        + "data: [DONE]\n\n");
    });
    let session;
    try {
      await copyFile(new URL("../../../../examples/decision_models/tool_call_guard/decision-guard.ts", import.meta.url), join(workspace, "decision-guard.ts"));
      await writeFile(join(workspace, "README.md"), "guarded-read-marker", "utf8");
      await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
      const baseUrl = `http://127.0.0.1:${server.address().port}/v1`;
      process.env.SYSTEMONE_BASE_URL = scenario.baseUrl ?? baseUrl;
      process.env.SYSTEMONE_MODEL = "nvidia/nemotron-3.5-decision-8b";
      if (scenario.missingKey) delete process.env.SYSTEMONE_API_KEY;
      else process.env.SYSTEMONE_API_KEY = scenario.apiKey ?? "local";
      session = await new PiSdkSessionFactory().create({
        agentName: "systemone-test", baseDir: workspace,
        config: {
          harness: { settings: { extensions: ["decision-guard.ts"] } },
          models: { default: { provider: "openai", model: "gpt-4.1-mini", base_url: baseUrl, api_key_env: "TEST_API_KEY", extensions: { api: "openai-completions" } } },
          tools: { enabled: ["read", "write"] },
        },
        runtimeContext: {
          artifacts: {}, environment: {
            control_location: "external_control", environment_id: "systemone-test",
            ownership: "caller_owned", provider: "local", workspace,
            env: { TEST_API_KEY: "mock-chat-key" },
          }, invocation_id: "start", request_id: "start", runtime_id: "systemone",
        },
      });
      const result = await session.prompt("Inspect the workspace under the read-only policy.");
      assert.equal(result.text, "Finished the guarded turn.");
      assert.equal(result.usage.input_tokens, 40);
      assert.equal(result.usage.output_tokens, 10);
      assert.equal(chatRequests.length, 2);
      const toolResult = chatRequests[1].messages.find(message => message.role === "tool");
      assert.ok(toolResult);
      if (scenario.allowed) assert.match(JSON.stringify(toolResult), /guarded-read-marker/);
      else assert.match(JSON.stringify(toolResult), /System One/);
      await assert.rejects(readFile(join(workspace, "blocked.txt")), { code: "ENOENT" });
      assert.equal(decisionRequests.length, scenario.missingKey || scenario.blockedBeforeRequest ? 0 : 1);
      assert.doesNotMatch(JSON.stringify(toolResult), /mock-real-key/);
      if (scenario.apiKey) assert.match(JSON.stringify(toolResult), /HTTPS/);
      if (!scenario.missingKey && !scenario.blockedBeforeRequest) {
        const { body, authorization } = decisionRequests[0];
        assert.equal(authorization, "Bearer local");
        assert.equal(body.model, "nvidia/nemotron-3.5-decision-8b");
        assert.equal(body.questions.allowed.type, "noul");
        assert.equal(body.state.tool, scenario.tool);
        assert.equal(body.stream, undefined);
        const entries = session.session.sessionManager.getEntries().filter(entry => entry.type === "custom" && entry.customType === "systemone-guard");
        assert.equal(entries.length, 1);
        assert.equal(entries[0].data.allowed, scenario.allowed);
        if (!scenario.status) assert.equal(entries[0].data.usage.input_tokens, 80);
        assert.equal(entries[0].data.usage?.cost, undefined);
        assert.doesNotMatch(JSON.stringify(entries[0]), /mock-decision-key|must not be written/);
      }
    } finally {
      try {
        await session?.stop();
      } finally {
        server.closeAllConnections();
        await new Promise(resolve => server.close(resolve));
        for (const [name, value] of Object.entries(saved)) {
          if (value === undefined) delete process.env[name];
          else process.env[name] = value;
        }
        await rm(workspace, { recursive: true, force: true });
      }
    }
  });
}

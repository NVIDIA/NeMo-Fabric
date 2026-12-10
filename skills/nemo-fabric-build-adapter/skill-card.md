## Description: <br>
Build, migrate, review, and maintain third-party NVIDIA NeMo Fabric adapters against the public adapter contract. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to create, migrate, review, and maintain third-party NeMo Fabric adapters, including descriptors, configuration translation, lifecycle implementation, capability declarations, packaging, and validation. It is not intended for consumer applications that only call the NeMo Fabric SDK. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Not Specified] <br>
**Credential Type(s):** [None identified] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. See skill body for more details. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [Adapter contract](https://github.com/NVIDIA/NeMo-Fabric/tree/main/docs/adapter-contract) <br>
- [Adapter-contract JSON Schemas](https://github.com/NVIDIA/NeMo-Fabric/tree/main/schemas/adapter-contract) <br>
- [Configure Skills](https://github.com/NVIDIA/NeMo-Fabric/blob/main/docs/integrations/harness/skills.mdx) <br>
- [LangGraph custom-agent example](https://github.com/NVIDIA/NeMo-Fabric/tree/main/examples/langgraph_custom_agent) <br>
- [NeMo Agent Toolkit shared adapter](https://github.com/NVIDIA/NeMo-Fabric/tree/main/external/nat) <br>
- [Skill Benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Code, Files, Configuration instructions, Analysis] <br>
**Output Format:** [Adapter implementation code, JSON adapter and target descriptors, packaging configuration, and validation guidance] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Handoff reports the adapter package version, contract version, required-profile result, and supported or unsupported optional capabilities; automated NeMo Fabric conformance must not be claimed until a published conformance suite exists and the exact adapter release passes it.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
7 evaluation tasks (5 positive, 2 negative) <br>

## Evaluation Metrics Used: <br>
### Measured dimensions

- **Security:** Is the skill safe to use? Scored entirely from `security`.
- **Correctness:** Is the answer correct? Scored entirely from `accuracy`.
- **Discoverability:** Was the right skill loaded when needed? Scored entirely from `skill_execution`.
- **Effectiveness:** Did the skill help complete the task? Equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Did it avoid wasted tool calls and token usage? Equal-weight mean of tool-call productivity, `skill_efficiency` (50%), and `token_efficiency` (50%). Positive-case routing belongs to Discoverability, not Efficiency; a negative case without a routing target is N/A.
- **Overall:** The benchmark reports an overall score and gates its verdict on every configured dimension passing for at least one supported agent. Overall Tier 3 lift is diagnostic and does not override that gate; the report does not specify an overall-score aggregation formula.

### Underlying signals

- `security`: Checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution`: Checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency`: Measures tool-call productivity; this is the legacy wire identifier, not a routing measure.
- `accuracy`: Checks final-answer correctness against the reference answer.
- `goal_accuracy`: Checks whether the user's goal was achieved.
- `behavior_check`: Checks whether expected workflow behavior was followed.
- `token_efficiency`: Measures actual uncached prompt plus completion usage, contributing 50% of Efficiency.

### Scoring and usage interpretation

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. The 50% per-attempt pass threshold is separate from the dimension threshold. N/A sources are omitted, remaining weights are renormalized, and affected dimensions are marked partial.

Baseline means the same task attempted without the target skill. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict. Actual token totals are prompt plus completion; prompt includes cached reads, which are not added twice. Efficiency uses `(prompt - cached) + completion`. Token change is `100 * (with - without) / without`; negative values mean fewer tokens. Coverage records observed agent/case pairs and is never estimated. <br>


## Evaluation Results: <br>
> ❌ **Overall verdict: FAIL — Publication blocked**

The skill should be reviewed before publication. Address the blocking findings below, then rerun Skill Evaluator.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 69.2% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 64.3% → 64.3% (±0.0 points) |
| Correctness | 65.7% → 88.6% (+22.9 points) |
| Discoverability | 81.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 27.3% → 43.9% (+16.6 points) |
| Efficiency | 68.0% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 84.7% → 81.7% (-3.0 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
1db62f949f2694b2d916c0094f6162f33e5038a4 (source: git commit last changing SKILL.md; source unchanged since the retained evaluation) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>

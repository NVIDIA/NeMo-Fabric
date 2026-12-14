---
name: maintain-ci
description: Maintain and review NeMo Fabric GitHub Actions workflows with minimum permissions, pinned action SHAs, deterministic caching, lockfile-backed tools, and local validation
author: NVIDIA Corporation and Affiliates
license: Apache-2.0
---


# Maintain GitHub Actions CI

## Companion Guidance

Use `karpathy-guidelines` alongside this skill for implementation or review
work. Keep changes scoped, surface assumptions, and define focused validation
before editing.

Use this skill when a change touches `.github/workflows/*.yml` or
`.github/workflows/*.yaml`, or when reviewing CI behavior for security,
reliability, or reproducibility.

## Standards

- Put `permissions:` on each job that needs token access.
- Avoid workflow-level permissions unless the repository intentionally centralizes
  them and the inheritance tradeoff is documented.
- Keep third-party actions pinned to full commit SHAs and preserve the readable
  version comment after the SHA.
- Prefer action-native or ecosystem-native caching over generic
  `actions/cache`.
- Use lockfiles or dependency manifests to drive cache invalidation.
- Keep deploy and publish permissions isolated to the jobs that need them.
- Publish the TypeScript contract from the dedicated
  `publish_typescript.yml` workflow through the protected `npmjs` environment.
  Grant `id-token: write` for npm trusted publishing, and do not provide an npm
  write token that could mask an OIDC configuration failure.
- Read both caller and callee when a workflow uses `workflow_call`.
- Keep documentation publish and preview credentials isolated to the Fern docs
  workflow.
- Keep local commands aligned with the corresponding `justfile` recipes when
  they provide equivalent behavior.
- Keep tag filters, prerelease normalization, and publication behavior aligned
  with `RELEASING.md`.

## Permission Model

- `contents: read` is the default minimum for checkout-based build, test, docs,
  and packaging jobs.
- `pull-requests: read` is required for PR metadata lookup jobs.
- `pages: write` should be limited to Pages deployment jobs and any caller that
  invokes them through a reusable workflow.
- `id-token: write` should be limited to jobs that exchange a GitHub OIDC token
  with a protected deployment target, including Pages deployment and the
  protected npm publication job.
- For reusable workflows, the caller must grant every permission the called
  jobs require. The callee cannot elevate beyond what the caller provides.

## Caching

- Prefer `astral-sh/setup-uv` cache support with `cache-dependency-glob`
  anchored to `uv.lock`.
- Prefer `Swatinem/rust-cache` with explicit `shared-key` and `workspaces`
  instead of ad hoc target-directory caching.
- Avoid caching generated outputs that can hide stale behavior unless the repo
  already relies on them deliberately.

## Review Checklist

- [ ] Each job has the minimum permissions it needs
- [ ] Reusable workflow callers grant only the scopes their callees require
- [ ] Every external action is pinned to a full SHA
- [ ] Cache settings are tied to lockfiles, manifests, or explicit tool versions
- [ ] Secrets are only passed to the jobs that consume them
- [ ] Python, Rust, and documentation jobs remain aligned with their lockfiles
      and `justfile` recipes
- [ ] Concurrency, branch filters, and documentation publish guards still
      reflect repository intent

## Validation

The blocking dependency-audits CI job runs every maintained Python project with
`just audit-python` and the full Rust feature graph with
`bash scripts/lint/check_cargo_dependencies.sh`. These commands use uv 0.13.4
and cargo-deny 0.19.1, pinned in `ci_check.yml`, then apply
`scripts/ci/check_dependency_audits.py` to their structured findings.

High and Critical ratings fail by default. Scanner errors, malformed output and
severity lookup failures also fail. Lower ratings and unrated advisories remain
visible without blocking. Published OSV/GitHub ratings take precedence; records
without a rating use CVSS v3 base scores, including package-scoped scores for
the matched package/ecosystem. Scored formats without a supported
rating/calculator fail instead of being silently skipped. The disclosed orjson
critical-priority CVEs explicitly block even without a published severity.
No advisory is hidden and no ignored-advisory list is added.

Local hooks remain manual: install the pinned tools, then run
`pre-commit run --hook-stage manual uv-audit --all-files` or
`pre-commit run --hook-stage manual cargo-deny --all-files`.
Python/Rust license and attribution checks remain separate in the existing
`attributions-python`, `attributions-rust` and `license-diff` hooks.

Start with the narrowest useful checks:

```bash
just --fmt --check
```

Use ripgrep to inspect the workflow graph before editing:

```bash
rg -n "uses:|permissions:|secrets:|concurrency:|cache|just " .github/workflows
```

If local lint passes but the question is whether GitHub will authorize the run,
inspect GitHub's permission model and the upstream action or reusable workflow
source instead of assuming local success proves remote success.

## Canonical References

- `.github/workflows/ci_python.yml`
- `.github/workflows/ci_rust.yml`
- `.github/workflows/fern-docs.yml`
- `.github/workflows/nightly-alpha-tag.yml`
- `.github/workflows/publish_rust.yml`
- `.github/workflows/publish_typescript.yml`
- `scripts/ci/publish_typescript_package.py`
- `.gitlab-ci.yml`
- `RELEASING.md`
- `Cargo.lock`
- `deny.toml`
- `scripts/lint/check_cargo_dependencies.sh`
- `uv.lock`
- `docs/package-lock.json`
- `justfile`
- `maintain-packaging`
- `validate-change`

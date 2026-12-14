# AGENTS.md

Project-wide instructions for coding agents. The root file follows the `AGENTS.md` standard; progressive-disclosure guides under `agents/` use `AGENT.md`.

## Project

quant-agentic — 积存黄金研究与影子交易后端：行情校验、PIT 回放、多模型预测与元决策、风控、模拟记账与对账。

## Start here

1. Read `CLAUDE.md` for architecture, commands, and project glossary.
2. Read only the relevant nested guide under `agents/`:
   - `agents/coding/AGENT.md` for implementation and refactoring.
   - `agents/architecture/AGENT.md` for layer-boundary decisions.
   - `agents/testing/AGENT.md` for test and quality-gate selection.
   - `agents/review/AGENT.md` for code review.
   - `agents/docs/AGENT.md` for README, docs, and ADR work.
   - `agents/operations/AGENT.md` for deploy, env, migration, and incident work.
3. Keep task-specific knowledge in the narrowest useful `agents/**/AGENT.md`; keep this root file short.

## Commands

All package and project commands use `uv`.

- `make dev` — start the dev server: `uv run uvicorn main:app --reload --port 8000`.
- `uv run python main.py` — run the composition root directly (port 8000, reload enabled).
- `make check-all` — lint, format, typecheck, architecture gates, and tests in one shot.
- `make ci-check` — read-only quality gates identical to `.github/workflows/python-quality-gates.yml` (`lint`, `format-check`, `typecheck`, `arch-check`, `test`).

## Safety rails

- Code comments and docstrings must be written in Chinese, and must not contain planning document clause numbers such as (§1.0) or G-1.
- Configuration files (`.env` and `.env.example`) must be organized into logical, functional blocks separated by clear section headers.
- Make assumptions explicit before editing.
- Keep changes surgical and tied to the request.
- Preserve existing project-specific guidance when merging this file.
- Do not confuse root `agents/` instruction files with runtime `src/agents/` application code.

## Rule-Enforcement Table

Every recurring rule must be paired with its highest feasible automated gate. When an operator corrects a repeated mistake whose rule has no enforcement below, upgrade it to an automated check in the same change; once a failure class becomes impossible by construction, remove its row.

| Rule | Enforcement |
| --- | --- |
| Layered dependency direction & `apps.https` / `apps.clis` isolation | `.importlinter` (`layers`, `apps_independence`) + `tests/architecture/test_layers.py::test_layered_imports` |
| `src/services/` horizontal domain DAG & sibling isolation (including deferred/relative imports) | `.importlinter` (`services_layers`) + `tests/architecture/test_layers.py::test_services_layered_imports`, `test_services_subpackages_acyclic` |
| Non-exempt modules must be class-managed with ordered members | `tests/architecture/test_layers.py::test_class_managed_modules` |
| `Settings` fields and `.env.example` stay in exact sync | `tests/architecture/test_config_and_di_contracts.py::test_env_example_matches_settings_fields` |
| `src/configs/__init__.py` has no re-exports; never instantiate `*Settings` group classes directly | `tests/architecture/test_config_and_di_contracts.py::test_configs_init_stays_empty`, `test_no_direct_settings_group_instantiation` |
| HTTP routers must not construct `RuntimeDependencies`, `ShadowLedger`, or `Settings` directly | `tests/architecture/test_config_and_di_contracts.py::test_http_routers_do_not_construct_runtime_or_ledger_directly` |
| Production docstrings in Chinese; no planning clause numbers (`§x.y`, `G-n`) in comments/docstrings | `tests/architecture/test_code_conventions.py::test_source_docstrings_are_chinese_and_free_of_clause_numbers` |
| No naive `datetime.now()` / `datetime.utcnow()`, bare `except`, undefined names, unused vars, mutable defaults | `.ruff.toml` (`DTZ003`, `DTZ005`, `E722`, `F821`, `F841`, `B006`) via `make ci-check` |
| Local and CI run identical Python quality gates | `Makefile` (`ci-check`) + `.github/workflows/python-quality-gates.yml` |
| Path boundary validation for HTTP/CLI file arguments | `src/runtime/path_guard.py` (`RuntimePathGuard`) + `tests/unit/test_architecture_optimizations.py`, `tests/test_review_optimizations.py` |
| PIT cutoff (`available_at <= decision_at`) & no look-ahead bias | `tests/unit/test_anti_leakage_fixes.py`, `tests/unit/test_review_p1_p2_fixes.py`, `tests/unit/test_factor_store_pit.py` |
| Surgical scope, explicit assumptions, `.env` logical grouping | Manual judgment (code review) |

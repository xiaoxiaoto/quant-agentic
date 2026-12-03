# Architecture

## Dependency direction

Arrows point in the allowed import direction. A layer may import any layer to its left; reverse imports fail the build.

```
(contracts | configs | commons) → (repositories | clients) → agents → services → runtime → apps
```

| Layer | May import | Purpose |
| --- | --- | --- |
| `src/contracts` | (nothing in `src/`) | Domain types, Pydantic v2 schemas, enums, domain exceptions |
| `src/configs` | (nothing in `src/`) | Settings (Pydantic Settings), env, constants |
| `src/commons` | (nothing in `src/`) | Cross-layer foundational utilities (logging, redaction, context) |
| `src/repositories` | `contracts`, `configs`, `commons` | SQLAlchemy ORM models + DB access |
| `src/clients` | `contracts`, `configs`, `commons` | External HTTP clients; no imports from repositories |
| `src/agents` | `contracts`, `configs`, `commons`, `repositories`, `clients` | Decision / orchestration (LLM tools, planners) |
| `src/services` | `contracts`, `configs`, `commons`, `repositories`, `clients`, `agents` | Business logic |
| `src/runtime` | all above | DI providers, middleware, lifespan, scheduler, request context |
| `src/apps` | all above | Application entry points: `src/apps/https` (HTTP / WebSocket) and `src/apps/clis` (CLI), mutually isolated |
| `main.py` | everything | Composition root; lives outside `src/` |

Two structural facts make the contract total:

- `main.py` lives outside `src/`, so "no `src/` package imports `apps`" needs no exception.
- `runtime` must never import `apps`; the `layers` contract forbids it, which keeps execution primitives usable by background workers, not just HTTP or CLI entry points.

## Enforcement

| Mechanism | Command | Catches |
| --- | --- | --- |
| `import-linter` (`layers` contract in `.importlinter`) | `uv run lint-imports` | Static reverse imports at module scope |
| AST test `tests/architecture/test_layers.py` | `uv run pytest tests/architecture/` | Imports inside functions / `TYPE_CHECKING`, plus class-managed module organization |

Both run in `make arch-check` and `make check-all`. A failure means the design is wrong, not the tool: invert the dependency (parameter injection, an interface in `types`, or move the shared piece down) rather than adding an `ignore_imports` entry.

`ignore_imports` is reserved for one-off integration constraints, one explicit `->` pair per line, with a comment on the offending import explaining why.

## Code organization

- Non-exempt modules are class-managed: at least one top-level class, no top-level business functions. Exempt: `main.py`, `src/apps/https/**`, `tests/**`.
- Class body order: private variables, public variables, private methods, public methods.
- Naming follows the table in `CLAUDE.md`; `ruff` enforces it.

## Adding a layer-crossing feature

1. Put the data shape in `src/contracts`.
2. Put the side effect (DB, HTTP call, model call) in the layer that owns it.
3. Wire concrete implementations in `main.py` or in `src/runtime` providers.
4. Run `uv run lint-imports && uv run pytest tests/architecture/`.

## Runtime invariants

### Research model online admission

- `gold_unified` models currently train on `WG-XAUUSD` reference returns without bilateral tradable ask quotes; they remain available for research training, registry queries, and offline evaluation, but `RuntimeDependencies._validate_runtime_promotion()` rejects promoting or rolling back `gold_unified` as the online primary predictor before any SQLite stage mutation.
- On startup, `RuntimeDependencies._restore_registered_champions()` skips any legacy `gold_unified` Champion in SQLite (preserving the record for audit) and restores other predictors per backend priority.
- Primary hot-swap and startup recovery share the same backend priority: when an explicit backend (`heuristic`, `kronos`, `timesfm`, `qlib`, `lightgbm`) or an explicit model directory fixes the primary predictor, registry hot-swaps targeting the primary instrument are rejected. Secondary instruments update only their own `instrument_models[canonical_id]` route.

### Active version verification and rollback compensation

- `ModelRegistryService.verify_active_version()` reports primary `serving_family`/`serving_model_id` from the actually mounted `ModelPredictor` instance, `target_model_id` from SQLite, and `active_model_id` from the corresponding primary or secondary mounted instance.
- Startup helpers `load_champion_bundle()` and `load_champion_gold_unified()` only load and validate artifacts without mutating active serving state.
- Before committing `promote` or `rollback`, affected SQLite stages/timestamps and runtime references are snapshotted, and `rollback` binds to the preloaded target `model_id`. If runtime publishing fails after SQLite commit, runtime references and SQLite stages/timestamps are restored conditionally by `model_id`; compensation failures are surfaced explicitly.

### Training job ownership and atomic publishing

- HTTP `POST /api/v1/models/gold-unified/jobs` only enqueues a `queued` job via `GoldUnifiedPipelineService.submit_training_job()`; `from_request` reads the lifespan-initialized container and returns `503` if unready.
- Background consumption is owned by ASGI `lifespan` through `RuntimeDependencies.gold_unified_consumer()`, which holds an independent non-blocking `flock` (`DATA_DIR/.gold-unified-consumer.lock`). Only the lock holder recovers stale `running` jobs and claims `queued` jobs; non-lock holders still serve submissions and queries, and plain container/CLI construction performs no job recovery.
- `GoldUnifiedPipelineService` owns market-bar PIT snapshot building (cut off at `job.created_at`), training, artifact verification, and atomic single-transaction completion (`GoldUnifiedRepository.complete_training_job`) that registers the Candidate and marks the job `succeeded` together. Version IDs are derived from `job_id`, existing version directories are never overwritten, and failure/recovery cleanup removes only unregistered directories produced by that job.

## Decisions

Architecture decision records go in `docs/adr/` (context, decision, consequences, date). No ADRs yet.

# Coding Agent Guide

Use this guide for implementation, refactoring, and bug fixes.

## Workflow

1. Identify the target layer and files before editing.
2. State assumptions when the request or existing code leaves room for interpretation.
3. Make the smallest change that solves the requested behavior.
4. Remove only unused code introduced by your own change.
5. Run the narrowest useful verification, then broaden if the change touches shared behavior.

## Change discipline

- 代码注释与文档字符串必须使用中文（Code comments and docstrings must be in Chinese），且注释中不得存在（§9.2）、G-1 等计划文档条款编号。
- Do not add features, abstractions, configuration, or defensive handling that was not requested.
- Match existing style and naming.
- Mention unrelated cleanup opportunities separately instead of folding them into the patch.

## Python naming

- Modules and packages: `lower_with_under`; internal modules: `_lower_with_under`.
- Classes and exceptions: `CapWords`; internal classes: `_CapWords`.
- Functions, methods, parameters, locals, and non-constant variables: `lower_with_under`; internal/protected names: `_lower_with_under`; private instance attributes and methods: `__lower_with_under`.
- Global and class constants: `CAPS_WITH_UNDER`; internal constants: `_CAPS_WITH_UNDER`.

## Python class organization

- New non-exempt `.py` modules must manage behavior with classes.
- Exempt paths are `main.py`, `src/apps/https/**`, and `tests/**`.
- Keep class bodies in this order: private variables, public variables, private methods, public methods.
- Do not add top-level business functions in non-exempt modules.

## Feature & pipeline consistency

When adding a new feature subsystem or multi-stage workflow (`<feature>` / `<Feature>`) that parallels existing modules, align its directory layout, file names, class names, method signatures, and contracts with the established peer implementation:

1. **Typed contracts first**
   - Define strongly typed domain, request, and response models in the contracts layer (e.g., `<Feature>StatusResponse`, `<Feature><Action>Request` / `<Feature><Action>Report`); avoid passing untyped `dict[str, Any]` across service and interface boundaries.
2. **Keep adapters and artifact logic in lower layers**
   - Consolidate engine loading, manifest parsing, integrity verification (e.g., checksums), and result mapping inside the lower adapter/agent layer rather than scattering them across orchestration services.
   - Isolate concurrent or offline workloads in-process using dedicated instances and scoped state (e.g., isolated RNG/context) instead of introducing ad-hoc subprocess worker commands unless true OS-level isolation is required.
3. **Split services by responsibility behind a thin facade**
   - Do not accumulate multi-stage workflows in a single monolithic service file. Split into focused components by responsibility (such as input preparation, core execution, evaluation, and a thin orchestration facade) with symmetrical file and public method naming across peer features.
   - Add feature-specific modules only for genuinely distinct capabilities, with clear names that do not overlap core responsibilities.
4. **Uniform CLI and router patterns**
   - Keep peer CLI entry points consistent in argument grouping, parser construction, testable `run(...) -> int` execution returning structured output, and non-zero error exit handling, delegating directly to the service facade.
   - Standardize interface routers with shared dependency type aliases, input/output path boundary guards, and a reusable lock/error-mapping helper to eliminate duplicated lock and `try/except/finally` boilerplate; name handlers `<verb>_<feature>_<resource>` and declare explicit response models.
5. **Robustness baselines**
   - Publish persisted artifacts or versioned directories atomically: write to a temporary directory, generate integrity metadata, verify by reading back, and atomically rename into place (cleaning up on failure).
   - Enforce explicit boundary validation on external paths, time ranges, and scope parameters at entry points to prevent path traversal, state corruption, and invalid intervals.

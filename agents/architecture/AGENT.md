# Architecture Agent Guide

Use this guide when deciding where code belongs or handling dependency-direction violations.

## Layer order

```text
(contracts | configs | commons) -> (repositories | clients) -> agents -> services -> runtime -> apps
```

Each layer may import layers to its left. Reverse imports are forbidden.

## Decisions

- Put pure domain data in `src/contracts`.
- Put settings and constants in `src/configs`.
- Put cross-layer foundational utilities (such as logging, redaction, and context helpers) in `src/commons`; `contracts`, `configs`, and `commons` are siblings and must not import each other.
- Put database access and ORM models in `src/repositories`.
- Put external HTTP clients in `src/clients`; `clients` and `repositories` are siblings and must not import each other.
- Put LLM orchestration, prompts, and tool wrappers in runtime `src/agents`.
- Put business rules and domain workflows in `src/services`.
- Put dependency injection, middleware, lifespan, scheduler, and request context in `src/runtime`.
- Put HTTP and WebSocket entry points in `src/apps/https` and CLI entry points in `src/apps/clis`; `https` and `clis` are siblings and must not import each other.

## Feature & pipeline boundaries

- Keep artifact loading, integrity verification, and adapter-level mapping in the lower adapter/agent layer rather than scattering them across `src/services`.
- Entry points in `src/apps/https` must call service facades wired through dependency injection; never import or invoke CLI command modules from `src/apps/clis` inside HTTP routers.
- Keep parallel feature packages under `src/services/<feature>/` consistently split by responsibility and pass typed `src/contracts` models across layers instead of raw `dict[str, Any]`.

When a dependency points upward, invert it with parameters, define a lower-layer interface, or move the shared code down. Do not relax the architecture contract to make tests pass.


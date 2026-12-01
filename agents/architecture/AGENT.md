# Architecture Agent Guide

Use this guide when deciding where code belongs or handling dependency-direction violations.

## Layer order

```text
(contracts | configs) -> (repositories | clients) -> agents -> services -> runtime -> routers
```

Each layer may import layers to its left. Reverse imports are forbidden.

## Decisions

- Put pure domain data in `src/contracts`.
- Put settings, constants, and logging setup in `src/configs`.
- Put database access and ORM models in `src/repositories`.
- Put external HTTP clients in `src/clients`; `clients` and `repositories` are siblings and must not import each other.
- Put LLM orchestration, prompts, and tool wrappers in runtime `src/agents`.
- Put business rules and domain workflows in `src/services`.
- Put dependency injection, middleware, lifespan, scheduler, and request context in `src/runtime`.
- Put HTTP and WebSocket entry points in `src/routers`.

## Feature & pipeline boundaries

- Keep artifact loading, integrity verification, and adapter-level mapping in the lower adapter/agent layer rather than scattering them across `src/services`.
- Entry points in `src/routers` must call service facades wired through dependency injection; never import or invoke CLI command modules from `src/runtime` inside routers.
- Keep parallel feature packages under `src/services/<feature>/` consistently split by responsibility and pass typed `src/contracts` models across layers instead of raw `dict[str, Any]`.

When a dependency points upward, invert it with parameters, define a lower-layer interface, or move the shared code down. Do not relax the architecture contract to make tests pass.


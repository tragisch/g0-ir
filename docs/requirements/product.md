+++
product_id: "G0-IR",
+++

# G0-IR product goals

# `PRD-001`: Represent a graph independently of its framework

- **Source:** "docs/specifications/graph.md / Data Model"

A producer can describe computation as a typed acyclic graph. Consumers can inspect values, ordered inputs and outputs, constants and state pairs without loading the training framework.

# `PRD-002`: Define executable semantics

- **Source:** "docs/specifications/operations.md and docs/specifications/graph.md / Structural Validation"

Producers can detect invalid graphs before execution. For supported graphs, operation contracts and the reference executor give backend authors an observable result to compare against, including repeated stateful steps.

# `PRD-003`: Exchange reproducible graphs and weights

- **Source:** "crates/g0-ir/spec/g0-ir-json.md and docs/specifications/weights.md / .girw Weight Packages (v2)"
- **Replaces:** ["PRD-007"]

## PRD-003: Exchange reproducible documents

Independent readers and writers can exchange a graph through versioned JSON. Canonical output enables byte comparisons. Invalid documents fail at a defined stage.

## PRD-007: Preserve weight integrity

Consumers can associate external weight bytes with the intended tensor, detect invalid packages and decode the declared storage representation.

# `PRD-004`: Preserve observable behavior through optimization

- **Source:** "docs/specifications/graph.md / Observable Values"

Optimization can remove internal work while keeping the public input and output contract, recurrent behavior and results under the applicable numerical rules.

# `PRD-005`: Interoperable and compatible extension points

- **Source:** "docs/specifications/plugin-protocol.md / Backends and docs/specifications/plugin-protocol.md and plugins/README.md"
- **Replaces:** ["PRD-008"]

## PRD-005: Check backend compatibility before handoff

A consumer can decide whether a prepared graph fits a backend profile and diagnose unsupported operations or representations before dispatch.

## PRD-008: Provide interoperable extension points

Third parties can add a frontend or backend across the documented library and process boundaries and check it against the shared conformance contract.

# `PRD-006`: Make resource estimates inspectable

- **Source:** "docs/specifications/graph.md / Static memory planning"

A deployer can inspect a prepared graph's tensor lifetimes and reproducible payload budgets, including persistent state, to evaluate resource constraints.

# `PRD-009`: Keep the core independent of third parties

- **Source:** "README.md and Cargo.toml"

An application can use the published Rust library without third-party Rust dependencies, frameworks, plugins, runtime SDKs or verification tools. Independently reusable functionality may live in approved first-party crates.

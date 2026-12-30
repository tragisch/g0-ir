# Typed If and While regions plan

Status: R1 to R3 implemented and verified (2026-12-30); plan written before
the implementation.
[Requirements](../requirements/dynamic-computation.md#req-dyn-008-execute-typed-conditional-regions) ·
[Region program](../specifications/region-program.md) ·
[Design](../architecture/dynamic-computation.md#des-dyn-003-compose-typed-regions-and-structured-control-flow) ·
[Roadmap](../roadmap.md)

## Goal

Represent and execute structured control flow on the reference executor:
an `If` region that runs exactly one of two branches selected by a computed
scalar `bool`, and a `While` region that carries explicitly typed values under
an invocation budget, both nestable. This covers REQ-DYN-008 and REQ-DYN-017
for the reference executor. Backends, importers and region visualization
(REQ-DYN-018) are not part of this plan.

## Findings

Read from this repository on 2026-12-30.

| Finding | Consequence |
| --- | --- |
| Graphs are acyclic dataflow graphs; `ReferenceExecutor` prepares one concrete graph and runs it repeatedly. | Regions contain concrete graphs as leaves and compose them; a region never adds a cycle inside a graph. |
| Runtime version 2 (Scan) is one fixed-arity region with a concrete body; plugins and the CLI dispatch on `runtime_version`. | Region programs get their own version, 3, so readers and backends that do not know it reject it by version. No backend advertises it. |
| `ScanSession` checks shapes and budget before the first step and holds only the current carry. | `While` follows the same rules; the budget counts every `While` iteration of an invocation, nested ones included. |
| `static_allocations.rs` measures live heap bytes with a counting allocator. | Constant carry memory across iteration counts is measured the same way. |

## Contract (runtime version 3)

A program has `runtime_version: 3`, a `name` and a `body` region. A region has
typed `inputs` (`name`, `dtype`, `shape` with fixed extents), a list of
`steps` and ordered `outputs` (names). Names are defined once per region:
inputs, then the outputs of each step. A step reads only names defined
earlier in its own region; nested regions see only their own inputs, so every
capture is explicit.

- `graph`: a concrete JSON v4 graph, its `inputs` (names bound in order to the
  graph inputs) and `outputs` (names given in order to the graph outputs).
  Types must match the graph's ports.
- `if`: a `condition` name of dtype `bool` and shape `[]`, `inputs` passed to
  both branches, `then` and `else` regions with the same input and output
  types, and `outputs` names. Only the selected branch runs.
- `while`: `inputs` (initial carry), a `condition` region (carry → one scalar
  `bool`) and a `body` region (carry → next carry with the same types), and
  `outputs` (final carry). The condition runs before every iteration; zero
  iterations return the initial carry.

An invocation supplies the program inputs and an iteration budget. Exceeding
the budget is an error. Every failure returns an error without changing the
caller's tensors; the session stays usable. Each graph is prepared once when
the session is created.

## Scope

Included: data model, JSON reader and canonical writer, validation, a
`RegionSession` on the reference executor, CLI `check` and `run` for version 3.
Excluded: backends (none advertise version 3), importers, Scan inside region
programs, region visualization, symbolic shapes in region signatures, dtypes
other than `float32`, `int64` and `bool` at region boundaries.

## Stages and gates

| Stage | Work | Gate |
| --- | --- | --- |
| R1 | Contract, data model, reader, writer, validation | Round trip is byte-stable; mismatched branch signatures, undefined names, implicit captures, redefinitions, non-scalar or non-bool conditions and changing carry types are rejected with the region path. |
| R2 | `RegionSession`: If and While | If with a condition computed from an intermediate matches an independent conditional calculation for both branches; the inactive branch holds a graph that fails if run and is skipped. While with 0, 1 and many iterations and nested If/While match independent loops; budget exhaustion fails; a failing iteration leaves the inputs unchanged and the retry gives the same result; live heap bytes stay constant across iteration counts (counting allocator). |
| R3 | CLI and documentation | `g0-ir check` and `g0-ir run` accept version 3; plugins reject it by version. |

## Results

- R1: `RegionProgram` validates on construction and on reading; errors name
  the region path. The writer is canonical; reading its output writes the same
  bytes.
- R2: `RegionSession` runs If with a condition computed from an intermediate
  for both branches against an independent calculation; the inactive branch
  fails when run on the same input and is skipped (two graph runs per call).
  While runs 0, 1, 7 and 100 iterations, alone and with a nested If whose
  branch holds an inner While, against independent loops; a budget one below
  the needed iterations fails. A failing iteration leaves the inputs unchanged,
  and the same call fails the same way after a valid call. The counting
  allocator measures the same peak for 1, 13 and 1000 iterations.
- R3: `g0-ir check`, `json` and `run` accept version 3; the built-in Rust
  backend and plugins reject it.

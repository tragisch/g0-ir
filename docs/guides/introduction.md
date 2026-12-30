# Introduction

G0-IR represents a computational model as a portable, typed graph. You can
validate a model once, inspect and optimize it, execute it with the Rust
reference implementation, and generate code for supported targets.

G0-IR is useful when you need to move the same static computation between
frameworks, compare generated code with a reference, or target a custom
runtime without writing a separate importer for every source framework.

| If you need… | Consider… |
| --- | --- |
| Training and running a model in one framework | PyTorch or TensorFlow directly |
| Interchange with ONNX-compatible deployment tools | ONNX and its ecosystem |
| A small versioned tensor graph, reference execution and target-specific code generation | G0-IR |
| Dynamic runtime shapes, general control flow or a complete training graph | A framework that implements these features |

G0-IR currently specializes static shapes at load time. See the [scope](scope.md)
and [backend capabilities](capabilities.md) before choosing a target.
For performance decisions, measure your model and inputs on the intended
backend and hardware.

## Choose your workflow

1. Convert an existing model: [PyTorch or TensorFlow frontend](frontends.md).
2. Describe a computation yourself: [create and run your first graph](quickstart.md), or use the [Rust builder](rust-api.md).
3. Add a new target: [write and test a backend](backends.md).

## Terms

| Term | Meaning |
| --- | --- |
| IR (intermediate representation) | Framework-independent description of a computation between import and execution or code generation |
| Static DAG | Directed acyclic graph of operations with concrete tensor shapes. Recurrent state is represented separately as feedback between steps. |
| Opset | Versioned set of operations and their semantics |
| Canonical JSON | Deterministic serialized graph with a defined field and ID order |
| Capability profile | A backend's declared accepted operations, types, attributes and restrictions |
| Lowering | Translating a graph into a target's code or representation |
| Conformance | Checking acceptance and numerical results against the shared reference corpus |

The [specification index](../specifications/README.md) gives the binding definitions.

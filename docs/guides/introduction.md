# Introduction

G0-IR describes a model as a typed graph: values with explicit dtypes and
shapes, and versioned operations between them. A graph can be validated and
optimized once, executed with the Rust reference executor, and then handed to
a backend that runs it or generates code for it.

It helps when you want to move the same computation between frameworks,
compare a backend's results with a reference, or try a new runtime without
writing an importer for every framework. For training, or for staying inside
one framework, use that framework directly. For broad deployment tooling, ONNX
and its ecosystem are the better fit; G0-IR can import and export ONNX.

Graphs have concrete shapes by default. [Runtime shapes](../specifications/runtime-shapes.md),
bounded [Scan](../specifications/scan-program.md) and typed
[If/While regions](../specifications/region-program.md) cover the dynamic cases,
but not every backend supports them. Check the [current limits](scope.md) and
[backend capabilities](capabilities.md) before choosing a target.

## Where to start

1. Convert an existing model: [importing models](frontends.md).
2. Describe a computation yourself: the [quickstart](quickstart.md), or the [Rust API](https://docs.rs/g0-ir).
3. Add a new target: [writing a backend](backends.md).

## Terms

| Term | Meaning |
| --- | --- |
| Opset | Versioned set of operations and their semantics |
| Canonical JSON | Serialized graph with a fixed field and ID order |
| Capability profile | What a backend accepts: operations, types, attributes and limits |
| Lowering | Translating a graph into a target's code or representation |
| Conformance | Checking a backend against the shared reference corpus |

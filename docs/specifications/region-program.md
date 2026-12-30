# Region program, runtime version 3

A region program composes concrete graphs with structured control flow. It has
`runtime_version: 3`, a `name` and a `body` region. The reference executor runs
it through `RegionSession`; no backend advertises version 3, so plugins and
backends reject it by version. See the [plan](../plans/regions.md) and
[DES-DYN-003](../architecture/dynamic-computation.md#des-dyn-003-compose-typed-regions-and-structured-control-flow).

## Regions

A region has `inputs` (objects with `name`, `dtype` and `shape`), ordered
`steps` and `outputs` (names). Input dtypes are `float32`, `int64` or `bool`;
shapes are fixed. Names are defined once per region: first the inputs, then
the outputs of each step in order. A step reads only names defined before it
in the same region. A nested region sees only its own inputs, so every value
it uses is passed explicitly; reading an outer name is rejected as undefined.

## Steps

Every step has `kind`, `inputs` and `outputs` (names of the enclosing region).

| Kind | Fields | Meaning |
| --- | --- | --- |
| `graph` | `graph` (concrete JSON v4) | Binds `inputs` to the graph inputs and `outputs` to the graph outputs in order. Types must match the graph ports. The graph has no StatePair, quantization or external weights. |
| `if` | `condition`, `then`, `else` | `condition` names a `bool` value of shape `[]`. Both branches take the types of `inputs` and return the same types. Only the selected branch runs. |
| `while` | `condition`, `body` | `inputs` are the initial carry. `condition` takes the carry and returns one `bool` of shape `[]`; `body` takes the carry and returns the next carry with the same types. The condition runs before every iteration; zero iterations return the initial carry. |

Unknown fields, step kinds and versions are rejected. The writer emits a
canonical form: a program read from it writes the same bytes.

## Invocation

An invocation supplies the body inputs with their declared dtype and shape and
an iteration budget. The budget bounds all `while` iterations of the
invocation, nested ones included; exceeding it is an error. A failure in any
step returns an error naming the region path (for example
`body.steps[1].else.steps[0]`) and leaves the caller's tensors unchanged; the
session stays usable. Each graph is prepared once when the session is created.
Values live only while their region invocation runs, so a `while` holds its
current carry and not its history.

The CLI accepts version 3 in `check`, `json` and `run` (one `--input` per body
input, a budget of 1,000,000 iterations).

## Example

```json
{"runtime_version":3,"name":"clamp_loop","body":{
  "inputs":[{"name":"i","dtype":"float32","shape":[]},{"name":"n","dtype":"float32","shape":[]}],
  "steps":[{"kind":"while","inputs":["i","n"],
    "condition":{"inputs":[...],"steps":[{"kind":"graph","inputs":["i","n"],"outputs":["c"],"graph":{...}}],"outputs":["c"]},
    "body":{"inputs":[...],"steps":[...],"outputs":["i2","n2"]},
    "outputs":["i_end","n_end"]}],
  "outputs":["i_end"]}}
```

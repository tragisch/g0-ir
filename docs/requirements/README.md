# Requirements and evidence

The [contract inventory](inventory.md) lists domain codes and product goals.
The [source map](sources.md) identifies their normative references.
The [contract review](../verification/review.md) describes evidence boundaries
and architecture decisions.

Use one permanent ID per coherent, independently reviewable contract. A
contract may have multiple acceptance criteria with named test evidence.
Allocate the next unused three-digit number in its namespace.

When consolidating goals, requirements or designs, keep the old IDs in the
[retired requirements and goals](retired.md) or [retired designs](../architecture/retired.md)
register. Mark each consolidated record with `- **Deprecated:** true` and
`- **Consolidated:** true`, and list the old IDs in the active successor's `- **Replaces:** ["REQ-DOM-NNN"]` field.
Keep the original obligations and acceptance criteria in the successor, using
ordinary subheadings with the original ID. Baseline checks follow the
replacement and preserve prior acceptance tests. Only use the consolidation
flag for equivalent obligations. A semantic replacement must establish its own
acceptance evidence.

| Record | Purpose | Evidence |
| --- | --- | --- |
| `PRD-NNN` | Product goal and motivation | Review of the child requirements |
| `REQ-DOM-NNN` | Observable contract for a domain | Named tests against all acceptance criteria |
| `DES-DOM-NNN` | Solution concept, invariant and limits | Review of the linked implementation |
| `ADR-NNN` | Decision, alternatives and consequences | Decision review |

Product goals and design records are review items.
Only active `REQ` records enter the denominator. A passing subset
cannot establish a whole product goal. Keep domain specifications as the
source of semantics. Resolve conflicts there before updating derived claims.

## Authoring

Use Mantra markup under `docs/requirements` and `docs/architecture` with
`product_id` set to `G0-IR`. Example of the record syntax (placeholders).

```markdown
# `REQ-DOM-NNN`: Short title

- **Parents:** ["PRD-NNN"]
- **Design:** "DES-DOM-NNN"
- **Source:** "path and section"
- **Method:** "Integration"

Explain the required behavior and why it matters.

**Acceptance.** State the observation, inputs and expected outcome.

For a related criterion, add a descriptive subheading and its own acceptance paragraph.
```

Use one primary product parent and one design per requirement.
Choose the primary acceptance method from `Unit`, `Integration`, `Reference`
(independent oracle), `Differential` (two implementations), `Golden` (fixed
output) or `Conformance` (specification or corpus). Add `- **Backend:** "Rust"`
or another precise scope when specific to a backend. The default is `Core`.
Record mutations and manual reviews separately from fresh test runs.
`Parents` expresses decomposition. `Design` is a cross-reference, so design
review stays separate from test aggregation. Use `Manual Verification` for
standalone designs and decisions only. Mantra propagates this flag to
children. Keep product goals as aggregation roots and review the scope
of their children separately. If no acceptance test is linked, describe
the missing evidence in a paragraph beginning `**Open.**`. For a requirement
awaiting implementation also set `- **Planned:** true`. Remove that flag
when linking code and close the gap when adding acceptance tests.
Keep run results out of the requirements. Execution acceptance uses observable numerical results, state transitions and architectural invariants such as schedule reuse. Absolute latency and normalized timing ratios are informative benchmark evidence on the measured host.

## Refactoring records

Keep the binding semantics, defaults and supported versions in the domain
specifications. Requirements state the observable obligation and its acceptance
case. Use inventories for navigation and evidence coverage, and architecture
records for design decisions. Link to the owning section when an existing
contract is needed elsewhere.

When reorganizing records, preserve IDs, methods, backend scopes and each
acceptance criterion. Update parent and design links to active successors.
Merge claims only when their evidence requirements share the same verification
scope and release availability. Compare the Mantra catalog and test assignments
before and after the edit. Review wording changes for semantic equivalence.

## Rust traces

Use one ID per comment and keep each group adjacent to its declaration.
Production functions, methods, constants, statics, traits and types under
`src` carry `// links: DES-DOM-NNN` and one or more
`// satisfies: REQ-DOM-NNN` comments. For unit and integration tests
place `// verifies: REQ-DOM-NNN` or `// clarifies: REQ-DOM-NNN` immediately
above `#[test]`. Use `verifies` only when the designated set of tests jointly
covers every acceptance criterion. Use `clarifies` for related observations,
examples and incomplete coverage. Review the assertions when adding a link. Historical criterion IDs remain valid
in source markers and external bindings. The collector resolves them to the
active successor and retains direct traces to the historical criterion. Test
results record original criterion roles and aggregate all distinct acceptance
tests for the active contract. Where the same test both verifies and clarifies
a merged record, its acceptance role takes precedence.
Inside a module add the exact path, for example `// libtest-module: halfprec::tests`,
between the markers and `#[test]`. Follow the attribute with `fn name(...)`.
These rules apply to the root and to plugins. For generated code mark
the tracked test source included by the generation rule.

For sources tracked separately, [bindings.json](../../tools/mantra/bindings.json)
maps a unique line prefix to requirement IDs. The collector reads the actual
source, hash and line. Rust test bindings require a unique native target
and a named `#[test]`. Without `--nm-lib-archive` the manual FFI target
is excluded from Bazel discovery for execution. Its linked cases appear
as skipped in Mantra. With the archive, every result is mandatory.

For Python, bind a unique `def test_…` method in its test file. The
[collector](../../tools/mantra/README.md#collect-requirements-evidence)
joins the suite path and method name. A failed subtest fails its parent.

## Reading the matrix

Join results by Bazel target **and** full libtest case name. Require one
fresh attempt and a complete result for every marked test. Missing,
ambiguous or malformed evidence invalidates the run. A marker alone never
establishes verification.

| State | Meaning, in priority order |
| --- | --- |
| failed | A designated acceptance test failed. |
| skipped | At least one acceptance test was ignored or skipped. |
| verified | All designated acceptance tests ran and passed, with an implementation trace. |
| partial | Only supplementary tests are linked. |
| uncovered | No test is linked. |

Supplementary cases keep their individual outcomes. A failed suite fails
the run even when the failing case has no acceptance link. Missing implementation
links invalidate the run except for explicit plans. Review items require explicit human judgment.
Passing tests give evidence for the stated examples and boundaries only.
They provide no formal proof or release-wide coverage figure.

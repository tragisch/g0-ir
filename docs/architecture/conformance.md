+++
product_id: "G0-IR",
+++

# Conformance corpus

# `DES-CONF-001`: Corpus integrity and coverage

- **Manual Verification:** true
- **Source:** "docs/specifications/conformance.md / Conformance Corpus"
- **Replaces:** ["DES-CONF-004"]

## DES-CONF-001: Bind files to the graph

Resolve named inputs by graph port and typed outputs by position. Check shape products before slicing. Decode little-endian payloads with the executor storage types, including widened int32 and emulated half precision.

## DES-CONF-004: Compare the corpus with the registries

Load the manifest through the shared corpus reader. Remove each observed node kind and graph version from the corresponding registry set. Report residual entries so additions to either registry require a fixture. Count coverage before backend preparation and keep execution verdicts separate.

# `DES-CONF-002`: Separate preparation and emission

- **Manual Verification:** true
- **Source:** "docs/specifications/conformance.md / Conformance Corpus"

Prepare every graph. Only call the emitter after profile acceptance, supplying the corpus directory for external weights. Preserve the rejection stage and error. The accepted names select runtime cases.

# `DES-CONF-003`: Compare in the expected domain

- **Manual Verification:** true
- **Source:** "docs/specifications/conformance.md / Conformance Corpus"

Compare structure before values. Retain the integer and boolean domains. Use the expected magnitude for the relative term and handle nonfinite values separately. The flat compatibility path has only an absolute term.

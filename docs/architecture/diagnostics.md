+++
product_id: "G0-IR",
+++

# Validation and error contracts

# `DES-VAL-003`: Separate construction and validation

- **Manual Verification:** true
- **Source:** "docs/requirements/error-inventory.md / Error inventory"

Check operands before inserting nodes. Validate structural invariants before profile restrictions and retain nested errors. Format node errors with names and shapes.

# `DES-VAL-004`: Keep data failures at their origin

- **Manual Verification:** true
- **Source:** "docs/requirements/error-inventory.md / Error inventory"

Preserve the failing path or value during resolution. Distinguish invalid metadata, unavailable bytes, malformed documents and comparison failures.

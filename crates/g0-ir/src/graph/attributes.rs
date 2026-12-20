/// Scalar or list parameter of an operation, distinct from its tensor inputs.
#[derive(Clone, Debug, PartialEq)]
// links: DES-TYP-001
// satisfies: REQ-TYP-001
pub enum AttributeValue {
    Int(i64),
    Float(f64),
    Bool(bool),
    String(String),
    Ints(Vec<i64>),
    Floats(Vec<f64>),
}

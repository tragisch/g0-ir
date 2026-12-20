use std::fmt;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Family {
    Source,
    Arithmetic,
    Comparison,
    Logical,
    Shape,
    Reduction,
    Normalization,
    Convolution,
    Matrix,
    Elementwise,
}

pub(crate) struct Contract {
    pub inputs: std::ops::RangeInclusive<usize>,
    family: Family,
    pub required: &'static [&'static str],
    pub optional: &'static [&'static str],
}

macro_rules! operations {
    ($($op:ident: $version:literal, $family:ident, $inputs:expr, $required:expr, $optional:expr;)+) => {
        /// A G0-IR operation. New opsets add variants in minor releases.
        #[derive(Clone, Debug, Eq, PartialEq)]
        #[non_exhaustive]
        pub enum Operation { $($op,)+ }
        impl Operation {
            /// Every operation of the newest opset, in declaration order.
            // links: DES-JSON-001
            // satisfies: REQ-JSON-009
            pub const ALL: &'static [Operation] = &[$(Self::$op,)+];
            pub fn as_str(&self)->&'static str { match self { $(Self::$op=>stringify!($op),)+ } }
            // Preserve the public Option-returning parser.
            #[allow(clippy::should_implement_trait)]
            pub fn from_str(input:&str)->Option<Self> {
                match input { $(stringify!($op)=>Some(Self::$op),)+ _=>None }
            }
            pub fn minimum_opset_version(&self)->u32 { match self { $(Self::$op=>$version,)+ } }
            pub(crate) fn contract(&self)->Contract {
                match self { $(Self::$op=>Contract { inputs:$inputs,family:Family::$family,required:&$required,optional:&$optional },)+ }
            }
        }
    }
}

// Minimum opset, family, input count, required and optional attributes.
// Extension attributes remain legal for compatibility with existing graphs.
operations! {
    Input: 1, Source, 0..=0, [], [];
    Constant: 1, Source, 0..=0, [], [];
    Add: 1, Arithmetic, 2..=2, [], [];
    Sub: 2, Arithmetic, 2..=2, [], [];
    Mul: 2, Arithmetic, 2..=2, [], [];
    Div: 2, Elementwise, 2..=2, [], [];
    Neg: 2, Elementwise, 1..=1, [], [];
    Exp: 2, Elementwise, 1..=1, [], [];
    Sqrt: 2, Elementwise, 1..=1, [], [];
    GELU: 2, Elementwise, 1..=1, [], ["approximate"];
    SiLU: 2, Elementwise, 1..=1, [], [];
    MatMul: 1, Matrix, 2..=2, [], [];
    ReduceMean: 2, Reduction, 1..=1, ["axes"], ["keepdims"];
    ReduceSum: 2, Reduction, 1..=1, ["axes"], ["keepdims"];
    ReduceMax: 2, Reduction, 1..=1, ["axes"], ["keepdims"];
    Concat: 2, Shape, 1..=usize::MAX, ["axis"], [];
    Gather: 2, Shape, 2..=2, ["axis"], [];
    Slice: 2, Shape, 1..=1, ["starts", "ends"], ["axes", "steps"];
    Expand: 2, Shape, 1..=1, ["shape"], [];
    Squeeze: 2, Shape, 1..=1, ["axes"], [];
    Unsqueeze: 2, Shape, 1..=1, ["axes"], [];
    Pad: 2, Shape, 1..=1, ["pads"], ["mode", "value"];
    Where: 2, Shape, 3..=3, [], [];
    Conv2D: 2, Convolution, 2..=3, [], ["strides", "pads", "dilations", "groups"];
    MaxPool2D: 2, Convolution, 1..=1, ["kernel"], ["strides", "pads"];
    AveragePool2D: 2, Convolution, 1..=1, ["kernel"], ["strides", "pads", "count_include_pad"];
    BatchNorm2D: 2, Normalization, 5..=5, [], ["epsilon"];
    LayerNorm: 2, Normalization, 1..=3, ["normalized_shape"], ["epsilon"];
    RMSNorm: 2, Normalization, 1..=2, ["normalized_shape"], ["epsilon"];
    ReLU: 1, Elementwise, 1..=1, [], [];
    Sigmoid: 1, Elementwise, 1..=1, [], [];
    Tanh: 1, Elementwise, 1..=1, [], [];
    Softmax: 1, Normalization, 1..=1, [], ["axis"];
    MaskedSoftmax: 4, Normalization, 1..=1, ["mask_value"], ["axis"];
    Reshape: 1, Shape, 1..=1, ["shape"], [];
    Transpose: 1, Shape, 1..=1, ["perm"], [];
    Equal: 3, Comparison, 2..=2, [], [];
    Less: 3, Comparison, 2..=2, [], [];
    LessOrEqual: 3, Comparison, 2..=2, [], [];
    Greater: 3, Comparison, 2..=2, [], [];
    GreaterOrEqual: 3, Comparison, 2..=2, [], [];
    Not: 3, Logical, 1..=1, [], [];
    And: 3, Logical, 2..=2, [], [];
    Or: 3, Logical, 2..=2, [], [];
    Cast: 3, Logical, 1..=1, ["to"], [];
    Range: 3, Logical, 0..=0, ["start", "limit", "delta"], [];
    Erf: 3, Elementwise, 1..=1, [], [];
    Log: 3, Elementwise, 1..=1, [], [];
    Abs: 5, Elementwise, 1..=1, [], [];
    Sin: 5, Elementwise, 1..=1, [], [];
    Cos: 5, Elementwise, 1..=1, [], [];
    Pow: 5, Elementwise, 2..=2, [], [];
    Min: 5, Elementwise, 2..=2, [], [];
    Max: 5, Elementwise, 2..=2, [], [];
    Clip: 5, Elementwise, 1..=1, [], ["min", "max"];
    ReduceMin: 5, Reduction, 1..=1, ["axes"], ["keepdims"];
    ArgMax: 5, Reduction, 1..=1, ["axis"], ["keepdims"];
}

impl Operation {
    pub fn is_comparison(&self) -> bool {
        self.contract().family == Family::Comparison
    }
    /// Structural checks constrain individual roles such as gather indices.
    pub(crate) fn accepts_any_element(&self) -> bool {
        matches!(
            self.contract().family,
            Family::Source | Family::Shape | Family::Logical | Family::Comparison
        )
    }
    pub(crate) fn integer_arithmetic(&self) -> bool {
        self.contract().family == Family::Arithmetic
    }
    /// Attribute names understood by this operation, required first.
    pub fn attributes(&self) -> (&'static [&'static str], &'static [&'static str]) {
        let c = self.contract();
        (c.required, c.optional)
    }
}

impl fmt::Display for Operation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

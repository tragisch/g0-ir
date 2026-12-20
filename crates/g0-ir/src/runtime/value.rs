/// A typed runtime tensor in flat row-major order.
///
/// `float32`, `float16`, and `bfloat16` values use `F32` (16-bit values are
/// kept rounded to their grid); `float64` values use `F64`; `int32` and
/// `int64` values both use `I64`; `bool` values use `Bool`. New variants are
/// added in minor releases, so code outside this crate must keep a wildcard
/// arm when it matches on one.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum TensorValue {
    F32(Vec<f32>),
    F64(Vec<f64>),
    I64(Vec<i64>),
    Bool(Vec<bool>),
}

impl TensorValue {
    pub fn len(&self) -> usize {
        match self {
            Self::F32(values) => values.len(),
            Self::F64(values) => values.len(),
            Self::I64(values) => values.len(),
            Self::Bool(values) => values.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn as_f32(&self) -> Option<&[f32]> {
        match self {
            Self::F32(values) => Some(values),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<&[f64]> {
        match self {
            Self::F64(values) => Some(values),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<&[i64]> {
        match self {
            Self::I64(values) => Some(values),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<&[bool]> {
        match self {
            Self::Bool(values) => Some(values),
            _ => None,
        }
    }

    /// Converts the values to `f32` (`f64` and integers rounded to nearest,
    /// `bool` as 0 or 1).
    pub fn to_f32(&self) -> Vec<f32> {
        match self {
            Self::F32(values) => values.clone(),
            Self::F64(values) => values.iter().map(|value| *value as f32).collect(),
            Self::I64(values) => values.iter().map(|value| *value as f32).collect(),
            Self::Bool(values) => values
                .iter()
                .map(|value| f32::from(u8::from(*value)))
                .collect(),
        }
    }

    /// Converts the values to `f64` (`f32` exactly, integers rounded to
    /// nearest, `bool` as 0 or 1).
    pub fn to_f64(&self) -> Vec<f64> {
        match self {
            Self::F32(values) => values.iter().map(|value| f64::from(*value)).collect(),
            Self::F64(values) => values.clone(),
            Self::I64(values) => values.iter().map(|value| *value as f64).collect(),
            Self::Bool(values) => values
                .iter()
                .map(|value| f64::from(u8::from(*value)))
                .collect(),
        }
    }

    pub(super) fn kind(&self) -> &'static str {
        match self {
            Self::F32(_) => "float32",
            Self::F64(_) => "float64",
            Self::I64(_) => "integer",
            Self::Bool(_) => "bool",
        }
    }
}

impl From<Vec<f32>> for TensorValue {
    fn from(values: Vec<f32>) -> Self {
        Self::F32(values)
    }
}

impl From<Vec<f64>> for TensorValue {
    fn from(values: Vec<f64>) -> Self {
        Self::F64(values)
    }
}

impl From<Vec<i64>> for TensorValue {
    fn from(values: Vec<i64>) -> Self {
        Self::I64(values)
    }
}

impl From<Vec<bool>> for TensorValue {
    fn from(values: Vec<bool>) -> Self {
        Self::Bool(values)
    }
}

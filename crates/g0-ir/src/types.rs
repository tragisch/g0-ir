//! Tensor types, shapes, layouts and quantization metadata.
//!
//! [`TensorType`] describes a tensor's logical [`DType`] and concrete shape.
//! Its optional layout and [`Quantization`] describe additional tensor contracts.
//! [`WeightStorageDType`] describes the physical encoding of external weights;
//! [`LinearQuantization`] specifies how quantized values map to logical values.
//! Runtime payloads use [`crate::TensorValue`], while graph constants use
//! [`crate::TensorData`].

use std::fmt;

/// A logical tensor element type. New types are added in minor releases, so
/// code outside this crate must keep a wildcard arm when it matches on one.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
// links: DES-TYP-001
// satisfies: REQ-TYP-002
pub enum DType {
    Float16,
    BFloat16,
    Float32,
    Float64,
    Int8,
    UInt8,
    Int32,
    Int64,
    Bool,
}

impl DType {
    /// Every dtype, in declaration order.
    // links: DES-JSON-001
    // satisfies: REQ-JSON-009
    pub const ALL: &'static [DType] = &[
        Self::Float16,
        Self::BFloat16,
        Self::Float32,
        Self::Float64,
        Self::Int8,
        Self::UInt8,
        Self::Int32,
        Self::Int64,
        Self::Bool,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Float16 => "float16",
            Self::BFloat16 => "bfloat16",
            Self::Float32 => "float32",
            Self::Float64 => "float64",
            Self::Int8 => "int8",
            Self::UInt8 => "uint8",
            Self::Int32 => "int32",
            Self::Int64 => "int64",
            Self::Bool => "bool",
        }
    }

    // Preserve the public Option-returning parser.
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(input: &str) -> Option<Self> {
        match input {
            "float16" => Some(Self::Float16),
            "bfloat16" => Some(Self::BFloat16),
            "float32" => Some(Self::Float32),
            "float64" => Some(Self::Float64),
            "int8" => Some(Self::Int8),
            "uint8" => Some(Self::UInt8),
            "int32" => Some(Self::Int32),
            "int64" => Some(Self::Int64),
            "bool" => Some(Self::Bool),
            _ => None,
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Physical storage types supported by a G0-IR weight package.
///
/// The logical tensor dtype remains part of [`TensorType`]. Integer storage
/// types are only valid together with a matching structured quantization
/// contract.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum WeightStorageDType {
    Float16,
    BFloat16,
    Float32,
    Float64,
    Int4,
    UInt4,
    Int8,
    UInt8,
}

impl WeightStorageDType {
    /// Every storage dtype, in declaration order.
    pub const ALL: &'static [WeightStorageDType] = &[
        Self::Float16,
        Self::BFloat16,
        Self::Float32,
        Self::Float64,
        Self::Int4,
        Self::UInt4,
        Self::Int8,
        Self::UInt8,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Float16 => "float16",
            Self::BFloat16 => "bfloat16",
            Self::Float32 => "float32",
            Self::Float64 => "float64",
            Self::Int4 => "int4",
            Self::UInt4 => "uint4",
            Self::Int8 => "int8",
            Self::UInt8 => "uint8",
        }
    }

    // Preserve the public Option-returning parser.
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(input: &str) -> Option<Self> {
        match input {
            "float16" => Some(Self::Float16),
            "bfloat16" => Some(Self::BFloat16),
            "float32" => Some(Self::Float32),
            "float64" => Some(Self::Float64),
            "int4" => Some(Self::Int4),
            "uint4" => Some(Self::UInt4),
            "int8" => Some(Self::Int8),
            "uint8" => Some(Self::UInt8),
            _ => None,
        }
    }

    pub fn bytes_for_elements(&self, elements: usize) -> Option<usize> {
        match self {
            Self::Float16 | Self::BFloat16 => elements.checked_mul(2),
            Self::Float32 => elements.checked_mul(4),
            Self::Float64 => elements.checked_mul(8),
            Self::Int4 | Self::UInt4 => elements.checked_add(1).map(|value| value / 2),
            Self::Int8 | Self::UInt8 => Some(elements),
        }
    }

    pub fn is_integer(&self) -> bool {
        matches!(self, Self::Int4 | Self::UInt4 | Self::Int8 | Self::UInt8)
    }
}

impl fmt::Display for WeightStorageDType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Physical storage for a linearly quantized floating-point tensor.
///
/// INT4 and UINT4 deliberately live here rather than in [`DType`]: they
/// describe packed storage, not the tensor's logical element type.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum QuantizedStorageDType {
    Int4,
    UInt4,
    Int8,
    UInt8,
}

impl QuantizedStorageDType {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Int4 => "int4",
            Self::UInt4 => "uint4",
            Self::Int8 => "int8",
            Self::UInt8 => "uint8",
        }
    }

    // Preserve the public Option-returning parser.
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(input: &str) -> Option<Self> {
        match input {
            "int4" => Some(Self::Int4),
            "uint4" => Some(Self::UInt4),
            "int8" => Some(Self::Int8),
            "uint8" => Some(Self::UInt8),
            _ => None,
        }
    }

    pub fn zero_point_range(&self) -> std::ops::RangeInclusive<i32> {
        match self {
            Self::Int4 => -8..=7,
            Self::UInt4 => 0..=15,
            Self::Int8 => -128..=127,
            Self::UInt8 => 0..=255,
        }
    }
}

impl fmt::Display for QuantizedStorageDType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Mapping between stored integers and real values.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum QuantizationScheme {
    Symmetric,
    Affine,
}

impl QuantizationScheme {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Symmetric => "symmetric",
            Self::Affine => "affine",
        }
    }

    // Preserve the public Option-returning parser.
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(input: &str) -> Option<Self> {
        match input {
            "symmetric" => Some(Self::Symmetric),
            "affine" => Some(Self::Affine),
            _ => None,
        }
    }
}

impl fmt::Display for QuantizationScheme {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Grouping of tensor elements that share a scale and zero point.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum QuantizationGranularity {
    PerTensor,
    PerChannel { axis: usize },
    PerBlock { axis: usize, block_size: usize },
}

/// Integer storage and the scale and zero point for each quantization group.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearQuantization {
    pub storage_dtype: QuantizedStorageDType,
    pub scheme: QuantizationScheme,
    pub granularity: QuantizationGranularity,
    pub scales: Vec<f32>,
    pub zero_points: Option<Vec<i32>>,
}

/// Structured linear quantization or preserved metadata from older documents.
#[derive(Clone, Debug, PartialEq)]
pub enum Quantization {
    Linear(LinearQuantization),
    /// Lossless representation of pre-v3 string metadata.
    ///
    /// Backends must reject it until a caller supplies a structured contract.
    Legacy(String),
}

/// The type of a tensor value. Build it with [`TensorType::new`] and the
/// `with_*` methods; fields may be added in minor releases.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
// links: DES-TYP-001
// satisfies: REQ-TYP-001
pub struct TensorType {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub layout: Option<String>,
    pub quantization: Option<Quantization>,
    pub name: Option<String>,
}

impl TensorType {
    pub fn new(dtype: DType, shape: impl Into<Vec<usize>>) -> Self {
        Self {
            dtype,
            shape: shape.into(),
            layout: None,
            quantization: None,
            name: None,
        }
    }

    pub fn named(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    pub fn with_layout(mut self, layout: impl Into<String>) -> Self {
        self.layout = Some(layout.into());
        self
    }

    #[deprecated(note = "use with_quantization_spec for structured quantization")]
    pub fn with_quantization(mut self, quantization: impl Into<String>) -> Self {
        self.quantization = Some(Quantization::Legacy(quantization.into()));
        self
    }

    pub fn with_quantization_spec(mut self, quantization: LinearQuantization) -> Self {
        self.quantization = Some(Quantization::Linear(quantization));
        self
    }

    pub fn same_shape_and_dtype(&self, other: &Self) -> bool {
        self.dtype == other.dtype && self.shape == other.shape
    }
}

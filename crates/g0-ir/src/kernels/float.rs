/// The floating-point element types the arithmetic kernels run on.
///
/// The methods forward to the inherent `f32`/`f64` methods of the same name,
/// so generic kernels round exactly like hand-written ones. [`Float::erf`] is
/// the exception: `f32` keeps its fast fitted approximation, `f64` uses a
/// series accurate to a few ulp.
pub trait Float:
    Copy
    + PartialEq
    + PartialOrd
    + Send
    + Sync
    + std::fmt::Debug
    + std::ops::Add<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Div<Output = Self>
    + std::ops::Neg<Output = Self>
    + std::ops::AddAssign
    + std::ops::SubAssign
    + std::ops::MulAssign
    + std::ops::DivAssign
    + std::iter::Sum
    + 'static
{
    const ZERO: Self;
    const ONE: Self;
    const HALF: Self;
    const INFINITY: Self;
    const NEG_INFINITY: Self;
    const NAN: Self;
    /// `1 / sqrt(2)`.
    const FRAC_1_SQRT_2: Self;
    /// `sqrt(2 / pi)`, used by the tanh approximation of GELU.
    const SQRT_2_OVER_PI: Self;
    /// The cubic coefficient of the tanh approximation of GELU.
    const GELU_CUBIC: Self;

    /// Rounds an `f64` to this type (`as` semantics).
    fn from_f64(value: f64) -> Self;
    /// Converts a count to this type (`as` semantics).
    fn from_usize(value: usize) -> Self;
    /// Converts a quantized integer to this type (`as` semantics).
    fn from_i32(value: i32) -> Self;
    /// Truncates toward zero, saturating, NaN to 0 (`as` semantics).
    fn to_i64(self) -> i64;
    fn to_f64(self) -> f64;
    fn exp(self) -> Self;
    fn ln(self) -> Self;
    fn sqrt(self) -> Self;
    fn tanh(self) -> Self;
    fn sin(self) -> Self;
    fn cos(self) -> Self;
    fn abs(self) -> Self;
    fn powf(self, exponent: Self) -> Self;
    fn powi(self, exponent: i32) -> Self;
    fn max(self, other: Self) -> Self;
    fn min(self, other: Self) -> Self;
    fn is_nan(self) -> bool;
    fn is_finite(self) -> bool;
    /// The error function.
    fn erf(self) -> Self;
}

macro_rules! impl_float {
    ($type:ident, $sqrt_2_over_pi:expr, $erf:path) => {
        impl Float for $type {
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            const HALF: Self = 0.5;
            const INFINITY: Self = $type::INFINITY;
            const NEG_INFINITY: Self = $type::NEG_INFINITY;
            const NAN: Self = $type::NAN;
            const FRAC_1_SQRT_2: Self = std::$type::consts::FRAC_1_SQRT_2;
            const SQRT_2_OVER_PI: Self = $sqrt_2_over_pi;
            const GELU_CUBIC: Self = 0.044_715;

            #[inline(always)]
            fn from_f64(value: f64) -> Self {
                value as $type
            }
            #[inline(always)]
            fn from_usize(value: usize) -> Self {
                value as $type
            }
            #[inline(always)]
            fn from_i32(value: i32) -> Self {
                value as $type
            }
            #[inline(always)]
            fn to_i64(self) -> i64 {
                self as i64
            }
            #[inline(always)]
            fn to_f64(self) -> f64 {
                self as f64
            }
            #[inline(always)]
            fn exp(self) -> Self {
                $type::exp(self)
            }
            #[inline(always)]
            fn ln(self) -> Self {
                $type::ln(self)
            }
            #[inline(always)]
            fn sqrt(self) -> Self {
                $type::sqrt(self)
            }
            #[inline(always)]
            fn tanh(self) -> Self {
                $type::tanh(self)
            }
            #[inline(always)]
            fn sin(self) -> Self {
                $type::sin(self)
            }
            #[inline(always)]
            fn cos(self) -> Self {
                $type::cos(self)
            }
            #[inline(always)]
            fn abs(self) -> Self {
                $type::abs(self)
            }
            #[inline(always)]
            fn powf(self, exponent: Self) -> Self {
                $type::powf(self, exponent)
            }
            #[inline(always)]
            fn powi(self, exponent: i32) -> Self {
                $type::powi(self, exponent)
            }
            #[inline(always)]
            fn max(self, other: Self) -> Self {
                $type::max(self, other)
            }
            #[inline(always)]
            fn min(self, other: Self) -> Self {
                $type::min(self, other)
            }
            #[inline(always)]
            fn is_nan(self) -> bool {
                $type::is_nan(self)
            }
            #[inline(always)]
            fn is_finite(self) -> bool {
                $type::is_finite(self)
            }
            #[inline(always)]
            fn erf(self) -> Self {
                $erf(self)
            }
        }
    };
}

impl_float!(f32, 0.797_884_6, erf_f32);
impl_float!(f64, 0.797_884_560_802_865_4, erf_f64);


pub fn add<F: Float>(left: F, right: F) -> F {
    left + right
}

pub fn sub<F: Float>(left: F, right: F) -> F {
    left - right
}

pub fn mul<F: Float>(left: F, right: F) -> F {
    left * right
}

pub fn div<F: Float>(left: F, right: F) -> F {
    left / right
}

// Both integer widths use i64 buffers. Narrow before arithmetic and
// sign-extend the wrapped result for the next operation.
// links: DES-NUM-004
// satisfies: REQ-NUM-006
pub fn add_i32(left: i64, right: i64) -> i64 {
    (left as i32).wrapping_add(right as i32) as i64
}

// links: DES-NUM-004
// satisfies: REQ-NUM-006
pub fn sub_i32(left: i64, right: i64) -> i64 {
    (left as i32).wrapping_sub(right as i32) as i64
}

// links: DES-NUM-004
// satisfies: REQ-NUM-006
pub fn mul_i32(left: i64, right: i64) -> i64 {
    (left as i32).wrapping_mul(right as i32) as i64
}

/// Integer addition with two's-complement wrap-around, never panicking.
pub fn add_i64(left: i64, right: i64) -> i64 {
    left.wrapping_add(right)
}

pub fn sub_i64(left: i64, right: i64) -> i64 {
    left.wrapping_sub(right)
}

pub fn mul_i64(left: i64, right: i64) -> i64 {
    left.wrapping_mul(right)
}

#[cfg_attr(g0_ir_benchmark, inline(never))]
pub fn broadcast_binary<T: Copy>(
    left: &[T],
    left_shape: &[usize],
    right: &[T],
    right_shape: &[usize],
    output_shape: &[usize],
    operation: impl Fn(T, T) -> T,
) -> Vec<T> {
    broadcast_map(
        left,
        left_shape,
        right,
        right_shape,
        output_shape,
        operation,
    )
}

/// Like [`broadcast_binary`], but the result type may differ from the inputs
/// (comparisons produce `bool`).
#[cfg_attr(g0_ir_benchmark, inline(never))]
pub fn broadcast_map<T: Copy, U>(
    left: &[T],
    left_shape: &[usize],
    right: &[T],
    right_shape: &[usize],
    output_shape: &[usize],
    operation: impl Fn(T, T) -> U,
) -> Vec<U> {
    if left_shape == output_shape && right.len() == 1 {
        return left
            .iter()
            .map(|&value| operation(value, right[0]))
            .collect();
    }
    if left_shape == right_shape {
        return left
            .iter()
            .zip(right)
            .map(|(&left, &right)| operation(left, right))
            .collect();
    }
    let rank = output_shape.len();
    let left_strides = aligned_strides(left_shape, rank);
    let right_strides = aligned_strides(right_shape, rank);
    let mut output = Vec::with_capacity(element_count(output_shape));
    walk_strided(output_shape, [&left_strides, &right_strides], |[l, r]| {
        output.push(operation(left[l], right[r]));
    });
    output
}

pub fn equal<T: PartialEq>(left: T, right: T) -> bool {
    left == right
}

pub fn less<T: PartialOrd>(left: T, right: T) -> bool {
    left < right
}

pub fn less_or_equal<T: PartialOrd>(left: T, right: T) -> bool {
    left <= right
}

pub fn greater<T: PartialOrd>(left: T, right: T) -> bool {
    left > right
}

pub fn greater_or_equal<T: PartialOrd>(left: T, right: T) -> bool {
    left >= right
}

pub fn and(left: bool, right: bool) -> bool {
    left && right
}

pub fn or(left: bool, right: bool) -> bool {
    left || right
}

/// `start, start + delta, ...` with `length` elements, each computed in `f64`
/// and then rounded once to `F`.
pub fn range_float<F: Float>(start: f64, delta: f64, length: usize) -> Vec<F> {
    (0..length)
        .map(|index| F::from_f64(start + index as f64 * delta))
        .collect()
}

pub fn range_i64(start: i64, delta: i64, length: usize) -> Vec<i64> {
    (0..length)
        .map(|index| start.wrapping_add((index as i64).wrapping_mul(delta)))
        .collect()
}

/// Broadcasts `input` to `output_shape` (the `Expand` operation).
#[cfg_attr(g0_ir_benchmark, inline(never))]
pub fn expand<T: Copy>(input: &[T], input_shape: &[usize], output_shape: &[usize]) -> Vec<T> {
    let strides = aligned_strides(input_shape, output_shape.len());
    copy_strided(input, 0, output_shape, &strides)
}

pub fn relu<F: Float>(value: F) -> F {
    value.max(F::ZERO)
}

pub fn sigmoid<F: Float>(value: F) -> F {
    if value >= F::ZERO {
        F::ONE / (F::ONE + (-value).exp())
    } else {
        let exp = value.exp();
        exp / (F::ONE + exp)
    }
}

pub fn tanh<F: Float>(value: F) -> F {
    value.tanh()
}

pub fn neg<F: Float>(value: F) -> F {
    -value
}

pub fn exp<F: Float>(value: F) -> F {
    value.exp()
}

pub fn sqrt<F: Float>(value: F) -> F {
    value.sqrt()
}

pub fn abs<F: Float>(value: F) -> F {
    value.abs()
}

pub fn sin<F: Float>(value: F) -> F {
    value.sin()
}

pub fn cos<F: Float>(value: F) -> F {
    value.cos()
}

// links: DES-NUM-005
// satisfies: REQ-NUM-009
pub fn pow<F: Float>(base: F, exponent: F) -> F {
    base.powf(exponent)
}

/// Elementwise minimum; unlike `f32::min`, a NaN operand gives NaN.
// links: DES-NUM-005
// satisfies: REQ-NUM-009
pub fn minimum<F: Float>(left: F, right: F) -> F {
    if left.is_nan() || right.is_nan() {
        F::NAN
    } else {
        left.min(right)
    }
}

/// Elementwise maximum; unlike `f32::max`, a NaN operand gives NaN.
// links: DES-NUM-005
// satisfies: REQ-NUM-009
pub fn maximum<F: Float>(left: F, right: F) -> F {
    if left.is_nan() || right.is_nan() {
        F::NAN
    } else {
        left.max(right)
    }
}

/// Clamps `value` to `[low, high]`; NaN stays NaN.
// links: DES-NUM-005
// satisfies: REQ-NUM-009
pub fn clip<F: Float>(value: F, low: F, high: F) -> F {
    if value < low {
        low
    } else if value > high {
        high
    } else {
        value
    }
}

/// Index of the first maximum along `axis`; NaN counts as larger than every
/// number. The flat layout is the same with or without kept dimensions.
// links: DES-NUM-005
// satisfies: REQ-NUM-010
pub fn argmax<F: Float>(input: &[F], shape: &[usize], axis: usize) -> Vec<i64> {
    let width = shape[axis];
    let inner = element_count(&shape[axis + 1..]);
    let outer = element_count(&shape[..axis]);
    let mut output = Vec::with_capacity(outer * inner);
    for outer_index in 0..outer {
        for inner_index in 0..inner {
            let base = outer_index * width * inner + inner_index;
            let mut best = 0usize;
            let mut best_value = input[base];
            for position in 1..width {
                let value = input[base + position * inner];
                if !best_value.is_nan() && (value.is_nan() || value > best_value) {
                    best = position;
                    best_value = value;
                }
            }
            output.push(best as i64);
        }
    }
    output
}

/// Tanh approximation of GELU.
pub fn gelu<F: Float>(value: F) -> F {
    F::HALF
        * value
        * (F::ONE + (F::SQRT_2_OVER_PI * (value + F::GELU_CUBIC * value.powi(3))).tanh())
}

/// Exact GELU, `x * Phi(x)`, using [`erf`].
#[inline]
pub fn gelu_exact<F: Float>(value: F) -> F {
    F::HALF * value * (F::ONE + erf(value * F::FRAC_1_SQRT_2))
}

/// The error function: [`erf_f32`] for `f32`, [`erf_f64`] for `f64`.
#[inline]
pub fn erf<F: Float>(value: F) -> F {
    value.erf()
}

/// Error function with an absolute error below 3e-7 (Numerical Recipes'
/// Chebyshev-fitted `erfc`, evaluated in f32 with a branch-free `exp` so loops
/// over it vectorize; the fit itself is good to 1.2e-7).
#[inline]
// links: DES-NUM-009
// satisfies: REQ-NUM-024
pub fn erf_f32(value: f32) -> f32 {
    const COEFFICIENTS: [f32; 10] = [
        -1.265_512_2,
        1.000_023_7,
        0.374_091_96,
        0.096_784_18,
        -0.186_288_06,
        0.278_868_07,
        -1.135_204,
        1.488_515_9,
        -0.822_152_2,
        0.170_872_77,
    ];
    let z = value.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let mut polynomial = COEFFICIENTS[9];
    for coefficient in COEFFICIENTS[..9].iter().rev() {
        polynomial = polynomial * t + coefficient;
    }
    let complement = t * exp_f32(polynomial - z * z);
    (1.0 - complement).copysign(value)
}

/// Error function in f64, within a few ulp.
///
/// For `|x| < 6` it sums the everywhere-positive series
/// `erf(x) = 2/sqrt(pi) * exp(-x^2) * sum_n 2^n x^(2n+1) / (1*3*...*(2n+1))`,
/// which has no cancellation; beyond that `erf(x)` rounds to `+-1`. NaN
/// propagates.
// links: DES-NUM-009
// satisfies: REQ-NUM-024
pub fn erf_f64(value: f64) -> f64 {
    if value.is_nan() {
        return value;
    }
    let z = value.abs();
    if z >= 6.0 {
        return 1.0f64.copysign(value);
    }
    let z2 = z * z;
    let mut term = z;
    let mut sum = z;
    let mut n = 0.0f64;
    loop {
        n += 1.0;
        term *= 2.0 * z2 / (2.0 * n + 1.0);
        sum += term;
        if term <= sum * 1e-17 {
            break;
        }
    }
    let result = std::f64::consts::FRAC_2_SQRT_PI * (-z2).exp() * sum;
    result.min(1.0).copysign(value)
}

/// `e^value` in f32, branch-free so loops over it vectorize (Cephes `expf`
/// polynomial, within about 2 ulp of the libm result). Inputs below
/// `ln(f32::MIN_POSITIVE)` give zero. `f64` code uses `f64::exp`, which is
/// already accurate to about 1 ulp.
#[inline(always)]
fn exp_f32(value: f32) -> f32 {
    const LN2_HI: f32 = 0.693_359_4;
    const LN2_LO: f32 = -2.121_944_4e-4;
    // A comparison rather than `min`, so NaN propagates; e^89 overflows.
    let clamped = if value > 89.0 { 89.0 } else { value };
    // clamped = n ln2 + r with |r| <= ln2 / 2, then e^clamped = 2^n e^r. The
    // scale 2^n is built from exponent bits, which reach only 2^127.
    let n = (clamped * std::f32::consts::LOG2_E).round();
    let r = clamped - n * LN2_HI - n * LN2_LO;
    let mut series = 1.987_569_1e-4;
    for coefficient in [
        1.398_199_9e-3,
        8.333_452e-3,
        4.166_579_6e-2,
        0.166_666_65,
        0.5,
    ] {
        series = series * r + coefficient;
    }
    let exponent = (n as i32).min(127);
    let scale = f32::from_bits((exponent.wrapping_add(127) as u32) << 23);
    let exp = (series * r * r + r + 1.0) * scale * if n > 127.0 { 2.0 } else { 1.0 };
    if value < -87.3 {
        0.0
    } else {
        exp
    }
}

pub fn log<F: Float>(value: F) -> F {
    value.ln()
}

pub fn silu<F: Float>(value: F) -> F {
    value * sigmoid(value)
}

#[cfg_attr(g0_ir_benchmark, inline(never))]
pub fn unary<F: Copy>(input: &[F], operation: impl Fn(F) -> F) -> Vec<F> {
    input.iter().copied().map(operation).collect()
}


const MATMUL_ROWS: usize = 4;

/// `C[m,n] += A[m,k] * B[k,n]`. Start at the bias for convolution or zero
/// for MatMul. The executor and all generated matrix layouts share this kernel.
pub(crate) fn matmul_2d<F: Float>(a: &[F], m: usize, k: usize, b: &[F], n: usize, c: &mut [F]) {
    const NR: usize = 8;
    let mut row = 0;
    while row + MATMUL_ROWS <= m {
        matmul_rows::<F, MATMUL_ROWS, NR>(&a[row * k..], k, b, n, &mut c[row * n..]);
        row += MATMUL_ROWS;
    }
    while row < m {
        matmul_rows::<F, 1, NR>(&a[row * k..], k, b, n, &mut c[row * n..]);
        row += 1;
    }
}

#[inline]
fn matmul_rows<F: Float, const R: usize, const N: usize>(
    a: &[F],
    k: usize,
    b: &[F],
    n: usize,
    c: &mut [F],
) {
    let mut col = 0;
    while col + N <= n {
        matmul_tile::<F, R, N>(a, k, b, n, c, col);
        col += N;
    }
    while col + 4 <= n {
        matmul_tile::<F, R, 4>(a, k, b, n, c, col);
        col += 4;
    }
    while col < n {
        matmul_tile::<F, R, 1>(a, k, b, n, c, col);
        col += 1;
    }
}

// One small tile stays live across the whole reduction. Only widen
// the rounded product, and visit k in exactly the original order.
#[inline(always)]
// links: DES-NUM-006
// satisfies: REQ-NUM-015
// satisfies: REQ-NUM-017
// satisfies: REQ-NUM-018
// satisfies: REQ-NUM-020
fn matmul_tile<F: Float, const R: usize, const N: usize>(
    a: &[F],
    k: usize,
    b: &[F],
    n: usize,
    c: &mut [F],
    col: usize,
) {
    let mut sums = [[0.0f64; N]; R];
    for r in 0..R {
        for j in 0..N {
            sums[r][j] = c[r * n + col + j].to_f64();
        }
    }
    for p in 0..k {
        let v = &b[p * n + col..][..N];
        for r in 0..R {
            let weight = a[r * k + p];
            for j in 0..N {
                sums[r][j] += (weight * v[j]).to_f64();
            }
        }
    }
    for r in 0..R {
        for j in 0..N {
            c[r * n + col + j] = F::from_f64(sums[r][j]);
        }
    }
}


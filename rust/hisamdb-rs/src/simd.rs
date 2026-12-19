//! Runtime-dispatched SIMD kernels (`AVX2 + FMA3 + F16C + POPCNT`) with portable fallbacks.
//!
//! All public kernels automatically choose the fastest verified ISA path supported
//! by the host CPU at runtime, while scalar fallbacks remain exposed for parity tests.

use crate::util::f16_to_f32;

/// Detected host CPU SIMD capabilities.
#[derive(Debug, Clone, Copy)]
pub struct SimdCapabilities {
    pub avx2: bool,
    pub fma: bool,
    pub popcnt: bool,
    pub f16c: bool,
}

impl SimdCapabilities {
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self {
                avx2: is_x86_feature_detected!("avx2"),
                fma: is_x86_feature_detected!("fma"),
                popcnt: is_x86_feature_detected!("popcnt"),
                f16c: is_x86_feature_detected!("f16c"),
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self {
                avx2: false,
                fma: false,
                popcnt: false,
                f16c: false,
            }
        }
    }

    pub fn summary(&self) -> String {
        let mut parts = Vec::new();
        if self.avx2 {
            parts.push("AVX2");
        }
        if self.fma {
            parts.push("FMA3");
        }
        if self.f16c {
            parts.push("F16C");
        }
        if self.popcnt {
            parts.push("POPCNT");
        }
        if parts.is_empty() {
            "Portable-Scalar".into()
        } else {
            parts.join("+")
        }
    }
}

#[inline]
pub fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
pub fn has_avx2_fma_f16c() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
pub fn has_popcnt() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("popcnt")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Hint CPU to prefetch vector data into L1 cache.
#[inline]
pub fn prefetch_f32(ptr: *const f32) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(ptr as *const i8);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = ptr;
    }
}

// ============================================================================
// Portable Scalar Fallback Kernels
// ============================================================================

#[inline]
pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let n = a.len();
    let mut i = 0;
    while i + 4 <= n {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut acc = (s0 + s1) + (s2 + s3);
    while i < n {
        acc += a[i] * b[i];
        i += 1;
    }
    acc
}

#[inline]
pub fn l2_sq_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let n = a.len();
    let mut i = 0;
    while i + 4 <= n {
        let d0 = a[i] - b[i];
        let d1 = a[i + 1] - b[i + 1];
        let d2 = a[i + 2] - b[i + 2];
        let d3 = a[i + 3] - b[i + 3];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
        i += 4;
    }
    let mut acc = (s0 + s1) + (s2 + s3);
    while i < n {
        let d = a[i] - b[i];
        acc += d * d;
        i += 1;
    }
    acc.max(0.0)
}

#[inline]
pub fn int8_dot_f32_scalar(q_scaled: &[f32], row: &[i8]) -> f32 {
    debug_assert_eq!(q_scaled.len(), row.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let n = q_scaled.len();
    let mut i = 0;
    while i + 4 <= n {
        s0 += q_scaled[i] * (row[i] as f32);
        s1 += q_scaled[i + 1] * (row[i + 1] as f32);
        s2 += q_scaled[i + 2] * (row[i + 2] as f32);
        s3 += q_scaled[i + 3] * (row[i + 3] as f32);
        i += 4;
    }
    let mut acc = (s0 + s1) + (s2 + s3);
    while i < n {
        acc += q_scaled[i] * (row[i] as f32);
        i += 1;
    }
    acc
}

#[inline]
pub fn f16_dot_f32_scalar(q: &[f32], row_f16: &[u16]) -> f32 {
    debug_assert_eq!(q.len(), row_f16.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let n = q.len();
    let mut i = 0;
    while i + 4 <= n {
        s0 += q[i] * f16_to_f32(row_f16[i]);
        s1 += q[i + 1] * f16_to_f32(row_f16[i + 1]);
        s2 += q[i + 2] * f16_to_f32(row_f16[i + 2]);
        s3 += q[i + 3] * f16_to_f32(row_f16[i + 3]);
        i += 4;
    }
    let mut acc = (s0 + s1) + (s2 + s3);
    while i < n {
        acc += q[i] * f16_to_f32(row_f16[i]);
        i += 1;
    }
    acc
}

#[inline]
pub fn binary_hamming_u64_scalar(q: &[u64], row: &[u64]) -> u32 {
    debug_assert_eq!(q.len(), row.len());
    let mut acc = 0u32;
    for (&a, &b) in q.iter().zip(row.iter()) {
        acc += (a ^ b).count_ones();
    }
    acc
}

// ============================================================================
// x86_64 AVX2 + FMA3 + F16C + POPCNT Kernels
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut i = 0usize;

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    while i + 32 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(ap.add(i + 8)),
            _mm256_loadu_ps(bp.add(i + 8)),
            acc1,
        );
        acc2 = _mm256_fmadd_ps(
            _mm256_loadu_ps(ap.add(i + 16)),
            _mm256_loadu_ps(bp.add(i + 16)),
            acc2,
        );
        acc3 = _mm256_fmadd_ps(
            _mm256_loadu_ps(ap.add(i + 24)),
            _mm256_loadu_ps(bp.add(i + 24)),
            acc3,
        );
        i += 32;
    }
    while i + 8 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
        i += 8;
    }

    let mut sum = hsum256_ps(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
    while i < n {
        sum += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_4rows_avx2(
    q: &[f32],
    db: &[f32],
    dim: usize,
    start_row: usize,
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let qp = q.as_ptr();
    let r0 = db.as_ptr().add(start_row * dim);
    let r1 = r0.add(dim);
    let r2 = r1.add(dim);
    let r3 = r2.add(dim);

    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut b0 = _mm256_setzero_ps();
    let mut b1 = _mm256_setzero_ps();
    let mut b2 = _mm256_setzero_ps();
    let mut b3 = _mm256_setzero_ps();

    let mut j = 0usize;
    while j + 16 <= dim {
        let qv0 = _mm256_loadu_ps(qp.add(j));
        let qv1 = _mm256_loadu_ps(qp.add(j + 8));
        a0 = _mm256_fmadd_ps(qv0, _mm256_loadu_ps(r0.add(j)), a0);
        b0 = _mm256_fmadd_ps(qv1, _mm256_loadu_ps(r0.add(j + 8)), b0);
        a1 = _mm256_fmadd_ps(qv0, _mm256_loadu_ps(r1.add(j)), a1);
        b1 = _mm256_fmadd_ps(qv1, _mm256_loadu_ps(r1.add(j + 8)), b1);
        a2 = _mm256_fmadd_ps(qv0, _mm256_loadu_ps(r2.add(j)), a2);
        b2 = _mm256_fmadd_ps(qv1, _mm256_loadu_ps(r2.add(j + 8)), b2);
        a3 = _mm256_fmadd_ps(qv0, _mm256_loadu_ps(r3.add(j)), a3);
        b3 = _mm256_fmadd_ps(qv1, _mm256_loadu_ps(r3.add(j + 8)), b3);
        j += 16;
    }
    while j + 8 <= dim {
        let qv = _mm256_loadu_ps(qp.add(j));
        a0 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(r0.add(j)), a0);
        a1 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(r1.add(j)), a1);
        a2 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(r2.add(j)), a2);
        a3 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(r3.add(j)), a3);
        j += 8;
    }

    let mut s0 = hsum256_ps(_mm256_add_ps(a0, b0));
    let mut s1 = hsum256_ps(_mm256_add_ps(a1, b1));
    let mut s2 = hsum256_ps(_mm256_add_ps(a2, b2));
    let mut s3 = hsum256_ps(_mm256_add_ps(a3, b3));

    while j < dim {
        let qv = *qp.add(j);
        s0 += qv * *r0.add(j);
        s1 += qv * *r1.add(j);
        s2 += qv * *r2.add(j);
        s3 += qv * *r3.add(j);
        j += 1;
    }
    [s0, s1, s2, s3]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn l2_sq_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut i = 0usize;

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    while i + 32 <= n {
        let d0 = _mm256_sub_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)));
        let d1 = _mm256_sub_ps(
            _mm256_loadu_ps(ap.add(i + 8)),
            _mm256_loadu_ps(bp.add(i + 8)),
        );
        let d2 = _mm256_sub_ps(
            _mm256_loadu_ps(ap.add(i + 16)),
            _mm256_loadu_ps(bp.add(i + 16)),
        );
        let d3 = _mm256_sub_ps(
            _mm256_loadu_ps(ap.add(i + 24)),
            _mm256_loadu_ps(bp.add(i + 24)),
        );
        acc0 = _mm256_fmadd_ps(d0, d0, acc0);
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);
        acc2 = _mm256_fmadd_ps(d2, d2, acc2);
        acc3 = _mm256_fmadd_ps(d3, d3, acc3);
        i += 32;
    }
    while i + 8 <= n {
        let d = _mm256_sub_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)));
        acc0 = _mm256_fmadd_ps(d, d, acc0);
        i += 8;
    }

    let mut sum = hsum256_ps(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
    while i < n {
        let d = *ap.add(i) - *bp.add(i);
        sum += d * d;
        i += 1;
    }
    sum.max(0.0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn int8_dot_f32_avx2(q_scaled: &[f32], row: &[i8]) -> f32 {
    use std::arch::x86_64::*;
    let n = q_scaled.len();
    let qp = q_scaled.as_ptr();
    let rp = row.as_ptr();
    let mut i = 0usize;

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();

    while i + 16 <= n {
        let raw0 = std::ptr::read_unaligned(rp.add(i) as *const i64);
        let raw1 = std::ptr::read_unaligned(rp.add(i + 8) as *const i64);
        let v0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(raw0)));
        let v1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(raw1)));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(i)), v0, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(i + 8)), v1, acc1);
        i += 16;
    }
    while i + 8 <= n {
        let raw0 = std::ptr::read_unaligned(rp.add(i) as *const i64);
        let v0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_cvtsi64_si128(raw0)));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(i)), v0, acc0);
        i += 8;
    }

    let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
    while i < n {
        sum += *qp.add(i) * (*rp.add(i) as f32);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn int8_dot_f32_matrix_avx2(
    q_scaled: &[f32],
    db_i8: &[i8],
    n: usize,
    d: usize,
    out: &mut [f32],
) {
    for i in 0..n {
        let row = &db_i8[i * d..(i + 1) * d];
        *out.get_unchecked_mut(i) = int8_dot_f32_avx2(q_scaled, row);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn f16_dot_f32_avx2(q: &[f32], row_f16: &[u16]) -> f32 {
    use std::arch::x86_64::*;
    let n = q.len();
    let qp = q.as_ptr();
    let rp = row_f16.as_ptr();
    let mut i = 0usize;

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();

    while i + 16 <= n {
        let h0 = _mm_loadu_si128(rp.add(i) as *const __m128i);
        let h1 = _mm_loadu_si128(rp.add(i + 8) as *const __m128i);
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(i)), _mm256_cvtph_ps(h0), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(i + 8)), _mm256_cvtph_ps(h1), acc1);
        i += 16;
    }
    while i + 8 <= n {
        let h0 = _mm_loadu_si128(rp.add(i) as *const __m128i);
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(qp.add(i)), _mm256_cvtph_ps(h0), acc0);
        i += 8;
    }

    let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
    while i < n {
        sum += *qp.add(i) * f16_to_f32(*rp.add(i));
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
unsafe fn binary_hamming_u64_popcnt(q: &[u64], row: &[u64]) -> u32 {
    let n = q.len();
    let mut w = 0usize;
    let mut d0 = 0u32;
    let mut d1 = 0u32;
    let mut d2 = 0u32;
    let mut d3 = 0u32;
    while w + 4 <= n {
        d0 += (*q.get_unchecked(w) ^ *row.get_unchecked(w)).count_ones();
        d1 += (*q.get_unchecked(w + 1) ^ *row.get_unchecked(w + 1)).count_ones();
        d2 += (*q.get_unchecked(w + 2) ^ *row.get_unchecked(w + 2)).count_ones();
        d3 += (*q.get_unchecked(w + 3) ^ *row.get_unchecked(w + 3)).count_ones();
        w += 4;
    }
    let mut acc = (d0 + d1) + (d2 + d3);
    while w < n {
        acc += (*q.get_unchecked(w) ^ *row.get_unchecked(w)).count_ones();
        w += 1;
    }
    acc
}

// ============================================================================
// Public Dispatched Entrypoints
// ============================================================================

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { dot_f32_avx2(a, b) };
        }
    }
    dot_f32_scalar(a, b)
}

/// Compute 4 contiguous row dot products against `q` simultaneously.
/// Caller ensures `start_row + 4 <= db.len() / dim` and `q.len() == dim`.
#[inline]
pub fn dot_f32_4rows(q: &[f32], db: &[f32], dim: usize, start_row: usize) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { dot_f32_4rows_avx2(q, db, dim, start_row) };
        }
    }
    let base = start_row * dim;
    [
        dot_f32_scalar(q, &db[base..base + dim]),
        dot_f32_scalar(q, &db[base + dim..base + 2 * dim]),
        dot_f32_scalar(q, &db[base + 2 * dim..base + 3 * dim]),
        dot_f32_scalar(q, &db[base + 3 * dim..base + 4 * dim]),
    ]
}

#[inline]
pub fn l2_sq_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { l2_sq_f32_avx2(a, b) };
        }
    }
    l2_sq_f32_scalar(a, b)
}

#[inline]
pub fn norm_sq_f32(a: &[f32]) -> f32 {
    dot_f32(a, a)
}

/// Normalize `src` into `dst` and return original L2 norm (leaves zeros unchanged).
#[inline]
pub fn normalize_into(src: &[f32], dst: &mut [f32]) -> f32 {
    debug_assert_eq!(src.len(), dst.len());
    let norm = norm_sq_f32(src).sqrt();
    if norm > 0.0 {
        let inv = 1.0 / norm;
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = s * inv;
        }
    } else {
        dst.fill(0.0);
    }
    norm
}

#[inline]
pub fn normalize_vec(src: &[f32]) -> Vec<f32> {
    let mut dst = vec![0.0f32; src.len()];
    normalize_into(src, &mut dst);
    dst
}

#[inline]
pub fn int8_dot_f32(q_scaled: &[f32], row: &[i8]) -> f32 {
    debug_assert_eq!(q_scaled.len(), row.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { int8_dot_f32_avx2(q_scaled, row) };
        }
    }
    int8_dot_f32_scalar(q_scaled, row)
}

/// Batch INT8 dot products: hoists runtime CPU feature dispatch outside the N-row loop.
pub fn int8_dot_f32_matrix(q_scaled: &[f32], db_i8: &[i8], n: usize, d: usize, out: &mut [f32]) {
    if n == 0 || d == 0 {
        return;
    }
    assert!(db_i8.len() >= n * d && out.len() >= n && q_scaled.len() == d);
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                int8_dot_f32_matrix_avx2(q_scaled, db_i8, n, d, out);
            }
            return;
        }
    }
    for i in 0..n {
        out[i] = int8_dot_f32_scalar(q_scaled, &db_i8[i * d..(i + 1) * d]);
    }
}

#[inline]
pub fn f16_dot_f32(q: &[f32], row_f16: &[u16]) -> f32 {
    debug_assert_eq!(q.len(), row_f16.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
        {
            return unsafe { f16_dot_f32_avx2(q, row_f16) };
        }
    }
    f16_dot_f32_scalar(q, row_f16)
}

#[inline]
pub fn binary_hamming_u64(q: &[u64], row: &[u64]) -> u32 {
    debug_assert_eq!(q.len(), row.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("popcnt") {
            return unsafe { binary_hamming_u64_popcnt(q, row) };
        }
    }
    binary_hamming_u64_scalar(q, row)
}

/// Batch Hamming distances with hoisted runtime feature check.
pub fn binary_hamming_u64_matrix(
    q_words: &[u64],
    db_words: &[u64],
    n: usize,
    words_per_vec: usize,
    out: &mut [u32],
) {
    if n == 0 || words_per_vec == 0 {
        return;
    }
    assert!(q_words.len() == words_per_vec && db_words.len() >= n * words_per_vec && out.len() >= n);
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("popcnt") {
            unsafe {
                for i in 0..n {
                    let row = &db_words[i * words_per_vec..(i + 1) * words_per_vec];
                    *out.get_unchecked_mut(i) = binary_hamming_u64_popcnt(q_words, row);
                }
            }
            return;
        }
    }
    for i in 0..n {
        let row = &db_words[i * words_per_vec..(i + 1) * words_per_vec];
        out[i] = binary_hamming_u64_scalar(q_words, row);
    }
}

/// L1-cache tiled Asymmetric Distance Computation (ADC) over column-major `(M, N)` uint8 codes.
pub fn pq_adc_u8(
    lut: &[f32],
    codes_t: &[u8],
    out: &mut [f32],
    m_cnt: usize,
    k_cnt: usize,
    n: usize,
    bias: f32,
) {
    if n == 0 || m_cnt == 0 {
        return;
    }
    assert!(lut.len() >= m_cnt * k_cnt && codes_t.len() >= m_cnt * n && out.len() >= n);
    const TILE: usize = 256;
    let mut start = 0usize;
    while start < n {
        let end = (start + TILE).min(n);
        let len = end - start;
        let out_tile = &mut out[start..end];
        let lut0 = &lut[0..k_cnt];
        let c0 = &codes_t[start..end];
        unsafe {
            for i in 0..len {
                *out_tile.get_unchecked_mut(i) =
                    bias + *lut0.get_unchecked(*c0.get_unchecked(i) as usize);
            }
            for m in 1..m_cnt {
                let lut_m = &lut[m * k_cnt..(m + 1) * k_cnt];
                let c_m = &codes_t[m * n + start..m * n + end];
                for i in 0..len {
                    *out_tile.get_unchecked_mut(i) +=
                        *lut_m.get_unchecked(*c_m.get_unchecked(i) as usize);
                }
            }
        }
        start = end;
    }
}

/// L1-cache tiled single-LUT ADC over pre-shifted column-major `(M, N)` uint16 codes (IVF-PQ hot path).
pub fn pq_adc_u16(
    flat_lut: &[f32],
    codes_t: &[u16],
    out: &mut [f32],
    m_cnt: usize,
    n: usize,
    bias: f32,
) {
    if n == 0 || m_cnt == 0 {
        return;
    }
    assert!(codes_t.len() >= m_cnt * n && out.len() >= n);
    const TILE: usize = 256;
    let mut start = 0usize;
    while start < n {
        let end = (start + TILE).min(n);
        let len = end - start;
        let out_tile = &mut out[start..end];
        let c0 = &codes_t[start..end];
        unsafe {
            for i in 0..len {
                let idx = *c0.get_unchecked(i) as usize;
                debug_assert!(idx < flat_lut.len());
                *out_tile.get_unchecked_mut(i) = bias + *flat_lut.get_unchecked(idx);
            }
            for m in 1..m_cnt {
                let c_m = &codes_t[m * n + start..m * n + end];
                for i in 0..len {
                    let idx = *c_m.get_unchecked(i) as usize;
                    debug_assert!(idx < flat_lut.len());
                    *out_tile.get_unchecked_mut(i) += *flat_lut.get_unchecked(idx);
                }
            }
        }
        start = end;
    }
}

/// Compute `dot_f32_scalar` directly for multiple contiguous queries on a single row matrix (exact reference).
#[cfg(target_arch = "x86_64")]
pub fn dot_f32_avx2_direct(a: &[f32], b: &[f32]) -> Option<f32> {
    if has_avx2_fma() {
        Some(unsafe { dot_f32_avx2(a, b) })
    } else {
        None
    }
}

#[cfg(target_arch = "x86_64")]
pub fn l2_sq_f32_avx2_direct(a: &[f32], b: &[f32]) -> Option<f32> {
    if has_avx2_fma() {
        Some(unsafe { l2_sq_f32_avx2(a, b) })
    } else {
        None
    }
}

#[cfg(target_arch = "x86_64")]
pub fn int8_dot_f32_avx2_direct(q: &[f32], row: &[i8]) -> Option<f32> {
    if has_avx2_fma() {
        Some(unsafe { int8_dot_f32_avx2(q, row) })
    } else {
        None
    }
}

#[cfg(target_arch = "x86_64")]
pub fn f16_dot_f32_avx2_direct(q: &[f32], row: &[u16]) -> Option<f32> {
    if has_avx2_fma_f16c() {
        Some(unsafe { f16_dot_f32_avx2(q, row) })
    } else {
        None
    }
}

#[cfg(target_arch = "x86_64")]
pub fn binary_hamming_u64_popcnt_direct(q: &[u64], row: &[u64]) -> Option<u32> {
    if has_popcnt() {
        Some(unsafe { binary_hamming_u64_popcnt(q, row) })
    } else {
        None
    }
}

//! Bit-exact re-implementations of the NumPy / pandas numeric kernels that the original Python
//! project relies on.  Every routine mirrors the *algorithm* (operation order, compensation terms,
//! seed values, branch structure) of numpy 2.5.x / pandas 3.0.x so that results are identical to the
//! last bit.
//!
//! Rust never contracts `a * b + c` into an FMA and has no fast-math mode, so the plain expressions
//! below evaluate exactly as written at every optimisation level.

/// numpy pairwise summation (`loops_utils.h.src: @TYPE@_pairwise_sum`): blocks of 128 with 8
/// independent accumulators; the recursion splits at a multiple of 8.
/// `np_sum_*` is `ndarray.sum()` on a contiguous 1-D array: the reduction is seeded with the additive
/// identity +0.0 (so an all-(-0.0) input sums to +0.0).
macro_rules! impl_pairwise {
    ($pairwise:ident, $np_sum:ident, $t:ty) => {
        pub fn $pairwise(a: &[$t]) -> $t {
            let n = a.len();
            if n < 8 {
                let mut res: $t = -0.0;
                for &x in a {
                    res += x;
                }
                return res;
            }
            if n <= 128 {
                let mut r: [$t; 8] = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
                let lim = n - (n % 8);
                let mut i = 8;
                while i < lim {
                    let blk = &a[i..i + 8];
                    r[0] += blk[0];
                    r[1] += blk[1];
                    r[2] += blk[2];
                    r[3] += blk[3];
                    r[4] += blk[4];
                    r[5] += blk[5];
                    r[6] += blk[6];
                    r[7] += blk[7];
                    i += 8;
                }
                let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
                while i < n {
                    res += a[i];
                    i += 1;
                }
                return res;
            }
            let mut n2 = n / 2;
            n2 -= n2 % 8;
            $pairwise(&a[..n2]) + $pairwise(&a[n2..])
        }

        #[inline]
        pub fn $np_sum(a: &[$t]) -> $t {
            if a.is_empty() {
                return 0.0;
            }
            0.0 + $pairwise(a)
        }
    };
}

impl_pairwise!(pairwise_sum_f64, np_sum_f64, f64);
impl_pairwise!(pairwise_sum_f32, np_sum_f32, f32);

/// `np.mean(x)` / pandas `Series.mean()` for NaN-free float64 data: `add.reduce / n`.
#[inline]
pub fn np_mean(a: &[f64]) -> f64 {
    np_sum_f64(a) / a.len() as f64
}

/// pandas `Series.std(ddof=0)` for NaN-free float64 data (nanops.nanvar two-pass algorithm).
pub fn pd_std0(a: &[f64], scratch: &mut Vec<f64>) -> f64 {
    let count = a.len() as f64;
    let avg = np_sum_f64(a) / count;
    scratch.clear();
    scratch.extend(a.iter().map(|&x| {
        let d = avg - x;
        d * d
    }));
    (np_sum_f64(scratch) / count).sqrt()
}

/// `np.percentile(values, q, method="linear")` with `q` already divided by 100.  `work` is reordered.
pub fn np_quantile_linear(work: &mut [f64], quantile: f64) -> f64 {
    let n = work.len() as isize;
    let virt = (n - 1) as f64 * quantile;
    let (prev, next);
    if virt >= (n - 1) as f64 {
        prev = n - 1;
        next = n - 1;
    } else if virt < 0.0 {
        prev = 0;
        next = 0;
    } else {
        prev = virt.floor() as isize;
        next = prev + 1;
    }
    work.sort_unstable_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    let a = work[prev as usize];
    let b = work[next as usize];
    let gamma = virt - prev as f64;
    let diff = b - a;
    let mut res = a + diff * gamma;
    if gamma >= 0.5 {
        res = b - diff * (1.0 - gamma);
    }
    res
}

/// pandas `window_aggregations.roll_mean`, fixed window (Kahan-compensated online add/remove).
/// `out[i]` = mean of the last `window` observations ending at `i`, NaN until `minp` are available.
pub fn roll_mean(values: &[f64], window: i64, minp: i64, out: &mut [f64]) {
    let n = values.len();
    debug_assert!(out.len() >= n);
    let minp = if minp < 1 { 1 } else { minp };
    let mut comp_add = 0.0f64;
    let mut comp_remove = 0.0f64;
    let mut sum_x = 0.0f64;
    let mut prev_value = 0.0f64;
    let mut nobs: i64 = 0;
    let mut neg_ct: i64 = 0;
    let mut num_consecutive_same: i64 = 0;
    let mut prev_end: i64 = 0;

    macro_rules! add {
        ($val:expr) => {{
            let val: f64 = $val;
            if val == val {
                nobs += 1;
                let y = val - comp_add;
                let t = sum_x + y;
                comp_add = t - sum_x - y;
                sum_x = t;
                if val.is_sign_negative() {
                    neg_ct += 1;
                }
                if val == prev_value {
                    num_consecutive_same += 1;
                } else {
                    num_consecutive_same = 1;
                }
                prev_value = val;
            }
        }};
    }
    macro_rules! remove {
        ($val:expr) => {{
            let val: f64 = $val;
            if val == val {
                nobs -= 1;
                let y = -val - comp_remove;
                let t = sum_x + y;
                comp_remove = t - sum_x - y;
                sum_x = t;
                if val.is_sign_negative() {
                    neg_ct -= 1;
                }
            }
        }};
    }

    for i in 0..n as i64 {
        let e = i + 1;
        let mut s = e - window;
        if s < 0 {
            s = 0;
        }
        if i == 0 || s >= prev_end {
            prev_value = values[s as usize];
            num_consecutive_same = 0;
            comp_add = 0.0;
            comp_remove = 0.0;
            sum_x = 0.0;
            nobs = 0;
            neg_ct = 0;
            for j in s..e {
                add!(values[j as usize]);
            }
        } else {
            let prev_start = if prev_end - window < 0 { 0 } else { prev_end - window };
            for j in prev_start..s {
                remove!(values[j as usize]);
            }
            for j in prev_end..e {
                add!(values[j as usize]);
            }
        }
        let result;
        if nobs >= minp && nobs > 0 {
            let mut r = sum_x / nobs as f64;
            if num_consecutive_same >= nobs {
                r = prev_value;
            } else if neg_ct == 0 && r < 0.0 {
                r = 0.0;
            } else if neg_ct == nobs && r > 0.0 {
                r = 0.0;
            }
            result = r;
        } else {
            result = f64::NAN;
        }
        out[i as usize] = result;
        prev_end = e;
    }
}

/// pandas `groupby(...).sum()` Kahan accumulation for one group (`group_sum`).
#[derive(Clone, Copy, Default)]
pub struct KahanGroupSum {
    pub sumx: f64,
    pub comp: f64,
}

impl KahanGroupSum {
    #[inline(always)]
    pub fn add(&mut self, val: f64) {
        if val == val {
            let y = val - self.comp;
            let t = self.sumx + y;
            self.comp = t - self.sumx - y;
            self.sumx = t;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// float32 statistics exactly as NumPy computes them for float32 input (used by portfolio selection).
//   mean: float32(float64(sum32) / n)      -- the divisor is an intp scalar, so the division is done
//   var : float32(float64(sum32((x-mean32)^2)) / n),  std = sqrtf(var)   in float64 and rounded back.
// ---------------------------------------------------------------------------------------------
#[inline]
pub fn np_mean_f32(a: &[f32]) -> f32 {
    let s = np_sum_f32(a);
    (s as f64 / a.len() as f64) as f32
}

/// 1-D contiguous float32 array: `arr.std()` (ddof=0).  `scratch` must hold at least `a.len()` floats.
pub fn np_std_f32(a: &[f32], scratch: &mut [f32]) -> f32 {
    let n = a.len();
    let mean = np_mean_f32(a);
    let sc = &mut scratch[..n];
    for (o, &x) in sc.iter_mut().zip(a) {
        let d = x - mean;
        *o = d * d;
    }
    let s = np_sum_f32(sc);
    let var = (s as f64 / n as f64) as f32;
    var.sqrt()
}

/// Python `round(x)` (banker's rounding) as a float.
#[inline(always)]
pub fn py_round_int(x: f64) -> f64 {
    x.round_ties_even()
}

/// `round(x, nd)` exactly as CPython: the correctly-rounded decimal with `nd` digits (round-half-even on
/// the exact binary value), converted back to the nearest double.  Exact integer arithmetic:
/// |x| = m / 2^sh, scaled by 10^nd, rounded half-even, then one correctly-rounded division.
pub fn py_round_decimals(x: f64, nd: i32) -> Result<f64, String> {
    if !x.is_finite() || x == 0.0 {
        return Ok(x);
    }
    if !(0..=3).contains(&nd) {
        return Err("py_round_decimals: decimals outside the supported range 0..=3".to_string());
    }
    let bits = x.abs().to_bits();
    let ef = (bits >> 52) as i64;
    let mf = bits & ((1u64 << 52) - 1);
    // normal: |x| = (2^52 + mf) * 2^(ef - 1075);  subnormal: |x| = mf * 2^(-1074)
    let (m, sh) = if ef == 0 { (mf, 1074i64) } else { (mf | (1u64 << 52), 1075 - ef) };
    if sh <= 0 {
        return Ok(x); // |x| >= 2^53: already an integer
    }
    let pow10: u64 = 10u64.pow(nd as u32);
    let num: u128 = m as u128 * pow10 as u128; // < 2^63
    let q: u64 = if sh >= 127 {
        0 // num < 2^63 is far below half of 2^sh
    } else {
        let mut q = (num >> sh) as u64;
        let rem = num - ((q as u128) << sh);
        let half = 1u128 << (sh - 1);
        if rem > half || (rem == half && (q & 1) == 1) {
            q += 1;
        }
        q
    };
    let r = q as f64 / pow10 as f64;
    Ok(if x < 0.0 { -r } else { r })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn negative_zero_sum_is_positive() {
        assert!(!np_sum_f64(&[-0.0, -0.0, -0.0]).is_sign_negative());
    }

    #[test]
    fn round_decimals_known_values() {
        // CPython: round(2.675, 2) == 2.67 ; round(0.125, 2) == 0.12 ; round(0.375, 2) == 0.38
        assert_eq!(py_round_decimals(2.675, 2).unwrap(), 2.67);
        assert_eq!(py_round_decimals(0.125, 2).unwrap(), 0.12);
        assert_eq!(py_round_decimals(0.375, 2).unwrap(), 0.38);
        assert_eq!(py_round_decimals(-1.005, 2).unwrap(), -1.0);
        assert_eq!(py_round_decimals(1e-40, 2).unwrap(), 0.0);
        assert_eq!(py_round_decimals(0.0015, 2).unwrap(), 0.0);
        assert_eq!(py_round_decimals(4.999, 2).unwrap(), 5.0);
    }
}

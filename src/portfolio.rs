//! Greedy Sharpe-improving portfolio construction (alib/aportfolio.comsha) and its float32 statistics.
//!
//! All arithmetic is float32 exactly like the NumPy original (float32 pairwise sums, float64-widened
//! divisions by the observation count, float32 sqrt), so selections and PnL are bit-identical.

use crate::numeric::{np_mean_f32, np_std_f32};

/// A window of rows over a set of float32 columns.  The columns are given as full-length slices, so
/// they may live anywhere (one contiguous matrix, or the per-task blocks the optimizer produced).
#[derive(Clone, Copy)]
pub struct PanelView<'a> {
    /// every column over the full date range
    pub columns: &'a [&'a [f32]],
    /// first row of the (reduced) window inside every column
    pub first_row: usize,
    /// rows in the (reduced) window
    pub rows: usize,
    pub cols: usize,
}

impl<'a> PanelView<'a> {
    #[inline(always)]
    pub fn column(&self, c: usize) -> &'a [f32] {
        &self.columns[c][self.first_row..self.first_row + self.rows]
    }
}

// ------------------------------------------------------------------------------------------------
// numpy's pairwise summation over the generated sequence  e[i] = a[i] + b[i]   (SQUARE = false)
//                                                    or   e[i] = ((a[i] + b[i]) - mean)^2  (SQUARE = true)
// with exactly the association order of numeric::pairwise_sum_f32, but without materialising e.
//
// The eight block accumulators are independent, so evaluating them in SIMD lanes performs the very
// same IEEE-754 operations per lane: the result is bit-identical to the scalar loop.  The body is
// compiled twice - for the x86-64 baseline (SSE2) and for AVX - and the faster one is picked at run time.
// ------------------------------------------------------------------------------------------------
macro_rules! def_pairwise_ab {
    ($name:ident $(, #[$attr:meta])?) => {
        $(#[$attr])?
        #[allow(clippy::missing_safety_doc)]
        unsafe fn $name<const SQUARE: bool>(a: &[f32], b: &[f32], mean: f32) -> f32 {
            let n = a.len();
            debug_assert_eq!(n, b.len());
            #[inline(always)]
            fn elem<const SQUARE: bool>(x: f32, y: f32, mean: f32) -> f32 {
                let v = x + y;
                if SQUARE {
                    let d = v - mean;
                    d * d
                } else {
                    v
                }
            }
            if n < 8 {
                let mut res = -0.0f32;
                for i in 0..n {
                    res += elem::<SQUARE>(a[i], b[i], mean);
                }
                return res;
            }
            if n <= 128 {
                let lim = n - (n % 8);
                let (ab, bb) = (&a[..lim], &b[..lim]);
                let mut r = [0.0f32; 8];
                for k in 0..8 {
                    r[k] = elem::<SQUARE>(ab[k], bb[k], mean);
                }
                for (ca, cb) in ab[8..].chunks_exact(8).zip(bb[8..].chunks_exact(8)) {
                    for k in 0..8 {
                        r[k] += elem::<SQUARE>(ca[k], cb[k], mean);
                    }
                }
                let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
                for i in lim..n {
                    res += elem::<SQUARE>(a[i], b[i], mean);
                }
                return res;
            }
            let mut n2 = n / 2;
            n2 -= n2 % 8;
            $name::<SQUARE>(&a[..n2], &b[..n2], mean) + $name::<SQUARE>(&a[n2..], &b[n2..], mean)
        }
    };
}

def_pairwise_ab!(pairwise_ab_base);
#[cfg(target_arch = "x86_64")]
def_pairwise_ab!(pairwise_ab_avx, #[target_feature(enable = "avx")]);

/// `ins_sharpe((a + b)[0:n])` without allocating the sum: two fused passes (mean, then squared deviations).
macro_rules! def_sharpe_sum {
    ($name:ident, $kernel:ident $(, #[$attr:meta])?) => {
        $(#[$attr])?
        #[allow(clippy::missing_safety_doc)]
        unsafe fn $name(a: &[f32], b: &[f32]) -> f32 {
            let n = a.len();
            let s1 = 0.0f32 + $kernel::<false>(a, b, 0.0);
            let mean = (s1 as f64 / n as f64) as f32;
            let s2 = 0.0f32 + $kernel::<true>(a, b, mean);
            let var = (s2 as f64 / n as f64) as f32;
            (mean / var.sqrt()) * 15.8745f32
        }
    };
}

def_sharpe_sum!(sharpe_sum_base, pairwise_ab_base);
#[cfg(target_arch = "x86_64")]
def_sharpe_sum!(sharpe_sum_avx, pairwise_ab_avx, #[target_feature(enable = "avx")]);

/// Annualised "sharpe" (literal 15.8745 factor) of the element-wise sum of two float32 slices.
#[inline]
pub fn ins_sharpe_sum_f32(a: &[f32], b: &[f32], use_avx: bool) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if use_avx {
        // SAFETY: `use_avx` is only true when the CPU reports AVX (see `avx_available`).
        return unsafe { sharpe_sum_avx(a, b) };
    }
    let _ = use_avx;
    // SAFETY: baseline build, no extra CPU features required.
    unsafe { sharpe_sum_base(a, b) }
}

pub fn avx_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Reusable buffers for [`comsha_prepare`] / [`comsha_run`].
#[derive(Default)]
pub struct ComshaScratch {
    tmp: Vec<f32>,
    sharpes: Vec<f64>,
    pnl: Vec<f32>,
    all_sharpes: Vec<f32>,
    already: Vec<bool>,
    alloc: Vec<i32>,
}

/// Ranking of the columns by in-sample Sharpe (`argsort(-sharpes)`).  It depends only on the window
/// and `ins_e`, so one ranking serves every portfolio size of a walk-forward step.
///   ins_e : number of leading rows forming the in-sample window  (all_date >= oos_date).argmax()
pub fn comsha_prepare(z: &PanelView, ins_e: usize, sc: &mut ComshaScratch, idx: &mut Vec<u32>) {
    let s_n = z.cols;
    // sharpes = mean(axis=0) / std(axis=0) * np.sqrt(252)   (float32 ratio, widened to float64)
    sc.tmp.resize(ins_e.max(1), 0.0);
    sc.sharpes.clear();
    let sqrt252 = 252.0f64.sqrt();
    for c in 0..s_n {
        let col = &z.column(c)[..ins_e];
        let mean = np_mean_f32(col);
        let sd = np_std_f32(col, &mut sc.tmp);
        let ratio = mean / sd;
        sc.sharpes.push(ratio as f64 * sqrt252);
    }
    // argsort(-sharpes): ascending order of the negated values; NaN last; stable among equals.
    idx.clear();
    idx.extend(0..s_n as u32);
    let sh = &sc.sharpes;
    idx.sort_by(|&a, &b| {
        let (va, vb) = (-sh[a as usize], -sh[b as usize]);
        match (va.is_nan(), vb.is_nan()) {
            (true, true) => std::cmp::Ordering::Equal,
            (false, true) => std::cmp::Ordering::Less,
            (true, false) => std::cmp::Ordering::Greater,
            (false, false) => va.partial_cmp(&vb).unwrap(),
        }
    });
}

/// The allocation rule `count / portfolio_size < max_allocation` only depends on the count, so it is
/// equivalent to `count < cap`; this returns that cap (clamped to `portfolio_size + 1`, which no count
/// can reach).  Portfolio sizes with the same cap follow the same greedy path.
pub fn allocation_cap(portfolio_size: i32, max_allocation_per_instrument: f64) -> i32 {
    let mut a = 0i32;
    while a <= portfolio_size && (a as f64 / portfolio_size as f64) < max_allocation_per_instrument {
        a += 1;
    }
    a
}

/// Greedy selection.  Runs `sizes.last()` additions and reports the portfolio pnl (length `z.rows`,
/// float32) through `on_done(k, pnl)` at the moment the portfolio holds `sizes[k]` members.
///
/// `sizes` must be ascending and share one [`allocation_cap`]: under that condition the first
/// `sizes[k]` additions of the longest run are exactly the run for `sizes[k]` alone, so a single pass
/// yields every size.
///   symbols : per column symbol group id ('_'.join(sid.split('_')[:2]))
#[allow(clippy::too_many_arguments)]
pub fn comsha_run(
    z: &PanelView,
    ins_e: usize,
    idx: &[u32],
    sizes: &[i32],
    min_threshold: f64,
    max_allocation_per_instrument: f64,
    symbols: &[i32],
    n_symbols: usize,
    use_avx: bool,
    sc: &mut ComshaScratch,
    mut on_done: impl FnMut(usize, &[f32]),
) {
    let t_n = z.rows;
    let s_n = z.cols;
    let lowest = f32::MIN; // np.finfo('float32').min
    let portfolio_size = *sizes.last().expect("at least one portfolio size");
    let cap = allocation_cap(portfolio_size, max_allocation_per_instrument);
    debug_assert!(sizes.iter().all(|&s| allocation_cap(s, max_allocation_per_instrument) == cap));

    sc.already.clear();
    sc.already.resize(s_n, false);
    if s_n > 0 {
        sc.already[0] = true; // the original pre-registers rank 0 (a quirk that is preserved)
    }
    sc.alloc.clear();
    sc.alloc.resize(n_symbols, 0);
    sc.all_sharpes.clear();
    sc.all_sharpes.resize(s_n, 0.0);
    sc.pnl.clear();
    sc.pnl.resize(t_n, 0.0);
    let mut portfolio_sharpe = lowest;
    let mut next_out = 0usize;

    let ComshaScratch { pnl, all_sharpes, already, alloc, .. } = sc;

    macro_rules! candidate_sharpe {
        ($rank:expr) => {
            ins_sharpe_sum_f32(&pnl[..ins_e], &z.column(idx[$rank] as usize)[..ins_e], use_avx)
        };
    }
    macro_rules! accept {
        ($rank:expr, $sharpe:expr) => {{
            let col_id = idx[$rank] as usize;
            let col = z.column(col_id);
            for (p, &v) in pnl.iter_mut().zip(col) {
                *p += v;
            }
            portfolio_sharpe = $sharpe;
            already[$rank] = true;
            alloc[symbols[col_id] as usize] += 1;
        }};
    }

    for j in 0..portfolio_size {
        let mut found = false;
        let threshold = portfolio_sharpe + min_threshold as f32;
        for i in 0..s_n {
            if already[i] {
                all_sharpes[i] = lowest; // masked in the fallback anyway
                continue;
            }
            let ns = candidate_sharpe!(i);
            all_sharpes[i] = ns;
            let a = alloc[symbols[idx[i] as usize] as usize];
            if ns > threshold && a < cap {
                accept!(i, ns);
                found = true;
                break;
            }
        }
        if !found {
            // fallback: best remaining candidate (np.argmax semantics: first NaN wins, else first maximum)
            let mut best: Option<usize> = None;
            for i in 0..s_n {
                let v = all_sharpes[i];
                if v != v {
                    best = Some(i);
                    break;
                }
                match best {
                    None => best = Some(i),
                    Some(b) => {
                        if v > all_sharpes[b] {
                            best = Some(i);
                        }
                    }
                }
            }
            let Some(best) = best else { break }; // empty panel
            let s = candidate_sharpe!(best);
            accept!(best, s);
        }
        while next_out < sizes.len() && sizes[next_out] == j + 1 {
            on_done(next_out, pnl);
            next_out += 1;
        }
    }
    // sizes that were not reached (empty panel, or a non-positive size): the pnl as it stands
    while next_out < sizes.len() {
        on_done(next_out, pnl);
        next_out += 1;
    }
}

/// Convenience wrapper with the original signature: one portfolio size, returns the pnl.
#[allow(clippy::too_many_arguments)]
pub fn comsha(
    z: &PanelView,
    ins_e: usize,
    portfolio_size: i32,
    min_threshold: f64,
    max_allocation_per_instrument: f64,
    symbols: &[i32],
    n_symbols: usize,
    sc: &mut ComshaScratch,
) -> Vec<f32> {
    let mut idx = Vec::new();
    comsha_prepare(z, ins_e, sc, &mut idx);
    let mut out = Vec::new();
    comsha_run(z, ins_e, &idx, &[portfolio_size], min_threshold, max_allocation_per_instrument, symbols, n_symbols, avx_available(), sc, |_, pnl| {
        out = pnl.to_vec()
    });
    out
}

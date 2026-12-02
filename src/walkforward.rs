//! Walk-forward portfolio construction (alib/walk_forward_fast_parallel_partial_in_sample_potf_sizes_loop)
//! and the post-optimization review summary (post_optimization_review.py).

use std::collections::HashMap;
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::numeric::{np_sum_f32, np_sum_f64, pairwise_sum_f64};
use crate::portfolio::{allocation_cap, avx_available, comsha_prepare, comsha_run, ComshaScratch, PanelView};

// ---- calendar helpers (proleptic Gregorian, UTC; pandas.DateOffset(years=n) semantics) ------------
pub fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = y - (m <= 2) as i64;
    let era = (if y >= 0 { y } else { y - 399 }) / 400;
    let yoe = (y - era * 400) as u32;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe as i64 - 719468
}

pub fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719468;
    let era = (if z >= 0 { z } else { z - 146096 }) / 146097;
    let doe = (z - era * 146097) as u32;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let mut y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    y += (m <= 2) as i64;
    (y, m, d)
}

pub fn days_in_month(y: i64, m: u32) -> u32 {
    const T: [u32; 12] = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    if m == 2 && leap {
        29
    } else {
        T[(m - 1) as usize]
    }
}

pub const NS_PER_DAY: i64 = 86_400 * 1_000_000_000;

/// `ts - DateOffset(years=n)`: same calendar day clipped to the month length, time of day preserved.
pub fn minus_years_ns(ts: i64, years: i32) -> i64 {
    let day = ts.div_euclid(NS_PER_DAY);
    let tod = ts - day * NS_PER_DAY;
    let (mut y, m, mut d) = civil_from_days(day);
    y -= years as i64;
    d = d.min(days_in_month(y, m));
    days_from_civil(y, m, d) * NS_PER_DAY + tod
}

/// "YYYY-MM-DD" (date-only part of a nanosecond timestamp)
pub fn iso_date(ts: i64) -> String {
    let (y, m, d) = civil_from_days(ts.div_euclid(NS_PER_DAY));
    format!("{:04}-{:02}-{:02}", y, m, d)
}

/// parse "YYYY-MM-DD" -> ns since epoch at midnight (as lenient as `sscanf("%d-%d-%d")`)
pub fn parse_date_ns(s: &str) -> Result<i64, String> {
    fn scan_int(b: &[u8], pos: &mut usize) -> Option<i64> {
        while *pos < b.len() && (b[*pos] as char).is_ascii_whitespace() {
            *pos += 1;
        }
        let start = *pos;
        if *pos < b.len() && (b[*pos] == b'-' || b[*pos] == b'+') {
            *pos += 1;
        }
        let digits = *pos;
        while *pos < b.len() && b[*pos].is_ascii_digit() {
            *pos += 1;
        }
        if *pos == digits {
            return None;
        }
        std::str::from_utf8(&b[start..*pos]).ok()?.parse::<i64>().ok()
    }
    let bad = || format!("bad date (expected YYYY-MM-DD): {}", s);
    let b = s.as_bytes();
    let mut pos = 0;
    let y = scan_int(b, &mut pos).ok_or_else(bad)?;
    if b.get(pos) != Some(&b'-') {
        return Err(bad());
    }
    pos += 1;
    let m = scan_int(b, &mut pos).ok_or_else(bad)?;
    if b.get(pos) != Some(&b'-') {
        return Err(bad());
    }
    pos += 1;
    let d = scan_int(b, &mut pos).ok_or_else(bad)?;
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return Err(bad());
    }
    Ok(days_from_civil(y, m as u32, d as u32) * NS_PER_DAY)
}

#[derive(Clone, Debug, Default)]
pub struct WalkForwardResult {
    pub sizes: Vec<i32>,
    /// full (filtered) date index, ns
    pub days: Vec<i64>,
    /// series[k] aligned with `days` for sizes[k]
    pub series: Vec<Vec<f32>>,
}

#[derive(Clone, Debug)]
pub struct WalkForwardConfig {
    pub sizes: Vec<i32>,
    pub days_wf: i32,
    pub oos_start_ns: i64,
    pub start_date_ns: i64,
    pub is_years_back: i32,
    pub threads: usize,
    pub verbose: bool,
}

impl Default for WalkForwardConfig {
    fn default() -> Self {
        WalkForwardConfig { sizes: vec![10, 15, 20, 30, 50, 100], days_wf: 30, oos_start_ns: 0, start_date_ns: 0, is_years_back: 30, threads: 1, verbose: true }
    }
}

const MIN_THRESHOLD: f64 = 0.01;
const MAX_ALLOCATION: f64 = 1.0 / 20.0;

/// `columns`: one full-length float32 slice per strategy, aligned with `panel_days` (ascending); any rows
/// before start_date are dropped here.
pub fn run_walk_forward(columns: &[&[f32]], panel_days: &[i64], names: &[String], cfg: &WalkForwardConfig) -> Result<WalkForwardResult, String> {
    let n_cols = columns.len();
    let t_full = panel_days.len();
    if n_cols == 0 || t_full == 0 {
        return Ok(WalkForwardResult::default());
    }
    if cfg.days_wf <= 0 {
        return Err("days_wf must be > 0.".to_string());
    }
    if cfg.is_years_back <= 0 {
        return Err("is_years_back must be > 0.".to_string());
    }
    let mut sizes = cfg.sizes.clone();
    sizes.sort_unstable();
    sizes.dedup();
    sizes.retain(|&v| v > 0);
    if sizes.is_empty() {
        return Err("portfolio_sizes must contain at least one positive integer.".to_string());
    }

    // rows with index >= start_date
    let r0 = panel_days.partition_point(|&d| d < cfg.start_date_ns);
    if r0 >= t_full {
        return Err("No rows remain after start_date filter.".to_string());
    }
    let t_n = t_full - r0;
    let dates: &[i64] = &panel_days[r0..];
    let first_oos_idx = dates.partition_point(|&d| d < cfg.oos_start_ns);
    if first_oos_idx == 0 {
        return Err("oos_date_start is at/before first data point.".to_string());
    }

    // symbol group per column: '_'.join(sid.split('_')[:2])
    let mut sym: Vec<i32> = Vec::with_capacity(n_cols);
    let mut ids: HashMap<&str, i32> = HashMap::new();
    for name in names.iter().take(n_cols) {
        let key: &str = match name.find('_') {
            None => name,
            Some(p1) => match name[p1 + 1..].find('_') {
                None => name,
                Some(p2) => &name[..p1 + 1 + p2],
            },
        };
        let next = ids.len() as i32;
        sym.push(*ids.entry(key).or_insert(next));
    }
    let n_sym = ids.len();

    let days_wf = cfg.days_wf as usize;
    let start_idx_for = |oos_pos: usize| -> usize {
        let oos_date = dates[oos_pos - 1];
        let start = minus_years_ns(oos_date, cfg.is_years_back);
        dates.partition_point(|&d| d < start)
    };
    let window = |start_idx: usize| PanelView { columns, first_row: r0 + start_idx, rows: t_n - start_idx, cols: n_cols };
    // first row (within the reduced window) whose date >= oos_date: (all_date >= oos).argmax()
    let ins_end = |start_idx: usize, oos_date: i64| -> usize {
        let tail = &dates[start_idx..];
        let k = tail.partition_point(|&d| d < oos_date);
        if k == tail.len() {
            0
        } else {
            k
        }
    };

    // Portfolio sizes whose allocation rule is the same share one greedy path (see portfolio::comsha_run),
    // so each group is computed in a single pass.  `groups[g]` = (indices into `sizes`, the sizes).
    let mut groups: Vec<(Vec<usize>, Vec<i32>)> = Vec::new();
    {
        let mut by_cap: Vec<(i32, usize)> = Vec::new(); // (cap, group index), in first-seen order
        for (k, &s) in sizes.iter().enumerate() {
            let cap = allocation_cap(s, MAX_ALLOCATION);
            let g = match by_cap.iter().find(|(c, _)| *c == cap) {
                Some(&(_, g)) => g,
                None => {
                    by_cap.push((cap, groups.len()));
                    groups.push((Vec::new(), Vec::new()));
                    groups.len() - 1
                }
            };
            groups[g].0.push(k);
            groups[g].1.push(s);
        }
    }
    let use_avx = avx_available();

    let mut res = WalkForwardResult { sizes: sizes.clone(), days: dates.to_vec(), series: vec![vec![0.0f32; t_n]; sizes.len()] };

    // One walk-forward block: rank the columns once, then run every size group.
    // `emit(k, pnl)` receives the full-window pnl for sizes[k].
    let run_block = |start_idx: usize, ie: usize, sc: &mut ComshaScratch, idx: &mut Vec<u32>, emit: &mut dyn FnMut(usize, &[f32])| {
        let v = window(start_idx);
        comsha_prepare(&v, ie, sc, idx);
        for (members, group_sizes) in &groups {
            comsha_run(&v, ie, idx, group_sizes, MIN_THRESHOLD, MAX_ALLOCATION, &sym, n_sym, use_avx, sc, |j, pnl| emit(members[j], pnl));
        }
    };

    {
        // initial block
        let d = first_oos_idx;
        let start_idx = start_idx_for(d);
        let local_oos_pos0 = d - 1 - start_idx;
        let fill_to = t_n.min(first_oos_idx + days_wf);
        let src_to = fill_to - start_idx;
        let ie = ins_end(start_idx, dates[start_idx + local_oos_pos0]);
        let mut sc = ComshaScratch::default();
        let mut idx = Vec::new();
        let series = &mut res.series;
        run_block(start_idx, ie, &mut sc, &mut idx, &mut |k, pnl| {
            series[k][start_idx..start_idx + src_to].copy_from_slice(&pnl[..src_to]);
        });
        if cfg.verbose {
            println!("Initial block: oos at {} up to(including) {}", iso_date(dates[start_idx + local_oos_pos0]), iso_date(dates[fill_to - 1]));
        }
    }

    #[derive(Clone, Copy)]
    struct Step {
        d: usize,
        idx_from: usize,
        idx_to: usize,
        start_idx: usize,
    }
    let mut steps: Vec<Step> = Vec::new();
    {
        let mut d = first_oos_idx + days_wf - 1;
        while d < t_n {
            steps.push(Step { d, idx_from: d + 1, idx_to: t_n.min(d + days_wf + 1), start_idx: start_idx_for(d) });
            d += days_wf;
        }
    }

    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let n_sizes = sizes.len();
    // every worker returns, per finished step, the out-of-sample slice of each size
    type StepOut = (usize, Vec<Vec<f32>>);
    let worker = || -> Vec<StepOut> {
        let mut sc = ComshaScratch::default();
        let mut idx = Vec::new();
        let mut outs: Vec<StepOut> = Vec::new();
        loop {
            let k = next.fetch_add(1, Ordering::Relaxed);
            if k >= steps.len() {
                break;
            }
            let st = steps[k];
            let rows = t_n - st.start_idx;
            // d >= start_idx always holds; the clamp mirrors the original's defensive bounds
            let local = st.d.saturating_sub(st.start_idx).min(rows - 1);
            let ie = ins_end(st.start_idx, dates[st.start_idx + local]);
            let (src_from, src_to) = (st.idx_from - st.start_idx, st.idx_to - st.start_idx);
            let mut slices: Vec<Vec<f32>> = vec![Vec::new(); n_sizes];
            run_block(st.start_idx, ie, &mut sc, &mut idx, &mut |s, pnl| {
                slices[s] = pnl[src_from..src_to].to_vec();
            });
            outs.push((k, slices));
            let n = done.fetch_add(1, Ordering::Relaxed) + 1;
            if cfg.verbose && (n % 5 == 0 || n == steps.len()) {
                print!("\rWF progress {}/{}", n, steps.len());
                let _ = std::io::stdout().flush();
            }
        }
        outs
    };
    let nt = cfg.threads.min(steps.len()).max(1);
    let mut all: Vec<StepOut> = Vec::with_capacity(steps.len());
    if nt == 1 {
        all = worker();
    } else {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..nt).map(|_| scope.spawn(worker)).collect();
            for h in handles {
                all.extend(h.join().expect("walk-forward worker panicked"));
            }
        });
    }
    for (k, slices) in all {
        let st = steps[k];
        for (s, sl) in slices.into_iter().enumerate() {
            res.series[s][st.idx_from..st.idx_to].copy_from_slice(&sl);
        }
    }
    if cfg.verbose && !steps.is_empty() {
        println!();
    }
    Ok(res)
}

// ---- review summary (post_optimization_review.py) ------------------------------------------------
/// pandas `Series.sum()` on float32 data: float32 pairwise sum.
pub fn series_sum_f32(x: &[f32]) -> f64 {
    np_sum_f32(x) as f64
}

/// `_annualized_sharpe` for a float32 Series (pandas nanops: float32 mean, float64-accumulated variance).
pub fn annualized_sharpe_f32(x: &[f32]) -> f64 {
    let n = x.len();
    if n == 0 {
        return 0.0;
    }
    // Series.std(ddof=0): values.sum(dtype=float64) is a casting reduction -> chunks of 8192 elements
    let mut sum64 = 0.0f64;
    let mut buf: Vec<f64> = Vec::with_capacity(8192);
    for chunk in x.chunks(8192) {
        buf.clear();
        buf.extend(chunk.iter().map(|&v| v as f64));
        sum64 += pairwise_sum_f64(&buf);
    }
    let avg = sum64 / n as f64;
    let sqr: Vec<f64> = x
        .iter()
        .map(|&v| {
            let d = avg - v as f64;
            d * d
        })
        .collect();
    let var64 = np_sum_f64(&sqr) / n as f64;
    let std32 = (var64 as f32).sqrt();
    let std_d = std32 as f64;
    if std_d == 0.0 {
        return 0.0;
    }
    // Series.mean(): float32 sum / float32 count (both numpy float32 scalars -> float32 division)
    let mean32 = np_sum_f32(x) / n as f32;
    let r = mean32 / std_d as f32;
    (r * 15.874507866387544f64 as f32) as f64
}

#[derive(Clone, Copy, Debug)]
pub struct ReviewRow {
    pub portfolio_size: i32,
    pub rows: i64,
    pub total_pnl: f64,
    pub is_pnl: f64,
    pub oos_pnl: f64,
    pub is_sharpe: f64,
    pub oos_sharpe: f64,
}

pub fn review_summary(wf: &WalkForwardResult, train_end_ns: i64) -> Vec<ReviewRow> {
    let n = wf.days.len();
    let k_in = wf.days.partition_point(|&d| d < train_end_ns);
    wf.sizes
        .iter()
        .zip(&wf.series)
        .map(|(&size, s)| ReviewRow {
            portfolio_size: size,
            rows: n as i64,
            total_pnl: series_sum_f32(s),
            is_pnl: if k_in > 0 { series_sum_f32(&s[..k_in]) } else { 0.0 },
            oos_pnl: if n - k_in > 0 { series_sum_f32(&s[k_in..]) } else { 0.0 },
            is_sharpe: annualized_sharpe_f32(&s[..k_in]),
            oos_sharpe: annualized_sharpe_f32(&s[k_in..]),
        })
        .collect()
}

//! Strategy + execution engine + fitness math (one chromosome evaluation).
//!
//!   strategies/DualMACross.generateDualMACrossSignals                     -> signals
//!   alib/execution_engine_lookinsidebar.run_signal_engine_lookinsidebar   -> engine
//!   alib/deap_optimizer evaluate() fitness maths                          -> metrics
//!
//! Scope: the order types the dual-MA strategy can emit - next-open market entries/exits and price
//! stop/target brackets, ADAPTIVE_OPEN_DISTANCE (or fixed) bar path, 1-minute look-inside-bar
//! resolution.  Operation order is kept identical to the original so IEEE-754 results are bit-equal.
//!
//! Two implementations live here and are tested to agree bit for bit:
//!   * [`Evaluator`]     - the straightforward three-pass version (signals -> engine -> metrics) that keeps
//!                         every intermediate array (signals, position, cash, equity, trades).  It is the
//!                         readable reference and backs `backtest` / the causality check.
//!   * [`FastEvaluator`] - what the optimizer runs: indicators come from a per-symbol cache shared by all
//!                         evaluations, and signals + engine + accounting are fused into one pass that
//!                         stores nothing but the daily PnL.

use std::sync::OnceLock;

use crate::numeric::{np_sum_f64, roll_mean, KahanGroupSum};

pub const DAY_NS: i64 = 86_400 * 1_000_000_000;
/// `float(252.0 ** 0.5)` exactly as CPython produces it (repr round-trips).
pub const SQRT252: f64 = 15.874507866387544;

/// Borrowed market data for one symbol.
#[derive(Clone, Copy, Default)]
pub struct Dataset<'a> {
    // daily bars
    pub ts: &'a [i64],
    pub open: &'a [f64],
    pub high: &'a [f64],
    pub low: &'a [f64],
    pub close: &'a [f64],
    // 1-minute bars used for look-inside-bar
    pub mts: &'a [i64],
    pub mopen: &'a [f64],
    pub mhigh: &'a [f64],
    pub mlow: &'a [f64],
    pub has_minute: bool,
    pub tick: f64,
    pub bpv: f64,
}

impl<'a> Dataset<'a> {
    #[inline]
    pub fn n(&self) -> usize {
        self.ts.len()
    }
    /// The same symbol truncated to its first `n` daily bars (minute data unchanged).
    pub fn prefix(&self, n: usize) -> Dataset<'a> {
        let mut d = *self;
        d.ts = &self.ts[..n];
        d.open = &self.open[..n];
        d.high = &self.high[..n];
        d.low = &self.low[..n];
        d.close = &self.close[..n];
        d
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BarPath {
    Ohlc,
    Olhc,
    Adaptive,
}

#[derive(Clone, Copy, Debug)]
pub struct EngineSettings {
    pub bar_path: BarPath,
    pub allow_reversal: bool,
    pub allow_same_bar_reentry: bool,
    pub limit_price_improvement: bool,
    pub cost_per_contract: f64,
    pub starting_cash: f64,
    pub ignore_first_bars: i64,
}

impl Default for EngineSettings {
    fn default() -> Self {
        EngineSettings {
            bar_path: BarPath::Adaptive,
            allow_reversal: true,
            allow_same_bar_reentry: true,
            limit_price_improvement: true,
            cost_per_contract: 0.0,
            starting_cash: 0.0,
            ignore_first_bars: 300,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct StrategyParams {
    pub dir: i32,
    pub fast: i64,
    pub slow: i64,
    pub atr: i64,
    pub qty_atr: i64,
    pub s: f64,
    pub x: f64,
    pub risk_dollars: f64,
    pub poz: i64,
}

impl Default for StrategyParams {
    fn default() -> Self {
        StrategyParams { dir: 2, fast: 20, slow: 60, atr: 20, qty_atr: 50, s: 2.0, x: 3.0, risk_dollars: 10000.0, poz: -2 }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FitnessSettings {
    pub train_end_ns: i64,
    pub margin_per_contract: f64,
    pub min_train_trades: i64,
    pub invalid_fitness: f64,
    pub use_sharpe: bool,
}

impl Default for FitnessSettings {
    fn default() -> Self {
        FitnessSettings { train_end_ns: 0, margin_per_contract: 0.0, min_train_trades: 20, invalid_fitness: -1e9, use_sharpe: false }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Metrics {
    pub fitness: f64,
    pub train_sharpe: f64,
    pub train_roa: f64,
    pub test_sharpe: f64,
    pub in_sample_sum: f64,
    pub train_trades: i64,
    pub daily_rows: i64,
}

impl Metrics {
    /// Bitwise equality (NaN-safe), used by the cross-checks between the two evaluators.
    pub fn bit_eq(&self, o: &Metrics) -> bool {
        self.fitness.to_bits() == o.fitness.to_bits()
            && self.train_sharpe.to_bits() == o.train_sharpe.to_bits()
            && self.train_roa.to_bits() == o.train_roa.to_bits()
            && self.test_sharpe.to_bits() == o.test_sharpe.to_bits()
            && self.in_sample_sum.to_bits() == o.in_sample_sum.to_bits()
            && self.train_trades == o.train_trades
            && self.daily_rows == o.daily_rows
    }
}

pub const R_ENTRY: i32 = 0;
pub const R_EXIT_SIGNAL: i32 = 1;
pub const R_EXIT_REV: i32 = 2;
pub const R_ENTRY_REV: i32 = 3;
pub const R_STOP: i32 = 4;
pub const R_TARGET: i32 = 5;

pub fn reason_name(r: i32) -> &'static str {
    match r {
        R_ENTRY => "ENTRY",
        R_EXIT_SIGNAL => "EXIT_SIGNAL",
        R_EXIT_REV => "EXIT_REV",
        R_ENTRY_REV => "ENTRY_REV",
        R_STOP => "STOP",
        R_TARGET => "TARGET",
        _ => "?",
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Trade {
    /// index into the daily bars (timestamp = ts[bar])
    pub bar: i64,
    /// +1 BUY, -1 SELL
    pub side: i32,
    pub qty: f64,
    pub price: f64,
    pub commission: f64,
    pub position_after: f64,
    pub reason: i32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Summary {
    pub bars: f64,
    pub fills: f64,
    pub final_position: f64,
    pub net_pnl: f64,
    pub total_commission: f64,
    pub ending_equity: f64,
    pub ambiguous_bars: f64,
    pub resolved_with_minute: f64,
}

// ------------------------------------------------------------------------------------------------
// shared scalar helpers (used by both evaluators so the price logic exists exactly once)
// ------------------------------------------------------------------------------------------------

/// Global floor-to-tick rounding: `floor(nextafter(price / tick, +inf)) * tick`.
#[inline(always)]
fn round_tick(tick: f64, price: f64) -> f64 {
    if tick <= 0.0 {
        return price;
    }
    (price / tick).next_up().floor() * tick
}

/// Python: `min(a, b)` -> a unless b < a ; `max(a, b)` -> a unless b > a
#[inline(always)]
fn py_min(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}
#[inline(always)]
fn py_max(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

#[derive(Clone, Copy)]
struct ExitCfg {
    bar_path: BarPath,
    limit_price_improvement: bool,
    tick: f64,
}

/// `_resolve_intrabar_exit` restricted to the STOP (adverse) / TARGET (favourable) candidates.
/// Returns `(price, reason)` when one of the levels is hit inside the bar.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn resolve_exit(
    cfg: ExitCfg,
    side: i32,
    open_p: f64,
    high_p: f64,
    low_p: f64,
    has_stop: bool,
    stop_price: f64,
    has_target: bool,
    target_price: f64,
) -> Option<(f64, i32)> {
    let stop_hit = has_stop && (if side > 0 { low_p <= stop_price } else { high_p >= stop_price });
    let target_hit = has_target && (if side > 0 { high_p >= target_price } else { low_p <= target_price });
    if !stop_hit && !target_hit {
        return None;
    }
    let ohlc = match cfg.bar_path {
        BarPath::Ohlc => true,
        BarPath::Olhc => false,
        BarPath::Adaptive => {
            let high_dist = (high_p - open_p).abs();
            let low_dist = (open_p - low_p).abs();
            high_dist <= low_dist
        }
    };
    // group order: side>0 -> OHLC: favourable first ; side<0 -> OHLC: adverse first
    let favourable_first = if side > 0 { ohlc } else { !ohlc };
    let pick_target = if favourable_first { target_hit } else { !stop_hit };
    let exit_side = -side;
    let (px, reason) = if pick_target {
        // fill_limit(-side, level, open)
        let px = if !cfg.limit_price_improvement {
            target_price
        } else if exit_side > 0 {
            py_min(open_p, target_price)
        } else {
            py_max(open_p, target_price)
        };
        (px, R_TARGET)
    } else {
        // fill_stop(-side, level, open)
        let px = if exit_side > 0 { py_max(open_p, stop_price) } else { py_min(open_p, stop_price) };
        (px, R_STOP)
    };
    Some((round_tick(cfg.tick, px), reason))
}

/// `std::upper_bound`: index of the first element greater than `v`.
#[inline]
fn upper_bound_ts(a: &[i64], v: i64) -> usize {
    a.partition_point(|&x| x <= v)
}

/// `upper_bound(a, v)` for a sorted `a` when every element before `start` is known to be `<= v`: gallops forward
/// from `start` (1, 2, 4, ... elements) and finishes with a binary search inside the last step. Same result as
/// `upper_bound_ts(a, v)`, but it only touches memory near the answer; a plain binary search over the 63 MB of
/// minute timestamps lands on a different cache line and page in almost every step.
fn upper_bound_from(a: &[i64], start: usize, v: i64) -> usize {
    let n = a.len();
    let mut lo = start;
    let mut step = 1usize;
    while lo < n && a[lo] <= v {
        let probe = (lo + step).min(n) - 1;
        if a[probe] <= v {
            lo = probe + 1;
            step *= 2;
        } else {
            return lo + a[lo..probe].partition_point(|&x| x <= v);
        }
    }
    lo
}

fn validate_params(p: &StrategyParams, bpv: f64) -> Result<(), String> {
    let bad = |m: &str| -> Result<(), String> { Err(m.to_string()) };
    if p.fast <= 0 {
        return bad("fast_period must be a positive integer.");
    }
    if p.slow <= 0 {
        return bad("slow_period must be a positive integer.");
    }
    if p.atr <= 0 {
        return bad("atr_period must be a positive integer.");
    }
    if p.qty_atr <= 0 {
        return bad("qty_atr_period must be a positive integer.");
    }
    if p.fast >= p.slow {
        return bad("fast_period must be smaller than slow_period.");
    }
    if p.dir != 0 && p.dir != 1 && p.dir != 2 {
        return bad("dir must be 0 (short), 1 (long), or 2 (both).");
    }
    if !p.s.is_finite() || p.s < 0.0 {
        return bad("s must be finite and nonnegative.");
    }
    if !p.x.is_finite() || p.x < 0.0 {
        return bad("x must be finite and nonnegative.");
    }
    if !bpv.is_finite() || bpv <= 0.0 {
        return bad("big_point_value must be finite and positive.");
    }
    if !p.risk_dollars.is_finite() || p.risk_dollars <= 0.0 {
        return bad("risk_dollars must be finite and positive.");
    }
    Ok(())
}

/// True range: max(|H-L|, |H-prevC|, |L-prevC|), the first bar has only |H-L| (NaNs skipped).
fn true_range(d: &Dataset, out: &mut [f64]) {
    for i in 0..d.n() {
        let mut t = (d.high[i] - d.low[i]).abs();
        if i > 0 {
            let a = (d.high[i] - d.close[i - 1]).abs();
            let b = (d.low[i] - d.close[i - 1]).abs();
            if a > t {
                t = a;
            }
            if b > t {
                t = b;
            }
        }
        out[i] = t;
    }
}

/// pandas `Series.dt.normalize()`: floor to midnight.
#[inline]
fn normalize_day(t: i64) -> i64 {
    t.div_euclid(DAY_NS) * DAY_NS
}

/// Position-sizing column after the engine-side normalisation (`_prepare_signals`: max(1, rint(qty))).
fn quantity_column(p: &StrategyParams, bpv: f64, qty_atr: Option<&[f64]>, out: &mut [f64]) {
    if p.poz == -2 {
        let qa_col = qty_atr.expect("qty ATR column required for risk-based sizing");
        for (o, &qa) in out.iter_mut().zip(qa_col) {
            let raw = if qa > 0.0 { p.risk_dollars / (qa * bpv) } else { f64::NAN };
            let mut q = (raw + 1.0).floor();
            if q.is_infinite() {
                q = f64::NAN;
            }
            if q != q {
                q = 1.0;
            }
            if q < 1.0 {
                q = 1.0;
            }
            *o = q;
        }
    } else {
        let q = std::cmp::max(1, if p.poz < 0 { -p.poz } else { p.poz }) as f64;
        for o in out.iter_mut() {
            *o = q;
        }
    }
    for o in out.iter_mut() {
        let r = o.round_ties_even();
        *o = if r > 1.0 { r } else { 1.0 };
    }
}

/// Annualised Sharpe of a daily PnL slice: pandas mean / std(ddof=0) * sqrt(252).
/// `sum` must be `np_sum_f64(x)` (passed in because the callers already have it).
#[inline]
fn sharpe_with_sum(x: &[f64], sum: f64, scratch: &mut Vec<f64>) -> f64 {
    let n = x.len();
    if n == 0 {
        return 0.0;
    }
    let count = n as f64;
    let avg = sum / count;
    scratch.clear();
    scratch.extend(x.iter().map(|&v| {
        let d = avg - v;
        d * d
    }));
    let sd = (np_sum_f64(scratch) / count).sqrt();
    if sd == 0.0 {
        return 0.0;
    }
    (avg / sd) * SQRT252
}

// ================================================================================================
// Reference evaluator (three passes, keeps every array)
// ================================================================================================

pub struct Evaluator<'a> {
    d: Dataset<'a>,
    cfg: EngineSettings,
    stop_on: bool,
    target_on: bool,
    fast_ma: Vec<f64>,
    slow_ma: Vec<f64>,
    tr: Vec<f64>,
    atr: Vec<f64>,
    qty_atr: Vec<f64>,
    qty: Vec<f64>,
    stop_val: Vec<f64>,
    target_val: Vec<f64>,
    entry_side: Vec<i8>,
    exit_sig: Vec<i8>,
    position: Vec<f64>,
    cash: Vec<f64>,
    equity: Vec<f64>,
    bar_pnl: Vec<f64>,
    day: Vec<i64>,
    daily_days: Vec<i64>,
    static_days: Vec<i64>,
    daily_pnl: Vec<f64>,
    scratch: Vec<f64>,
    trades: Vec<Trade>,
    ambiguous: i64,
    resolved_minute: i64,
    final_position: f64,
    end_equity: f64,
}

impl<'a> Evaluator<'a> {
    pub fn new(d: Dataset<'a>, cfg: EngineSettings) -> Self {
        let n = d.n();
        let day: Vec<i64> = d.ts.iter().map(|&t| normalize_day(t)).collect();
        let mut static_days = Vec::new();
        for i in 0..n {
            if i == 0 || day[i] != day[i - 1] {
                static_days.push(day[i]);
            }
        }
        Evaluator {
            d,
            cfg,
            stop_on: false,
            target_on: false,
            fast_ma: vec![0.0; n],
            slow_ma: vec![0.0; n],
            tr: vec![0.0; n],
            atr: vec![0.0; n],
            qty_atr: vec![0.0; n],
            qty: vec![0.0; n],
            stop_val: vec![0.0; n],
            target_val: vec![0.0; n],
            entry_side: vec![0; n],
            exit_sig: vec![0; n],
            position: vec![0.0; n],
            cash: vec![0.0; n],
            equity: vec![0.0; n],
            bar_pnl: vec![0.0; n],
            day,
            daily_days: Vec::new(),
            static_days,
            daily_pnl: Vec::new(),
            scratch: Vec::new(),
            trades: Vec::new(),
            ambiguous: 0,
            resolved_minute: 0,
            final_position: 0.0,
            end_equity: 0.0,
        }
    }

    // ------------------------------------------------------------------ strategy signals
    pub fn generate_signals(&mut self, p: &StrategyParams) -> Result<(), String> {
        let d = self.d;
        let n = d.n();
        validate_params(p, d.bpv)?;

        roll_mean(d.close, p.fast, p.fast, &mut self.fast_ma);
        roll_mean(d.close, p.slow, p.slow, &mut self.slow_ma);
        true_range(&d, &mut self.tr);
        roll_mean(&self.tr, p.atr, p.atr, &mut self.atr);

        // regime / crosses / entry side / exit signal
        let mut regime = f64::NAN;
        for i in 0..n {
            let prev_regime = regime; // regime.shift(1): previous (forward-filled) value, NaN before the first bar
            let diff = self.fast_ma[i] - self.slow_ma[i];
            let mut sg = f64::NAN;
            if diff == diff {
                // sign(); 0 -> NaN
                sg = if diff > 0.0 {
                    1.0
                } else if diff < 0.0 {
                    -1.0
                } else {
                    f64::NAN
                };
            }
            if sg == sg {
                regime = sg; // ffill
            }
            let cross_up = regime == 1.0 && prev_regime == -1.0;
            let cross_down = regime == -1.0 && prev_regime == 1.0;
            let a = self.atr[i];
            let ready = a == a && a > 0.0;
            let mut es: i8 = 0;
            if p.dir != 0 && cross_up && ready {
                es = 1;
            }
            if p.dir != 1 && cross_down && ready {
                es = -1;
            }
            self.entry_side[i] = es;
            self.exit_sig[i] = if p.dir == 1 {
                cross_down as i8
            } else if p.dir == 0 {
                cross_up as i8
            } else {
                0
            };
        }

        // quantity
        if p.poz == -2 {
            roll_mean(&self.tr, p.qty_atr, 1, &mut self.qty_atr);
            quantity_column(p, d.bpv, Some(&self.qty_atr), &mut self.qty);
        } else {
            quantity_column(p, d.bpv, None, &mut self.qty);
        }

        // stop / target brackets anchored to the next open, carried forward (ffill)
        self.stop_on = p.s > 0.0;
        self.target_on = p.x > 0.0;
        let mut cur_stop = f64::NAN;
        let mut cur_target = f64::NAN;
        for i in 0..n {
            let fill_side = if i > 0 { self.entry_side[i - 1] as f64 } else { 0.0 };
            if fill_side != 0.0 {
                let entry_atr = if i > 0 { self.atr[i - 1] } else { f64::NAN };
                cur_stop = d.open[i] - fill_side * entry_atr * p.s;
                cur_target = d.open[i] + fill_side * entry_atr * p.x;
            }
            self.stop_val[i] = if self.stop_on { cur_stop } else { f64::NAN };
            self.target_val[i] = if self.target_on { cur_target } else { f64::NAN };
        }
        Ok(())
    }

    // ------------------------------------------------------------------ execution engine
    pub fn run_engine(&mut self) {
        const P_NONE: i32 = 0;
        const P_ENTER: i32 = 1;
        const P_EXIT: i32 = 2;
        const P_REVERSE: i32 = 3;
        #[derive(Clone, Copy)]
        struct Pending {
            action: i32,
            side: i32,
            qty: f64,
            st: bool,
            tt: bool,
            sv: f64,
            tv: f64,
        }

        let d = self.d;
        let cfg = self.cfg;
        let n = d.n();
        let bpv = d.bpv;
        let xc = ExitCfg { bar_path: cfg.bar_path, limit_price_improvement: cfg.limit_price_improvement, tick: d.tick };
        self.trades.clear();
        let trades = &mut self.trades;
        let mut cash = cfg.starting_cash;
        let mut position = 0.0f64;
        let mut stop_price = false;
        let mut target_price = false;
        let mut stop_value = f64::NAN;
        let mut target_value = f64::NAN;
        let mut pend = Pending { action: P_NONE, side: 0, qty: 0.0, st: false, tt: false, sv: f64::NAN, tv: f64::NAN };
        let mut prev_equity = cash;
        let mut ambiguous = 0i64;
        let mut resolved_minute = 0i64;

        macro_rules! fill {
            ($bar:expr, $side:expr, $qty:expr, $px:expr, $reason:expr) => {{
                let side: i32 = $side;
                let px_filled = round_tick(d.tick, $px);
                let aq = ($qty as f64).abs();
                let signed_q = if side > 0 { aq } else { -aq };
                let comm = aq * cfg.cost_per_contract;
                cash -= signed_q * px_filled * bpv;
                cash -= comm;
                position += signed_q;
                trades.push(Trade {
                    bar: $bar as i64,
                    side: if side > 0 { 1 } else { -1 },
                    qty: aq,
                    price: px_filled,
                    commission: comm,
                    position_after: position,
                    reason: $reason,
                });
            }};
        }
        macro_rules! flat {
            () => {{
                position = 0.0;
                stop_price = false;
                stop_value = f64::NAN;
                target_price = false;
                target_value = f64::NAN;
            }};
        }

        let signal_stop_type = self.stop_on;
        let signal_target_type = self.target_on;
        for i in 0..n {
            let (open_p, high_p, low_p, close_p) = (d.open[i], d.high[i], d.low[i], d.close[i]);
            let mut exited_this_bar = false;
            let exit_signal_i = self.exit_sig[i] as i32;
            let desired_side = self.entry_side[i] as i32;
            let signal_qty = self.qty[i];
            let stop_value_i = self.stop_val[i];
            let target_value_i = self.target_val[i];
            let is_active = i as i64 >= cfg.ignore_first_bars;

            if is_active && pend.action != P_NONE {
                if pend.action == P_ENTER {
                    fill!(i, pend.side, pend.qty, open_p, R_ENTRY);
                    stop_price = pend.st;
                    stop_value = pend.sv;
                    target_price = pend.tt;
                    target_value = pend.tv;
                } else if pend.action == P_EXIT {
                    if position > 0.0 {
                        fill!(i, -1, position.abs(), open_p, R_EXIT_SIGNAL);
                    } else if position < 0.0 {
                        fill!(i, 1, position.abs(), open_p, R_EXIT_SIGNAL);
                    }
                    flat!();
                    exited_this_bar = true;
                } else {
                    // REVERSE
                    if position > 0.0 {
                        fill!(i, -1, position.abs(), open_p, R_EXIT_REV);
                    } else if position < 0.0 {
                        fill!(i, 1, position.abs(), open_p, R_EXIT_REV);
                    }
                    fill!(i, pend.side, pend.qty, open_p, R_ENTRY_REV);
                    stop_price = pend.st;
                    stop_value = pend.sv;
                    target_price = pend.tt;
                    target_value = pend.tv;
                    exited_this_bar = true;
                }
                pend.action = P_NONE;
            }

            if is_active && position != 0.0 {
                // dynamic risk refresh: explicit "none" clears, a numeric value replaces
                if !signal_stop_type {
                    stop_price = false;
                    stop_value = f64::NAN;
                } else if stop_value_i == stop_value_i {
                    stop_price = true;
                    stop_value = stop_value_i;
                }
                if !signal_target_type {
                    target_price = false;
                    target_value = f64::NAN;
                } else if target_value_i == target_value_i {
                    target_price = true;
                    target_value = target_value_i;
                }

                let side: i32 = if position > 0.0 { 1 } else { -1 };
                let exit_qty = position.abs();
                let has_stop = stop_price && stop_value == stop_value;
                let has_target = target_price && target_value == target_value;
                // ambiguity: a favourable and an adverse level both touched inside the daily bar
                let (mut fav, mut adv) = (false, false);
                if side > 0 {
                    if has_target && high_p >= target_value {
                        fav = true;
                    }
                    if has_stop && low_p <= stop_value {
                        adv = true;
                    }
                } else {
                    if has_target && low_p <= target_value {
                        fav = true;
                    }
                    if has_stop && high_p >= stop_value {
                        adv = true;
                    }
                }
                let mut found: Option<(f64, i32)> = None;
                if d.has_minute && fav && adv {
                    ambiguous += 1;
                    let s_idx = if i > 0 { upper_bound_ts(d.mts, d.ts[i - 1]) } else { 0 };
                    let e_idx = upper_bound_ts(d.mts, d.ts[i]);
                    for j in s_idx..e_idx {
                        if let Some(hit) =
                            resolve_exit(xc, side, d.mopen[j], d.mhigh[j], d.mlow[j], has_stop, stop_value, has_target, target_value)
                        {
                            found = Some(hit);
                            resolved_minute += 1;
                            break;
                        }
                    }
                }
                if found.is_none() {
                    found = resolve_exit(xc, side, open_p, high_p, low_p, has_stop, stop_value, has_target, target_value);
                }
                if let Some((ex_px, ex_reason)) = found {
                    fill!(i, -side, exit_qty, ex_px, ex_reason);
                    flat!();
                    exited_this_bar = true;
                }
            }

            if is_active && position != 0.0 && exit_signal_i == 1 {
                pend.action = P_EXIT; // exit_type is mkt_next_open
            }

            if is_active && desired_side != 0 && !(exited_this_bar && !cfg.allow_same_bar_reentry) {
                if position == 0.0 {
                    pend = Pending {
                        action: P_ENTER,
                        side: desired_side,
                        qty: signal_qty,
                        st: signal_stop_type,
                        tt: signal_target_type,
                        sv: stop_value_i,
                        tv: target_value_i,
                    };
                } else {
                    let current_side = if position > 0.0 { 1 } else { -1 };
                    if desired_side != current_side && cfg.allow_reversal {
                        pend = Pending {
                            action: P_REVERSE,
                            side: desired_side,
                            qty: signal_qty,
                            st: signal_stop_type,
                            tt: signal_target_type,
                            sv: stop_value_i,
                            tv: target_value_i,
                        };
                    }
                }
            }

            let equity = cash + position * close_p * bpv;
            let bar_pnl = equity - prev_equity;
            prev_equity = equity;
            self.position[i] = position;
            self.cash[i] = cash;
            self.equity[i] = equity;
            self.bar_pnl[i] = bar_pnl;
        }
        self.ambiguous = ambiguous;
        self.resolved_minute = resolved_minute;
        self.final_position = position;
        self.end_equity = if n > 0 { self.equity[n - 1] } else { cfg.starting_cash };
        self.build_daily();
    }

    /// groupby(bars.index.normalize()).sum() with pandas' Kahan accumulation
    fn build_daily(&mut self) {
        self.daily_days.clear();
        self.daily_pnl.clear();
        let n = self.d.n();
        let mut i = 0;
        while i < n {
            let mut j = i;
            let mut g = KahanGroupSum::default();
            while j < n && self.day[j] == self.day[i] {
                g.add(self.bar_pnl[j]);
                j += 1;
            }
            self.daily_days.push(self.day[i]);
            self.daily_pnl.push(g.sumx);
            i = j;
        }
    }

    // ------------------------------------------------------------------ fitness math
    pub fn metrics(&mut self, f: &FitnessSettings) -> Metrics {
        let n = self.d.n();
        let mut m = Metrics::default();
        let nd = self.daily_pnl.len();
        // split by train_end (the daily index is the normalised date)
        let mut k_in = 0;
        while k_in < nd && self.daily_days[k_in] < f.train_end_ns {
            k_in += 1;
        }
        let pnl = &self.daily_pnl;
        let sum_in = np_sum_f64(&pnl[..k_in]);
        m.in_sample_sum = if k_in > 0 { sum_in } else { 0.0 };
        m.train_sharpe = sharpe_with_sum(&pnl[..k_in], sum_in, &mut self.scratch);
        let sum_out = np_sum_f64(&pnl[k_in..]);
        m.test_sharpe = sharpe_with_sum(&pnl[k_in..], sum_out, &mut self.scratch);
        // return on account over the in-sample bars
        let mut b_in = 0;
        while b_in < n && self.d.ts[b_in] < f.train_end_ns {
            b_in += 1;
        }
        let mut roa = 0.0;
        if b_in > 0 {
            let mut running_max = self.equity[0];
            let mut max_dd = 0.0f64;
            let mut first = true;
            let mut max_contracts = 0.0f64;
            for i in 0..b_in {
                let e = self.equity[i];
                if first {
                    running_max = e;
                    first = false;
                } else if e > running_max {
                    running_max = e;
                }
                let dd = running_max - e;
                if i == 0 || dd > max_dd {
                    max_dd = dd;
                }
                let ap = self.position[i].abs();
                if i == 0 || ap > max_contracts {
                    max_contracts = ap;
                }
            }
            let margin = if f.margin_per_contract > 0.0 { f.margin_per_contract } else { 0.0 };
            let required = max_dd + margin * max_contracts;
            roa = if required <= 0.0 { 0.0 } else { m.in_sample_sum / required };
        }
        m.train_roa = roa;
        let mut trades_in = 0i64;
        for t in &self.trades {
            if self.d.ts[t.bar as usize] < f.train_end_ns && (t.reason == R_ENTRY || t.reason == R_ENTRY_REV) {
                trades_in += 1;
            }
        }
        m.train_trades = trades_in;
        let raw = if f.use_sharpe { m.train_sharpe } else { m.train_roa };
        m.fitness = if trades_in >= f.min_train_trades { raw } else { f.invalid_fitness };
        m.daily_rows = nd as i64;
        m
    }

    // ------------------------------------------------------------------ accessors for full outputs
    pub fn fast_ma(&self) -> &[f64] {
        &self.fast_ma
    }
    pub fn slow_ma(&self) -> &[f64] {
        &self.slow_ma
    }
    pub fn atr(&self) -> &[f64] {
        &self.atr
    }
    pub fn entry_side(&self) -> &[i8] {
        &self.entry_side
    }
    pub fn qty(&self) -> &[f64] {
        &self.qty
    }
    pub fn exit_signal(&self) -> &[i8] {
        &self.exit_sig
    }
    pub fn stop_value(&self) -> &[f64] {
        &self.stop_val
    }
    pub fn target_value(&self) -> &[f64] {
        &self.target_val
    }
    pub fn position(&self) -> &[f64] {
        &self.position
    }
    pub fn cash(&self) -> &[f64] {
        &self.cash
    }
    pub fn equity(&self) -> &[f64] {
        &self.equity
    }
    pub fn bar_pnl(&self) -> &[f64] {
        &self.bar_pnl
    }
    pub fn trades(&self) -> &[Trade] {
        &self.trades
    }
    pub fn daily_days(&self) -> &[i64] {
        &self.daily_days
    }
    /// parameter-independent
    pub fn static_days(&self) -> &[i64] {
        &self.static_days
    }
    pub fn daily_pnl(&self) -> &[f64] {
        &self.daily_pnl
    }
    pub fn ambiguous_bars(&self) -> i64 {
        self.ambiguous
    }
    pub fn resolved_with_minute(&self) -> i64 {
        self.resolved_minute
    }
    pub fn summary(&self) -> Summary {
        let c: Vec<f64> = self.trades.iter().map(|t| t.commission).collect();
        Summary {
            bars: self.d.n() as f64,
            fills: self.trades.len() as f64,
            final_position: self.final_position,
            ending_equity: self.end_equity,
            net_pnl: self.end_equity - self.cfg.starting_cash,
            total_commission: if c.is_empty() { 0.0 } else { np_sum_f64(&c) },
            ambiguous_bars: self.ambiguous as f64,
            resolved_with_minute: self.resolved_minute as f64,
        }
    }
    pub fn dataset(&self) -> &Dataset<'a> {
        &self.d
    }
    pub fn settings(&self) -> &EngineSettings {
        &self.cfg
    }
}

// ================================================================================================
// Per-symbol cache of everything that does not depend on the chromosome
// ================================================================================================

/// Rolling means are cached per window up to this size; larger windows are computed on demand.
const MAX_CACHED_WINDOW: usize = 1024;

type Lazy = OnceLock<Box<[f64]>>;

/// Parameter-independent data derived from one symbol's bars, shared (read-only, lazily filled) by
/// every evaluation of that symbol: all directions, all generations, all threads.
///
/// The GA evaluates thousands of chromosomes, but there are only a few hundred distinct moving-average
/// windows; each rolling mean is computed once with the exact pandas algorithm and then reused, so the
/// cached values are bit-identical to recomputing them.
pub struct SymbolCache {
    n: usize,
    tr: Vec<f64>,
    day: Vec<i64>,
    static_days: Vec<i64>,
    one_bar_per_day: bool,
    /// `upper_bound(minute_ts, daily_ts[i])` for every daily bar (look-inside-bar window ends).
    minute_end: Vec<u32>,
    close_ma: Vec<Lazy>,
    atr_ma: Vec<Lazy>,
    qty_ma: Vec<Lazy>,
}

impl SymbolCache {
    pub fn new(d: &Dataset) -> Self {
        let n = d.n();
        let mut tr = vec![0.0; n];
        true_range(d, &mut tr);
        let day: Vec<i64> = d.ts.iter().map(|&t| normalize_day(t)).collect();
        let mut static_days = Vec::new();
        for i in 0..n {
            if i == 0 || day[i] != day[i - 1] {
                static_days.push(day[i]);
            }
        }
        let one_bar_per_day = static_days.len() == n;
        let mut minute_end = Vec::new();
        if d.has_minute {
            assert!(d.mts.len() < u32::MAX as usize, "minute series too long");
            minute_end.reserve_exact(n);
            // daily timestamps are (normally) ascending, so each search can start at the previous result
            let mut lo = 0usize;
            let mut prev_ts = i64::MIN;
            for &t in d.ts {
                let base = if t >= prev_ts { lo } else { 0 };
                let e = upper_bound_from(d.mts, base, t);
                minute_end.push(e as u32);
                lo = e;
                prev_ts = t;
            }
        }
        let lazies = |k: usize| (0..k).map(|_| OnceLock::new()).collect::<Vec<Lazy>>();
        SymbolCache {
            n,
            tr,
            day,
            static_days,
            one_bar_per_day,
            minute_end,
            close_ma: lazies(MAX_CACHED_WINDOW + 1),
            atr_ma: lazies(MAX_CACHED_WINDOW + 1),
            qty_ma: lazies(MAX_CACHED_WINDOW + 1),
        }
    }

    pub fn static_days(&self) -> &[i64] {
        &self.static_days
    }

    fn rolling<'s>(slots: &'s [Lazy], values: &[f64], window: i64, minp: i64, local: &'s mut Vec<f64>) -> &'s [f64] {
        if window >= 1 && (window as usize) < slots.len() {
            slots[window as usize].get_or_init(|| {
                let mut v = vec![0.0; values.len()];
                roll_mean(values, window, minp, &mut v);
                v.into_boxed_slice()
            })
        } else {
            local.resize(values.len(), 0.0);
            roll_mean(values, window, minp, local);
            local
        }
    }
}

// ================================================================================================
// Fused single-pass evaluator used by the optimizer
// ================================================================================================

pub struct FastEvaluator<'a> {
    d: Dataset<'a>,
    cache: &'a SymbolCache,
    cfg: EngineSettings,
    // fallbacks for windows that are too large to cache
    fast_local: Vec<f64>,
    slow_local: Vec<f64>,
    atr_local: Vec<f64>,
    qty_atr_local: Vec<f64>,
    // position sizing column, recomputed only when its inputs change
    qty: Vec<f64>,
    qty_key: Option<(i64, i64, u64)>,
    // train/test split positions, recomputed only when train_end changes
    split_key: Option<i64>,
    k_in: usize,
    b_in: usize,
    daily_pnl: Vec<f64>,
    scratch: Vec<f64>,
    pub ambiguous: i64,
    pub resolved_minute: i64,
    pub fills: i64,
    /// position and equity after the last bar of the last evaluation
    pub final_position: f64,
    pub ending_equity: f64,
}

impl<'a> FastEvaluator<'a> {
    pub fn new(d: Dataset<'a>, cache: &'a SymbolCache, cfg: EngineSettings) -> Self {
        assert_eq!(d.n(), cache.n, "cache was built for a different dataset");
        FastEvaluator {
            d,
            cache,
            cfg,
            fast_local: Vec::new(),
            slow_local: Vec::new(),
            atr_local: Vec::new(),
            qty_atr_local: Vec::new(),
            qty: Vec::new(),
            qty_key: None,
            split_key: None,
            k_in: 0,
            b_in: 0,
            daily_pnl: Vec::new(),
            scratch: Vec::new(),
            ambiguous: 0,
            resolved_minute: 0,
            fills: 0,
            final_position: 0.0,
            ending_equity: 0.0,
        }
    }

    /// A second evaluator over the same data and cache (for another thread).
    pub fn fork(&self) -> FastEvaluator<'a> {
        FastEvaluator::new(self.d, self.cache, self.cfg)
    }

    /// Daily PnL of the last evaluation (aligned with `static_days`).
    pub fn daily_pnl(&self) -> &[f64] {
        &self.daily_pnl
    }
    pub fn static_days(&self) -> &'a [i64] {
        &self.cache.static_days
    }
    pub fn dataset(&self) -> &Dataset<'a> {
        &self.d
    }
    pub fn settings(&self) -> &EngineSettings {
        &self.cfg
    }

    /// Signals + engine + fitness for one parameter set.
    #[allow(unused_assignments)]
    pub fn evaluate(&mut self, p: &StrategyParams, f: &FitnessSettings) -> Result<Metrics, String> {
        const P_NONE: i32 = 0;
        const P_ENTER: i32 = 1;
        const P_EXIT: i32 = 2;
        const P_REVERSE: i32 = 3;

        let d = self.d;
        let cache = self.cache;
        let cfg = self.cfg;
        let n = d.n();
        validate_params(p, d.bpv)?;

        // ---- parameter-independent / cached inputs
        let fast_ma = SymbolCache::rolling(&cache.close_ma, d.close, p.fast, p.fast, &mut self.fast_local);
        let slow_ma = SymbolCache::rolling(&cache.close_ma, d.close, p.slow, p.slow, &mut self.slow_local);
        let atr = SymbolCache::rolling(&cache.atr_ma, &cache.tr, p.atr, p.atr, &mut self.atr_local);
        let qty_key = (p.poz, p.qty_atr, p.risk_dollars.to_bits());
        if self.qty_key != Some(qty_key) {
            self.qty.resize(n, 0.0);
            if p.poz == -2 {
                let qa = SymbolCache::rolling(&cache.qty_ma, &cache.tr, p.qty_atr, 1, &mut self.qty_atr_local);
                quantity_column(p, d.bpv, Some(qa), &mut self.qty);
            } else {
                quantity_column(p, d.bpv, None, &mut self.qty);
            }
            self.qty_key = Some(qty_key);
        }
        if self.split_key != Some(f.train_end_ns) {
            let days = &cache.static_days;
            let mut k_in = 0;
            while k_in < days.len() && days[k_in] < f.train_end_ns {
                k_in += 1;
            }
            let mut b_in = 0;
            while b_in < n && d.ts[b_in] < f.train_end_ns {
                b_in += 1;
            }
            self.k_in = k_in;
            self.b_in = b_in;
            self.split_key = Some(f.train_end_ns);
        }
        let (k_in, b_in) = (self.k_in, self.b_in);

        let nd = cache.static_days.len();
        self.daily_pnl.clear();
        self.daily_pnl.resize(nd, 0.0);

        // equal-length views so the loop below needs no bounds checks
        let (ts, open, high, low, close) = (&d.ts[..n], &d.open[..n], &d.high[..n], &d.low[..n], &d.close[..n]);
        let (fast_ma, slow_ma, atr) = (&fast_ma[..n], &slow_ma[..n], &atr[..n]);
        let qty = &self.qty[..n];
        let day = &cache.day[..n];
        let daily = &mut self.daily_pnl[..];
        let one_bar_per_day = cache.one_bar_per_day;

        let bpv = d.bpv;
        let tick = d.tick;
        let xc = ExitCfg { bar_path: cfg.bar_path, limit_price_improvement: cfg.limit_price_improvement, tick };
        let cost = cfg.cost_per_contract;
        let stop_on = p.s > 0.0;
        let target_on = p.x > 0.0;
        let dir = p.dir;
        let train_end = f.train_end_ns;

        // ---- signal state
        let mut regime = f64::NAN;
        let mut cur_stop = f64::NAN;
        let mut cur_target = f64::NAN;
        let mut prev_es: i32 = 0;

        // ---- engine state
        let mut cash = cfg.starting_cash;
        let mut position = 0.0f64;
        let mut stop_price = false;
        let mut target_price = false;
        let mut stop_value = f64::NAN;
        let mut target_value = f64::NAN;
        let mut pend_action = P_NONE;
        let mut pend_side = 0i32;
        let mut pend_qty = 0.0f64;
        let (mut pend_st, mut pend_tt) = (false, false);
        let (mut pend_sv, mut pend_tv) = (f64::NAN, f64::NAN);
        let mut prev_equity = cash;
        let mut ambiguous = 0i64;
        let mut resolved_minute = 0i64;
        let mut fills = 0i64;
        let mut trades_in = 0i64;

        // ---- in-sample account statistics (return on account)
        let mut running_max = 0.0f64;
        let mut max_dd = 0.0f64;
        let mut max_contracts = 0.0f64;

        // ---- daily grouping (only used when a day has several bars)
        let mut group = KahanGroupSum::default();
        let mut group_idx = 0usize;

        macro_rules! fill {
            ($bar:expr, $side:expr, $qty:expr, $px:expr, $is_entry:expr, $reason:expr) => {{
                let side: i32 = $side;
                let px_filled = round_tick(tick, $px);
                let aq = ($qty as f64).abs();
                let signed_q = if side > 0 { aq } else { -aq };
                let comm = aq * cost;
                cash -= signed_q * px_filled * bpv;
                cash -= comm;
                position += signed_q;
                fills += 1;
                if $is_entry && ts[$bar] < train_end {
                    trades_in += 1;
                }
                let _ = $reason;
            }};
        }
        macro_rules! flat {
            () => {{
                position = 0.0;
                stop_price = false;
                stop_value = f64::NAN;
                target_price = false;
                target_value = f64::NAN;
            }};
        }

        for i in 0..n {
            // ================= signals for bar i =================
            // brackets are anchored to this bar's open when the previous bar signalled an entry
            if prev_es != 0 {
                let fill_side = prev_es as f64;
                let entry_atr = atr[i - 1];
                cur_stop = open[i] - fill_side * entry_atr * p.s;
                cur_target = open[i] + fill_side * entry_atr * p.x;
            }
            let stop_value_i = if stop_on { cur_stop } else { f64::NAN };
            let target_value_i = if target_on { cur_target } else { f64::NAN };

            let prev_regime = regime;
            let diff = fast_ma[i] - slow_ma[i];
            if diff > 0.0 {
                regime = 1.0;
            } else if diff < 0.0 {
                regime = -1.0;
            }
            let cross_up = regime == 1.0 && prev_regime == -1.0;
            let cross_down = regime == -1.0 && prev_regime == 1.0;
            let a = atr[i];
            let ready = a > 0.0;
            let mut desired_side: i32 = 0;
            if dir != 0 && cross_up && ready {
                desired_side = 1;
            }
            if dir != 1 && cross_down && ready {
                desired_side = -1;
            }
            let exit_signal_i = if dir == 1 {
                cross_down
            } else if dir == 0 {
                cross_up
            } else {
                false
            };
            prev_es = desired_side;

            // ================= engine step =================
            let (open_p, high_p, low_p, close_p) = (open[i], high[i], low[i], close[i]);
            let mut exited_this_bar = false;
            let is_active = i as i64 >= cfg.ignore_first_bars;

            if is_active && pend_action != P_NONE {
                if pend_action == P_ENTER {
                    fill!(i, pend_side, pend_qty, open_p, true, R_ENTRY);
                    stop_price = pend_st;
                    stop_value = pend_sv;
                    target_price = pend_tt;
                    target_value = pend_tv;
                } else if pend_action == P_EXIT {
                    if position > 0.0 {
                        fill!(i, -1, position.abs(), open_p, false, R_EXIT_SIGNAL);
                    } else if position < 0.0 {
                        fill!(i, 1, position.abs(), open_p, false, R_EXIT_SIGNAL);
                    }
                    flat!();
                    exited_this_bar = true;
                } else {
                    if position > 0.0 {
                        fill!(i, -1, position.abs(), open_p, false, R_EXIT_REV);
                    } else if position < 0.0 {
                        fill!(i, 1, position.abs(), open_p, false, R_EXIT_REV);
                    }
                    fill!(i, pend_side, pend_qty, open_p, true, R_ENTRY_REV);
                    stop_price = pend_st;
                    stop_value = pend_sv;
                    target_price = pend_tt;
                    target_value = pend_tv;
                    exited_this_bar = true;
                }
                pend_action = P_NONE;
            }

            if is_active && position != 0.0 {
                if !stop_on {
                    stop_price = false;
                    stop_value = f64::NAN;
                } else if stop_value_i == stop_value_i {
                    stop_price = true;
                    stop_value = stop_value_i;
                }
                if !target_on {
                    target_price = false;
                    target_value = f64::NAN;
                } else if target_value_i == target_value_i {
                    target_price = true;
                    target_value = target_value_i;
                }

                let side: i32 = if position > 0.0 { 1 } else { -1 };
                let exit_qty = position.abs();
                let has_stop = stop_price && stop_value == stop_value;
                let has_target = target_price && target_value == target_value;
                let (mut fav, mut adv) = (false, false);
                if side > 0 {
                    if has_target && high_p >= target_value {
                        fav = true;
                    }
                    if has_stop && low_p <= stop_value {
                        adv = true;
                    }
                } else {
                    if has_target && low_p <= target_value {
                        fav = true;
                    }
                    if has_stop && high_p >= stop_value {
                        adv = true;
                    }
                }
                if fav || adv {
                    let mut found: Option<(f64, i32)> = None;
                    if d.has_minute && fav && adv {
                        ambiguous += 1;
                        let s_idx = if i > 0 { cache.minute_end[i - 1] as usize } else { 0 };
                        let e_idx = cache.minute_end[i] as usize;
                        if s_idx < e_idx {
                            let (mo, mh, ml) = (&d.mopen[s_idx..e_idx], &d.mhigh[s_idx..e_idx], &d.mlow[s_idx..e_idx]);
                            for j in 0..mo.len() {
                                if let Some(hit) =
                                    resolve_exit(xc, side, mo[j], mh[j], ml[j], has_stop, stop_value, has_target, target_value)
                                {
                                    found = Some(hit);
                                    resolved_minute += 1;
                                    break;
                                }
                            }
                        }
                    }
                    if found.is_none() {
                        found = resolve_exit(xc, side, open_p, high_p, low_p, has_stop, stop_value, has_target, target_value);
                    }
                    if let Some((ex_px, ex_reason)) = found {
                        fill!(i, -side, exit_qty, ex_px, false, ex_reason);
                        flat!();
                        exited_this_bar = true;
                    }
                }
            }

            if is_active && position != 0.0 && exit_signal_i {
                pend_action = P_EXIT;
            }

            if is_active && desired_side != 0 && !(exited_this_bar && !cfg.allow_same_bar_reentry) {
                let enter = if position == 0.0 {
                    Some(P_ENTER)
                } else {
                    let current_side = if position > 0.0 { 1 } else { -1 };
                    if desired_side != current_side && cfg.allow_reversal {
                        Some(P_REVERSE)
                    } else {
                        None
                    }
                };
                if let Some(action) = enter {
                    pend_action = action;
                    pend_side = desired_side;
                    pend_qty = qty[i];
                    pend_st = stop_on;
                    pend_tt = target_on;
                    pend_sv = stop_value_i;
                    pend_tv = target_value_i;
                }
            }

            // ================= accounting =================
            let equity = cash + position * close_p * bpv;
            let bar_pnl = equity - prev_equity;
            prev_equity = equity;

            if i < b_in {
                if i == 0 {
                    running_max = equity;
                } else if equity > running_max {
                    running_max = equity;
                }
                let dd = running_max - equity;
                if i == 0 || dd > max_dd {
                    max_dd = dd;
                }
                let ap = position.abs();
                if i == 0 || ap > max_contracts {
                    max_contracts = ap;
                }
            }

            if one_bar_per_day {
                // a Kahan group with a single member: sum = 0.0 + value (NaN members are skipped)
                daily[i] = if bar_pnl == bar_pnl { 0.0 + bar_pnl } else { 0.0 };
            } else {
                if i > 0 && day[i] != day[i - 1] {
                    daily[group_idx] = group.sumx;
                    group_idx += 1;
                    group = KahanGroupSum::default();
                }
                group.add(bar_pnl);
                if i == n - 1 {
                    daily[group_idx] = group.sumx;
                }
            }
        }
        self.ambiguous = ambiguous;
        self.resolved_minute = resolved_minute;
        self.fills = fills;
        self.final_position = position;
        self.ending_equity = if n > 0 { prev_equity } else { cfg.starting_cash };

        // ================= fitness =================
        let pnl = &self.daily_pnl[..];
        let mut m = Metrics::default();
        let sum_in = np_sum_f64(&pnl[..k_in]);
        m.in_sample_sum = if k_in > 0 { sum_in } else { 0.0 };
        m.train_sharpe = sharpe_with_sum(&pnl[..k_in], sum_in, &mut self.scratch);
        let sum_out = np_sum_f64(&pnl[k_in..]);
        m.test_sharpe = sharpe_with_sum(&pnl[k_in..], sum_out, &mut self.scratch);
        let mut roa = 0.0;
        if b_in > 0 {
            let margin = if f.margin_per_contract > 0.0 { f.margin_per_contract } else { 0.0 };
            let required = max_dd + margin * max_contracts;
            roa = if required <= 0.0 { 0.0 } else { m.in_sample_sum / required };
        }
        m.train_roa = roa;
        m.train_trades = trades_in;
        let raw = if f.use_sharpe { m.train_sharpe } else { m.train_roa };
        m.fitness = if trades_in >= f.min_train_trades { raw } else { f.invalid_fitness };
        m.daily_rows = nd as i64;
        Ok(m)
    }
}

#[cfg(test)]
mod search_tests {
    use super::{upper_bound_from, upper_bound_ts};

    #[test]
    fn galloping_upper_bound_matches_binary_search() {
        // sorted with long runs of duplicates, like minute timestamps around gaps
        let mut a = Vec::new();
        let mut x = 0i64;
        let mut seed = 12345u64;
        for _ in 0..20000 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            x += ((seed >> 33) % 4) as i64;
            a.push(x);
        }
        for v in -3..(x + 3) {
            let want = upper_bound_ts(&a, v);
            for start in [0usize, want.saturating_sub(1), want / 2, want] {
                // precondition: everything before `start` is <= v
                assert_eq!(upper_bound_from(&a, start, v), want, "v={} start={}", v, start);
            }
        }
        assert_eq!(upper_bound_from(&[], 0, 5), 0);
    }
}

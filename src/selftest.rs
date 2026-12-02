//! Built-in known-answer tests (expected values were produced by CPython 3.14 / numpy 2.5 / pandas 3.0
//! with the original project code).  Run with:  dualma selftest

use crate::engine::{BarPath, Dataset, EngineSettings, Evaluator, FastEvaluator, FitnessSettings, StrategyParams, SymbolCache};
use crate::format::{py_repr, py_repr_f32};
use crate::ga::{GAConfig, GAResult, GeneSpec, GA};
use crate::numeric::{np_sum_f64, roll_mean};
use crate::portfolio::{comsha, ComshaScratch, PanelView};
use crate::pyrandom::PyRandom;
use crate::walkforward::{iso_date, minus_years_ns, parse_date_ns};
use crate::zip;

struct Checker {
    fail: u32,
    total: u32,
}

impl Checker {
    fn check(&mut self, ok: bool, what: &str) {
        self.total += 1;
        if !ok {
            self.fail += 1;
            println!("  FAIL  {}", what);
        }
    }
}

/// Deterministic synthetic market used by the engine checks: a trending sine with an intraday range,
/// optional several-bars-per-day timestamps and optional 1-minute bars for look-inside-bar.
pub struct Synthetic {
    pub ts: Vec<i64>,
    pub open: Vec<f64>,
    pub high: Vec<f64>,
    pub low: Vec<f64>,
    pub close: Vec<f64>,
    pub mts: Vec<i64>,
    pub mopen: Vec<f64>,
    pub mhigh: Vec<f64>,
    pub mlow: Vec<f64>,
}

impl Synthetic {
    pub fn new(n: usize, bars_per_day: usize, with_minute: bool, seed: u64) -> Synthetic {
        let mut rng = PyRandom::with_hashing(seed, false);
        let step_ns: i64 = 86_400_000_000_000 / bars_per_day as i64;
        let mut s = Synthetic { ts: vec![], open: vec![], high: vec![], low: vec![], close: vec![], mts: vec![], mopen: vec![], mhigh: vec![], mlow: vec![] };
        let mut prev_close = 100.0f64;
        for i in 0..n {
            let t = 1_500_000_000i64 * 1_000_000_000 + step_ns * i as i64;
            let drift = 20.0 * (2.0 * std::f64::consts::PI * i as f64 / 80.0).sin() + 0.005 * i as f64;
            let o = prev_close + (rng.random() - 0.5) * 0.6;
            let c = 100.0 + drift + (rng.random() - 0.5) * 2.0;
            // a handful of intrabar points gives a realistic high/low and the minute path
            let k = 8usize;
            let mut path = Vec::with_capacity(k + 2);
            path.push(o);
            for j in 1..=k {
                let w = j as f64 / (k + 1) as f64;
                path.push(o + (c - o) * w + (rng.random() - 0.5) * 3.0);
            }
            path.push(c);
            let hi = path.iter().cloned().fold(f64::MIN, f64::max) + 0.05;
            let lo = path.iter().cloned().fold(f64::MAX, f64::min) - 0.05;
            let q = |v: f64| (v * 100.0).round() / 100.0;
            s.ts.push(t);
            s.open.push(q(o));
            s.high.push(q(hi));
            s.low.push(q(lo));
            s.close.push(q(c));
            if with_minute {
                // minute bars stamped inside (previous bar, this bar]
                for j in 0..path.len() - 1 {
                    let (a, b) = (q(path[j]), q(path[j + 1]));
                    s.mts.push(t - step_ns + (j as i64 + 1) * (step_ns / path.len() as i64));
                    s.mopen.push(a);
                    s.mhigh.push(if j == 0 { q(hi).max(a.max(b)) } else { a.max(b) });
                    s.mlow.push(if j + 2 == path.len() { q(lo).min(a.min(b)) } else { a.min(b) });
                }
            }
            prev_close = q(c);
        }
        s
    }

    pub fn dataset(&self, tick: f64, bpv: f64) -> Dataset<'_> {
        Dataset {
            ts: &self.ts,
            open: &self.open,
            high: &self.high,
            low: &self.low,
            close: &self.close,
            mts: &self.mts,
            mopen: &self.mopen,
            mhigh: &self.mhigh,
            mlow: &self.mlow,
            has_minute: !self.mts.is_empty(),
            tick,
            bpv,
        }
    }
}

/// Runs both evaluators over `count` random parameter sets and returns the number of mismatches
/// (metrics, daily PnL, fill and ambiguity counters must agree bit for bit).
pub fn cross_check_evaluators(d: &Dataset, es: &EngineSettings, fit: &FitnessSettings, count: usize, seed: u64, max_slow: i64) -> (usize, usize, i64) {
    let cache = SymbolCache::new(d);
    let mut fast = FastEvaluator::new(*d, &cache, *es);
    let mut reference = Evaluator::new(*d, *es);
    let mut rng = PyRandom::with_hashing(seed, false);
    let mut mismatches = 0usize;
    let mut total_fills = 0i64;
    for k in 0..count {
        let fast_p = rng.randint(2, (max_slow / 4).max(3));
        let slow_p = rng.randint(fast_p + 1, max_slow);
        let p = StrategyParams {
            dir: rng.randint(0, 2) as i32,
            fast: fast_p,
            slow: slow_p,
            atr: rng.randint(2, 50),
            qty_atr: rng.randint(1, 60),
            s: if k % 7 == 0 { 0.0 } else { (rng.uniform(0.2, 5.0) * 100.0).round() / 100.0 },
            x: if k % 5 == 0 { 0.0 } else { (rng.uniform(0.2, 8.0) * 100.0).round() / 100.0 },
            risk_dollars: 10000.0,
            poz: if k % 3 == 0 { 1 + (k % 4) as i64 } else { -2 },
        };
        let m_fast = match fast.evaluate(&p, fit) {
            Ok(m) => m,
            Err(_) => {
                mismatches += 1;
                continue;
            }
        };
        if reference.generate_signals(&p).is_err() {
            mismatches += 1;
            continue;
        }
        reference.run_engine();
        let m_ref = reference.metrics(fit);
        let same_daily = fast.daily_pnl().len() == reference.daily_pnl().len()
            && fast.daily_pnl().iter().zip(reference.daily_pnl()).all(|(a, b)| a.to_bits() == b.to_bits());
        let same = m_fast.bit_eq(&m_ref)
            && same_daily
            && fast.fills == reference.trades().len() as i64
            && fast.ambiguous == reference.ambiguous_bars()
            && fast.resolved_minute == reference.resolved_with_minute()
            && fast.static_days() == reference.daily_days();
        if !same {
            mismatches += 1;
        }
        total_fills += fast.fills;
    }
    (mismatches, count, total_fills)
}

pub fn run_selftest() -> i32 {
    let mut c = Checker { fail: 0, total: 0 };

    // --- CPython random.Random(42) -----------------------------------------------------------------
    {
        let mut r = PyRandom::new(42);
        c.check(py_repr(r.random()) == "0.6394267984578837", "random() #1");
        c.check(py_repr(r.random()) == "0.025010755222666936", "random() #2");
        c.check(py_repr(r.random()) == "0.27502931836911926", "random() #3");
        c.check(r.getrandbits(5) == 7, "getrandbits(5)");
        c.check(r.randint(-7, 7) == -5, "randint(-7, 7)");
        c.check(r.choice_index(500) == 377, "choice(range(500))");
        c.check(py_repr(r.uniform(0.5, 5.0)) == "0.9612282927717837", "uniform(0.5, 5.0)");
    }
    // --- pandas rolling mean (Kahan online algorithm) ---------------------------------------------------
    {
        let x = [3.0, 1.5, -2.25, 8.0, 0.1, 0.2, 0.3, 5.5, 7.0, -1.0, 2.0, 2.0, 2.0];
        let mut out = [0.0f64; 13];
        roll_mean(&x, 3, 3, &mut out);
        let exp3 = ["nan", "nan", "0.75", "2.4166666666666665", "1.95", "2.766666666666667", "0.19999999999999998", "2.0", "4.266666666666667", "3.8333333333333335", "2.6666666666666665", "1.0", "2.0"];
        c.check(out.iter().zip(exp3).all(|(v, e)| py_repr(*v) == e), "rolling(3).mean()");
        roll_mean(&x, 4, 1, &mut out);
        let exp4 = ["3.0", "2.25", "0.75", "2.5625", "1.8375", "1.5125", "2.1500000000000004", "1.5250000000000001", "3.25", "2.95", "3.375", "2.5", "1.2500000000000002"];
        c.check(out.iter().zip(exp4).all(|(v, e)| py_repr(*v) == e), "rolling(4, min_periods=1).mean()");
    }
    // --- numpy summation conventions ----------------------------------------------------------------
    {
        c.check(!np_sum_f64(&[-0.0, -0.0, -0.0]).is_sign_negative(), "np.sum([-0.0, ...]) is +0.0");
    }
    // --- text formatting ---------------------------------------------------------------------------
    {
        c.check(py_repr(1.0) == "1.0" && py_repr(0.1) == "0.1" && py_repr(1e-5) == "1e-05" && py_repr(1e16) == "1e+16", "float64 repr (1)");
        c.check(
            py_repr(123456789012345.0) == "123456789012345.0" && py_repr(1.5e300) == "1.5e+300" && py_repr(2.5e-7) == "2.5e-07" && py_repr(-0.0) == "-0.0" && py_repr(100.0) == "100.0",
            "float64 repr (2)",
        );
        c.check(
            py_repr_f32(0.1) == "0.1"
                && py_repr_f32(3.0) == "3.0"
                && py_repr_f32(123456.79) == "123456.79"
                && py_repr_f32(1e-5) == "1e-05"
                && py_repr_f32(1000000.0) == "1e+06"
                && py_repr_f32(1234567.0) == "1.234567e+06"
                && py_repr_f32(999999.9375) == "999999.94",
            "float32 repr",
        );
    }
    // --- calendar ----------------------------------------------------------------------------------------
    {
        let d = |s: &str| parse_date_ns(s).unwrap();
        c.check(iso_date(d("2024-02-29")) == "2024-02-29", "date round trip");
        c.check(iso_date(minus_years_ns(d("2024-02-29"), 1)) == "2023-02-28", "DateOffset(years=1) clips Feb 29");
        c.check(iso_date(minus_years_ns(d("2025-04-07"), 30)) == "1995-04-07", "DateOffset(years=30)");
    }
    // --- portfolio selection vs original aportfolio.comsha ---------------------------------------------
    {
        let (t_n, s_n) = (400i64, 12i64);
        let mut m = vec![0f32; (t_n * s_n) as usize];
        for col in 0..s_n {
            for t in 0..t_n {
                m[(col * t_n + t) as usize] = ((((t * 7919 + col * 104729 + (t * col) % 17 * 31) % 2001) - 900) as f64 / 10.0) as f32;
            }
        }
        let columns: Vec<&[f32]> = m.chunks_exact(t_n as usize).collect();
        let v = PanelView { columns: &columns, first_row: 0, rows: t_n as usize, cols: s_n as usize };
        let sym: Vec<i32> = (0..s_n as i32).map(|k| k % 4).collect();
        let mut sc = ComshaScratch::default();
        let pnl = comsha(&v, 300, 5, 0.01, 1.0 / 20.0, &sym, 4, &mut sc);
        let mut sum = 0.0f64;
        for f in &pnl {
            sum += *f as f64;
        }
        c.check(py_repr(sum) == "18559.899946451187", &format!("comsha portfolio pnl (checksum {})", py_repr(sum)));
    }
    // --- zip / deflate / inflate / crc ----------------------------------------------------------------------
    {
        c.check(zip::crc32_update(0, b"123456789") == 0xCBF4_3926, "crc32 of '123456789'");
        let roundtrip = |data: &[u8]| -> (bool, usize) {
            let mut packed: Vec<u8> = Vec::new();
            {
                let mut df = zip::Deflater::new(|p: &[u8]| packed.extend_from_slice(p));
                if data.is_empty() {
                    df.write(&[], true);
                }
                let mut off = 0;
                while off < data.len() {
                    let take = (1usize << 20).min(data.len() - off);
                    df.write(&data[off..off + take], off + take == data.len());
                    off += take;
                }
            }
            let mut back: Vec<u8> = Vec::new();
            let mut rp = 0usize;
            let ok = {
                let mut inf = zip::Inflater::new(
                    |p: &mut [u8]| {
                        let k = p.len().min(packed.len() - rp);
                        p[..k].copy_from_slice(&packed[rp..rp + k]);
                        rp += k;
                        k
                    },
                    |p: &[u8]| back.extend_from_slice(p),
                );
                inf.run().is_ok()
            };
            (ok && back == data, packed.len())
        };
        let zeros = vec![0u8; 5 << 20];
        let mut noise = vec![0u8; 1 << 20];
        let mut x: u32 = 12345;
        for b in noise.iter_mut() {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (x >> 24) as u8;
        }
        let mut text: Vec<u8> = Vec::new();
        for _ in 0..20000 {
            text.extend_from_slice(b"dual moving average cross, ");
        }
        let mut mixed: Vec<u8> = Vec::new();
        for i in 0..300usize {
            mixed.extend(std::iter::repeat(0u8).take(1000 + i));
            mixed.extend_from_slice(&noise[..50 + i]);
        }
        let (r0, r1, r2, r3, r4) = (roundtrip(&zeros), roundtrip(&noise), roundtrip(&text), roundtrip(&mixed), roundtrip(&[]));
        c.check(r0.0 && r1.0 && r2.0 && r3.0 && r4.0, "deflate -> inflate round trip (zeros, noise, text, mixed, empty)");
        c.check(r0.1 < zeros.len() / 100, "zero-heavy data compresses >100x");
    }
    // --- GA determinism: thread count must not change results -----------------------------------------
    {
        let n = 900usize;
        let ts: Vec<i64> = (0..n as i64).map(|i| (1_500_000_000 + 86_400 * i) * 1_000_000_000).collect();
        let cl: Vec<f64> = (0..n).map(|i| 100.0 + 20.0 * (2.0 * std::f64::consts::PI * i as f64 / 80.0).sin() + 0.005 * i as f64).collect();
        let op: Vec<f64> = (0..n).map(|i| if i > 0 { cl[i - 1] } else { cl[0] }).collect();
        let hi: Vec<f64> = (0..n).map(|i| op[i].max(cl[i]) + 0.15).collect();
        let lo: Vec<f64> = (0..n).map(|i| op[i].min(cl[i]) - 0.15).collect();
        let d = Dataset { ts: &ts, open: &op, high: &hi, low: &lo, close: &cl, tick: 0.01, bpv: 1.0, ..Dataset::default() };
        let spec = |nm: &str, lo: f64, hi: f64, is_int: bool, dec: i32| GeneSpec { name: nm.to_string(), lower: lo, upper: hi, is_int, decimals: dec };
        let specs = vec![
            spec("fast_period", 3.0, 12.0, true, -1),
            spec("slow_period", 20.0, 60.0, true, -1),
            spec("atr_period", 5.0, 20.0, true, -1),
            spec("s", 1.0, 3.0, false, 2),
            spec("x", 1.0, 4.0, false, 2),
        ];
        let base = StrategyParams { dir: 2, poz: 1, ..StrategyParams::default() };
        let mut cfg = GAConfig { population_size: 40, generations: 6, ..GAConfig::default() };
        cfg.fitness.train_end_ns = ts[600];
        cfg.fitness.min_train_trades = 3;
        let es = EngineSettings { ignore_first_bars: 50, ..EngineSettings::default() };
        let cache = SymbolCache::new(&d);
        let run = |threads: usize| -> GAResult {
            let mut cfg = cfg.clone();
            cfg.n_threads = threads;
            let mut ga = GA::new(FastEvaluator::new(d, &cache, es), specs.clone(), base).unwrap();
            ga.run(&cfg, 7, 1_000_003 * 7 + 12_345).unwrap()
        };
        let a = run(1);
        let b = run(4);
        c.check(a.n_evaluations > 20, "GA evaluated individuals");
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let bits32 = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        c.check(
            bits(&a.evals_fitness) == bits(&b.evals_fitness)
                && bits(&a.final_genes) == bits(&b.final_genes)
                && bits32(&a.panel_values) == bits32(&b.panel_values)
                && a.rng_local == b.rng_local
                && a.rng_global == b.rng_global,
            "GA result identical for 1 and 4 evaluation threads",
        );
    }
    let ported = c.total;

    // --- Rust-specific: the fused optimizer path must equal the three-pass reference bit for bit ----------
    {
        let fit = |train_end: i64, sharpe: bool| FitnessSettings { train_end_ns: train_end, min_train_trades: 3, use_sharpe: sharpe, margin_per_contract: if sharpe { 0.0 } else { 250.0 }, ..FitnessSettings::default() };
        // daily bars with 1-minute look-inside data, adaptive path, costs
        let syn = Synthetic::new(1400, 1, true, 11);
        let d = syn.dataset(0.01, 50.0);
        let es = EngineSettings { ignore_first_bars: 60, cost_per_contract: 2.5, ..EngineSettings::default() };
        let (bad, n, fills) = cross_check_evaluators(&d, &es, &fit(syn.ts[900], false), 400, 1, 120);
        c.check(bad == 0 && fills > 1000, &format!("fused evaluator == reference (daily + minute data): {} of {} differ", bad, n));
        // no minute data, fixed O-H-L-C path, no same-bar re-entry, no reversals, coarse tick
        let d2 = Dataset { has_minute: false, tick: 0.25, bpv: 12.5, ..d };
        let es2 = EngineSettings { bar_path: BarPath::Ohlc, allow_same_bar_reentry: false, allow_reversal: false, limit_price_improvement: false, starting_cash: 1000.0, ..es };
        let (bad, n, _) = cross_check_evaluators(&d2, &es2, &fit(syn.ts[700], true), 300, 2, 200);
        c.check(bad == 0, &format!("fused evaluator == reference (fixed bar path, restrictions): {} of {} differ", bad, n));
        // several bars per calendar day (daily PnL is a Kahan group sum), O-L-H-C path
        let syn3 = Synthetic::new(1500, 3, true, 5);
        let d3 = syn3.dataset(0.05, 1.0);
        let es3 = EngineSettings { bar_path: BarPath::Olhc, ignore_first_bars: 10, ..EngineSettings::default() };
        let (bad, n, _) = cross_check_evaluators(&d3, &es3, &fit(syn3.ts[800], false), 300, 3, 90);
        c.check(bad == 0, &format!("fused evaluator == reference (intraday bars): {} of {} differ", bad, n));
    }

    println!("selftest: {}/{} checks passed ({} ported known-answer checks + {} Rust cross-checks)", c.total - c.fail, c.total, ported, c.total - ported);
    if c.fail > 0 {
        1
    } else {
        0
    }
}

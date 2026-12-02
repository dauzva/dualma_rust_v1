//! Orchestration: symbol discovery, per-symbol/direction GA runs, per-task result files, merge of the
//! daily-PnL panel, run summary and progress tables.  Replaces run_all_symbols_optimization_dir_split.py
//! + optimize_all_symbols.py (optimization part) and post_optimization_review.py.

use std::collections::{BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use crate::config::{split, Options};
use crate::engine::{BarPath, Dataset, EngineSettings, Evaluator, FastEvaluator, StrategyParams, SymbolCache};
use crate::format::{csv_field, f32_as_bytes, f32_as_bytes_mut, i64_as_bytes, i64_as_bytes_mut, npy_header_f32_fortran, py_repr, py_repr_f32};
use crate::ga::{GAConfig, GA};
use crate::market_data::{read_dat, read_dat_mode, require_clean, BarSeries, ReadMode};
use crate::walkforward::{iso_date, parse_date_ns, review_summary, run_walk_forward, WalkForwardConfig};
use crate::{pzip, xlsx, zip};

#[derive(Clone, Debug, Default)]
pub struct SymbolFile {
    pub path: PathBuf,
    /// file name, e.g. A_OHLCV_@ES_minutes_1440_1703-1557.dat
    pub name: String,
    /// token parsed from the file name, e.g. @ES
    pub symbol: String,
    /// 1703-1557
    pub session: String,
    /// 1440
    pub barsize: String,
    /// 1-based position in the sorted file list
    pub index: i32,
}

pub fn path_str(p: &Path) -> String {
    p.to_string_lossy().into_owned()
}

/// Writes a text file the way the original does on each platform: Python's `to_csv` / text-mode streams
/// end lines with CR LF on Windows and LF elsewhere, so the files are byte-identical to the original's.
pub fn write_text(path: &Path, text: &str) -> Result<(), String> {
    let res = if cfg!(windows) { fs::write(path, text.replace('\n', "\r\n").as_bytes()) } else { fs::write(path, text.as_bytes()) };
    res.map_err(|e| format!("cannot write {}: {}", path_str(path), e))
}

/// fnmatch-style '*' and '?' only
pub fn glob_match(pat: &[u8], s: &[u8]) -> bool {
    let (mut pi, mut si) = (0usize, 0usize);
    while pi < pat.len() {
        if pat[pi] == b'*' {
            return (si..=s.len()).any(|k| glob_match(&pat[pi + 1..], &s[k..]));
        }
        if si >= s.len() || (pat[pi] != b'?' && pat[pi] != s[si]) {
            return false;
        }
        pi += 1;
        si += 1;
    }
    si == s.len()
}

/// Full match of `A_OHLCV_(.+?)_minutes_(\d+)_([0-9]{4}-[0-9]{4})\.dat` -> (symbol, session, barsize)
pub fn parse_identity(name: &str) -> Option<(String, String, String)> {
    let rest = name.strip_prefix("A_OHLCV_")?;
    let rb = rest.as_bytes();
    const MID: &str = "_minutes_";
    let mut from = 1usize; // the symbol needs at least one character
    while from <= rest.len() {
        let k = from + rest.get(from..)?.find(MID)?;
        let tail = &rb[k + MID.len()..];
        let nd = tail.iter().take_while(|c| c.is_ascii_digit()).count();
        let sess = &tail[nd.min(tail.len())..];
        // "_dddd-dddd.dat"
        let ok = nd >= 1
            && sess.len() == 14
            && sess[0] == b'_'
            && sess[1..5].iter().all(|c| c.is_ascii_digit())
            && sess[5] == b'-'
            && sess[6..10].iter().all(|c| c.is_ascii_digit())
            && &sess[10..] == b".dat";
        if ok {
            let symbol = rest[..k].to_string();
            let barsize = String::from_utf8_lossy(&tail[..nd]).into_owned();
            let session = String::from_utf8_lossy(&sess[1..10]).into_owned();
            return Some((symbol, session, barsize));
        }
        from = k + 1;
        while from < rest.len() && !rest.is_char_boundary(from) {
            from += 1;
        }
    }
    None
}

pub fn discover_files(o: &Options) -> Result<Vec<SymbolFile>, String> {
    let dir = Path::new(&o.data_dir);
    if !dir.is_dir() {
        return Err(format!("data_dir not found: {}", o.data_dir));
    }
    let mut files: Vec<SymbolFile> = Vec::new();
    for e in fs::read_dir(dir).map_err(|e| format!("cannot list {}: {}", o.data_dir, e))? {
        let e = e.map_err(|e| format!("cannot list {}: {}", o.data_dir, e))?;
        let path = e.path();
        if !path.is_file() {
            continue;
        }
        let name = e.file_name().to_string_lossy().into_owned();
        if !glob_match(o.pattern.as_bytes(), name.as_bytes()) {
            continue;
        }
        let (symbol, session, barsize) = parse_identity(&name).ok_or_else(|| format!("Unexpected data filename: {}", name))?;
        files.push(SymbolFile { path, name, symbol, session, barsize, index: 0 });
    }
    files.sort_by_cached_key(|f| f.name.to_ascii_lowercase());
    if !o.symbols.is_empty() {
        files.retain(|f| o.symbols.contains(&f.symbol));
    }
    if o.max_symbols > 0 && files.len() > o.max_symbols as usize {
        files.truncate(o.max_symbols as usize);
    }
    for (i, f) in files.iter_mut().enumerate() {
        f.index = i as i32 + 1;
    }
    if files.is_empty() {
        return Err(format!("No files for pattern {} in {}", o.pattern, o.data_dir));
    }
    Ok(files)
}

// ----- slippage / commission ----------------------------------------------------------------------
/// Symbol -> cost per contract per fill, in insertion order (Python `dict` semantics).
pub type SlipMap = Vec<(String, f64)>;

fn slip_set(m: &mut SlipMap, key: &str, v: f64) {
    match m.iter_mut().find(|(k, _)| k == key) {
        Some(e) => e.1 = v,
        None => m.push((key.to_string(), v)),
    }
}

pub fn norm_symbol(s: &str) -> String {
    s.bytes().filter(|c| c.is_ascii_alphanumeric()).map(|c| c.to_ascii_uppercase() as char).collect()
}

/// C `strtod`-style prefix parse: the longest leading decimal number, `None` when there is none.
fn parse_f64_prefix(s: &str) -> Option<f64> {
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() && (b[i] as char).is_ascii_whitespace() {
        i += 1;
    }
    let start = i;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        i += 1;
    }
    let int_start = i;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    let mut digits = i - int_start;
    if i < b.len() && b[i] == b'.' {
        let frac_start = i + 1;
        let mut j = frac_start;
        while j < b.len() && b[j].is_ascii_digit() {
            j += 1;
        }
        digits += j - frac_start;
        if digits > 0 {
            i = j;
        }
    }
    if digits == 0 {
        return None;
    }
    if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        let mut j = i + 1;
        if j < b.len() && (b[j] == b'+' || b[j] == b'-') {
            j += 1;
        }
        let exp_start = j;
        while j < b.len() && b[j].is_ascii_digit() {
            j += 1;
        }
        if j > exp_start {
            i = j;
        }
    }
    s[start..i].parse::<f64>().ok()
}

pub fn load_slippage_csv(path: &str) -> Result<SlipMap, String> {
    let mut m = SlipMap::new();
    if path.is_empty() {
        return Ok(m);
    }
    let text = fs::read_to_string(path).map_err(|_| format!("cannot open slippage_csv {}", path))?;
    for line in text.lines() {
        let p = split(line, ',');
        if p.len() < 2 || p[0].is_empty() {
            continue;
        }
        let Some(v) = parse_f64_prefix(&p[1]) else { continue }; // header or junk
        slip_set(&mut m, &p[0], v);
    }
    Ok(m)
}

/// alib/execution_engine.resolve_cost_per_contract
pub fn resolve_cost(symbol: &str, m: &SlipMap) -> Option<f64> {
    if m.is_empty() {
        return None;
    }
    let nosign: String = symbol.chars().filter(|&c| c != '@').collect();
    for key in [symbol.to_string(), format!("@{}", symbol), nosign] {
        if let Some((_, v)) = m.iter().find(|(k, _)| *k == key) {
            return Some(*v);
        }
        let nk = norm_symbol(&key);
        // dict comprehension over the items: the last entry with this normalised key wins
        if let Some((_, v)) = m.iter().rev().find(|(k, _)| norm_symbol(k) == nk) {
            return Some(*v);
        }
    }
    None
}

// ----- strategy id formatting (alib/deap_optimizer._fmt_value_for_sid) --------------------------------
pub fn fmt_sid_value(v: f64, is_int: bool) -> String {
    if is_int || v == v.floor() {
        return format!("{}", v as i64);
    }
    let s = format!("{:.6}", v);
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

// ----- per-task result container + binary file ---------------------------------------------------------
#[derive(Clone, Copy, Debug, Default)]
pub struct ProgressRow {
    pub generation: i64,
    pub best: f64,
    pub best_ever: f64,
    pub avg: f64,
    pub invalid: i64,
    pub top_pct: f64,
    pub top_mean_fit: f64,
    pub top_mean_test: f64,
    pub top_count: i64,
    pub accepted: i64,
    pub eval_count: i64,
    pub elapsed: f64,
}

#[derive(Clone, Debug, Default)]
pub struct TaskResult {
    pub dir: i32,
    pub file_index: i32,
    pub dat: String,
    pub dat_path: String,
    pub symbol: String,
    pub strategy: String,
    pub session: String,
    pub barsize: String,
    pub error: String,
    pub evaluated: i64,
    pub days: Vec<i64>,
    pub names: Vec<String>,
    /// column-major, names.len() x days.len()
    pub values: Vec<f32>,
    pub progress: Vec<ProgressRow>,
    pub seconds: f64,
    /// byte offset of the value block inside the task file (set by `read_task`)
    pub values_offset: u64,
}

const TASK_MAGIC: u32 = 0x4B54_4D44;

pub fn write_task(path: &str, r: &TaskResult) -> Result<(), String> {
    let tmp = format!("{}.tmp", path);
    let werr = |_| format!("cannot write {}", tmp);
    {
        let f = File::create(&tmp).map_err(werr)?;
        let mut w = BufWriter::with_capacity(1 << 20, f);
        let mut head: Vec<u8> = Vec::with_capacity(4096);
        let put_str = |h: &mut Vec<u8>, s: &str| {
            h.extend_from_slice(&(s.len() as u32).to_le_bytes());
            h.extend_from_slice(s.as_bytes());
        };
        head.extend_from_slice(&TASK_MAGIC.to_le_bytes());
        head.extend_from_slice(&1u32.to_le_bytes());
        head.extend_from_slice(&r.dir.to_le_bytes());
        head.extend_from_slice(&r.file_index.to_le_bytes());
        for s in [&r.dat, &r.dat_path, &r.symbol, &r.strategy, &r.session, &r.barsize, &r.error] {
            put_str(&mut head, s);
        }
        head.extend_from_slice(&r.evaluated.to_le_bytes());
        head.extend_from_slice(&r.seconds.to_le_bytes());
        head.extend_from_slice(&(r.names.len() as i64).to_le_bytes());
        head.extend_from_slice(&(r.days.len() as i64).to_le_bytes());
        head.extend_from_slice(i64_as_bytes(&r.days));
        for n in &r.names {
            put_str(&mut head, n);
        }
        w.write_all(&head).map_err(werr)?;
        w.write_all(f32_as_bytes(&r.values)).map_err(werr)?;
        let mut tail: Vec<u8> = Vec::with_capacity(8 + r.progress.len() * 96);
        tail.extend_from_slice(&(r.progress.len() as i64).to_le_bytes());
        for p in &r.progress {
            tail.extend_from_slice(&p.generation.to_le_bytes());
            tail.extend_from_slice(&p.best.to_le_bytes());
            tail.extend_from_slice(&p.best_ever.to_le_bytes());
            tail.extend_from_slice(&p.avg.to_le_bytes());
            tail.extend_from_slice(&p.invalid.to_le_bytes());
            tail.extend_from_slice(&p.top_pct.to_le_bytes());
            tail.extend_from_slice(&p.top_mean_fit.to_le_bytes());
            tail.extend_from_slice(&p.top_mean_test.to_le_bytes());
            tail.extend_from_slice(&p.top_count.to_le_bytes());
            tail.extend_from_slice(&p.accepted.to_le_bytes());
            tail.extend_from_slice(&p.eval_count.to_le_bytes());
            tail.extend_from_slice(&p.elapsed.to_le_bytes());
        }
        w.write_all(&tail).map_err(werr)?;
        w.flush().map_err(werr)?;
    }
    fs::rename(&tmp, path).map_err(|e| format!("cannot rename {} -> {}: {}", tmp, path, e))
}

struct TaskReader {
    f: BufReader<File>,
    pos: u64,
}

impl TaskReader {
    fn raw(&mut self, buf: &mut [u8]) -> Result<(), String> {
        self.f.read_exact(buf).map_err(|_| "corrupt task file".to_string())?;
        self.pos += buf.len() as u64;
        Ok(())
    }
    fn u32(&mut self) -> Result<u32, String> {
        let mut b = [0u8; 4];
        self.raw(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }
    fn i32(&mut self) -> Result<i32, String> {
        Ok(self.u32()? as i32)
    }
    fn i64(&mut self) -> Result<i64, String> {
        let mut b = [0u8; 8];
        self.raw(&mut b)?;
        Ok(i64::from_le_bytes(b))
    }
    fn f64(&mut self) -> Result<f64, String> {
        let mut b = [0u8; 8];
        self.raw(&mut b)?;
        Ok(f64::from_le_bytes(b))
    }
    fn string(&mut self) -> Result<String, String> {
        let n = self.u32()? as usize;
        let mut b = vec![0u8; n];
        self.raw(&mut b)?;
        Ok(String::from_utf8_lossy(&b).into_owned())
    }
}

/// header_only: skip the value block (used to size the merged panel cheaply)
pub fn read_task(path: &str, header_only: bool) -> Result<TaskResult, String> {
    let f = File::open(path).map_err(|_| format!("cannot read {}", path))?;
    let mut rd = TaskReader { f: BufReader::with_capacity(1 << 16, f), pos: 0 };
    if rd.u32()? != TASK_MAGIC || rd.u32()? != 1 {
        return Err(format!("not a task file: {}", path));
    }
    let mut r = TaskResult { dir: rd.i32()?, file_index: rd.i32()?, ..TaskResult::default() };
    r.dat = rd.string()?;
    r.dat_path = rd.string()?;
    r.symbol = rd.string()?;
    r.strategy = rd.string()?;
    r.session = rd.string()?;
    r.barsize = rd.string()?;
    r.error = rd.string()?;
    r.evaluated = rd.i64()?;
    r.seconds = rd.f64()?;
    let nc = rd.i64()? as usize;
    let nd = rd.i64()? as usize;
    r.days = vec![0i64; nd];
    rd.raw(i64_as_bytes_mut(&mut r.days))?;
    r.names.reserve_exact(nc);
    for _ in 0..nc {
        r.names.push(rd.string()?);
    }
    r.values_offset = rd.pos;
    let value_bytes = (nc * nd * 4) as u64;
    if header_only {
        rd.f.seek(SeekFrom::Start(rd.pos + value_bytes)).map_err(|_| "corrupt task file".to_string())?;
        rd.pos += value_bytes;
    } else {
        r.values = vec![0f32; nc * nd];
        rd.raw(f32_as_bytes_mut(&mut r.values))?;
    }
    let np = rd.i64()?;
    for _ in 0..np {
        r.progress.push(ProgressRow {
            generation: rd.i64()?,
            best: rd.f64()?,
            best_ever: rd.f64()?,
            avg: rd.f64()?,
            invalid: rd.i64()?,
            top_pct: rd.f64()?,
            top_mean_fit: rd.f64()?,
            top_mean_test: rd.f64()?,
            top_count: rd.i64()?,
            accepted: rd.i64()?,
            eval_count: rd.i64()?,
            elapsed: rd.f64()?,
        });
    }
    Ok(r)
}

pub fn task_path(o: &Options, dir: i32, f: &SymbolFile) -> PathBuf {
    let tok: String = f.name.bytes().map(|c| if c.is_ascii_alphanumeric() || c == b'_' || c == b'.' || c == b'-' { c as char } else { '_' }).collect();
    Path::new(&o.output_root).join(&o.run_name).join("tasks").join(format!("dir{}", dir)).join(format!("{:03}_{}.task", f.index, tok))
}

// ----- strategy causality check (alib/strategy_runner.validate_strategy_causality) -------------------
/// Returns an empty string when the signals at 25 probe bars do not change if the future is cut off.
pub fn check_causality(d: &Dataset, es: &EngineSettings, p: &StrategyParams) -> Result<String, String> {
    let n = d.n() as i64;
    let warm: i64 = 100;
    if n <= warm + 2 {
        return Ok(String::new());
    }
    let mut full = Evaluator::new(*d, *es);
    full.generate_signals(p)?;
    let close = |a: f64, b: f64| -> bool {
        if a != a && b != b {
            return true;
        }
        if a != a || b != b {
            return false;
        }
        (a - b).abs() <= 1e-12 + 1e-9 * b.abs()
    };
    let num: i64 = 25;
    for k in 0..num {
        let i = if k == num - 1 { n - 2 } else { (warm as f64 + k as f64 * ((n - 2 - warm) as f64 / (num - 1) as f64)) as i64 } as usize;
        let pre = d.prefix(i + 1);
        let mut ev = Evaluator::new(pre, *es);
        ev.generate_signals(p)?;
        let ok = full.entry_side()[i] == ev.entry_side()[i]
            && full.exit_signal()[i] == ev.exit_signal()[i]
            && close(full.qty()[i], ev.qty()[i])
            && close(full.stop_value()[i], ev.stop_value()[i])
            && close(full.target_value()[i], ev.target_value()[i]);
        if !ok {
            return Ok(format!("Lookahead detected at bar {}", i));
        }
    }
    Ok(String::new())
}

pub fn engine_settings(o: &Options, cost_per_contract: f64) -> EngineSettings {
    EngineSettings {
        ignore_first_bars: o.ignore_first_bars,
        bar_path: match o.bar_path.as_str() {
            "O-H-L-C" => BarPath::Ohlc,
            "O-L-H-C" => BarPath::Olhc,
            _ => BarPath::Adaptive,
        },
        cost_per_contract: if 0.0 < cost_per_contract { cost_per_contract } else { 0.0 },
        ..EngineSettings::default()
    }
}

/// Daily + (optional) minute bars of one symbol, validated the way the original validates them.
pub struct LoadedSymbol {
    pub daily: BarSeries,
    pub minute: BarSeries,
    pub lookinsidebar: bool,
}

impl LoadedSymbol {
    pub fn dataset(&self) -> Dataset<'_> {
        let mut ds = Dataset {
            ts: &self.daily.ts,
            open: &self.daily.open,
            high: &self.daily.high,
            low: &self.daily.low,
            close: &self.daily.close,
            tick: self.daily.header.tick_size,
            bpv: self.daily.header.big_point_value,
            ..Dataset::default()
        };
        if self.lookinsidebar {
            ds.mts = &self.minute.ts;
            ds.mopen = &self.minute.open;
            ds.mhigh = &self.minute.high;
            ds.mlow = &self.minute.low;
            ds.has_minute = !self.minute.ts.is_empty();
        }
        ds
    }
}

pub fn minute_path(o: &Options, header_symbol: &str, session: &str) -> PathBuf {
    Path::new(&o.minute_dir).join(format!("A_OHLCV_{}_minutes_1_{}.dat", header_symbol, session))
}

pub fn load_symbol(o: &Options, f: &SymbolFile) -> Result<LoadedSymbol, String> {
    let daily = read_dat(&path_str(&f.path))?;
    require_clean(&daily, &f.name, true)?;
    let mut minute = BarSeries::default();
    if o.lookinsidebar {
        let mp = minute_path(o, &daily.header.symbol, &f.session);
        if !mp.exists() {
            return Err(format!("minute file not found: {}", path_str(&mp)));
        }
        // the original drops rows with non-finite O/H/L/C, then requires a sorted index
        minute = read_dat_mode(&path_str(&mp), ReadMode::MinuteOhl)?;
        if minute.ts.windows(2).any(|w| w[1] < w[0]) {
            return Err(format!("{}: minute timestamps not sorted", f.name));
        }
    }
    Ok(LoadedSymbol { daily, minute, lookinsidebar: o.lookinsidebar })
}

const STRATEGY_TOKEN: &str = "generateDualMACrossSignals";

/// One (symbol, direction) optimization -> the task result that is stored on disk.
fn optimize_direction(o: &Options, f: &SymbolFile, dir: i32, ds: &Dataset, cache: &SymbolCache, es: &EngineSettings, tr: &mut TaskResult) -> Result<(), String> {
    let base = StrategyParams { dir, poz: o.base_poz, qty_atr: o.base_qty_atr_period, risk_dollars: o.base_risk_dollars, ..StrategyParams::default() };
    if o.validate_causality {
        let msg = check_causality(ds, es, &base)?;
        if !msg.is_empty() {
            return Err(format!("Strategy causality check failed: {}", msg));
        }
    }
    let mut cfg = GAConfig {
        population_size: o.population_size,
        generations: o.generations,
        crossover_probability: o.crossover_rate,
        mutation_probability: o.mutation_rate,
        tournament_size: o.tournament_size,
        elitism_count: o.elitism_count,
        progress_top_percentile: o.progress_top_pct,
        n_threads: o.eval_threads.max(1) as usize,
        ..GAConfig::default()
    };
    cfg.fitness.train_end_ns = parse_date_ns(&o.train_end)?;
    cfg.fitness.margin_per_contract = o.margin_per_contract;
    cfg.fitness.min_train_trades = o.min_train_trades;
    cfg.fitness.invalid_fitness = o.invalid_fitness;
    cfg.fitness.use_sharpe = o.fitness_metric == "sharpe";
    let ev = FastEvaluator::new(*ds, cache, *es);
    let mut ga = GA::new(ev, o.genes.clone(), base)?;
    // The original never seeds DEAP's module-level random stream; here it is seeded deterministically.
    let gseed = 1_000_003u64.wrapping_mul(o.seed).wrapping_add(12_345);
    let mut res = ga.run(&cfg, o.seed, gseed)?;

    tr.evaluated = res.n_evaluations;
    let g_n = o.genes.len();
    tr.days = std::mem::take(&mut res.panel_days);
    tr.values = std::mem::take(&mut res.panel_values);
    let slipfmt = fmt_sid_value(es.cost_per_contract, false);
    tr.names.reserve_exact(res.panel_eval_index.len());
    for &e in &res.panel_eval_index {
        let e = e as usize;
        let mut inputs = String::with_capacity(64);
        for g in 0..g_n {
            if g > 0 {
                inputs.push(',');
            }
            inputs.push_str(&fmt_sid_value(res.evals_genes[e * g_n + g], o.genes[g].is_int));
        }
        // remaining base-only keys, sorted by name: dir, poz, qty_atr_period, risk_dollars
        inputs.push(',');
        inputs.push_str(&fmt_sid_value(dir as f64, true));
        inputs.push(',');
        inputs.push_str(&fmt_sid_value(o.base_poz as f64, true));
        inputs.push(',');
        inputs.push_str(&fmt_sid_value(o.base_qty_atr_period as f64, true));
        inputs.push(',');
        inputs.push_str(&fmt_sid_value(o.base_risk_dollars, false));
        tr.names.push(format!("{}_{}_{}_{}_{}_{}", f.symbol, STRATEGY_TOKEN, f.session, f.barsize, inputs, slipfmt));
    }
    for g in 0..res.prog_best.len() {
        tr.progress.push(ProgressRow {
            generation: g as i64,
            best: res.prog_best[g],
            best_ever: res.prog_best_ever[g],
            avg: res.prog_avg_feasible[g],
            invalid: res.prog_invalid[g],
            top_pct: o.progress_top_pct,
            top_mean_fit: res.prog_top_mean_fitness[g],
            top_mean_test: res.prog_top_mean_test_sharpe[g],
            top_count: res.prog_top_count[g],
            accepted: res.prog_accepted[g],
            eval_count: res.prog_eval_count[g],
            elapsed: res.prog_elapsed[g],
        });
    }
    Ok(())
}

// ----- the merged panel ----------------------------------------------------------------------------------
/// Maps a task's own calendar onto the rows of a wider calendar, as contiguous runs (src, dst, len).
/// `None` when one of the task's days is missing from that calendar.
fn row_runs(task_days: &[i64], calendar: &[i64]) -> Option<Vec<(usize, usize, usize)>> {
    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    let mut j = 0usize;
    for (k, &dk) in task_days.iter().enumerate() {
        while j < calendar.len() && calendar[j] < dk {
            j += 1;
        }
        if j >= calendar.len() || calendar[j] != dk {
            return None;
        }
        match runs.last_mut() {
            Some((s, d, len)) if *s + *len == k && *d + *len == j => *len += 1,
            _ => runs.push((k, j, 1)),
        }
    }
    Some(runs)
}

/// Spreads compact task values (`n_cols` x `n_days`, column-major) over `rows` calendar rows; days the
/// task does not have stay 0.0 (the original's `fillna(0)`).
fn scatter_block(values: Vec<f32>, n_cols: usize, n_days: usize, rows: usize, runs: &[(usize, usize, usize)]) -> Vec<f32> {
    if n_days == rows && runs.len() == 1 && runs[0] == (0, 0, rows) {
        return values; // same calendar: the task block is the panel block
    }
    let mut data = vec![0f32; n_cols * rows];
    for c in 0..n_cols {
        let src = &values[c * n_days..(c + 1) * n_days];
        let dst = &mut data[c * rows..(c + 1) * rows];
        for &(s, d, len) in runs {
            dst[d..d + len].copy_from_slice(&src[s..s + len]);
        }
    }
    data
}

/// The merged daily-PnL panel: float32, one column per accepted strategy, one row per calendar day.
///
/// The columns live in *blocks* (one per optimization task, each a column-major matrix with `rows`
/// rows).  When the optimizer has just produced the blocks they are used in place; a panel read from a
/// `.npy` file is a single block.  `col_ref` lists the columns in panel order.
#[derive(Default)]
pub struct Panel {
    blocks: Vec<Vec<f32>>,
    /// panel column -> (block, column inside the block)
    col_ref: Vec<(u32, u32)>,
    pub rows: usize,
    pub names: Vec<String>,
    pub days: Vec<i64>,
}

impl Panel {
    /// A panel held as one column-major matrix.
    pub fn from_matrix(data: Vec<f32>, rows: usize, cols: usize, names: Vec<String>, days: Vec<i64>) -> Panel {
        Panel { blocks: vec![data], col_ref: (0..cols as u32).map(|c| (0, c)).collect(), rows, names, days }
    }

    pub fn cols(&self) -> usize {
        self.col_ref.len()
    }

    /// One full-length slice per column, in panel order.
    pub fn columns(&self) -> Vec<&[f32]> {
        let rows = self.rows;
        self.col_ref.iter().map(|&(b, c)| &self.blocks[b as usize][c as usize * rows..(c as usize + 1) * rows]).collect()
    }

    /// The values in `.npy` (column-major) order as a short list of byte slices: neighbouring columns of a
    /// block are returned as one slice.
    pub fn byte_parts(&self) -> Vec<&[u8]> {
        let rows = self.rows;
        let mut parts: Vec<&[u8]> = Vec::new();
        let mut i = 0;
        while i < self.col_ref.len() {
            let (b, c0) = self.col_ref[i];
            let mut j = i + 1;
            while j < self.col_ref.len() && self.col_ref[j] == (b, c0 + (j - i) as u32) {
                j += 1;
            }
            let slice = &self.blocks[b as usize][c0 as usize * rows..(c0 as usize + (j - i)) * rows];
            if !slice.is_empty() {
                parts.push(f32_as_bytes(slice));
            }
            i = j;
        }
        parts
    }

    pub fn npy_header(&self) -> Vec<u8> {
        npy_header_f32_fortran(self.rows as i64, self.cols() as i64)
    }

    /// Size of the `.npy` file this panel is stored as.
    pub fn npy_len(&self) -> u64 {
        self.npy_header().len() as u64 + (self.rows as u64) * (self.cols() as u64) * 4
    }

    pub fn write_npy(&self, path: &Path) -> Result<(), String> {
        let mut f = File::create(path).map_err(|_| format!("cannot write {}", path_str(path)))?;
        let werr = |_| format!("short write {}", path_str(path));
        f.write_all(&self.npy_header()).map_err(werr)?;
        for part in self.byte_parts() {
            f.write_all(part).map_err(werr)?;
        }
        Ok(())
    }
}

// ----- one symbol: all requested directions -----------------------------------------------------------
/// A finished task kept in memory: its header (without the values) and its block of the panel.
struct Retained {
    head: TaskResult,
    /// head.names.len() x calendar rows, column-major
    block: Vec<f32>,
}

/// Where finished tasks are collected when the panel is assembled in memory (the `run` command).
struct RetainCtx<'a> {
    /// every day any symbol trades on, ascending (a superset of the final panel index)
    calendar: &'a [i64],
    /// slot = direction rank * number of files + file position
    slots: &'a Mutex<Vec<Option<Retained>>>,
    /// requested directions, ascending and distinct
    dirs_sorted: &'a [i32],
    /// set when a task could not be placed on the calendar: the caller then merges from the task files
    failed: &'a AtomicBool,
}

pub fn run_symbol(o: &Options, f: &SymbolFile, slip: &SlipMap, print_mu: &Mutex<()>, n_files: usize) -> Result<(), String> {
    run_symbol_impl(o, f, slip, print_mu, n_files, None)
}

fn run_symbol_impl(o: &Options, f: &SymbolFile, slip: &SlipMap, print_mu: &Mutex<()>, n_files: usize, retain: Option<&RetainCtx>) -> Result<(), String> {
    // skip when every direction is already on disk
    let all_done = o.resume && o.dirs.iter().all(|&d| task_path(o, d, f).exists());
    if all_done {
        let _g = print_mu.lock().unwrap();
        println!("[{}/{}] {}: resumed from existing task files", f.index, n_files, f.name);
        return Ok(());
    }
    let t_load = Instant::now();
    let mut loaded = load_symbol(o, f);
    let load_sec = t_load.elapsed().as_secs_f64();
    let mut load_error = String::new();
    let mut header_symbol = String::new();
    let mut cache: Option<SymbolCache> = None;
    match &mut loaded {
        Ok(l) => {
            header_symbol = l.daily.header.symbol.clone();
            let (tick, bpv) = (l.daily.header.tick_size, l.daily.header.big_point_value);
            if !(tick > 0.0) {
                load_error = format!("Invalid tick_size in data metadata: {}", f.name);
            }
            if !(bpv > 0.0) {
                load_error = format!("Invalid big_point_value in data metadata: {}", f.name);
            }
            if load_error.is_empty() {
                // everything that does not depend on the chromosome is computed once per symbol
                cache = Some(SymbolCache::new(&l.dataset()));
                // the cache now knows each day's minute window; the 8 bytes per minute bar of timestamps
                // are no longer needed by the optimizer
                l.minute.ts = Vec::new();
            }
        }
        Err(e) => load_error = e.clone(),
    }
    let ds = match &loaded {
        Ok(l) => {
            let mut ds = l.dataset();
            ds.has_minute = l.lookinsidebar && !l.minute.open.is_empty();
            ds
        }
        Err(_) => Dataset::default(),
    };

    let mut cost = o.cost_per_contract;
    if let Some(c) = resolve_cost(&header_symbol, slip) {
        cost = c;
    }
    let es = engine_settings(o, cost);
    if std::env::var_os("DUALMA_PROFILE").is_some() {
        eprintln!("  [load] {:<44} read+parse {:.2}s, total incl. cache {:.2}s, minute bars {}", f.name, load_sec, t_load.elapsed().as_secs_f64(), ds.mopen.len());
    }

    for &dir in &o.dirs {
        let mut tr = TaskResult {
            dir,
            file_index: f.index,
            dat: f.name.clone(),
            dat_path: path_str(&f.path),
            symbol: f.symbol.clone(),
            strategy: STRATEGY_TOKEN.to_string(),
            session: f.session.clone(),
            barsize: f.barsize.clone(),
            ..TaskResult::default()
        };
        let t0 = Instant::now();
        let outcome = match &cache {
            Some(cache) => optimize_direction(o, f, dir, &ds, cache, &es, &mut tr),
            None => Err(load_error.clone()),
        };
        if let Err(e) = outcome {
            tr.error = e;
            tr.evaluated = 0;
            tr.names.clear();
            tr.values.clear();
            tr.days.clear();
            tr.progress.clear();
        }
        tr.seconds = t0.elapsed().as_secs_f64();
        let tp = task_path(o, dir, f);
        if let Some(parent) = tp.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("cannot create {}: {}", path_str(parent), e))?;
        }
        let t_write = Instant::now();
        write_task(&path_str(&tp), &tr)?;
        if std::env::var_os("DUALMA_PROFILE").is_some() {
            eprintln!("  [task] {:<44} dir={} ga {:.2}s, write {:.2}s ({:.1} MB)", f.name, dir, tr.seconds, t_write.elapsed().as_secs_f64(), tr.values.len() as f64 * 4e-6);
        }
        {
            let _g = print_mu.lock().unwrap();
            if tr.error.is_empty() {
                println!("[{}/{}] {:<44} dir={}  evaluated={:<6} kept={:<6} {:.1}s", f.index, n_files, f.name, dir, tr.evaluated, tr.names.len(), tr.seconds);
            } else {
                println!("[{}/{}] {:<44} dir={}  ERROR: {}", f.index, n_files, f.name, dir, tr.error);
            }
            let _ = std::io::stdout().flush();
        }
        if let Some(rc) = retain {
            // keep the block in its final layout, so the merge does not have to read the task file back
            let values = std::mem::take(&mut tr.values);
            match row_runs(&tr.days, rc.calendar) {
                Some(runs) => {
                    let block = scatter_block(values, tr.names.len(), tr.days.len(), rc.calendar.len(), &runs);
                    if let Some(rank) = rc.dirs_sorted.iter().position(|&d| d == dir) {
                        rc.slots.lock().unwrap()[rank * n_files + (f.index as usize - 1)] = Some(Retained { head: tr, block });
                    }
                }
                None => rc.failed.store(true, Ordering::Relaxed),
            }
        }
    }
    Ok(())
}

// ----- final merge: panel (.npy), summary and progress CSVs -------------------------------------------
#[derive(Default)]
pub struct MergeInfo {
    pub rows: i64,
    pub cols: i64,
    pub errors: i32,
    /// parallel symbol phase / panel merge
    pub tasks_sec: f64,
    pub merge_sec: f64,
    /// the merged panel when it was assembled in memory (the review then needs no file)
    pub panel: Option<Panel>,
    /// true when the panel has not been written as `.npy` yet because it is going to be archived
    /// straight from memory after the review
    pub npy_deferred: bool,
}

/// Task files in the original order: direction ascending, then file order.
fn task_paths(o: &Options, files: &[SymbolFile]) -> Vec<String> {
    let mut dirs = o.dirs.clone();
    dirs.sort_unstable();
    let mut paths: Vec<String> = Vec::with_capacity(dirs.len() * files.len());
    for &d in &dirs {
        for f in files {
            paths.push(path_str(&task_path(o, d, f)));
        }
    }
    paths
}

/// What the panel looks like, derived from the task headers alone.
struct Layout {
    /// union of the tasks' days = the panel index
    days: Vec<i64>,
    /// per task: its columns that survive, in order (duplicate column names: the last occurrence wins)
    kept_of_task: Vec<Vec<usize>>,
    /// panel column names
    names: Vec<String>,
}

fn layout(heads: &[TaskResult]) -> Layout {
    let mut union_days: BTreeSet<i64> = BTreeSet::new();
    for h in heads {
        union_days.extend(h.days.iter().copied());
    }
    let mut last_pos: HashMap<&str, usize> = HashMap::new(); // name -> global column ordinal
    let mut ord = 0usize;
    for h in heads {
        for n in &h.names {
            last_pos.insert(n.as_str(), ord);
            ord += 1;
        }
    }
    let mut kept_of_task: Vec<Vec<usize>> = Vec::with_capacity(heads.len());
    let mut names: Vec<String> = Vec::with_capacity(last_pos.len());
    ord = 0;
    for h in heads {
        let mut kept = Vec::with_capacity(h.names.len());
        for (c, n) in h.names.iter().enumerate() {
            if last_pos[n.as_str()] == ord {
                kept.push(c);
                names.push(n.clone());
            }
            ord += 1;
        }
        kept_of_task.push(kept);
    }
    Layout { days: union_days.into_iter().collect(), kept_of_task, names }
}

/// Column list, date index, run summary and GA progress table.  Returns the number of failed tasks.
fn write_tables(run: &Path, heads: &[TaskResult], lay: &Layout) -> Result<i32, String> {
    {
        let mut text = String::with_capacity(lay.names.iter().map(|n| n.len() + 1).sum());
        for n in &lay.names {
            text.push_str(n);
            text.push('\n');
        }
        write_text(&run.join("all_symbols_daily_pnl_columns.txt"), &text)?;
    }
    {
        let mut text = String::with_capacity(5 + lay.days.len() * 11);
        text.push_str("date\n");
        for &d in &lay.days {
            text.push_str(&iso_date(d));
            text.push('\n');
        }
        write_text(&run.join("all_symbols_daily_pnl_index.csv"), &text)?;
    }
    // all_symbols_run_summary.csv  (dat,evaluated,kept,sid_cols,error,dir_run) and global_progress.csv
    let mut errors = 0;
    let mut sum = String::from("dat,evaluated,kept,sid_cols,error,dir_run\n");
    let mut prog = String::from(
        "generation,best_fitness,best_fitness_ever,avg_fitness,avg_fitness_feasible_only,invalid_count,top_percentile,\
         top_percentile_mean_fitness,top_percentile_mean_train_sharpe,top_percentile_mean_test_sharpe,top_percentile_count,\
         accepted_sid_count,eval_count,elapsed_sec,symbol,strategy,session,barsize,dat_path,dir_run\n",
    );
    for t in heads {
        sum.push_str(&format!("{},{},{},{},{},{}\n", csv_field(&t.dat), t.evaluated, t.names.len(), t.names.len(), csv_field(&t.error), t.dir));
        if !t.error.is_empty() {
            errors += 1;
        }
        for p in &t.progress {
            prog.push_str(&format!(
                "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n",
                p.generation,
                py_repr(p.best),
                py_repr(p.best_ever),
                py_repr(p.avg),
                py_repr(p.avg),
                p.invalid,
                py_repr(p.top_pct),
                py_repr(p.top_mean_fit),
                py_repr(p.top_mean_fit),
                py_repr(p.top_mean_test),
                p.top_count,
                p.accepted,
                p.eval_count,
                py_repr(p.elapsed),
                csv_field(&t.symbol),
                t.strategy,
                t.session,
                t.barsize,
                csv_field(&t.dat_path),
                t.dir
            ));
        }
    }
    write_text(&run.join("all_symbols_run_summary.csv"), &sum)?;
    write_text(&run.join("global_progress.csv"), &prog)?;
    Ok(errors)
}

/// Merge from the task files, one task at a time, streaming the panel to disk (low memory: one task's
/// values plus one column).  Used by `optimize` and whenever the in-memory path is not available.
pub fn merge_outputs(o: &Options, files: &[SymbolFile], run_dir: &str) -> Result<MergeInfo, String> {
    let paths = task_paths(o, files);
    // pass 1: headers only (names, days, progress) - cheap, and enough to lay out the whole panel
    let mut heads: Vec<TaskResult> = Vec::with_capacity(paths.len());
    for p in &paths {
        if !Path::new(p).exists() {
            return Err(format!("missing task file {}", p));
        }
        heads.push(read_task(p, true)?);
    }
    let lay = layout(&heads);
    let rows = lay.days.len();
    let run = Path::new(run_dir);

    // pass 2: streaming write of the Fortran-ordered .npy (columns are contiguous)
    {
        let npy = run.join("all_symbols_daily_pnl.npy");
        let f = File::create(&npy).map_err(|_| format!("cannot write {}", path_str(&npy)))?;
        let mut w = BufWriter::with_capacity(8 << 20, f);
        let werr = |_| format!("short write {}", path_str(&npy));
        w.write_all(&npy_header_f32_fortran(rows as i64, lay.names.len() as i64)).map_err(werr)?;
        let mut col = vec![0f32; rows];
        for (t, h) in heads.iter().enumerate() {
            let kept = &lay.kept_of_task[t];
            if kept.is_empty() || rows == 0 {
                continue;
            }
            let full = read_task(&paths[t], false)?;
            let nd = h.days.len();
            let runs = row_runs(&h.days, &lay.days).ok_or_else(|| format!("inconsistent task file {}", paths[t]))?;
            let same_calendar = nd == rows;
            for &c in kept {
                let src = &full.values[c * nd..(c + 1) * nd];
                if same_calendar {
                    w.write_all(f32_as_bytes(src)).map_err(werr)?;
                } else {
                    col.iter_mut().for_each(|v| *v = 0.0);
                    for &(s, d, len) in &runs {
                        col[d..d + len].copy_from_slice(&src[s..s + len]);
                    }
                    w.write_all(f32_as_bytes(&col)).map_err(werr)?;
                }
            }
        }
        w.flush().map_err(werr)?;
    }
    let errors = write_tables(run, &heads, &lay)?;
    Ok(MergeInfo { rows: rows as i64, cols: lay.names.len() as i64, errors, ..MergeInfo::default() })
}

/// Merge from the blocks the workers kept in memory (tasks that were resumed are read from their files).
/// The blocks become the panel as they are - nothing is copied and nothing is read back.
///
/// `defer_npy_min_mb`: when set and the panel is at least that large, the `.npy` file is not written here;
/// the caller archives the panel straight from memory after the review.
/// Returns `None` when a task does not fit the calendar the blocks were laid out on (the caller then uses
/// the streaming merge).
fn merge_retained(
    o: &Options,
    files: &[SymbolFile],
    run_dir: &str,
    slots: Vec<Option<Retained>>,
    calendar: Vec<i64>,
    defer_npy_min_mb: Option<f64>,
) -> Result<Option<MergeInfo>, String> {
    let paths = task_paths(o, files);
    let cal_rows = calendar.len();
    let mut heads: Vec<TaskResult> = Vec::with_capacity(paths.len());
    let mut blocks: Vec<Vec<f32>> = Vec::with_capacity(paths.len());
    for (slot, p) in slots.into_iter().zip(&paths) {
        match slot {
            Some(r) => {
                heads.push(r.head);
                blocks.push(r.block);
            }
            None => {
                // resumed from an earlier run: the values come from the task file
                if !Path::new(p).exists() {
                    return Err(format!("missing task file {}", p));
                }
                let mut t = read_task(p, false)?;
                let Some(runs) = row_runs(&t.days, &calendar) else { return Ok(None) };
                let values = std::mem::take(&mut t.values);
                blocks.push(scatter_block(values, t.names.len(), t.days.len(), cal_rows, &runs));
                heads.push(t);
            }
        }
    }
    let lay = layout(&heads);
    let rows = lay.days.len();
    if rows != cal_rows {
        // some days of the calendar belong only to symbols without a single accepted strategy: the panel
        // index does not contain them, so those rows are removed
        let runs = row_runs(&lay.days, &calendar).expect("task days are on the calendar");
        for (block, h) in blocks.iter_mut().zip(&heads) {
            let nc = h.names.len();
            let mut compact = vec![0f32; nc * rows];
            for c in 0..nc {
                for &(new_r, old_r, len) in &runs {
                    compact[c * rows + new_r..c * rows + new_r + len].copy_from_slice(&block[c * cal_rows + old_r..c * cal_rows + old_r + len]);
                }
            }
            *block = compact;
        }
    }
    let mut col_ref: Vec<(u32, u32)> = Vec::with_capacity(lay.names.len());
    for (t, kept) in lay.kept_of_task.iter().enumerate() {
        col_ref.extend(kept.iter().map(|&c| (t as u32, c as u32)));
    }
    let run = Path::new(run_dir);
    let errors = write_tables(run, &heads, &lay)?;
    let panel = Panel { blocks, col_ref, rows, names: lay.names, days: lay.days };
    let npy = run.join("all_symbols_daily_pnl.npy");
    let size_mb = panel.npy_len() as f64 / (1024.0 * 1024.0);
    let npy_deferred = matches!(defer_npy_min_mb, Some(min) if size_mb >= min);
    if npy_deferred {
        let _ = fs::remove_file(&npy); // a file left by an earlier run would not belong to this panel
    } else {
        panel.write_npy(&npy)?;
    }
    Ok(Some(MergeInfo { rows: rows as i64, cols: panel.cols() as i64, errors, panel: Some(panel), npy_deferred, ..MergeInfo::default() }))
}

// ----- review: load the panel, run walk-forward, write CSVs ----------------------------------------------
/// Incremental parser for a float32 / fortran-order .npy stream: feed it bytes in order.
struct NpyStream {
    what: String,
    head: Vec<u8>,
    data: Vec<f32>,
    rows: usize,
    cols: usize,
    filled: usize, // bytes of `data` written so far
    ready: bool,
    error: Option<String>,
}

impl NpyStream {
    fn new(what: &str) -> Self {
        NpyStream { what: what.to_string(), head: Vec::new(), data: Vec::new(), rows: 0, cols: 0, filled: 0, ready: false, error: None }
    }

    fn parse_header(header: &str, what: &str) -> Result<(usize, usize), String> {
        if !header.contains("'<f4'") || !header.contains("True") {
            return Err(format!("unsupported npy layout (need float32, fortran_order) in {}", what));
        }
        let shape = || -> Option<(usize, usize)> {
            let sp = header.find("'shape': (")?;
            let rest = &header[sp + 10..];
            let end = rest.find(')')?;
            let mut it = rest[..end].split(',').map(|p| p.trim()).filter(|p| !p.is_empty());
            Some((it.next()?.parse::<usize>().ok()?, it.next()?.parse::<usize>().ok()?))
        };
        shape().ok_or_else(|| format!("cannot parse npy shape in {}", what))
    }

    fn feed(&mut self, mut p: &[u8]) {
        if self.error.is_some() {
            return;
        }
        if !self.ready {
            // magic (6) + version (2) + header length (2) + header
            loop {
                let need = if self.head.len() < 10 { 10 } else { 10 + u16::from_le_bytes([self.head[8], self.head[9]]) as usize };
                if self.head.len() >= 10 && self.head.len() == need {
                    break; // header complete
                }
                if p.is_empty() {
                    return; // header still incomplete
                }
                let take = (need - self.head.len()).min(p.len());
                self.head.extend_from_slice(&p[..take]);
                p = &p[take..];
            }
            match Self::parse_header(&String::from_utf8_lossy(&self.head[10..]), &self.what) {
                Ok((r, c)) => {
                    self.rows = r;
                    self.cols = c;
                    self.data = vec![0f32; r * c];
                    self.ready = true;
                }
                Err(e) => {
                    self.error = Some(e);
                    return;
                }
            }
        }
        let dst = f32_as_bytes_mut(&mut self.data);
        let take = (dst.len() - self.filled).min(p.len());
        dst[self.filled..self.filled + take].copy_from_slice(&p[..take]);
        self.filled += take;
    }

    fn finish(self) -> Result<(Vec<f32>, usize, usize), String> {
        if let Some(e) = self.error {
            return Err(e);
        }
        if !self.ready || self.filled != self.rows * self.cols * 4 {
            return Err(format!("short npy {}", self.what));
        }
        Ok((self.data, self.rows, self.cols))
    }
}

pub fn read_npy_f32_fortran(path: &str) -> Result<(Vec<f32>, usize, usize), String> {
    let mut f = File::open(path).map_err(|_| format!("cannot open {}", path))?;
    let mut pre = [0u8; 10];
    f.read_exact(&mut pre).map_err(|_| format!("short npy {}", path))?;
    let hl = u16::from_le_bytes([pre[8], pre[9]]) as usize;
    let mut hb = vec![0u8; hl];
    f.read_exact(&mut hb).map_err(|_| format!("short npy {}", path))?;
    let (rows, cols) = NpyStream::parse_header(&String::from_utf8_lossy(&hb), path)?;
    let mut data = vec![0f32; rows * cols];
    f.read_exact(f32_as_bytes_mut(&mut data)).map_err(|_| format!("short npy {}", path))?;
    Ok((data, rows, cols))
}

/// Extracts the first (only) entry of a zip archive to `dest`.
pub fn unzip_first_entry(zip_path: &str, dest: &str) -> Result<(), String> {
    let entries = zip::list_entries(zip_path)?;
    let first = entries.first().ok_or_else(|| format!("empty archive: {}", zip_path))?;
    let f = File::create(dest).map_err(|_| format!("cannot write {}", dest))?;
    let mut out = BufWriter::with_capacity(1 << 20, f);
    let mut werr = false;
    zip::extract_entry(zip_path, first, |p| {
        if out.write_all(p).is_err() {
            werr = true;
        }
    })?;
    if werr || out.flush().is_err() {
        return Err(format!("cannot write {}", dest));
    }
    Ok(())
}

/// Loads the merged panel of an existing run directory (transparently from the .zip archive, which is
/// decompressed straight into memory - no temporary copy on disk).
pub fn load_panel(o: &Options, run_dir: &str) -> Result<Panel, String> {
    let run = Path::new(run_dir);
    let npy = run.join("all_symbols_daily_pnl.npy");
    let npy_s = path_str(&npy);
    let z = format!("{}.zip", npy_s);
    let (data, rows, cols) = if !npy.exists() && Path::new(&z).exists() {
        if !o.quiet {
            println!("panel is archived: reading {}", z);
        }
        let entries = zip::list_entries(&z)?;
        let first = entries.first().ok_or_else(|| format!("empty archive: {}", z))?;
        let mut st = NpyStream::new(&z);
        zip::extract_entry(&z, first, |p| st.feed(p))?;
        st.finish()?
    } else {
        read_npy_f32_fortran(&npy_s)?
    };
    let names: Vec<String> = match fs::read_to_string(run.join("all_symbols_daily_pnl_columns.txt")) {
        Ok(t) => t.lines().map(|l| l.to_string()).collect(),
        Err(_) => Vec::new(),
    };
    let mut days: Vec<i64> = Vec::new();
    if let Ok(t) = fs::read_to_string(run.join("all_symbols_daily_pnl_index.csv")) {
        for line in t.lines().skip(1) {
            if !line.is_empty() {
                days.push(parse_date_ns(line)?);
            }
        }
    }
    if names.len() != cols || days.len() != rows {
        return Err("panel metadata does not match the .npy shape".to_string());
    }
    Ok(Panel::from_matrix(data, rows, cols, names, days))
}

/// Walk-forward portfolio review of a merged panel; writes the two walk-forward CSV files.
pub fn run_review(o: &Options, run_dir: &str, panel: &Panel) -> Result<(), String> {
    if panel.names.len() != panel.cols() || panel.days.len() != panel.rows {
        return Err("panel metadata does not match the .npy shape".to_string());
    }
    if panel.cols() == 0 {
        return Err("no strategy survived the filters (min_train_trades and positive in-sample PnL), so there is nothing to \
                    review. Typical reasons: transaction costs make every candidate unprofitable, or min_train_trades is too \
                    high for this data."
            .to_string());
    }
    if !o.quiet {
        println!("Loaded panel: rows={} cols={}", panel.rows, panel.cols());
    }

    let wc = WalkForwardConfig {
        sizes: o.portfolio_sizes.clone(),
        days_wf: o.days_wf,
        oos_start_ns: parse_date_ns(&o.oos_start)?,
        start_date_ns: parse_date_ns(&o.review_start_date)?,
        is_years_back: o.is_years_back,
        threads: o.review_threads.max(1) as usize,
        verbose: !o.quiet,
    };
    let columns = panel.columns();
    let wf = run_walk_forward(&columns, &panel.days, &panel.names, &wc)?;
    if wf.sizes.is_empty() {
        return Err("Walk-forward output is empty.".to_string());
    }

    let run = Path::new(run_dir);
    {
        let mut out = String::with_capacity(wf.days.len() * (12 + wf.sizes.len() * 12));
        for s in &wf.sizes {
            out.push_str(&format!(",wf_portfolio_{}", s));
        }
        out.push('\n');
        for (r, &day) in wf.days.iter().enumerate() {
            out.push_str(&iso_date(day));
            for series in &wf.series {
                out.push(',');
                out.push_str(&py_repr_f32(series[r]));
            }
            out.push('\n');
        }
        write_text(&run.join("walk_forward_portfolios.csv"), &out)?;
    }
    {
        let mut out = String::from("portfolio_size,rows,total_pnl,is_pnl,oos_pnl,is_sharpe,oos_sharpe\n");
        for r in review_summary(&wf, parse_date_ns(&o.train_end)?) {
            out.push_str(&format!(
                "{},{},{},{},{},{},{}\n",
                r.portfolio_size,
                r.rows,
                py_repr(r.total_pnl),
                py_repr(r.is_pnl),
                py_repr(r.oos_pnl),
                py_repr(r.is_sharpe),
                py_repr(r.oos_sharpe)
            ));
        }
        write_text(&run.join("walk_forward_portfolios_summary.csv"), &out)?;
    }
    Ok(())
}

// ----- run configuration signature (read by the notebooks, same file name as the original) -------------
fn json_escape(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' | '\\' => {
                o.push('\\');
                o.push(c);
            }
            '\n' => o.push_str("\\n"),
            _ => o.push(c),
        }
    }
    o
}

pub fn write_run_config_json(o: &Options, n_symbols: usize, run_dir: &str) -> Result<(), String> {
    let mut f = String::new();
    f.push_str("{\n  \"engine\": \"dualma (Rust)\",\n  \"strategy\": \"dual_ma_cross\",\n");
    f.push_str(&format!(
        "  \"base_params\": {{\"poz\": {}, \"qty_atr_period\": {}, \"risk_dollars\": {}}},\n  \"param_specs_wo_dir\": [",
        o.base_poz,
        o.base_qty_atr_period,
        py_repr(o.base_risk_dollars)
    ));
    for (i, g) in o.genes.iter().enumerate() {
        f.push_str(&format!(
            "{}{{\"name\": \"{}\", \"lower\": {}, \"upper\": {}, \"kind\": \"{}\"",
            if i > 0 { ", " } else { "" },
            g.name,
            py_repr(g.lower),
            py_repr(g.upper),
            if g.is_int { "int" } else { "float" }
        ));
        if g.decimals >= 0 {
            f.push_str(&format!(", \"decimals\": {}", g.decimals));
        }
        f.push('}');
    }
    f.push_str("],\n  \"dir_values\": [");
    f.push_str(&o.dirs.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(", "));
    f.push_str(&format!("],\n  \"data_dir\": \"{}\",\n  \"pattern\": \"{}\",\n", json_escape(&o.data_dir), json_escape(&o.pattern)));
    f.push_str(&format!(
        "  \"oos_start\": \"{}\",\n  \"population_size\": {},\n  \"generations\": {},\n  \"seed\": {},\n  \"crossover_rate\": {},\n  \"mutation_rate\": {},\n  \"min_train_trades\": {},\n  \"fitness_metric\": \"{}\",\n  \"margin_per_contract\": {},\n  \"use_lookinsidebar\": {},\n  \"lookinsidebar_minute_data_dir\": \"{}\",\n  \"slippage_xlsx\": \"{}\",\n  \"slippage_csv\": \"{}\",\n  \"cost_per_contract\": {},\n  \"expected_symbols_per_dir\": {}\n}}\n",
        o.train_end,
        o.population_size,
        o.generations,
        o.seed,
        py_repr(o.crossover_rate),
        py_repr(o.mutation_rate),
        o.min_train_trades,
        o.fitness_metric,
        py_repr(o.margin_per_contract),
        if o.lookinsidebar { "true" } else { "false" },
        json_escape(&o.minute_dir),
        json_escape(&o.slippage_xlsx),
        json_escape(&o.slippage_csv),
        py_repr(o.cost_per_contract),
        n_symbols
    ));
    write_text(&Path::new(run_dir).join("dir_split_run_config.json"), &f)
}

// ----- notebook generation (original: _create_final_overview_notebook / _create_typical_strategy_charts_notebook)
const NOTEBOOKS: [&str; 2] = ["post_optimization_overview.ipynb", "typical_strategy_pnl_charts.ipynb"];

pub fn find_notebook_dir(o: &Options) -> Option<PathBuf> {
    let mut cand: Vec<PathBuf> = Vec::new();
    if !o.notebook_dir.is_empty() {
        cand.push(PathBuf::from(&o.notebook_dir));
    }
    if !o.exe_dir.is_empty() {
        // <project>/target/release/dualma.exe -> <project>/notebooks, then the folder that contains the project
        let exe = Path::new(&o.exe_dir);
        cand.push(exe.join("..").join("notebooks"));
        cand.push(exe.join("..").join("..").join("notebooks"));
        cand.push(exe.join("..").join("..").join("..").join("notebooks"));
    }
    cand.push(PathBuf::from("notebooks"));
    cand.push(Path::new("..").join("notebooks"));
    cand.push(Path::new("dual_ma_rust").join("notebooks"));
    cand.into_iter().find(|c| c.join(NOTEBOOKS[0]).exists())
}

pub fn write_notebooks(o: &Options, n_symbols: usize, run_dir: &str) -> Vec<String> {
    let mut written = Vec::new();
    let Some(dir) = find_notebook_dir(o) else { return written };
    let dirs_text = format!("[{}]", o.dirs.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(", "));
    for name in NOTEBOOKS {
        let src = dir.join(name);
        let Ok(bytes) = fs::read(&src) else { continue };
        let text = String::from_utf8_lossy(&bytes)
            .replace("REPLACE_WITH_RUN_FOLDER_NAME", &o.run_name)
            .replace("__EXPECTED_SYMBOLS_PER_DIR__", &n_symbols.to_string())
            .replace("__DIR_VALUES__", &dirs_text);
        let dst = Path::new(run_dir).join(name);
        if fs::write(&dst, text.as_bytes()).is_ok() {
            written.push(path_str(&dst));
        }
    }
    written
}

// ----- archiving (original: _archive_pickle) -------------------------------------------------------------
/// Returns (archived?, message).  Zips `path` next to itself as <name>.zip, verifies size and CRC by fully
/// decompressing the archive, then removes the original.
pub fn archive_file(path: &Path, min_size_mb: f64) -> Result<(bool, String), String> {
    if !path.exists() {
        return Ok((false, "missing".to_string()));
    }
    let src_len = fs::metadata(path).map_err(|e| e.to_string())?.len();
    let size_mb = src_len as f64 / (1024.0 * 1024.0);
    if size_mb < min_size_mb {
        return Ok((false, format!("small({:.1}MB)", size_mb)));
    }
    let src = path_str(path);
    let zip_path = format!("{}.zip", src);
    let tmp = format!("{}.zip.tmp", src);
    let _ = fs::remove_file(&tmp);
    let entry_name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    zip::write_zip_single(&tmp, &entry_name, &src)?;
    // verify: central directory sizes + full CRC check of the compressed stream
    let entries = zip::list_entries(&tmp)?;
    if entries.len() != 1 || entries[0].usize_ != src_len {
        let _ = fs::remove_file(&tmp);
        return Ok((false, "archive verify failed: size mismatch".to_string()));
    }
    let mut n = 0u64;
    let verified = zip::extract_entry(&tmp, &entries[0], |p| n += p.len() as u64);
    if verified.is_err() || n != src_len {
        let _ = fs::remove_file(&tmp);
        return Ok((false, "archive verify failed".to_string()));
    }
    let _ = fs::remove_file(&zip_path);
    fs::rename(&tmp, &zip_path).map_err(|e| format!("cannot rename {} -> {}: {}", tmp, zip_path, e))?;
    fs::remove_file(path).map_err(|e| format!("cannot remove {}: {}", src, e))?;
    let zmb = fs::metadata(&zip_path).map(|m| m.len()).unwrap_or(0) as f64 / (1024.0 * 1024.0);
    Ok((true, format!("archived({:.1}MB -> {:.1}MB)", size_mb, zmb)))
}

/// Archives a panel that is still in memory: compresses it on `threads` threads straight into
/// `<npy_path>.zip` (the same archive `archive_file` would produce from the `.npy` file, entry name and
/// content included), then verifies the archive by reading every piece back from disk.
/// If the archive cannot be verified the panel is written as a plain `.npy` instead, so nothing is lost.
pub fn archive_panel(panel: &Panel, npy_path: &Path, threads: usize) -> Result<(bool, String), String> {
    let src = path_str(npy_path);
    let zip_path = format!("{}.zip", src);
    let tmp = format!("{}.zip.tmp", src);
    let _ = fs::remove_file(&tmp);
    let entry_name = npy_path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let header = panel.npy_header();
    let mut parts: Vec<&[u8]> = vec![&header];
    parts.extend(panel.byte_parts());
    let size_mb = panel.npy_len() as f64 / (1024.0 * 1024.0);
    let written = pzip::write_zip_parallel(&tmp, &entry_name, &parts, threads).and_then(|layout| {
        if layout.usize_ != panel.npy_len() {
            return Err("archive verify failed: size mismatch".to_string());
        }
        pzip::verify_zip_parallel(&tmp, &layout, threads)
    });
    if let Err(e) = written {
        let _ = fs::remove_file(&tmp);
        panel.write_npy(npy_path)?;
        return Ok((false, if e.starts_with("archive verify failed") { e } else { format!("archive failed: {}", e) }));
    }
    let _ = fs::remove_file(&zip_path);
    fs::rename(&tmp, &zip_path).map_err(|e| format!("cannot rename {} -> {}: {}", tmp, zip_path, e))?;
    let _ = fs::remove_file(npy_path);
    let zmb = fs::metadata(&zip_path).map(|m| m.len()).unwrap_or(0) as f64 / (1024.0 * 1024.0);
    Ok((true, format!("archived({:.1}MB -> {:.1}MB)", size_mb, zmb)))
}

// ----- top-level: optimization over all symbols --------------------------------------------------------
/// Every day on which at least one of the symbols has a daily bar, ascending.  The panel index is the
/// union of the days of the symbols with accepted strategies - normally exactly this calendar.
fn trading_calendar(files: &[SymbolFile]) -> Vec<i64> {
    let mut days: BTreeSet<i64> = BTreeSet::new();
    for f in files {
        if let Ok(d) = read_dat(&path_str(&f.path)) {
            days.extend(d.ts.iter().map(|&t| t.div_euclid(crate::engine::DAY_NS) * crate::engine::DAY_NS));
        }
    }
    days.into_iter().collect()
}

/// Optimizes every symbol and direction, then merges the results.
///
/// `keep_panel` (the `run` command): the panel is assembled in memory from the blocks the workers produce
/// and returned in `MergeInfo::panel`, so the review that follows needs no file; when the panel is large
/// enough to be archived (`archive_after_review`), writing the raw `.npy` is skipped as well.
/// Without it (`optimize`) the merge streams from the task files and keeps the memory use small.
pub fn run_optimization(o: &Options, run_dir: &str, keep_panel: bool) -> Result<MergeInfo, String> {
    let t_start = Instant::now();
    let files = discover_files(o)?;
    fs::create_dir_all(run_dir).map_err(|e| format!("cannot create {}: {}", run_dir, e))?;
    let mut slip = SlipMap::new();
    if !o.slippage_xlsx.is_empty() {
        slip = xlsx::load_slippage_by_symbol(&o.slippage_xlsx)?;
        println!("slippage_xlsx: {} symbols read from {}", slip.len(), o.slippage_xlsx);
        if slip.is_empty() {
            println!(
                "WARNING: no symbols could be read from the workbook. Like the original reader, only symbols stored\n         \
                 as shared strings in column A and numbers in column B are understood (not inline strings)."
            );
        }
    }
    for (k, v) in load_slippage_csv(&o.slippage_csv)? {
        slip_set(&mut slip, &k, v); // csv overrides xlsx
    }
    if slip.is_empty() && o.cost_per_contract == 0.0 {
        println!(
            "WARNING: transaction costs are ZERO (no slippage_xlsx / slippage_csv and cost_per_contract = 0).\n         \
             Every fill is free, so all PnL, fitness values and portfolios are optimistic.\n         \
             Provide --slippage-xlsx <workbook>, --slippage-csv <symbol,cost per contract per fill> or\n         \
             --cost-per-contract <x>."
        );
    }
    write_run_config_json(o, files.len(), run_dir)?;

    let mut dirs_sorted = o.dirs.clone();
    dirs_sorted.sort_unstable();
    let distinct_dirs = dirs_sorted.windows(2).all(|w| w[0] != w[1]);
    let retain = keep_panel && distinct_dirs;
    let calendar: Vec<i64> = if retain { trading_calendar(&files) } else { Vec::new() };
    let slots: Mutex<Vec<Option<Retained>>> = Mutex::new((0..dirs_sorted.len() * files.len()).map(|_| None).collect());
    let failed = AtomicBool::new(false);
    let rc = RetainCtx { calendar: &calendar, slots: &slots, dirs_sorted: &dirs_sorted, failed: &failed };

    let print_mu = Mutex::new(());
    let next = AtomicUsize::new(0);
    let nt = (o.jobs.max(1) as usize).min(files.len());
    if !o.quiet {
        println!("symbols={} dirs={} jobs={} eval_threads={}", files.len(), o.dirs.len(), nt, o.eval_threads);
    }
    let worker = || -> Result<(), String> {
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= files.len() {
                return Ok(());
            }
            run_symbol_impl(o, &files[i], &slip, &print_mu, files.len(), if retain { Some(&rc) } else { None })?;
        }
    };
    if nt == 1 {
        worker()?;
    } else {
        let results: Vec<Result<(), String>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..nt).map(|_| scope.spawn(worker)).collect();
            handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("symbol worker panicked".to_string()))).collect()
        });
        for r in results {
            r?;
        }
    }
    let tasks_sec = t_start.elapsed().as_secs_f64();
    let t_merge = Instant::now();
    let mut merged: Option<MergeInfo> = None;
    if retain && !failed.load(Ordering::Relaxed) {
        let defer = if o.archive_after_review { Some(o.archive_min_size_mb) } else { None };
        merged = merge_retained(o, &files, run_dir, slots.into_inner().unwrap(), calendar, defer)?;
    }
    let mut mi = match merged {
        Some(mi) => mi,
        None => merge_outputs(o, &files, run_dir)?,
    };
    mi.tasks_sec = tasks_sec;
    mi.merge_sec = t_merge.elapsed().as_secs_f64();
    Ok(mi)
}

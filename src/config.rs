//! Run configuration: defaults mirror the "USER CONFIG" block of run_all_symbols_optimization_dir_split.py.
//! Sources, lowest to highest priority:  built-in defaults  <  --config file.ini  <  --key value options.

use crate::ga::GeneSpec;

#[derive(Clone, Debug)]
pub struct Options {
    // data
    pub data_dir: String,
    pub pattern: String,
    pub minute_dir: String,
    pub lookinsidebar: bool,
    /// optional filter: symbol tokens such as @ES (empty = all files)
    pub symbols: Vec<String>,
    /// 0 = no limit (first N files in sorted order)
    pub max_symbols: i32,
    // output
    pub output_root: String,
    pub run_name: String,
    pub resume: bool,
    // strategy search space (dir is handled by `dirs`)
    pub dirs: Vec<i32>,
    pub genes: Vec<GeneSpec>,
    pub base_poz: i64,
    pub base_qty_atr_period: i64,
    pub base_risk_dollars: f64,
    // GA
    pub population_size: i64,
    pub generations: i64,
    pub crossover_rate: f64,
    pub mutation_rate: f64,
    pub tournament_size: i64,
    pub elitism_count: i64,
    pub seed: u64,
    pub min_train_trades: i64,
    pub fitness_metric: String,
    pub margin_per_contract: f64,
    pub progress_top_pct: f64,
    pub train_end: String,
    pub invalid_fitness: f64,
    // execution model
    pub cost_per_contract: f64,
    /// optional "symbol,cost" lines
    pub slippage_csv: String,
    /// original-format workbook (first sheet: column A symbol, column B cost)
    pub slippage_xlsx: String,
    pub ignore_first_bars: i64,
    pub bar_path: String,
    pub validate_causality: bool,
    // parallelism
    /// symbols processed concurrently
    pub jobs: i32,
    /// threads evaluating one GA batch (keep 1 when jobs > 1)
    pub eval_threads: i32,
    // post review
    pub portfolio_sizes: Vec<i32>,
    pub days_wf: i32,
    pub review_start_date: String,
    /// default: train_end
    pub oos_start: String,
    pub is_years_back: i32,
    pub review_threads: i32,
    pub quiet: bool,
    // artifacts
    /// zip large artifacts after a successful review (original: ARCHIVE_AFTER_POST_REVIEW)
    pub archive_after_review: bool,
    /// original: ARCHIVE_MIN_SIZE_MB
    pub archive_min_size_mb: f64,
    /// copy the notebook templates into the run folder
    pub notebooks: bool,
    /// template folder (default: auto-detect next to the executable / project)
    pub notebook_dir: String,
    /// set by main(), used to locate templates
    pub exe_dir: String,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            data_dir: "data/1440min".into(),
            pattern: "*.dat".into(),
            minute_dir: "data/1min".into(),
            lookinsidebar: true,
            symbols: Vec::new(),
            max_symbols: 0,
            output_root: "outputs/rust_runs".into(),
            run_name: "run".into(),
            resume: true,
            dirs: vec![0, 1, 2],
            genes: Vec::new(),
            base_poz: -2,
            base_qty_atr_period: 50,
            base_risk_dollars: 10000.0,
            population_size: 500,
            generations: 6,
            crossover_rate: 0.8,
            mutation_rate: 0.1,
            tournament_size: 3,
            elitism_count: 3,
            seed: 77,
            min_train_trades: 20,
            fitness_metric: "return_on_account".into(),
            margin_per_contract: 0.0,
            progress_top_pct: 10.0,
            train_end: "2020-01-01".into(),
            invalid_fitness: -1e9,
            cost_per_contract: 0.0,
            slippage_csv: String::new(),
            slippage_xlsx: String::new(),
            ignore_first_bars: 300,
            bar_path: "ADAPTIVE_OPEN_DISTANCE".into(),
            validate_causality: true,
            jobs: 1,
            eval_threads: 1,
            portfolio_sizes: vec![10, 15, 20, 30, 50, 100],
            days_wf: 30,
            review_start_date: "2004-01-01".into(),
            oos_start: String::new(),
            is_years_back: 30,
            review_threads: 1,
            quiet: false,
            archive_after_review: true,
            archive_min_size_mb: 200.0,
            notebooks: true,
            notebook_dir: String::new(),
            exe_dir: String::new(),
        }
    }
}

/// C `isspace` in the "C" locale.
#[inline]
pub fn is_c_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c')
}

pub fn trim(s: &str) -> &str {
    s.trim_matches(is_c_space)
}

pub fn split(s: &str, sep: char) -> Vec<String> {
    s.split(sep).map(|p| trim(p).to_string()).collect()
}

fn to_bool(v: &str, key: &str) -> Result<bool, String> {
    match v.to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => Err(format!("option {}: expected true/false, got '{}'", key, v)),
    }
}

fn to_double(v: &str, key: &str) -> Result<f64, String> {
    v.parse::<f64>().map_err(|_| format!("option {}: expected a number, got '{}'", key, v))
}

fn to_int(v: &str, key: &str) -> Result<i64, String> {
    v.parse::<i64>().map_err(|_| format!("option {}: expected an integer, got '{}'", key, v))
}

fn to_int_list(v: &str, key: &str) -> Result<Vec<i32>, String> {
    let mut out = Vec::new();
    for p in split(v, ',') {
        if !p.is_empty() {
            out.push(to_int(&p, key)? as i32);
        }
    }
    Ok(out)
}

pub fn default_genes() -> Vec<GeneSpec> {
    let g = |n: &str, lo: f64, hi: f64, is_int: bool, dec: i32| GeneSpec { name: n.to_string(), lower: lo, upper: hi, is_int, decimals: dec };
    vec![
        g("fast_period", 5.0, 50.0, true, -1),
        g("slow_period", 51.0, 250.0, true, -1),
        g("atr_period", 5.0, 50.0, true, -1),
        g("s", 0.5, 5.0, false, 2),
        g("x", 0.5, 10.0, false, 2),
    ]
}

/// Applies one key/value; `genes_reset` clears the default genes the first time `gene` is specified.
pub fn apply_option(o: &mut Options, key_in: &str, value: &str, genes_reset: &mut bool) -> Result<(), String> {
    let key = key_in.replace('-', "_");
    let key = key.as_str();
    let v = value.to_string();
    match key {
        "data_dir" => o.data_dir = v,
        "pattern" => o.pattern = v,
        "minute_dir" => o.minute_dir = v,
        "lookinsidebar" => o.lookinsidebar = to_bool(value, key)?,
        "symbols" => o.symbols = split(value, ',').into_iter().filter(|s| !s.is_empty()).collect(),
        "max_symbols" => o.max_symbols = to_int(value, key)? as i32,
        "output_root" => o.output_root = v,
        "run_name" => o.run_name = v,
        "resume" => o.resume = to_bool(value, key)?,
        "dirs" => o.dirs = to_int_list(value, key)?,
        "gene" => {
            if !*genes_reset {
                o.genes.clear();
                *genes_reset = true;
            }
            let p = split(value, ',');
            if p.len() < 4 {
                return Err("gene = name, lower, upper, int|float[, decimals]".to_string());
            }
            if p[3] != "int" && p[3] != "float" {
                return Err(format!("gene kind must be int or float: {}", value));
            }
            o.genes.push(GeneSpec {
                name: p[0].clone(),
                lower: to_double(&p[1], key)?,
                upper: to_double(&p[2], key)?,
                is_int: p[3] == "int",
                decimals: if p.len() > 4 { to_int(&p[4], key)? as i32 } else { -1 },
            });
        }
        "base.poz" | "base_poz" => o.base_poz = to_int(value, key)?,
        "base.qty_atr_period" | "base_qty_atr_period" => o.base_qty_atr_period = to_int(value, key)?,
        "base.risk_dollars" | "base_risk_dollars" => o.base_risk_dollars = to_double(value, key)?,
        "population_size" => o.population_size = to_int(value, key)?,
        "generations" => o.generations = to_int(value, key)?,
        "crossover_rate" => o.crossover_rate = to_double(value, key)?,
        "mutation_rate" => o.mutation_rate = to_double(value, key)?,
        "tournament_size" => o.tournament_size = to_int(value, key)?,
        "elitism_count" => o.elitism_count = to_int(value, key)?,
        "seed" => o.seed = to_int(value, key)? as u64,
        "min_train_trades" => o.min_train_trades = to_int(value, key)?,
        "fitness_metric" => o.fitness_metric = v,
        "margin_per_contract" => o.margin_per_contract = to_double(value, key)?,
        "progress_top_pct" => o.progress_top_pct = to_double(value, key)?,
        "train_end" => o.train_end = v,
        "invalid_fitness" => o.invalid_fitness = to_double(value, key)?,
        "cost_per_contract" => o.cost_per_contract = to_double(value, key)?,
        "slippage_csv" => o.slippage_csv = v,
        "slippage_xlsx" => o.slippage_xlsx = v,
        "archive_after_review" => o.archive_after_review = to_bool(value, key)?,
        "archive_min_size_mb" => o.archive_min_size_mb = to_double(value, key)?,
        "notebooks" => o.notebooks = to_bool(value, key)?,
        "notebook_dir" => o.notebook_dir = v,
        "ignore_first_bars" => o.ignore_first_bars = to_int(value, key)?,
        "bar_path" => o.bar_path = v,
        "validate_causality" => o.validate_causality = to_bool(value, key)?,
        "jobs" | "symbol_jobs" => o.jobs = to_int(value, key)? as i32,
        "eval_threads" => o.eval_threads = to_int(value, key)? as i32,
        "portfolio_sizes" => o.portfolio_sizes = to_int_list(value, key)?,
        "days_wf" => o.days_wf = to_int(value, key)? as i32,
        "review_start_date" => o.review_start_date = v,
        "oos_start" => o.oos_start = v,
        "is_years_back" => o.is_years_back = to_int(value, key)? as i32,
        "review_threads" => o.review_threads = to_int(value, key)? as i32,
        "quiet" => o.quiet = to_bool(value, key)?,
        _ => return Err(format!("unknown option: {}", key_in)),
    }
    Ok(())
}

pub fn load_ini(o: &mut Options, path: &str, genes_reset: &mut bool) -> Result<(), String> {
    let text = std::fs::read_to_string(path).map_err(|_| format!("cannot open config file {}", path))?;
    for (ln, raw) in text.lines().enumerate() {
        let mut line = raw;
        if let Some(h) = line.find('#') {
            line = &line[..h];
        }
        let line = trim(line);
        if line.is_empty() {
            continue;
        }
        let eq = line.find('=').ok_or_else(|| format!("{}:{}: expected key = value", path, ln + 1))?;
        apply_option(o, trim(&line[..eq]), trim(&line[eq + 1..]), genes_reset)?;
    }
    Ok(())
}

pub fn validate(o: &mut Options) -> Result<(), String> {
    if o.genes.is_empty() {
        o.genes = default_genes();
    }
    if o.oos_start.is_empty() {
        o.oos_start = o.train_end.clone();
    }
    if o.dirs.is_empty() {
        return Err("dirs must be non-empty".to_string());
    }
    for &d in &o.dirs {
        if !(0..=2).contains(&d) {
            return Err("dirs may only contain 0/1/2".to_string());
        }
    }
    for g in &o.genes {
        if g.name == "dir" {
            return Err("'dir' is handled by the 'dirs' option; remove it from the genes".to_string());
        }
        if g.lower > g.upper {
            return Err(format!("gene {}: lower > upper", g.name));
        }
    }
    if o.population_size < 1 || o.generations < 0 {
        return Err("population_size >= 1 and generations >= 0 required".to_string());
    }
    if o.tournament_size < 1 {
        return Err("tournament_size >= 1 required".to_string());
    }
    if o.fitness_metric != "return_on_account" && o.fitness_metric != "sharpe" {
        return Err("fitness_metric must be return_on_account or sharpe".to_string());
    }
    if o.bar_path != "O-H-L-C" && o.bar_path != "O-L-H-C" && o.bar_path != "ADAPTIVE_OPEN_DISTANCE" {
        return Err("bar_path must be O-H-L-C, O-L-H-C or ADAPTIVE_OPEN_DISTANCE".to_string());
    }
    o.jobs = o.jobs.max(1);
    o.eval_threads = o.eval_threads.max(1);
    o.review_threads = o.review_threads.max(1);
    Ok(())
}

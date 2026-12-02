// dualma - dual moving-average strategy optimizer (Rust rewrite of the Python "dual_ma_share" bundle)
//
//   dualma run        optimise all symbols/directions, merge the PnL panel, run the walk-forward review
//   dualma optimize   optimisation only
//   dualma review     walk-forward portfolio review of an existing run directory
//   dualma check-data validate the data files without running anything
//   dualma selftest   built-in known-answer tests
//   dualma backtest   one parameter set, full outputs (trades, bars, signals, daily PnL) as CSV
//   dualma crosscheck fused optimizer path vs three-pass reference on real data, with timings

use std::fs;
use std::path::Path;
use std::time::Instant;

use dualma::config::{apply_option, load_ini, validate, Options};
use dualma::engine::{reason_name, Evaluator, FastEvaluator, FitnessSettings, StrategyParams, SymbolCache};
use dualma::format::{fmt_g, py_repr};
use dualma::market_data::{read_dat, require_clean};
use dualma::runner::{
    archive_file, archive_panel, discover_files, engine_settings, load_panel, load_slippage_csv, load_symbol, minute_path, path_str, resolve_cost, run_optimization, run_review, unzip_first_entry, write_notebooks, write_text, SlipMap,
};
use dualma::selftest::{cross_check_evaluators, run_selftest};
use dualma::walkforward::{iso_date, parse_date_ns};
use dualma::{xlsx, zip};

fn usage() {
    println!(
        "dualma <command> [--config file.ini] [--option value ...]\n\
         \n\
         commands:\n\
         \x20 run         optimization + merge + walk-forward portfolio review (full pipeline)\n\
         \x20 optimize    optimization + merge only\n\
         \x20 review      portfolio review of an existing run (needs --output-root/--run-name of that run)\n\
         \x20 check-data  verify the .dat files (headers, ordering, finite values, minute files)\n\
         \x20 selftest    run built-in known-answer tests\n\
         \x20 backtest    one parameter set with full outputs:  --symbol @ES --params fast,slow,atr,s,x --dir 2 --out DIR\n\
         \x20 crosscheck  compare the optimizer's fused evaluation with the reference engine:  [--count N]\n\
         \x20 sweep       metrics for many parameter sets on all cores:  --symbol @ES --params-file F [--out F --threads N --cost C]\n\
         \n\
         common options (see config/*.ini for the full list):\n\
         \x20 --data-dir D --minute-dir D --pattern GLOB --symbols @ES,@TY --max-symbols N\n\
         \x20 --dirs 0,1,2 --population-size N --generations N --seed N --min-train-trades N\n\
         \x20 --jobs N (symbols in parallel) --eval-threads N --review-threads N\n\
         \x20 --output-root D --run-name NAME --portfolio-sizes 10,15,20 --days-wf 30"
    );
}

/// Parses `--key value` / `--key=value` options.  Keys listed in `extra` are returned separately
/// (command-specific arguments); everything else must be a configuration option.
fn parse_cli(args: &[String], first: usize, extra: &[&str]) -> Result<(Options, Vec<(String, String)>), String> {
    let mut o = Options::default();
    let mut genes_reset = false;
    let mut overrides: Vec<(String, String)> = Vec::new();
    let mut extras: Vec<(String, String)> = Vec::new();
    let mut config = String::new();
    let mut i = first;
    while i < args.len() {
        let a0 = &args[i];
        let Some(mut a) = a0.strip_prefix("--").map(|s| s.to_string()) else {
            return Err(format!("unexpected argument: {}", a0));
        };
        let v: String;
        if let Some(eq) = a.find('=') {
            v = a[eq + 1..].to_string();
            a.truncate(eq);
        } else if matches!(a.as_str(), "quiet" | "no-resume" | "no-lookinsidebar" | "no-validate-causality") {
            v = String::new();
        } else {
            if i + 1 >= args.len() {
                return Err(format!("option --{} needs a value", a));
            }
            i += 1;
            v = args[i].clone();
        }
        i += 1;
        match a.as_str() {
            "config" => config = v,
            "no-resume" => overrides.push(("resume".into(), "false".into())),
            "no-lookinsidebar" => overrides.push(("lookinsidebar".into(), "false".into())),
            "no-validate-causality" => overrides.push(("validate_causality".into(), "false".into())),
            "quiet" => overrides.push(("quiet".into(), "true".into())),
            k if extra.contains(&k) => extras.push((a, v)),
            _ => overrides.push((a, v)),
        }
    }
    if !config.is_empty() {
        load_ini(&mut o, &config, &mut genes_reset)?;
    }
    for (k, v) in &overrides {
        apply_option(&mut o, k, v, &mut genes_reset)?;
    }
    validate(&mut o)?;
    Ok((o, extras))
}

fn extra<'a>(extras: &'a [(String, String)], key: &str) -> Option<&'a str> {
    extras.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
}

fn cmd_check_data(o: &Options) -> Result<i32, String> {
    let files = discover_files(o)?;
    let mut bad = 0;
    for f in &files {
        let check = || -> Result<String, String> {
            let d = read_dat(&path_str(&f.path))?;
            require_clean(&d, &f.name, true)?;
            let mut minute_note = "minute: not required".to_string();
            if o.lookinsidebar {
                let mp = minute_path(o, &d.header.symbol, &f.session);
                if !mp.exists() {
                    return Err(format!("minute file not found: {}", path_str(&mp)));
                }
                let m = read_dat(&path_str(&mp))?;
                let nonfinite = (0..m.len()).filter(|&i| !(m.open[i].is_finite() && m.high[i].is_finite() && m.low[i].is_finite() && m.close[i].is_finite())).count();
                let unsorted = m.ts.windows(2).filter(|w| w[1] < w[0]).count();
                if unsorted > 0 {
                    return Err(format!("minute timestamps are not sorted ({} violations)", unsorted));
                }
                minute_note = format!("minute bars={}{}", m.len(), if nonfinite > 0 { format!(" (dropped {} non-finite)", nonfinite) } else { String::new() });
            }
            Ok(format!("OK    {:<44} bars={:<6} tick={} bpv={}  {}", f.name, d.len(), fmt_g(d.header.tick_size), fmt_g(d.header.big_point_value), minute_note))
        };
        match check() {
            Ok(line) => println!("{}", line),
            Err(e) => {
                bad += 1;
                println!("FAIL  {:<44} {}", f.name, e);
            }
        }
    }
    println!("{} files checked, {} failed", files.len(), bad);
    Ok(if bad > 0 { 1 } else { 0 })
}

fn load_slippage(o: &Options) -> Result<SlipMap, String> {
    let mut slip = SlipMap::new();
    if !o.slippage_xlsx.is_empty() {
        slip = xlsx::load_slippage_by_symbol(&o.slippage_xlsx)?;
    }
    for (k, v) in load_slippage_csv(&o.slippage_csv)? {
        match slip.iter_mut().find(|(s, _)| *s == k) {
            Some(e) => e.1 = v,
            None => slip.push((k, v)),
        }
    }
    Ok(slip)
}

/// `dualma backtest`: one parameter set through the reference engine, everything written as CSV with
/// Python-repr floats so it can be diffed against the original `run_strategy` output.
fn cmd_backtest(o: &Options, extras: &[(String, String)]) -> Result<i32, String> {
    let params = extra(extras, "params").ok_or("backtest needs --params fast,slow,atr,s,x")?;
    let parts: Vec<&str> = params.split(',').map(|p| p.trim()).collect();
    if parts.len() != 5 {
        return Err("--params expects fast,slow,atr,s,x".to_string());
    }
    let num = |s: &str| s.parse::<f64>().map_err(|_| format!("bad number in --params: {}", s));
    let dir: i32 = extra(extras, "dir").unwrap_or("2").parse().map_err(|_| "bad --dir".to_string())?;
    let out_dir = extra(extras, "out").unwrap_or("backtest_out").to_string();
    let p = StrategyParams {
        dir,
        fast: num(parts[0])? as i64,
        slow: num(parts[1])? as i64,
        atr: num(parts[2])? as i64,
        s: num(parts[3])?,
        x: num(parts[4])?,
        qty_atr: o.base_qty_atr_period,
        risk_dollars: o.base_risk_dollars,
        poz: o.base_poz,
    };
    let files = discover_files(o)?;
    let f = match extra(extras, "symbol") {
        Some(sym) => files.iter().find(|f| f.symbol == sym).ok_or_else(|| format!("symbol {} not found in {}", sym, o.data_dir))?,
        None => &files[0],
    };
    let loaded = load_symbol(o, f)?;
    let ds = loaded.dataset();
    let slip = load_slippage(o)?;
    let cost = resolve_cost(&loaded.daily.header.symbol, &slip).unwrap_or(o.cost_per_contract);
    let es = engine_settings(o, cost);
    let fit = FitnessSettings {
        train_end_ns: parse_date_ns(&o.train_end)?,
        margin_per_contract: o.margin_per_contract,
        min_train_trades: o.min_train_trades,
        invalid_fitness: o.invalid_fitness,
        use_sharpe: o.fitness_metric == "sharpe",
    };

    let mut ev = Evaluator::new(ds, es);
    ev.generate_signals(&p)?;
    ev.run_engine();
    let m = ev.metrics(&fit);
    // the optimizer's fused path must agree exactly
    let cache = SymbolCache::new(&ds);
    let mut fast = FastEvaluator::new(ds, &cache, es);
    let mf = fast.evaluate(&p, &fit)?;
    let agree = mf.bit_eq(&m) && fast.daily_pnl().iter().zip(ev.daily_pnl()).all(|(a, b)| a.to_bits() == b.to_bits());

    fs::create_dir_all(&out_dir).map_err(|e| format!("cannot create {}: {}", out_dir, e))?;
    let out = Path::new(&out_dir);
    let w = |name: &str, text: String| fs::write(out.join(name), text).map_err(|e| format!("cannot write {}: {}", name, e));
    let mut t = String::from("ts_ns,side,qty,price,commission,reason,position_after\n");
    for tr in ev.trades() {
        t.push_str(&format!(
            "{},{},{},{},{},{},{}\n",
            ds.ts[tr.bar as usize],
            if tr.side > 0 { "BUY" } else { "SELL" },
            py_repr(tr.qty),
            py_repr(tr.price),
            py_repr(tr.commission),
            reason_name(tr.reason),
            py_repr(tr.position_after)
        ));
    }
    w("trades.csv", t)?;
    let mut b = String::from("ts_ns,position,cash,equity,bar_pnl,open,high,low,close\n");
    for i in 0..ds.n() {
        b.push_str(&format!(
            "{},{},{},{},{},{},{},{},{}\n",
            ds.ts[i],
            py_repr(ev.position()[i]),
            py_repr(ev.cash()[i]),
            py_repr(ev.equity()[i]),
            py_repr(ev.bar_pnl()[i]),
            py_repr(ds.open[i]),
            py_repr(ds.high[i]),
            py_repr(ds.low[i]),
            py_repr(ds.close[i])
        ));
    }
    w("bars.csv", b)?;
    let mut s = String::from("ts_ns,entry_side,qty,exit_signal,stop_value,target_value,fast_ma,slow_ma,atr\n");
    for i in 0..ds.n() {
        s.push_str(&format!(
            "{},{},{},{},{},{},{},{},{}\n",
            ds.ts[i],
            ev.entry_side()[i],
            py_repr(ev.qty()[i]),
            ev.exit_signal()[i],
            py_repr(ev.stop_value()[i]),
            py_repr(ev.target_value()[i]),
            py_repr(ev.fast_ma()[i]),
            py_repr(ev.slow_ma()[i]),
            py_repr(ev.atr()[i])
        ));
    }
    w("signals.csv", s)?;
    let mut dp = String::from("date,pnl\n");
    for (d, v) in ev.daily_days().iter().zip(ev.daily_pnl()) {
        dp.push_str(&format!("{},{}\n", iso_date(*d), py_repr(*v)));
    }
    w("daily_pnl.csv", dp)?;
    let sm = ev.summary();
    let summary = format!(
        "symbol={}\nbars={}\nfills={}\nfinal_position={}\nnet_pnl={}\ntotal_commission={}\nending_equity={}\nambiguous_bars={}\nresolved_with_minute={}\ncost_per_contract={}\n\
         fitness={}\ntrain_sharpe={}\ntrain_roa={}\ntest_sharpe={}\nin_sample_sum={}\ntrain_trades={}\nfused_path_identical={}\n\
         tick_size={}\nbig_point_value={}\n",
        f.symbol,
        sm.bars as i64,
        sm.fills as i64,
        py_repr(sm.final_position),
        py_repr(sm.net_pnl),
        py_repr(sm.total_commission),
        py_repr(sm.ending_equity),
        sm.ambiguous_bars as i64,
        sm.resolved_with_minute as i64,
        py_repr(es.cost_per_contract),
        py_repr(m.fitness),
        py_repr(m.train_sharpe),
        py_repr(m.train_roa),
        py_repr(m.test_sharpe),
        py_repr(m.in_sample_sum),
        m.train_trades,
        agree,
        py_repr(ds.tick),
        py_repr(ds.bpv)
    );
    print!("{}", summary);
    w("summary.txt", summary)?;
    println!("written: {}", out_dir);
    Ok(if agree { 0 } else { 1 })
}

/// `dualma crosscheck`: random parameter sets through both evaluators on every configured symbol.
fn cmd_crosscheck(o: &Options, extras: &[(String, String)]) -> Result<i32, String> {
    let count: usize = extra(extras, "count").unwrap_or("300").parse().map_err(|_| "bad --count".to_string())?;
    let files = discover_files(o)?;
    let slip = load_slippage(o)?;
    let fit = FitnessSettings {
        train_end_ns: parse_date_ns(&o.train_end)?,
        margin_per_contract: o.margin_per_contract,
        min_train_trades: o.min_train_trades,
        invalid_fitness: o.invalid_fitness,
        use_sharpe: o.fitness_metric == "sharpe",
    };
    let mut total_bad = 0usize;
    for f in &files {
        let loaded = load_symbol(o, f)?;
        let ds = loaded.dataset();
        let cost = resolve_cost(&loaded.daily.header.symbol, &slip).unwrap_or(o.cost_per_contract);
        let es = engine_settings(o, cost);
        let (bad, n, fills) = cross_check_evaluators(&ds, &es, &fit, count, o.seed, 250);
        total_bad += bad;

        // timing of the two paths over the same parameter list
        let plist: Vec<StrategyParams> = (0..count as i64)
            .map(|k| StrategyParams { dir: (k % 3) as i32, fast: 5 + k % 46, slow: 51 + (k * 7) % 200, atr: 5 + (k * 3) % 46, s: 0.5 + (k % 10) as f64 * 0.45, x: 0.5 + (k % 20) as f64 * 0.47, qty_atr: o.base_qty_atr_period, risk_dollars: o.base_risk_dollars, poz: o.base_poz })
            .collect();
        let cache = SymbolCache::new(&ds);
        let mut fast = FastEvaluator::new(ds, &cache, es);
        for p in &plist {
            fast.evaluate(p, &fit)?; // warm the indicator cache
        }
        let t = Instant::now();
        for p in &plist {
            fast.evaluate(p, &fit)?;
        }
        let us_fast = t.elapsed().as_secs_f64() * 1e6 / count as f64;
        let mut reference = Evaluator::new(ds, es);
        let t = Instant::now();
        for p in &plist {
            reference.generate_signals(p)?;
            reference.run_engine();
            reference.metrics(&fit);
        }
        let us_ref = t.elapsed().as_secs_f64() * 1e6 / count as f64;
        println!(
            "{} {:<44} {} of {} parameter sets differ  (fills checked: {})   reference {:.1} us/eval, fused {:.1} us/eval ({:.1}x)",
            if bad == 0 { "OK  " } else { "FAIL" },
            f.name,
            bad,
            n,
            fills,
            us_ref,
            us_fast,
            us_ref / us_fast
        );
    }
    println!("{} symbols checked, {} mismatching evaluations", files.len(), total_bad);
    Ok(if total_bad > 0 { 1 } else { 0 })
}

/// `dualma sweep`: many parameter sets on one symbol, evaluated on all cores with the optimizer's engine, one
/// metrics row per strategy. Input: `--params-file` with one `dir,fast,slow,atr,s,x` line per strategy.
/// Output CSV (`--out`, default stdout) keeps the input order. `--cost` overrides the cost per contract.
fn cmd_sweep(o: &Options, extras: &[(String, String)]) -> Result<i32, String> {
    let pfile = extra(extras, "params-file").ok_or("sweep needs --params-file FILE (one dir,fast,slow,atr,s,x line per strategy)")?;
    let text = fs::read_to_string(pfile).map_err(|e| format!("cannot read {}: {}", pfile, e))?;
    let mut plist: Vec<StrategyParams> = Vec::new();
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let parts: Vec<&str> = line.split(',').map(str::trim).collect();
        if parts.len() != 6 {
            return Err(format!("bad parameter line (want dir,fast,slow,atr,s,x): {}", line));
        }
        let num = |s: &str| s.parse::<f64>().map_err(|_| format!("bad number in parameter line: {}", line));
        plist.push(StrategyParams {
            dir: num(parts[0])? as i32,
            fast: num(parts[1])? as i64,
            slow: num(parts[2])? as i64,
            atr: num(parts[3])? as i64,
            s: num(parts[4])?,
            x: num(parts[5])?,
            qty_atr: o.base_qty_atr_period,
            risk_dollars: o.base_risk_dollars,
            poz: o.base_poz,
        });
    }
    let files = discover_files(o)?;
    let f = match extra(extras, "symbol") {
        Some(sym) => files.iter().find(|f| f.symbol == sym).ok_or_else(|| format!("symbol {} not found in {}", sym, o.data_dir))?,
        None => &files[0],
    };
    let loaded = load_symbol(o, f)?;
    let ds = loaded.dataset();
    let slip = load_slippage(o)?;
    let cost = match extra(extras, "cost") {
        Some(c) => c.parse::<f64>().map_err(|_| "bad --cost".to_string())?,
        None => resolve_cost(&loaded.daily.header.symbol, &slip).unwrap_or(o.cost_per_contract),
    };
    let es = engine_settings(o, cost);
    let fit = FitnessSettings {
        train_end_ns: parse_date_ns(&o.train_end)?,
        margin_per_contract: o.margin_per_contract,
        min_train_trades: o.min_train_trades,
        invalid_fitness: o.invalid_fitness,
        use_sharpe: o.fitness_metric == "sharpe",
    };
    let threads: usize = match extra(extras, "threads") {
        Some(t) => t.parse().map_err(|_| "bad --threads".to_string())?,
        None => std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
    }
    .max(1);
    let t0 = Instant::now();
    let cache = SymbolCache::new(&ds);
    let k_in = cache.static_days().iter().take_while(|&&d| d < fit.train_end_ns).count();
    let chunk = plist.len().div_ceil(threads).max(1);
    let rows: Vec<Result<Vec<String>, String>> = std::thread::scope(|scope| {
        let handles: Vec<_> = plist
            .chunks(chunk)
            .map(|part| {
                let (cache, fit) = (&cache, &fit);
                scope.spawn(move || -> Result<Vec<String>, String> {
                    let mut ev = FastEvaluator::new(ds, cache, es);
                    let mut out = Vec::with_capacity(part.len());
                    for p in part {
                        let m = ev.evaluate(p, fit)?;
                        let pnl = ev.daily_pnl();
                        // drawdowns of the cumulative daily PnL: whole history, and the out-of-sample part on its own
                        let (mut eq, mut peak, mut dd) = (0.0f64, 0.0f64, 0.0f64);
                        let (mut oos, mut peak_oos, mut dd_oos) = (0.0f64, 0.0f64, 0.0f64);
                        for (k, &v) in pnl.iter().enumerate() {
                            eq += v;
                            peak = peak.max(eq);
                            dd = dd.max(peak - eq);
                            if k >= k_in {
                                oos += v;
                                peak_oos = peak_oos.max(oos);
                                dd_oos = dd_oos.max(peak_oos - oos);
                            }
                        }
                        out.push(format!(
                            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                            p.dir,
                            p.fast,
                            p.slow,
                            p.atr,
                            py_repr(p.s),
                            py_repr(p.x),
                            ev.fills,
                            m.train_trades,
                            py_repr(m.fitness),
                            py_repr(m.train_sharpe),
                            py_repr(m.test_sharpe),
                            py_repr(m.train_roa),
                            py_repr(m.in_sample_sum),
                            py_repr(oos),
                            py_repr(eq),
                            py_repr(dd),
                            py_repr(dd_oos),
                            ev.ambiguous
                        ));
                    }
                    Ok(out)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("sweep thread panicked".to_string()))).collect()
    });
    let mut text = String::from(
        "dir,fast_period,slow_period,atr_period,s,x,fills,train_trades,fitness,train_sharpe,test_sharpe,train_roa,in_sample_pnl,oos_pnl,total_pnl,max_drawdown,oos_max_drawdown,ambiguous_bars\n",
    );
    for r in rows {
        for line in r? {
            text.push_str(&line);
            text.push('\n');
        }
    }
    let secs = t0.elapsed().as_secs_f64();
    match extra(extras, "out") {
        Some(out) => {
            write_text(Path::new(out), &text)?;
            eprintln!("sweep: {} strategies on {} in {:.3} s ({} threads, cost per contract {})", plist.len(), f.symbol, secs, threads, py_repr(cost));
        }
        None => print!("{}", text),
    }
    Ok(0)
}

fn real_main() -> Result<i32, String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 || args[1] == "--help" || args[1] == "-h" {
        usage();
        return Ok(if args.len() < 2 { 2 } else { 0 });
    }
    let cmd = args[1].as_str();
    if cmd == "selftest" {
        return Ok(run_selftest());
    }
    if cmd == "xlsx-dump" && args.len() >= 3 {
        // dualma xlsx-dump <slippage.xlsx>: prints "symbol,value" lines (sorted by symbol)
        let mut rows = xlsx::load_slippage_by_symbol(&args[2])?;
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        for (k, v) in rows {
            println!("{},{}", k, py_repr(v));
        }
        return Ok(0);
    }
    if cmd == "zip" && args.len() >= 4 {
        // dualma zip <file> <out.zip>
        let name = Path::new(&args[2]).file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        zip::write_zip_single(&args[3], &name, &args[2])?;
        let e = zip::list_entries(&args[3])?;
        println!("{}: {} -> {} bytes", args[3], e[0].usize_, e[0].csize);
        return Ok(0);
    }
    if cmd == "unzip" && args.len() >= 4 {
        // dualma unzip <archive.zip> <out file>   (first entry)
        unzip_first_entry(&args[2], &args[3])?;
        return Ok(0);
    }
    let extra_keys: &[&str] = match cmd {
        "backtest" => &["symbol", "params", "dir", "out"],
        "crosscheck" => &["count"],
        "sweep" => &["symbol", "params-file", "out", "threads", "cost"],
        _ => &[],
    };
    let (mut o, extras) = parse_cli(&args, 2, extra_keys)?;
    o.exe_dir = std::env::current_exe().ok().and_then(|p| p.parent().map(path_str)).unwrap_or_default();
    let run_dir = path_str(&Path::new(&o.output_root).join(&o.run_name));
    match cmd {
        "check-data" => return cmd_check_data(&o),
        "backtest" => return cmd_backtest(&o, &extras),
        "crosscheck" => return cmd_crosscheck(&o, &extras),
        "sweep" => return cmd_sweep(&o, &extras),
        _ => {}
    }

    let t0 = Instant::now();
    if cmd == "review" {
        let panel = load_panel(&o, &run_dir)?;
        run_review(&o, &run_dir, &panel)?;
        println!("elapsed_sec: {:.1}", t0.elapsed().as_secs_f64());
        return Ok(0);
    }
    if cmd != "run" && cmd != "optimize" {
        usage();
        return Ok(2);
    }
    // `run` keeps the merged panel in memory for the review; `optimize` streams it to disk
    let mut mi = run_optimization(&o, &run_dir, cmd == "run")?;
    let t_opt = t0.elapsed().as_secs_f64();
    println!("\n=== FINAL MERGE ===\nsaved_sid_columns_total: {}\nsaved_daily_rows_total: {}\nrun_dir: {}", mi.cols, mi.rows, run_dir);
    if o.notebooks {
        let nbs = write_notebooks(&o, discover_files(&o)?.len(), &run_dir);
        for nb in &nbs {
            println!("notebook: {}", nb);
        }
        if nbs.is_empty() {
            println!("notebook: templates not found (set --notebook-dir); skipped");
        }
    }
    let mut t_rev = 0.0;
    let mut t_arch = 0.0;
    if cmd == "run" {
        let t1 = Instant::now();
        let npy = Path::new(&run_dir).join("all_symbols_daily_pnl.npy");
        let panel = match mi.panel.take() {
            Some(p) => p,
            None => load_panel(&o, &run_dir)?,
        };
        if let Err(e) = run_review(&o, &run_dir, &panel) {
            if mi.npy_deferred {
                panel.write_npy(&npy)?; // the review failed: leave the panel on disk like the optimization alone would
            }
            return Err(e);
        }
        t_rev = t1.elapsed().as_secs_f64();
        if o.archive_after_review {
            let t2 = Instant::now();
            println!("Archiving large artifacts (>= {:.0} MB)...", o.archive_min_size_mb);
            let threads = o.jobs.max(o.review_threads).max(1) as usize;
            let (done, msg) = if mi.npy_deferred { archive_panel(&panel, &npy, threads)? } else { archive_file(&npy, o.archive_min_size_mb)? };
            println!("  all_symbols_daily_pnl.npy: {}{}", msg, if done { " [done]" } else { "" });
            let (done, msg) = archive_file(&Path::new(&run_dir).join("walk_forward_portfolios.csv"), o.archive_min_size_mb)?;
            println!("  walk_forward_portfolios.csv: {}{}", msg, if done { " [done]" } else { "" });
            t_arch = t2.elapsed().as_secs_f64();
        }
    }
    let total = t0.elapsed().as_secs_f64();
    println!(
        "\nruns_failed: {}\ntasks_sec: {:.2}\nmerge_sec: {:.2}\noptimization_sec: {:.2}\nreview_sec: {:.2}\narchive_sec: {:.2}\ntotal_sec: {:.2}",
        mi.errors, mi.tasks_sec, mi.merge_sec, t_opt, t_rev, t_arch, total
    );
    let timing = format!("optimization_sec={}\nreview_sec={}\ntotal_sec={}\n", fmt_g(t_opt), fmt_g(t_rev), fmt_g(total));
    let _ = write_text(&Path::new(&run_dir).join("timing.txt"), &timing);
    Ok(if mi.errors > 0 { 1 } else { 0 })
}

fn main() {
    let code = match real_main() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {}", e);
            1
        }
    };
    std::process::exit(code);
}

//! Port of alib/deap_optimizer.optimize_strategy_parameters (DEAP + the project's own operators).
//! Random decisions come from two Python-compatible Mersenne Twister streams:
//!   local  = random.Random(seed)            -> init, crossover gate, mutation gates, mutation deltas
//!   global = module-level `random`          -> DEAP selTournament (choice) and cxUniform (random)

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use crate::engine::{FastEvaluator, FitnessSettings, Metrics, StrategyParams};
use crate::numeric::{np_mean, np_quantile_linear, py_round_decimals, py_round_int};
use crate::pyrandom::PyRandom;

pub const MAX_GENES: usize = 8;

#[derive(Clone, Debug)]
pub struct GeneSpec {
    pub name: String,
    pub lower: f64,
    pub upper: f64,
    pub is_int: bool,
    /// -1: none
    pub decimals: i32,
}

#[derive(Clone, Debug)]
pub struct GAConfig {
    pub population_size: i64,
    pub generations: i64,
    pub crossover_probability: f64,
    pub mutation_probability: f64,
    pub tournament_size: i64,
    pub elitism_count: i64,
    pub progress_top_percentile: f64,
    /// >1 evaluates the new unique individuals of a batch in parallel (results are committed in
    /// sequential order, so the outcome does not depend on the thread count)
    pub n_threads: usize,
    pub fitness: FitnessSettings,
}

impl Default for GAConfig {
    fn default() -> Self {
        GAConfig {
            population_size: 40,
            generations: 12,
            crossover_probability: 0.8,
            mutation_probability: 0.1,
            tournament_size: 3,
            elitism_count: 3,
            progress_top_percentile: 10.0,
            n_threads: 1,
            fitness: FitnessSettings::default(),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct GAResult {
    pub genes: usize,
    // evaluation history, in evaluation order
    pub evals_genes: Vec<f64>, // E x G
    pub evals_fitness: Vec<f64>,
    pub evals_train_sharpe: Vec<f64>,
    pub evals_train_roa: Vec<f64>,
    pub evals_test_sharpe: Vec<f64>,
    pub evals_in_sample_sum: Vec<f64>,
    pub evals_train_trades: Vec<i64>,
    pub evals_daily_rows: Vec<i64>,
    // per-generation progress (gen 0 .. G)
    pub prog_best: Vec<f64>,
    pub prog_best_ever: Vec<f64>,
    pub prog_avg_feasible: Vec<f64>,
    pub prog_top_mean_fitness: Vec<f64>,
    pub prog_top_mean_test_sharpe: Vec<f64>,
    pub prog_invalid: Vec<i64>,
    pub prog_top_count: Vec<i64>,
    pub prog_accepted: Vec<i64>,
    pub prog_eval_count: Vec<i64>,
    /// seconds since GA start (the original's elapsed_sec column)
    pub prog_elapsed: Vec<f64>,
    // final population
    pub final_genes: Vec<f64>,
    pub final_fitness: Vec<f64>,
    // accepted panel columns
    pub panel_eval_index: Vec<i64>,
    pub panel_days: Vec<i64>,
    /// K x D daily PnL of the accepted evaluations, already narrowed to float32 (the stored dtype)
    pub panel_values: Vec<f32>,
    pub rng_local: String,
    pub rng_global: String,
    pub native_seconds: f64,
    pub n_evaluations: i64,
    pub n_cache_hits: i64,
}

type Key = [f64; MAX_GENES];
type KeyBits = [u64; MAX_GENES];

/// Hash key with Python `dict` semantics for floats: 0.0 and -0.0 are the same key.
#[inline]
fn key_bits(k: &Key) -> KeyBits {
    let mut b = [0u64; MAX_GENES];
    for (o, &v) in b.iter_mut().zip(k.iter()) {
        *o = if v == 0.0 { 0 } else { v.to_bits() };
    }
    b
}

#[derive(Clone, Copy)]
struct Ind {
    g: Key,
    fit: f64,
    valid: bool,
}

struct Job {
    key: Key,
    m: Metrics,
    accepted: bool,
    /// float32 copy of the daily pnl when the evaluation is accepted into the panel
    pnl: Vec<f32>,
}

pub struct GA<'a> {
    evs: Vec<FastEvaluator<'a>>,
    specs: Vec<GeneSpec>,
    base: StrategyParams,
    cfg: GAConfig,
    res: GAResult,
    g: usize,
    accepted_count: i64,
    best_ever: f64,
    t0: Instant,
    cache: HashMap<KeyBits, f64>,
}

impl<'a> GA<'a> {
    pub fn new(ev: FastEvaluator<'a>, specs: Vec<GeneSpec>, base: StrategyParams) -> Result<Self, String> {
        if specs.len() > MAX_GENES {
            return Err("too many genes".to_string());
        }
        for sp in &specs {
            match sp.name.as_str() {
                "dir" | "fast_period" | "slow_period" | "atr_period" | "qty_atr_period" | "s" | "x" | "risk_dollars" => {}
                other => return Err(format!("unsupported gene name: {}", other)),
            }
        }
        Ok(GA {
            evs: vec![ev],
            specs,
            base,
            cfg: GAConfig::default(),
            res: GAResult::default(),
            g: 0,
            accepted_count: 0,
            best_ever: 0.0,
            t0: Instant::now(),
            cache: HashMap::new(),
        })
    }

    pub fn run(&mut self, cfg: &GAConfig, seed: u64, global_seed: u64) -> Result<GAResult, String> {
        let t0 = Instant::now();
        self.t0 = t0;
        self.cfg = cfg.clone();
        self.g = self.specs.len();
        let g_n = self.g;
        let mut rng = PyRandom::new(seed);
        let mut grng = PyRandom::new(global_seed);
        self.res = GAResult { genes: g_n, ..GAResult::default() };
        self.cache.clear();
        self.cache.reserve(1024);
        self.accepted_count = 0;
        self.best_ever = f64::NEG_INFINITY;

        let mut pop: Vec<Ind> = Vec::with_capacity(cfg.population_size.max(0) as usize);
        for _ in 0..cfg.population_size {
            let mut ind = Ind { g: [0.0; MAX_GENES], fit: 0.0, valid: false };
            for g in 0..g_n {
                ind.g[g] = rng.uniform(self.specs[g].lower, self.specs[g].upper);
            }
            pop.push(ind);
        }
        let idx: Vec<usize> = (0..pop.len()).collect();
        self.assign_fitness(&mut pop, &idx)?;
        self.record_progress(&pop);

        for _gen in 1..=cfg.generations {
            let p_n = pop.len() as i64;
            let elite_n = 0.max(p_n.min(cfg.elitism_count)) as usize;
            // selBest: stable descending sort
            let mut order: Vec<usize> = (0..pop.len()).collect();
            order.sort_by(|&a, &b| pop[b].fit.partial_cmp(&pop[a].fit).unwrap_or(std::cmp::Ordering::Equal));
            let elites: Vec<Ind> = order[..elite_n].iter().map(|&k| pop[k]).collect();

            // selTournament(pop, P - elite_n)
            let k_off = pop.len() - elite_n;
            let mut off: Vec<Ind> = Vec::with_capacity(k_off);
            self.select_tournament(&pop, k_off, &mut grng, &mut off);

            // crossover on consecutive pairs
            let mut i = 0;
            while i + 1 < off.len() {
                if rng.random() < cfg.crossover_probability {
                    for g in 0..g_n {
                        if grng.random() < 0.5 {
                            let t = off[i].g[g];
                            off[i].g[g] = off[i + 1].g[g];
                            off[i + 1].g[g] = t;
                        }
                    }
                    off[i].valid = false;
                    off[i + 1].valid = false;
                }
                i += 2;
            }
            // mutation
            for m in off.iter_mut() {
                if rng.random() < cfg.mutation_probability {
                    self.mutate(m, &mut rng);
                    m.valid = false;
                }
            }
            let invalid: Vec<usize> = (0..off.len()).filter(|&i| !off[i].valid).collect();
            self.assign_fitness(&mut off, &invalid)?;
            pop.clear();
            pop.extend_from_slice(&elites);
            pop.extend_from_slice(&off);
            self.record_progress(&pop);
        }

        self.res.final_genes.reserve(pop.len() * g_n);
        for ind in &pop {
            self.res.final_genes.extend_from_slice(&ind.g[..g_n]);
            self.res.final_fitness.push(ind.fit);
        }
        self.res.rng_local = rng.fingerprint();
        self.res.rng_global = grng.fingerprint();
        self.res.native_seconds = t0.elapsed().as_secs_f64();
        Ok(std::mem::take(&mut self.res))
    }

    fn select_tournament(&self, pop: &[Ind], k: usize, grng: &mut PyRandom, out: &mut Vec<Ind>) {
        let p = pop.len() as u32;
        for _ in 0..k {
            let mut best: Option<usize> = None;
            for _ in 0..self.cfg.tournament_size {
                let c = grng.choice_index(p) as usize;
                best = match best {
                    None => Some(c),
                    // Fitness.__gt__ == not __le__
                    Some(b) => Some(if !(pop[c].fit <= pop[b].fit) { c } else { b }),
                };
            }
            out.push(pop[best.expect("tournament_size must be >= 1")]);
        }
    }

    fn mutate(&self, ind: &mut Ind, rng: &mut PyRandom) {
        for i in 0..self.g {
            let sp = &self.specs[i];
            if rng.random() > self.cfg.mutation_probability {
                continue;
            }
            let span = sp.upper - sp.lower;
            let step = span * 0.15;
            let delta = if sp.is_int {
                let k = std::cmp::max(1, py_round_int(step) as i64);
                rng.randint(-k, k) as f64
            } else {
                rng.uniform(-step, step)
            };
            let mut v = ind.g[i] + delta;
            v = if sp.lower > v { sp.lower } else { v }; // max(v, lower)
            v = if sp.upper < v { sp.upper } else { v }; // min(v, upper)
            ind.g[i] = v;
        }
    }

    /// `_decode_individual`
    fn decode(&self, ind: &Ind) -> Result<Key, String> {
        let mut out = [0.0; MAX_GENES];
        for i in 0..self.g {
            let sp = &self.specs[i];
            let mut clipped = ind.g[i];
            clipped = if sp.lower > clipped { sp.lower } else { clipped };
            clipped = if sp.upper < clipped { sp.upper } else { clipped };
            if sp.is_int {
                out[i] = py_round_int(clipped);
                continue;
            }
            let mut f = clipped;
            if sp.decimals >= 0 {
                f = py_round_decimals(f, sp.decimals)?;
                f = if sp.lower > f { sp.lower } else { f };
                f = if sp.upper < f { sp.upper } else { f };
            }
            out[i] = f;
        }
        Ok(out)
    }

    fn params_from(specs: &[GeneSpec], base: &StrategyParams, v: &Key) -> StrategyParams {
        let mut p = *base;
        for (i, sp) in specs.iter().enumerate() {
            match sp.name.as_str() {
                "dir" => p.dir = v[i] as i32,
                "fast_period" => p.fast = v[i] as i64,
                "slow_period" => p.slow = v[i] as i64,
                "atr_period" => p.atr = v[i] as i64,
                "qty_atr_period" => p.qty_atr = v[i] as i64,
                "s" => p.s = v[i],
                "x" => p.x = v[i],
                "risk_dollars" => p.risk_dollars = v[i],
                _ => unreachable!("gene names are validated in GA::new"),
            }
        }
        p
    }

    fn run_job(ev: &mut FastEvaluator<'a>, specs: &[GeneSpec], base: &StrategyParams, fit: &FitnessSettings, job: &mut Job) -> Result<(), String> {
        let p = Self::params_from(specs, base, &job.key);
        job.m = ev.evaluate(&p, fit)?;
        job.accepted = job.m.train_trades >= fit.min_train_trades && job.m.in_sample_sum > 0.0;
        if job.accepted {
            job.pnl.clear();
            job.pnl.extend(ev.daily_pnl().iter().map(|&v| v as f32));
        }
        Ok(())
    }

    /// Sequential semantics of the original: individuals are evaluated in list order; a decoded parameter
    /// vector seen before (earlier in the run, or earlier in this batch) is a cache hit.  Here the unique new
    /// vectors are collected first, evaluated (optionally in parallel), then committed in the original order.
    fn assign_fitness(&mut self, pop: &mut [Ind], which: &[usize]) -> Result<(), String> {
        let mut jobs: Vec<Job> = Vec::new();
        let mut job_of: Vec<Option<usize>> = vec![None; which.len()];
        let mut batch_first: HashMap<KeyBits, usize> = HashMap::new();
        let mut keys: Vec<KeyBits> = Vec::with_capacity(which.len());
        for (w, &pi) in which.iter().enumerate() {
            let key = self.decode(&pop[pi])?;
            let kb = key_bits(&key);
            keys.push(kb);
            if self.cache.contains_key(&kb) {
                continue;
            }
            if let Some(&j) = batch_first.get(&kb) {
                job_of[w] = Some(j);
                continue;
            }
            job_of[w] = Some(jobs.len());
            batch_first.insert(kb, jobs.len());
            jobs.push(Job { key, m: Metrics::default(), accepted: false, pnl: Vec::new() });
        }

        let nt = self.cfg.n_threads.min(jobs.len()).max(1);
        let specs = &self.specs[..];
        let base = &self.base;
        let fit = &self.cfg.fitness;
        if nt <= 1 {
            let ev = &mut self.evs[0];
            for j in jobs.iter_mut() {
                Self::run_job(ev, specs, base, fit, j)?;
            }
        } else {
            while self.evs.len() < nt {
                let e = self.evs[0].fork();
                self.evs.push(e);
            }
            let next = AtomicUsize::new(0);
            let n_jobs = jobs.len();
            // each worker claims job indices from the shared counter and returns its finished jobs
            let jobs_ptr = SharedJobs(jobs.as_mut_ptr());
            let results: Vec<Result<(), String>> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(nt);
                for ev in self.evs[..nt].iter_mut() {
                    let next = &next;
                    let jobs_ptr = &jobs_ptr;
                    handles.push(scope.spawn(move || -> Result<(), String> {
                        loop {
                            let k = next.fetch_add(1, Ordering::Relaxed);
                            if k >= n_jobs {
                                return Ok(());
                            }
                            // SAFETY: every index k is handed out exactly once by the atomic counter, so no two
                            // threads touch the same Job, and `jobs` outlives the scope.
                            let job = unsafe { &mut *jobs_ptr.0.add(k) };
                            Self::run_job(ev, specs, base, fit, job)?;
                        }
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("evaluation thread panicked".to_string()))).collect()
            });
            for r in results {
                r?;
            }
        }

        // commit in sequential order
        let g_n = self.g;
        let mut committed = vec![false; jobs.len()];
        for (w, &pi) in which.iter().enumerate() {
            let ind = &mut pop[pi];
            let j = match job_of[w] {
                None => {
                    // cached before this batch
                    ind.fit = self.cache[&keys[w]];
                    ind.valid = true;
                    self.res.n_cache_hits += 1;
                    continue;
                }
                Some(j) => j,
            };
            let job = &jobs[j];
            if committed[j] {
                // duplicate inside the batch -> cache hit
                ind.fit = job.m.fitness;
                ind.valid = true;
                self.res.n_cache_hits += 1;
                continue;
            }
            committed[j] = true;
            let m = &job.m;
            let res = &mut self.res;
            res.n_evaluations += 1;
            res.evals_genes.extend_from_slice(&job.key[..g_n]);
            res.evals_fitness.push(m.fitness);
            res.evals_train_sharpe.push(m.train_sharpe);
            res.evals_train_roa.push(m.train_roa);
            res.evals_test_sharpe.push(m.test_sharpe);
            res.evals_in_sample_sum.push(m.in_sample_sum);
            res.evals_train_trades.push(m.train_trades);
            res.evals_daily_rows.push(m.daily_rows);
            if job.accepted {
                if res.panel_eval_index.is_empty() {
                    res.panel_days = self.evs[0].static_days().to_vec();
                }
                res.panel_eval_index.push(res.n_evaluations - 1);
                res.panel_values.extend_from_slice(&job.pnl);
                self.accepted_count += 1;
            }
            self.cache.insert(keys[w], m.fitness);
            ind.fit = m.fitness;
            ind.valid = true;
        }
        Ok(())
    }

    fn record_progress(&mut self, pop: &[Ind]) {
        // generation_stats
        let mut best = f64::NEG_INFINITY;
        let mut feasible: Vec<f64> = Vec::new();
        let inv = self.cfg.fitness.invalid_fitness;
        let mut any = false;
        for ind in pop {
            if !any || ind.fit > best {
                best = ind.fit;
            }
            any = true;
            if ind.fit > inv {
                feasible.push(ind.fit);
            }
        }
        let avg = if feasible.is_empty() { inv } else { np_mean(&feasible) };
        let invalid_count = pop.len() as i64 - feasible.len() as i64;
        if best > self.best_ever {
            self.best_ever = best;
        }
        // summarize_top_percentile over the whole evaluation history
        let mut tc = 0i64;
        let mut tis = 0.0;
        let mut toos = 0.0;
        {
            let ef = &self.res.evals_fitness;
            let mut work: Vec<f64> = ef.iter().copied().filter(|&v| v > inv).collect();
            if !work.is_empty() {
                let top_pct = 0.1f64.max(100.0f64.min(self.cfg.progress_top_percentile));
                let q = (100.0 - top_pct) / 100.0; // np.percentile: q = true_divide(q, 100)
                let cutoff = np_quantile_linear(&mut work, q);
                let mut top_f: Vec<f64> = Vec::new();
                let mut top_t: Vec<f64> = Vec::new();
                for (i, &v) in ef.iter().enumerate() {
                    if v > inv && v >= cutoff {
                        top_f.push(v);
                        top_t.push(self.res.evals_test_sharpe[i]);
                    }
                }
                if !top_f.is_empty() {
                    tc = top_f.len() as i64;
                    tis = np_mean(&top_f);
                    toos = np_mean(&top_t);
                }
            }
        }
        let res = &mut self.res;
        res.prog_best.push(best);
        res.prog_best_ever.push(self.best_ever);
        res.prog_avg_feasible.push(avg);
        res.prog_invalid.push(invalid_count);
        res.prog_top_mean_fitness.push(tis);
        res.prog_top_mean_test_sharpe.push(toos);
        res.prog_top_count.push(tc);
        res.prog_accepted.push(self.accepted_count);
        res.prog_eval_count.push(res.evals_fitness.len() as i64);
        res.prog_elapsed.push(self.t0.elapsed().as_secs_f64());
    }
}

/// Raw pointer to the job array that worker threads index disjointly (see `assign_fitness`).
struct SharedJobs(*mut Job);
unsafe impl Sync for SharedJobs {}
unsafe impl Send for SharedJobs {}

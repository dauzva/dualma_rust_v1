//! dualma - dual moving-average (SMA cross) futures strategy optimizer.
//!
//! A Rust port of the Python "dual_ma_share" bundle (via its C++ rewrite) that reproduces the original
//! bit for bit: same trades, fitness values, GA decisions, merged PnL panel and walk-forward portfolios.
//!
//! | module          | what                                                                          |
//! |-----------------|-------------------------------------------------------------------------------|
//! | `numeric`       | pandas/numpy-exact kernels (rolling mean, pairwise sums, percentile, rounding) |
//! | `pyrandom`      | CPython-compatible Mersenne Twister (+ `blake2b` draw-stream fingerprint)       |
//! | `market_data`   | `.dat` reader and data checks                                                  |
//! | `engine`        | strategy signals, execution engine, look-inside-bar, fitness                   |
//! | `ga`            | genetic algorithm with deterministic parallel evaluation                       |
//! | `portfolio`     | greedy Sharpe-improving portfolio selection                                    |
//! | `walkforward`   | walk-forward driver, calendar helpers, review summary                          |
//! | `runner`        | orchestration: tasks, merge, review, notebooks, archiving                      |
//! | `config`        | options (defaults < .ini < command line)                                       |
//! | `format`        | Python-compatible float repr, CSV, NPY                                         |
//! | `zip`, `xlsx`   | ZIP/deflate and the slippage workbook reader                                   |

// `x == x` / `x != x` are the NaN tests of the original code (pandas' `val == val`); they are kept in
// that form on purpose so the port can be read side by side with it.
#![allow(clippy::eq_op)]

pub mod blake2b;
pub mod config;
pub mod engine;
pub mod format;
pub mod ga;
pub mod market_data;
pub mod numeric;
pub mod portfolio;
pub mod pzip;
pub mod pyrandom;
pub mod runner;
pub mod selftest;
pub mod walkforward;
pub mod xlsx;
pub mod zip;

# dualma

A fast optimizer and backtester for a dual moving-average (SMA cross) futures strategy, written in Rust with no
external dependencies.

For every symbol and trading direction it searches the strategy's parameters with a genetic algorithm, keeps the daily
profit and loss of every strategy that passes a filter, and builds walk-forward portfolios from them. Its results are
bit-identical to the Python project it was ported from (the same trades, fitness values, GA decisions and portfolios).

## Folder layout

| Path | What |
|---|---|
| `dualma.exe` | The program, prebuilt for 64-bit Windows (no installation or runtime needed) |
| `config/` | `quick.ini` (6 symbols, a few seconds) and `production.ini` (every symbol in `data/`) |
| `data/` | Market data: **put your `.dat` files here** (see `data/README.txt`); `slippage.xlsx` holds the trading cost per symbol |
| `outputs/` | Results of every run, one folder per run name |
| `notebooks/` | `walkthrough.ipynb`: the whole research loop with charts, driven by the program |
| `src/`, `Cargo.toml` | Source code, to rebuild or change the program |

## Market data

The program reads the binary `A_OHLCV_*.dat` files:

```
data/1440min/A_OHLCV_<symbol>_minutes_1440_<session>.dat     daily bars, one file per symbol
data/1min/A_OHLCV_<symbol>_minutes_1_<session>.dat           1-minute bars of the same symbol (for look-inside-bar)
data/slippage.xlsx                                            cost per contract per fill (column A symbol, column B cost)
```

`<symbol>` and `<session>` must match between the two files, for example `A_OHLCV_@ES_minutes_1440_1703-1557.dat` and
`A_OHLCV_@ES_minutes_1_1703-1557.dat`. Check the files with `dualma.exe check-data --config config\quick.ini`.

## Run

Run from this folder (the paths in the config files are relative to it):

```
dualma.exe check-data --config config\production.ini        validate the data files, compute nothing
dualma.exe run --config config\quick.ini                     6 symbols, a few seconds
dualma.exe run --config config\production.ini                every symbol x 3 directions
```

Any setting can be overridden on the command line, for example
`dualma.exe run --config config\production.ini --population-size 200 --fitness-metric sharpe --run-name test`.

| Command | What it does |
|---|---|
| `run` | Optimization, merged daily-PnL panel and walk-forward portfolio review (the full pipeline) |
| `optimize` | Optimization and merge only; writes the panel to disk as it goes and needs little memory |
| `review` | Portfolio review of an existing run (give that run's `--run-name`) |
| `check-data` | Validates the `.dat` files without running anything |
| `backtest` | One parameter set with every detail as CSV: `--symbol @ES --params fast,slow,atr,s,x --dir 2 --out DIR` |
| `sweep` | Metrics for many parameter sets on one symbol, on all cores: `--symbol @ES --params-file F [--out F --cost C]` (one `dir,fast,slow,atr,s,x` line per strategy) |
| `selftest` | Built-in known-answer tests of the numerics, random generator, file formats and engine |
| `crosscheck` | Runs random parameter sets through the program's two engine implementations on your data and requires identical results: `--count N` |
| `zip`, `unzip` | `dualma.exe unzip outputs\run\all_symbols_daily_pnl.npy.zip panel.npy` restores an archived panel |
| `xlsx-dump` | `dualma.exe xlsx-dump data\slippage.xlsx` prints the cost table as the program reads it |

### Main settings

| Key (command line: `--key-with-dashes`) | Meaning |
|---|---|
| `symbols` | `@ES,@CL,...` to limit a run to some symbols (default: every file in `data_dir`) |
| `dirs` | Directions to optimize: `0` short only, `1` long only, `2` both |
| `gene` | Searched parameters and their ranges (see `config/production.ini`) |
| `population_size`, `generations` | GA size per symbol and direction |
| `fitness_metric` | `return_on_account` (in-sample PnL / max drawdown) or `sharpe` |
| `min_train_trades` | Minimum in-sample trades; fewer gives an invalid fitness and the strategy is not kept |
| `margin_per_contract` | Added to the drawdown in `return_on_account` per contract held |
| `train_end` | End of the in-sample period (default 2020-01-01); later data is only used for out-of-sample statistics |
| `seed` | Random seed: the same seed gives the same results, whatever the number of threads |
| `slippage_xlsx`, `cost_per_contract` | Trading cost per contract per fill: from the workbook, or a flat value for symbols it does not list |
| `portfolio_sizes`, `days_wf`, `review_start_date` | Walk-forward review: portfolio sizes, rebalancing interval in days, start |
| `jobs`, `review_threads` | Symbols optimized at the same time, threads of the review |
| `archive_after_review`, `archive_min_size_mb` | Zip large outputs after a successful run |
| `run_name`, `output_root`, `resume` | Where results go; `resume` reuses finished symbols of an interrupted run |

## Outputs

`outputs/<run_name>/`:

| File | Content |
|---|---|
| `all_symbols_daily_pnl.npy` (or `.npy.zip`) | float32 matrix: one row per day, one column per kept strategy |
| `all_symbols_daily_pnl_columns.txt`, `_index.csv` | Strategy id of every column (symbol, parameters, cost), date of every row |
| `all_symbols_run_summary.csv` | Per symbol and direction: strategies evaluated and kept, errors |
| `global_progress.csv` | Per generation: best and average fitness, out-of-sample Sharpe of the top 10% |
| `walk_forward_portfolios.csv`, `_summary.csv` | Daily PnL of every portfolio size; in-sample and out-of-sample totals and Sharpe |
| `dir_split_run_config.json`, `timing.txt` | The settings of the run, phase timings |
| `tasks/` | One file per symbol and direction, used to resume an interrupted run |

## Memory

`run` keeps the whole panel in memory for the review: days x kept strategies x 4 bytes. With `config/production.ini`
at population 500 and 6 generations that was 6.5 GB, so about 8 GB of free memory; more generations or a larger population
keep more strategies and need more. Lower `population_size` or `generations` if memory is short, or use `optimize`, which
streams the panel to disk (then `review`, which loads it).

## Walkthrough notebook

`notebooks/walkthrough.ipynb` runs a search, then analyses it: what the GA did, every kept strategy in-sample against
out-of-sample, the walk-forward portfolios, choosing one strategy on in-sample data only, robustness sweeps, a full backtest
with trades on the price chart, cost and parameter stress tests, and the same search with a longer out-of-sample period.

```
pip install -r notebooks/requirements.txt
jupyter lab notebooks/walkthrough.ipynb
```

Set `MODE`, `POPULATION`, `FITNESS_METRIC` and `MIN_TRADES` in its first cell.

## Build from source

Needs Rust (https://rustup.rs; on Windows it uses the Visual Studio C++ build tools).

```
cargo build --release          ->  target\release\dualma.exe
target\release\dualma.exe selftest
cargo test --release
```

The release build links the C runtime statically (`.cargo/config.toml`), so the program runs on Windows machines without
the Visual C++ redistributable. Rust never fuses `a*b + c` into one instruction and has no fast-math mode, so every build
gives the same floating-point results.

## Source code

| File | What |
|---|---|
| `src/main.rs` | Command-line interface |
| `src/config.rs` | Settings: defaults, `.ini` files, command line |
| `src/market_data.rs` | `.dat` reader and data checks |
| `src/engine.rs` | Strategy signals, execution engine with look-inside-bar, fitness; the per-symbol indicator cache and the fast single-pass engine |
| `src/ga.rs` | Genetic algorithm with deterministic parallel evaluation |
| `src/portfolio.rs`, `src/walkforward.rs` | Greedy Sharpe portfolio selection, walk-forward review |
| `src/runner.rs` | The pipeline: symbol tasks, merged panel, review, archiving |
| `src/numeric.rs`, `src/pyrandom.rs`, `src/format.rs` | Exact numeric kernels, the random generator, number formatting |
| `src/zip.rs`, `src/pzip.rs`, `src/xlsx.rs`, `src/blake2b.rs` | ZIP/DEFLATE, the parallel zip writer, the cost workbook reader, hashing |
| `src/selftest.rs` | The `selftest` and `crosscheck` commands |

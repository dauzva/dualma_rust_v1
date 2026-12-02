"""Helpers for the walkthrough notebook: run the Rust program, read its output, compute strategy statistics, draw charts.

Needs numpy, pandas and matplotlib (the repository's requirements). Everything heavy is done by
dualma.exe; this module only starts it and reads what it writes.

    import dualma_nb as nb
    nb.ensure_built()
    nb.run_cli(["run", "--config", "config/quick.ini", "--run-name", "example"])
    run = nb.load_run("outputs/example")
    table = nb.strategy_table(run)                       # one row per kept strategy: IS / OOS PnL, Sharpe, drawdown
    bt = nb.backtest("@ES", dict(fast=20, slow=60, atr=20, s=2.0, x=3.0, dir=2))
    sw = nb.sweep("@ES", rows)                           # metrics for many parameter sets, all cores
"""
from __future__ import annotations

import io
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent                                     # the project folder
_NAME = "dualma.exe" if os.name == "nt" else "dualma"
BUILT = PROJECT / "target" / "release" / _NAME              # made by `cargo build --release`
SHIPPED = PROJECT / _NAME                                   # the prebuilt program in the project folder
EXE = BUILT if BUILT.exists() or not SHIPPED.exists() else SHIPPED
GENES = ("fast_period", "slow_period", "atr_period", "s", "x")
DIR_NAME = {0: "short", 1: "long", 2: "long+short"}


# ------------------------------------------------------------------------------------------------ the program
def ensure_built(quiet: bool = False) -> Path:
    """Uses target/release/dualma.exe if you built it, else the prebuilt dualma.exe in the project folder;
    builds with cargo when neither exists (needs Rust, https://rustup.rs)."""
    if EXE.exists():
        if not quiet:
            print(f"program: {EXE}")
        return EXE
    cargo = "cargo"
    home_cargo = Path.home() / ".cargo" / "bin" / ("cargo.exe" if os.name == "nt" else "cargo")
    if home_cargo.exists():
        cargo = str(home_cargo)
    print("building dualma (first time only, about a minute)...")
    r = subprocess.run([cargo, "build", "--release"], cwd=PROJECT, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("cargo build failed:\n" + r.stderr[-3000:])
    return EXE


def run_cli(args: list, *, live: bool = True, check: bool = True, filter_lines=None) -> tuple[str, float]:
    """Runs `dualma <args>` from the project folder (config paths are relative to it).
    Output is shown while it runs; returns (output, seconds)."""
    cmd = [str(EXE)] + [str(a) for a in args]
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, cwd=PROJECT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = []
    for line in p.stdout:
        lines.append(line)
        if live and (filter_lines is None or filter_lines(line)):
            print(line, end="", flush=True)
    p.wait()
    secs = time.perf_counter() - t0
    out = "".join(lines)
    if check and p.returncode != 0:
        raise RuntimeError(f"dualma {' '.join(map(str, args[:1]))} failed (exit {p.returncode}):\n{out[-3000:]}")
    return out, secs


# ------------------------------------------------------------------------------------------------ run folders
def _open_maybe_zipped(path: Path):
    if path.exists():
        return open(path, "rb")
    z = path.with_name(path.name + ".zip")
    if z.exists():
        zf = zipfile.ZipFile(z)
        return zf.open(zf.namelist()[0])
    raise FileNotFoundError(f"{path} (or {z.name})")


@dataclass
class Run:
    run_dir: Path
    config: dict
    summary: pd.DataFrame          # one row per symbol x direction run
    progress: pd.DataFrame         # per-generation GA statistics of every run
    columns: list                  # strategy ids (one per panel column)
    days: pd.DatetimeIndex         # panel rows
    values: np.ndarray             # days x strategies, float32 (memory-mapped when the .npy is on disk)
    wf: pd.DataFrame | None        # walk-forward portfolios, daily PnL per portfolio size
    wf_summary: pd.DataFrame | None

    @property
    def train_end(self) -> pd.Timestamp:
        return pd.Timestamp(self.config.get("oos_start", "2020-01-01"))

    def pnl(self, sids) -> pd.DataFrame:
        """Daily PnL of some strategies as a DataFrame (float64)."""
        idx = [self.columns.index(s) for s in sids]
        return pd.DataFrame(np.asarray(self.values[:, idx], dtype=np.float64), index=self.days, columns=list(sids))


def load_run(run_dir) -> Run:
    run_dir = Path(run_dir)
    if not run_dir.is_absolute():
        run_dir = PROJECT / run_dir
    cfg = run_dir / "dir_split_run_config.json"
    config = json.loads(cfg.read_text()) if cfg.exists() else {}
    cols = (run_dir / "all_symbols_daily_pnl_columns.txt").read_text().splitlines()
    days = pd.DatetimeIndex(pd.to_datetime(pd.read_csv(run_dir / "all_symbols_daily_pnl_index.csv")["date"]))
    npy = run_dir / "all_symbols_daily_pnl.npy"
    if npy.exists():
        values = np.load(npy, mmap_mode="r")                # nothing is read until it is used
    else:
        with _open_maybe_zipped(npy) as fh:
            values = np.load(io.BytesIO(fh.read()))
    wf = wfs = None
    try:
        with _open_maybe_zipped(run_dir / "walk_forward_portfolios.csv") as fh:
            wf = pd.read_csv(fh, index_col=0, parse_dates=True)
    except FileNotFoundError:
        pass
    if (run_dir / "walk_forward_portfolios_summary.csv").exists():
        wfs = pd.read_csv(run_dir / "walk_forward_portfolios_summary.csv")
    return Run(run_dir, config, pd.read_csv(run_dir / "all_symbols_run_summary.csv").fillna({"error": ""}),
               pd.read_csv(run_dir / "global_progress.csv"), cols, days, values, wf, wfs)


def parse_sid(sid: str) -> dict:
    """'@ES_generateDualMACrossSignals_1703-1557_1440_20,60,20,2.5,3,2,-2,50,10000_13' -> parameters.
    The inputs are the five genes, then dir, poz, qty_atr_period, risk_dollars; the last token is the cost per fill."""
    symbol, _strategy, session, _bars, inputs, cost = sid.rsplit("_", 5)
    v = inputs.split(",")
    return {"symbol": symbol, "session": session, "fast": int(float(v[0])), "slow": int(float(v[1])), "atr": int(float(v[2])),
            "s": float(v[3]), "x": float(v[4]), "dir": int(float(v[5])), "cost": float(cost)}


# ------------------------------------------------------------------------------------------------ statistics
SQRT252 = math.sqrt(252.0)


def sharpe(pnl) -> float:
    a = np.asarray(pnl, dtype=np.float64)
    sd = a.std()
    return float(a.mean() / sd * SQRT252) if len(a) and sd > 0 else 0.0


def max_drawdown(pnl) -> float:
    eq = np.cumsum(np.asarray(pnl, dtype=np.float64))
    return float((np.maximum.accumulate(np.r_[0.0, eq])[1:] - eq).max()) if len(eq) else 0.0


def strategy_table(run: Run, chunk: int = 2000) -> pd.DataFrame:
    """One row per kept strategy (panel column): parameters, in-sample and out-of-sample PnL, Sharpe and drawdown.
    Read column block by column block, so even a multi-GB panel never has to fit in memory twice."""
    k_in = int(np.searchsorted(run.days.values, np.datetime64(run.train_end)))
    n = len(run.columns)
    out = {k: np.empty(n) for k in ("is_pnl", "oos_pnl", "is_sharpe", "oos_sharpe", "is_maxdd", "oos_maxdd", "oos_active_days")}
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        blk = np.asarray(run.values[:, a:b], dtype=np.float64)
        blk = np.nan_to_num(blk)
        for name, part in (("is", blk[:k_in]), ("oos", blk[k_in:])):
            s = part.sum(axis=0)
            sd = part.std(axis=0)
            out[f"{name}_pnl"][a:b] = s
            with np.errstate(divide="ignore", invalid="ignore"):
                out[f"{name}_sharpe"][a:b] = np.where(sd > 0, part.mean(axis=0) / sd * SQRT252, 0.0)
            eq = np.cumsum(part, axis=0)
            out[f"{name}_maxdd"][a:b] = (np.maximum.accumulate(np.vstack([np.zeros((1, b - a)), eq]), axis=0)[1:] - eq).max(axis=0) if len(part) else 0.0
        out["oos_active_days"][a:b] = (blk[k_in:] != 0).sum(axis=0)
    t = pd.DataFrame([parse_sid(s) for s in run.columns])
    t.insert(0, "sid", run.columns)
    for k, v in out.items():
        t[k] = v
    t["direction"] = t["dir"].map(DIR_NAME)
    return t


def equal_risk_portfolio(run: Run, mask, chunk: int = 4000) -> pd.Series:
    """Daily PnL of a portfolio of the selected strategies, each scaled to the same in-sample risk
    (weight = 1 / in-sample daily standard deviation). Uses no out-of-sample information."""
    k_in = int(np.searchsorted(run.days.values, np.datetime64(run.train_end)))
    idx = np.flatnonzero(np.asarray(mask))
    tot = np.zeros(len(run.days))
    for a in range(0, len(idx), chunk):
        cols = idx[a:a + chunk]
        blk = np.nan_to_num(np.asarray(run.values[:, cols], dtype=np.float64))
        sd = blk[:k_in].std(axis=0)
        tot += blk @ np.where(sd > 0, 1.0 / np.where(sd > 0, sd, 1.0), 0.0)
    return pd.Series(tot, index=run.days)


def expected_max_sharpe(n_trials: int, n_days: int) -> float:
    """Annualised Sharpe that the best of `n_trials` independent strategies with NO edge reaches by luck alone
    (Bailey & Lopez de Prado's expected maximum; daily Sharpe estimate has standard error ~ 1/sqrt(n_days)).
    The strategies of a run are strongly correlated, so the real bar is lower: treat this as an upper bound."""
    if n_trials < 2 or n_days < 2:
        return 0.0
    g = 0.5772156649
    nd = NormalDist()
    z = (1 - g) * nd.inv_cdf(1 - 1 / n_trials) + g * nd.inv_cdf(1 - 1 / (n_trials * math.e))
    return z * SQRT252 / math.sqrt(n_days)


def sharpe_pvalue(sr_annual: float, n_days: int) -> float:
    """One-sided probability of an annualised Sharpe this high from a strategy with no edge (normal approximation)."""
    if n_days < 2:
        return 1.0
    return 1 - NormalDist().cdf(sr_annual / SQRT252 * math.sqrt(n_days))


# ------------------------------------------------------------------------------------------------ single backtests
@dataclass
class Backtest:
    params: dict
    symbol: str
    trades: pd.DataFrame
    bars: pd.DataFrame
    signals: pd.DataFrame
    daily: pd.Series
    summary: dict

    def round_trips(self) -> pd.DataFrame:
        """Entry -> exit pairs from the fill list, with PnL (price move x quantity x point value, minus commissions)."""
        rows, cur = [], None
        bpv = float(self.summary["big_point_value"])
        for ts, r in self.trades.iterrows():
            if r.reason in ("ENTRY", "ENTRY_REV"):
                cur = (ts, r)
            elif cur is not None:
                t0, e = cur
                side = 1 if e.side == "BUY" else -1
                rows.append({"entry": t0, "exit": ts, "side": "long" if side > 0 else "short", "qty": e.qty, "entry_price": e.price,
                             "exit_price": r.price, "exit_reason": r.reason, "commission": e.commission + r.commission,
                             "points": side * (r.price - e.price)})
                cur = None
        rt = pd.DataFrame(rows)
        if len(rt):
            rt["days_held"] = (rt["exit"] - rt["entry"]).dt.days
            rt["pnl"] = rt["points"] * rt["qty"] * bpv - rt["commission"]
        return rt


def _params_arg(p: dict) -> str:
    return f"{int(p['fast'])},{int(p['slow'])},{int(p['atr'])},{float(p['s'])!r},{float(p['x'])!r}"


def backtest(symbol: str, params: dict, *, config: str = "config/production.ini", extra: list | None = None) -> Backtest:
    """One strategy with every detail: fills, bar-by-bar position/cash/equity, signals and indicators, daily PnL."""
    out = Path(tempfile.mkdtemp(prefix="dualma_bt_"))
    run_cli(["backtest", "--config", config, "--symbol", symbol, "--params", _params_arg(params), "--dir", int(params.get("dir", 2)),
             "--out", out, *(extra or [])], live=False)
    ts = lambda df: pd.to_datetime(df.pop("ts_ns"), unit="ns")  # noqa: E731
    trades = pd.read_csv(out / "trades.csv", float_precision="round_trip")
    trades.index = ts(trades)
    bars = pd.read_csv(out / "bars.csv", float_precision="round_trip")
    bars.index = ts(bars)
    sig = pd.read_csv(out / "signals.csv", float_precision="round_trip")
    sig.index = ts(sig)
    daily = pd.read_csv(out / "daily_pnl.csv", index_col=0, parse_dates=True, float_precision="round_trip")["pnl"]
    summ = dict(line.split("=", 1) for line in (out / "summary.txt").read_text().splitlines())
    for k, v in list(summ.items()):
        try:
            summ[k] = float(v)
        except ValueError:
            pass
    return Backtest(dict(params), symbol, trades, bars, sig, daily, summ)


def sweep(symbol: str, rows, *, config: str = "config/production.ini", cost: float | None = None, extra: list | None = None) -> pd.DataFrame:
    """Evaluates many parameter sets on one symbol with the optimizer's engine on all cores.
    `rows`: DataFrame / list of dicts with fast, slow, atr, s, x, dir. Returns one metrics row per input row."""
    df = pd.DataFrame(rows)
    tmp = Path(tempfile.mkdtemp(prefix="dualma_sw_"))
    pf, of = tmp / "params.txt", tmp / "out.csv"
    with open(pf, "w", newline="\n") as f:
        for r in df.itertuples(index=False):
            f.write(f"{int(r.dir)},{int(r.fast)},{int(r.slow)},{int(r.atr)},{float(r.s)!r},{float(r.x)!r}\n")
    args = ["sweep", "--config", config, "--symbol", symbol, "--params-file", pf, "--out", of, *(extra or [])]
    if cost is not None:
        args += ["--cost", repr(float(cost))]
    _, secs = run_cli(args, live=False)
    res = pd.read_csv(of)
    res.attrs["seconds"] = secs
    return res


# ------------------------------------------------------------------------------------------------ charts
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
BLUE, ORANGE, AQUA, VIOLET, RED, GREEN = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#d03b3b", "#0ca30c"


def style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
    ax.tick_params(colors=INK2, labelsize=8.5)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    return ax


def setup_matplotlib():
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
                         "font.size": 9.5, "axes.titlesize": 11, "axes.titlelocation": "left", "axes.titleweight": "bold",
                         "legend.frameon": False, "figure.dpi": 110})


def shade_oos(ax, train_end, label=True):
    lo, hi = ax.get_xlim()
    import matplotlib.dates as mdates
    x0 = mdates.date2num(pd.Timestamp(train_end))
    ax.axvspan(x0, hi, color="#2a78d6", alpha=0.06, lw=0)
    ax.axvline(x0, color=INK2, lw=1)
    if label:
        ax.text(x0, 0.98, "  out-of-sample", transform=ax.get_xaxis_transform(), fontsize=8, color=INK2, va="top")
    ax.set_xlim(lo, hi)


def size_colors(n: int) -> list:
    """Ordered series (portfolio sizes): one blue ramp, light to dark."""
    import matplotlib as mpl
    cmap = mpl.colormaps["Blues"]
    return [cmap(v) for v in np.linspace(0.45, 0.95, max(n, 1))]


def monthly_table(daily: pd.Series) -> pd.DataFrame:
    m = daily.groupby([daily.index.year, daily.index.month]).sum().unstack()
    m.columns = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][: m.shape[1]]
    m["Year"] = m.sum(axis=1)
    return m

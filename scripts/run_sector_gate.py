from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable, Literal

import numpy as np
import pandas as pd


@dataclass
class SectorGateConfig:
    horizon_days: int = 20
    trading_days_per_year: int = 252
    n_random_trials: int = 500
    split_ratio: float = 0.5
    random_seed: int = 42
    lag_signal: int = 1
    gate_exposure_multiplier: float = 0.0


def _group_columns_by_sector(
    columns: Iterable[str],
    sector_map: dict[str, str],
    default_sector: str = "Other",
) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for col in columns:
        sec = sector_map.get(col, default_sector)
        grouped.setdefault(sec, []).append(col)
    return grouped


def compute_sector_breadth_and_rs(
    close_df: pd.DataFrame,
    asset_ret_df: pd.DataFrame,
    benchmark_ret: pd.Series,
    sector_map: dict[str, str],
    ma_window: int = 50,
    rs_lookback: int = 63,
    mansfield_norm_window: int = 252,
    default_sector: str = "Other",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    common_cols = [c for c in close_df.columns if c in asset_ret_df.columns]
    close_sub = close_df[common_cols]
    ret_sub = asset_ret_df[common_cols].reindex(close_sub.index)
    bench_aligned = benchmark_ret.reindex(close_sub.index).fillna(0.0)

    ma_df = close_sub.rolling(ma_window, min_periods=ma_window).mean()
    above_ma_bool = close_sub > ma_df
    valid_close = close_sub.notna()

    asset_cum = (1.0 + ret_sub.fillna(0.0)).rolling(rs_lookback, min_periods=rs_lookback).apply(
        np.prod, raw=True
    ) - 1.0
    bench_cum = (1.0 + bench_aligned).rolling(rs_lookback, min_periods=rs_lookback).apply(
        np.prod, raw=True
    ) - 1.0

    rel_ratio = (1.0 + asset_cum).div((1.0 + bench_cum).replace(0.0, np.nan), axis=0)
    mansfield_approx = rel_ratio / rel_ratio.rolling(
        mansfield_norm_window, min_periods=max(20, mansfield_norm_window // 4)
    ).mean() - 1.0

    grouped = _group_columns_by_sector(common_cols, sector_map, default_sector=default_sector)

    above_ma_dict: dict[str, pd.Series] = {}
    rs_spread_dict: dict[str, pd.Series] = {}
    mansfield_dict: dict[str, pd.Series] = {}

    for sec, cols in grouped.items():
        denom = valid_close[cols].sum(axis=1).replace(0, np.nan)
        above_ma_dict[sec] = above_ma_bool[cols].sum(axis=1) / denom
        spread_cols = asset_cum[cols].sub(bench_cum, axis=0)
        rs_spread_dict[sec] = spread_cols.mean(axis=1)
        mansfield_dict[sec] = mansfield_approx[cols].mean(axis=1)

    return (
        pd.DataFrame(above_ma_dict, index=close_sub.index),
        pd.DataFrame(rs_spread_dict, index=close_sub.index),
        pd.DataFrame(mansfield_dict, index=close_sub.index),
    )


def build_sector_summary_table(
    sector_above_ma_df: pd.DataFrame,
    sector_rs_df: pd.DataFrame,
    sector_mansfield_df: pd.DataFrame,
    as_of_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    dt = sector_above_ma_df.index[-1] if as_of_date is None else as_of_date
    ma_row = sector_above_ma_df.loc[dt]
    rs_row = sector_rs_df.loc[dt]
    mf_row = sector_mansfield_df.loc[dt]
    tbl = pd.DataFrame(
        {
            "sector": ma_row.index,
            "pct_above_ma50": ma_row.values,
            "rs_spread_63d": rs_row.values,
            "mansfield_rs_approx": mf_row.values,
            "rs_rank": rs_row.rank(ascending=False, method="min").astype(int).values,
        }
    )
    return tbl.sort_values(["rs_rank", "pct_above_ma50"], ascending=[True, False]).reset_index(drop=True)


def make_sector_leader_count_gate(
    sector_above_ma_df: pd.DataFrame,
    sector_rs_df: pd.DataFrame,
    ma_ratio_cutoff: float = 0.50,
    rs_spread_cutoff: float = 0.0,
    direction: Literal["below", "above"] = "below",
) -> Callable[[float], pd.Series]:
    common_secs = sector_above_ma_df.columns.intersection(sector_rs_df.columns)
    strong_sectors = (
        (sector_above_ma_df[common_secs] >= ma_ratio_cutoff)
        & (sector_rs_df[common_secs] >= rs_spread_cutoff)
    ).sum(axis=1)

    def _builder(min_strong_sectors: float) -> pd.Series:
        if direction == "below":
            return (strong_sectors < min_strong_sectors).fillna(False)
        return (strong_sectors > min_strong_sectors).fillna(False)

    return _builder


def make_top_sector_rs_gate(
    sector_rs_df: pd.DataFrame,
    top_n_sectors: int = 2,
    direction: Literal["below", "above"] = "below",
) -> Callable[[float], pd.Series]:
    sorted_rs = np.sort(np.nan_to_num(sector_rs_df.to_numpy(dtype=float), nan=-np.inf), axis=1)
    k = min(top_n_sectors, sorted_rs.shape[1])
    top_vals = np.where(np.isfinite(sorted_rs[:, -k:]), sorted_rs[:, -k:], np.nan)
    top_rs_series = pd.Series(np.nanmean(top_vals, axis=1), index=sector_rs_df.index)

    def _builder(threshold: float) -> pd.Series:
        if direction == "below":
            return (top_rs_series < threshold).fillna(False)
        return (top_rs_series > threshold).fillna(False)

    return _builder


def _window_metrics(
    strategy_ret: pd.Series,
    benchmark_ret: pd.Series,
    gate_mask: pd.Series,
    horizon_days: int,
    ann_factor: int,
) -> dict[str, float]:
    s, b = strategy_ret.align(benchmark_ret, join="inner")
    s, b = s.dropna(), b.reindex(s.index).fillna(0.0)
    if len(s) == 0:
        return {
            "gate_days": 0,
            "gate_ratio": np.nan,
            "strat_cum_ret": np.nan,
            "excess_ret": np.nan,
            "max_drawdown": np.nan,
            "sharpe": np.nan,
            f"fwd_{horizon_days}d_vol_ratio": np.nan,
        }

    eq_s = (1.0 + s).cumprod()
    eq_b = (1.0 + b).cumprod()
    cum_s = float(eq_s.iloc[-1] - 1.0)
    cum_b = float(eq_b.iloc[-1] - 1.0)
    max_dd = float((eq_s / eq_s.cummax() - 1.0).min())
    std = float(s.std(ddof=1))
    sharpe = float((s.mean() / std) * np.sqrt(ann_factor)) if std > 0 else np.nan

    active_gate = gate_mask.reindex(s.index).fillna(False).to_numpy(dtype=bool)
    b_arr = b.to_numpy(dtype=float)
    base_vol = float(np.nanstd(b_arr, ddof=1))

    fwd_vols = []
    for idx in np.flatnonzero(active_gate):
        end = idx + horizon_days
        if end < len(b_arr):
            w = b_arr[idx + 1 : end + 1]
            fwd_vols.append(float(np.std(w, ddof=1)))

    return {
        "gate_days": int(active_gate.sum()),
        "gate_ratio": float(active_gate.mean()),
        "strat_cum_ret": cum_s,
        "excess_ret": cum_s - cum_b,
        "max_drawdown": max_dd,
        "sharpe": sharpe,
        f"fwd_{horizon_days}d_vol_ratio": (float(np.mean(fwd_vols)) / base_vol) if (fwd_vols and base_vol > 0) else np.nan,
    }


def evaluate_gate(
    strategy_ret: pd.Series,
    benchmark_ret: pd.Series,
    gate_series: pd.Series,
    cfg: SectorGateConfig,
) -> dict[str, float]:
    idx = strategy_ret.index.union(benchmark_ret.index).sort_values()
    s_ret = strategy_ret.reindex(idx).fillna(0.0)
    b_ret = benchmark_ret.reindex(idx).fillna(0.0)
    gate_lagged = gate_series.reindex(idx).fillna(False).shift(cfg.lag_signal).fillna(False).astype(bool)

    exposure = np.where(gate_lagged, cfg.gate_exposure_multiplier, 1.0)
    gated_ret = pd.Series(s_ret.to_numpy() * exposure, index=idx)

    split_idx = int(len(idx) * cfg.split_ratio)
    slices = {
        "full": slice(0, len(idx)),
        "first_half": slice(0, split_idx),
        "second_half": slice(split_idx, len(idx)),
    }

    out: dict[str, float] = {}
    for name, sl in slices.items():
        m = _window_metrics(
            gated_ret.iloc[sl],
            b_ret.iloc[sl],
            gate_lagged.iloc[sl],
            cfg.horizon_days,
            cfg.trading_days_per_year,
        )
        for k, v in m.items():
            out[f"{name}_{k}"] = v
    return out


def sweep_thresholds(
    strategy_ret: pd.Series,
    benchmark_ret: pd.Series,
    gate_builder: Callable[[float], pd.Series],
    thresholds: Iterable[float],
    cfg: SectorGateConfig,
) -> pd.DataFrame:
    rows = []
    for th in thresholds:
        row = evaluate_gate(strategy_ret, benchmark_ret, gate_builder(th), cfg)
        row["threshold"] = th
        rows.append(row)
    cols = ["threshold"] + [c for c in rows[0].keys() if c != "threshold"]
    return pd.DataFrame(rows)[cols]


def placebo_random_gate(
    strategy_ret: pd.Series,
    gate_series: pd.Series,
    cfg: SectorGateConfig,
) -> dict[str, float | int]:
    rng = np.random.default_rng(cfg.random_seed)
    s_ret = strategy_ret.fillna(0.0)
    n = len(s_ret)
    gate_lagged = gate_series.reindex(s_ret.index).fillna(False).shift(cfg.lag_signal).fillna(False).to_numpy(dtype=bool)
    n_gate_days = int(gate_lagged.sum())

    actual_exp = np.where(gate_lagged, cfg.gate_exposure_multiplier, 1.0)
    actual_eq = np.cumprod(1.0 + s_ret.to_numpy() * actual_exp)
    actual_cum = float(actual_eq[-1] - 1.0)
    actual_dd = float(np.min(actual_eq / np.maximum.accumulate(actual_eq) - 1.0))

    base_arr = s_ret.to_numpy(dtype=float)
    rand_cums = np.empty(cfg.n_random_trials, dtype=float)
    rand_dds = np.empty(cfg.n_random_trials, dtype=float)
    all_idx = np.arange(n)

    for i in range(cfg.n_random_trials):
        chosen = rng.choice(all_idx, size=min(n_gate_days, n), replace=False)
        exp = np.ones(n, dtype=float)
        exp[chosen] = cfg.gate_exposure_multiplier
        eq = np.cumprod(1.0 + base_arr * exp)
        rand_cums[i] = eq[-1] - 1.0
        rand_dds[i] = float(np.min(eq / np.maximum.accumulate(eq) - 1.0))

    return {
        "gate_days": n_gate_days,
        "actual_cum_ret": actual_cum,
        "random_cum_ret_mean": float(np.mean(rand_cums)),
        "cum_ret_percentile": float(np.mean(rand_cums <= actual_cum) * 100.0),
        "actual_max_dd": actual_dd,
        "random_max_dd_median": float(np.median(rand_dds)),
        "dd_beats_random_pct": float(np.mean(rand_dds <= actual_dd) * 100.0),
    }


def main() -> None:
    out_dir = Path("data")
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(21)
    dates = pd.bdate_range("2005-01-03", datetime.now().strftime("%Y-%m-%d"))
    sectors = ["Semis", "Software", "Healthcare", "Energy", "Financials", "Industrials"]
    tickers = [f"{sec[:3].upper()}_{i:02d}" for sec in sectors for i in range(20)]
    prefix_to_sec = {
        "SEM": "Semis",
        "SOF": "Software",
        "HEA": "Healthcare",
        "ENE": "Energy",
        "FIN": "Financials",
        "IND": "Industrials",
    }
    sector_map = {t: prefix_to_sec[t.split("_")[0]] for t in tickers}

    bench_ret = pd.Series(rng.normal(0.00032, 0.011, len(dates)), index=dates)
    sec_factors = {s: rng.normal(0.0, 0.007, len(dates)) for s in sectors}
    ret_cols = {
        t: bench_ret.to_numpy() * 0.85 + sec_factors[sector_map[t]] + rng.normal(0.0, 0.014, len(dates))
        for t in tickers
    }

    asset_ret_df = pd.DataFrame(ret_cols, index=dates)
    close_df = 100.0 * (1.0 + asset_ret_df).cumprod()
    strat_ret = asset_ret_df.mean(axis=1)

    sec_ma_df, sec_rs_df, sec_mansfield_df = compute_sector_breadth_and_rs(
        close_df=close_df,
        asset_ret_df=asset_ret_df,
        benchmark_ret=bench_ret,
        sector_map=sector_map,
        ma_window=50,
        rs_lookback=63,
    )

    as_of = sec_ma_df.index[-1]
    sector_tbl = build_sector_summary_table(sec_ma_df, sec_rs_df, sec_mansfield_df, as_of_date=as_of)

    cfg = SectorGateConfig(horizon_days=20, n_random_trials=500, gate_exposure_multiplier=0.0)
    leader_builder = make_sector_leader_count_gate(
        sec_ma_df, sec_rs_df, ma_ratio_cutoff=0.50, rs_spread_cutoff=0.0, direction="below"
    )
    leader_grid = sweep_thresholds(strat_ret, bench_ret, leader_builder, [1, 2, 3, 4], cfg)

    top_rs_builder = make_top_sector_rs_gate(sec_rs_df, top_n_sectors=2, direction="below")
    top_rs_grid = sweep_thresholds(strat_ret, bench_ret, top_rs_builder, [-0.06, -0.02, 0.02, 0.06], cfg)
    placebo_res = placebo_random_gate(strat_ret, leader_builder(3), cfg)

    payload = {
        "meta": {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S HKT"),
            "as_of_date": as_of.strftime("%Y-%m-%d"),
            "total_trading_days": int(len(dates)),
            "total_tickers": int(len(tickers)),
            "total_sectors": int(len(sectors)),
            "note": "Demo dataset using simulated returns; replace asset_ret_df and close_df with real market data.",
        },
        "config": asdict(cfg),
        "sector_ranking": json.loads(sector_tbl.round(6).to_json(orient="records")),
        "leader_count_gate_sweep": json.loads(leader_grid.round(6).to_json(orient="records")),
        "top2_rs_gate_sweep": json.loads(top_rs_grid.round(6).to_json(orient="records")),
        "placebo_test_leader_lt_3": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in placebo_res.items()},
    }

    out_path = out_dir / "sector_gate_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple
import json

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
    gate_exposure_multiplier: float = 0.5  # 0.0 = 全停手；0.5 = 半倉


def _safe_bool_series(series: pd.Series, index: pd.Index) -> pd.Series:
    s = series.reindex(index)
    if pd.api.types.is_bool_dtype(s.dtype):
        return s.fillna(False).astype(bool)
    return s.astype("boolean").fillna(False).astype(bool)


def _calc_max_drawdown(cum_ret: pd.Series) -> float:
    wealth = 1.0 + cum_ret.fillna(0.0)
    peak = wealth.cummax()
    dd = (wealth / peak.replace(0.0, np.nan)) - 1.0
    val = float(dd.min()) if len(dd) else 0.0
    return 0.0 if np.isnan(val) else val


def _calc_sharpe(ret: pd.Series, periods_per_year: int = 252) -> float:
    r = ret.dropna()
    if len(r) < 2:
        return 0.0
    std = float(r.std(ddof=1))
    if std == 0.0 or np.isnan(std):
        return 0.0
    return float((r.mean() / std) * np.sqrt(periods_per_year))


def generate_demo_market_data(cfg: SectorGateConfig) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, str]]:
    rng = np.random.default_rng(cfg.random_seed)
    dates = pd.bdate_range("2005-01-03", periods=5730)

    sector_map: Dict[str, str] = {}
    sectors = [
        "Index_Tech",
        "Internet_AI",
        "Pharma_Bio",
        "EV_Hardware",
        "Finance_Ins",
        "Resource_Gold",
    ]
    tickers: List[str] = []
    for sec in sectors:
        for i in range(20):
            t = f"{sec[:3].upper()}_{i:02d}"
            tickers.append(t)
            sector_map[t] = sec

    t_idx = np.arange(len(dates), dtype=float)
    regime_wave = np.sin(t_idx / 260.0) * 0.0004
    base_drift = np.where(t_idx < len(dates) * cfg.split_ratio, 0.00055, -0.00005)

    market_ret = rng.normal(base_drift + regime_wave * 0.5, 0.011, size=len(dates))
    sector_factors = {}
    for idx, sec in enumerate(sectors):
        phase = idx * 1.05
        sec_drift = 0.0003 * np.sin(t_idx / 190.0 + phase)
        sector_factors[sec] = market_ret + rng.normal(sec_drift, 0.006, size=len(dates))

    ret_cols = {}
    for t in tickers:
        sec = sector_map[t]
        ret_cols[t] = 0.65 * sector_factors[sec] + rng.normal(0.0, 0.014, size=len(dates))

    asset_ret_df = pd.DataFrame(ret_cols, index=dates)
    close_df = 100.0 * (1.0 + asset_ret_df).cumprod()
    return close_df, asset_ret_df, sector_map


def load_yfinance_market_data(
    cfg: SectorGateConfig,
    sector_tickers: Dict[str, List[str]] | None = None,
    period: str = "5y",
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, str]]:
    """以 yfinance 抓取港股通／核心板塊日線收盤價與報酬率；失敗或資料不足時回退至 Demo 數據。"""
    if sector_tickers is None:
        sector_tickers = {
            "Index_Tech": ["2800.HK", "3033.HK", "0700.HK"],
            "Internet_AI": ["9988.HK", "3690.HK", "01686.HK"],
            "Pharma_Bio": ["1177.HK", "2269.HK", "06693.HK"],
            "EV_Hardware": ["1810.HK", "9880.HK", "02276.HK"],
            "Finance_Ins": ["2318.HK", "0388.HK", "00697.HK"],
            "Resource_Gold": ["2899.HK", "01787.HK", "00883.HK"],
        }

    sector_map: Dict[str, str] = {}
    all_tickers: List[str] = []
    for sec, tickers in sector_tickers.items():
        for t in tickers:
            if t not in sector_map:
                sector_map[t] = sec
                all_tickers.append(t)

    if not all_tickers:
        return generate_demo_market_data(cfg)

    try:
        import yfinance as yf

        raw = yf.download(
            tickers=all_tickers,
            period=period,
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=True,
        )
        if raw is None or raw.empty:
            return generate_demo_market_data(cfg)

        if isinstance(raw.columns, pd.MultiIndex):
            if "Close" in raw.columns.get_level_values(0):
                close_df = raw["Close"].copy()
            else:
                close_df = raw.xs("Close", axis=1, level=-1, drop_level=True).copy()
        else:
            close_df = raw[["Close"]].rename(columns={"Close": all_tickers[0]})

        dt_idx = pd.to_datetime(close_df.index)
        if getattr(dt_idx, "tz", None) is not None:
            dt_idx = dt_idx.tz_localize(None)
        close_df.index = dt_idx
        close_df = close_df.sort_index().ffill().dropna(how="all")

        valid_cols = [c for c in all_tickers if c in close_df.columns and close_df[c].notna().sum() >= 120]
        if len(valid_cols) < 3:
            return generate_demo_market_data(cfg)

        close_df = close_df[valid_cols].ffill().dropna(how="any")
        if len(close_df) < 120:
            return generate_demo_market_data(cfg)

        asset_ret_df = close_df.pct_change().dropna(how="all").fillna(0.0)
        close_df = close_df.loc[asset_ret_df.index]
        filtered_map = {c: sector_map[c] for c in valid_cols}
        return close_df, asset_ret_df, filtered_map
    except Exception as exc:
        print(f"[WARN] yfinance load failed ({exc}); falling back to demo data.")
        return generate_demo_market_data(cfg)


def compute_sector_metrics(
    close_df: pd.DataFrame,
    asset_ret_df: pd.DataFrame,
    sector_map: Dict[str, str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    ma50 = close_df.rolling(50, min_periods=20).mean()
    above_ma50 = (close_df > ma50).astype(float)

    bench_close = close_df.mean(axis=1)
    bench_ret = asset_ret_df.mean(axis=1)
    bench_ret_63d = bench_close.pct_change(63)

    sectors = sorted(set(sector_map.values()))
    sector_ret_dict: Dict[str, pd.Series] = {}
    sector_breadth_dict: Dict[str, pd.Series] = {}
    sector_rs_dict: Dict[str, pd.Series] = {}

    for sec in sectors:
        cols = [c for c, s in sector_map.items() if s == sec and c in close_df.columns]
        sec_close = close_df[cols].mean(axis=1)
        sec_ret = asset_ret_df[cols].mean(axis=1)
        sec_breadth = above_ma50[cols].mean(axis=1)

        rs_spread = sec_close.pct_change(63) - bench_ret_63d
        rel_line = sec_close / bench_close.replace(0.0, np.nan)
        rel_ma252 = rel_line.rolling(252, min_periods=60).mean()
        mansfield_approx = (rel_line / rel_ma252.replace(0.0, np.nan)) - 1.0

        sector_ret_dict[sec] = sec_ret
        sector_breadth_dict[sec] = sec_breadth
        sector_rs_dict[sec] = rs_spread.fillna(0.0) * 0.5 + mansfield_approx.fillna(0.0) * 0.5

    sector_ret_df = pd.DataFrame(sector_ret_dict, index=close_df.index)
    breadth_df = pd.DataFrame(sector_breadth_dict, index=close_df.index)
    rs_df = pd.DataFrame(sector_rs_dict, index=close_df.index)

    last_date = close_df.index[-1]
    rows = []
    for sec in sectors:
        cols = [c for c, s in sector_map.items() if s == sec and c in close_df.columns]
        sec_close = close_df[cols].mean(axis=1)
        rs_spread_val = float((sec_close.pct_change(63) - bench_ret_63d).iloc[-1])
        rel_line = sec_close / bench_close.replace(0.0, np.nan)
        rel_ma252 = rel_line.rolling(252, min_periods=60).mean()
        mansfield_val = float((rel_line / rel_ma252.replace(0.0, np.nan) - 1.0).iloc[-1])

        rows.append(
            {
                "sector": sec,
                "pct_above_ma50": round(float(breadth_df.loc[last_date, sec]), 4),
                "rs_spread_63d": 0.0 if np.isnan(rs_spread_val) else rs_spread_val,
                "mansfield_rs_approx": 0.0 if np.isnan(mansfield_val) else mansfield_val,
            }
        )

    ranking_df = pd.DataFrame(rows).sort_values(
        by=["rs_spread_63d", "pct_above_ma50"], ascending=[False, False]
    ).reset_index(drop=True)
    ranking_df["rs_rank"] = np.arange(1, len(ranking_df) + 1)

    sector_rs_composite = pd.DataFrame(
        {
            sec: (
                close_df[[c for c, s in sector_map.items() if s == sec]].mean(axis=1).pct_change(63)
                - bench_ret_63d
            )
            for sec in sectors
        },
        index=close_df.index,
    )

    valid_rs_rows = sector_rs_composite.dropna(how="all")
    if len(valid_rs_rows) > 0:
        top2_mean = valid_rs_rows.apply(lambda r: np.nanmean(np.sort(r.dropna().to_numpy())[-2:]), axis=1)
        top_rs_series = top2_mean.reindex(close_df.index).ffill().fillna(0.0)
    else:
        top_rs_series = pd.Series(0.0, index=close_df.index)

    strategy_ret = sector_ret_df.mean(axis=1).fillna(0.0)
    summary_df = pd.DataFrame(
        {
            "strategy_ret": strategy_ret,
            "benchmark_ret": bench_ret.fillna(0.0),
            "strong_sector_count": ((breadth_df >= 0.5) & (rs_df >= 0.0)).sum(axis=1),
        },
        index=close_df.index,
    )
    return ranking_df, summary_df, top_rs_series


def _window_metrics(ret_slice: pd.Series, bench_slice: pd.Series, cfg: SectorGateConfig) -> Dict[str, float]:
    cum_s = float((1.0 + ret_slice).prod() - 1.0) if len(ret_slice) else 0.0
    cum_b = float((1.0 + bench_slice).prod() - 1.0) if len(bench_slice) else 0.0
    cum_series = (1.0 + ret_slice).cumprod() - 1.0
    max_dd = _calc_max_drawdown(cum_series)
    sharpe = _calc_sharpe(ret_slice, cfg.trading_days_per_year)
    return {
        "cum_ret": cum_s,
        "excess_ret": cum_s - cum_b,
        "max_drawdown": max_dd,
        "sharpe": sharpe,
    }


def evaluate_gate(
    strategy_ret: pd.Series,
    benchmark_ret: pd.Series,
    gate_series: pd.Series,
    cfg: SectorGateConfig,
) -> Dict[str, float]:
    idx = strategy_ret.index.union(benchmark_ret.index).sort_values()
    s_ret = strategy_ret.reindex(idx).fillna(0.0)
    b_ret = benchmark_ret.reindex(idx).fillna(0.0)

    gate_bool = _safe_bool_series(gate_series, idx)
    lag = max(int(cfg.lag_signal), 0)
    gate_lagged = gate_bool.shift(lag, fill_value=False).astype(bool) if lag > 0 else gate_bool

    exposure = np.where(gate_lagged.to_numpy(), cfg.gate_exposure_multiplier, 1.0)
    gated_ret = pd.Series(s_ret.to_numpy() * exposure, index=idx)

    split_idx = int(len(idx) * cfg.split_ratio)
    slices = {
        "full": slice(0, len(idx)),
        "first_half": slice(0, split_idx),
        "second_half": slice(split_idx, len(idx)),
    }

    out: Dict[str, float] = {
        "gate_days": int(gate_bool.sum()),
        "gate_ratio": float(gate_bool.mean()) if len(gate_bool) else 0.0,
    }

    for name, sl in slices.items():
        m = _window_metrics(gated_ret.iloc[sl], b_ret.iloc[sl], cfg)
        out[f"{name}_strat_cum_ret"] = m["cum_ret"]
        out[f"{name}_excess_ret"] = m["excess_ret"]
        out[f"{name}_max_drawdown"] = m["max_drawdown"]
        out[f"{name}_sharpe"] = m["sharpe"]

    base_vol = float(s_ret.rolling(cfg.horizon_days).std().mean())
    gate_positions = np.flatnonzero(gate_lagged.to_numpy())
    fwd_vols: List[float] = []
    s_arr = s_ret.to_numpy()
    for pos in gate_positions:
        end = pos + cfg.horizon_days
        if end < len(s_arr):
            window = s_arr[pos:end]
            if len(window) >= 5:
                fwd_vols.append(float(np.std(window, ddof=1)))

    out["full_fwd_20d_vol_ratio"] = float(np.mean(fwd_vols) / base_vol) if (fwd_vols and base_vol > 0) else 1.0
    return out


def run_placebo_test(
    strategy_ret: pd.Series,
    benchmark_ret: pd.Series,
    actual_gate_series: pd.Series,
    cfg: SectorGateConfig,
) -> Dict[str, float]:
    idx = strategy_ret.index.union(benchmark_ret.index).sort_values()
    actual_eval = evaluate_gate(strategy_ret, benchmark_ret, actual_gate_series, cfg)
    target_ratio = actual_eval["gate_ratio"]

    rng = np.random.default_rng(cfg.random_seed)
    n = len(idx)
    n_gate = int(round(n * target_ratio))

    rand_cum_rets: List[float] = []
    rand_max_dds: List[float] = []

    for _ in range(cfg.n_random_trials):
        mask = np.zeros(n, dtype=bool)
        if 0 < n_gate < n:
            chosen = rng.choice(n, size=n_gate, replace=False)
            mask[chosen] = True
        rand_gate = pd.Series(mask, index=idx)
        res = evaluate_gate(strategy_ret, benchmark_ret, rand_gate, cfg)
        rand_cum_rets.append(res["full_strat_cum_ret"])
        rand_max_dds.append(res["full_max_drawdown"])

    ret_arr = np.asarray(rand_cum_rets, dtype=float)
    dd_arr = np.asarray(rand_max_dds, dtype=float)
    actual_ret = actual_eval["full_strat_cum_ret"]
    actual_dd = actual_eval["full_max_drawdown"]

    return {
        "trials": cfg.n_random_trials,
        "target_gate_ratio": round(float(target_ratio), 4),
        "actual_cum_ret": round(float(actual_ret), 4),
        "random_cum_ret_mean": round(float(np.mean(ret_arr)), 4),
        "cum_ret_percentile": round(float((ret_arr <= actual_ret).mean() * 100.0), 2),
        "actual_max_dd": round(float(actual_dd), 4),
        "random_max_dd_median": round(float(np.median(dd_arr)), 4),
        "dd_beats_random_pct": round(float((dd_arr >= actual_dd).mean() * 100.0), 2),
    }


def main() -> None:
    cfg = SectorGateConfig()
    close_df, asset_ret_df, sector_map = load_yfinance_market_data(cfg, period="5y")
    ranking_df, summary_df, top_rs_series = compute_sector_metrics(close_df, asset_ret_df, sector_map)

    leader_sweep = []
    for thr in [1, 2, 3, 4]:
        gate = summary_df["strong_sector_count"] < thr
        ev = evaluate_gate(summary_df["strategy_ret"], summary_df["benchmark_ret"], gate, cfg)
        leader_sweep.append({"threshold": thr, **ev})

    top2_rs_sweep = []
    for thr in [-0.06, -0.02, 0.02, 0.06]:
        gate = top_rs_series < thr
        ev = evaluate_gate(summary_df["strategy_ret"], summary_df["benchmark_ret"], gate, cfg)
        top2_rs_sweep.append({"threshold": thr, **ev})

    placebo = run_placebo_test(
        summary_df["strategy_ret"],
        summary_df["benchmark_ret"],
        summary_df["strong_sector_count"] < 3,
        cfg,
    )

    payload = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
            "as_of_date": close_df.index[-1].strftime("%Y-%m-%d"),
            "total_trading_days": int(len(close_df)),
            "total_tickers": int(close_df.shape[1]),
            "total_sectors": int(ranking_df.shape[0]),
            "note": "Live yfinance HK Stock Connect / sector dataset (with demo fallback).",
        },
        "config": {
            "horizon_days": cfg.horizon_days,
            "trading_days_per_year": cfg.trading_days_per_year,
            "n_random_trials": cfg.n_random_trials,
            "split_ratio": cfg.split_ratio,
            "random_seed": cfg.random_seed,
            "lag_signal": cfg.lag_signal,
            "gate_exposure_multiplier": cfg.gate_exposure_multiplier,
        },
        "sector_ranking": ranking_df.to_dict(orient="records"),
        "leader_count_gate_sweep": leader_sweep,
        "top2_rs_gate_sweep": top2_rs_sweep,
        "placebo_test_leader_lt_3": placebo,
    }

    out_path = Path("data/sector_gate_summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()

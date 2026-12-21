def load_yfinance_market_data(
    cfg: SectorGateConfig,
    sector_tickers: Dict[str, List[str]] | None = None,
    period: str = "5y",
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, str]]:
    """以 yfinance 抓取真實日線收盤價與報酬率；失敗或資料不足時回退至 Demo 數據。"""
    if sector_tickers is None:
        sector_tickers = {
            "Healthcare": ["XLV", "IBB", "VHT"],
            "Software": ["IGV", "SKYY", "WCLD"],
            "Semiconductors": ["SMH", "SOXX", "XSD"],
            "Energy": ["XLE", "OIH", "XOP"],
            "Financials": ["XLF", "KBE", "KRE"],
            "Industrials": ["XLI", "ITA", "JETS"],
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

        close_df.index = pd.to_datetime(close_df.index).tz_localize(None)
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

from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
START_DATE = "2006-01-01"

# 1. Universo invertible: 11 sectores + 2 commodities + 4 renta fija
ETFS = [
    "XLK", "XLY", "XLF", "XLI", "XLB", "XLE", "XLRE", "XLP", "XLV", "XLU", "XLC",
    "GLD", "DBC",
    "SHY", "IEF", "TLT", "LQD",
]

# Tickers auxiliares de mercado para construir ratios adelantados
MARKET_PROXIES = ["^VIX", "^VIX3M", "RSP", "SPY", "TIP", "CPER"]

# Series de alta frecuencia en FRED (descarga directa CSV sin API key)
FRED_SERIES = {
    "DGS2": 0,          # Bono Tesoro 2Y (diario)
    "T10Y3M": 0,        # Pendiente curva 10Y - 3M (diario)
    "BAMLH0A0HYM2": 0,  # Spread crédito High Yield (diario)
    "NFCI": 2,          # Condiciones financieras Chicago Fed (semanal, rezago +2d)
    "ICSA": 2,          # Solicitudes iniciales de desempleo (semanal, rezago +2d)
}


def fetch_yahoo_prices(tickers: list[str], start: str) -> pd.DataFrame:
    raw = yf.download(tickers, start=start, auto_adjust=True, progress=False)["Close"]
    if isinstance(raw, pd.Series):
        raw = raw.to_frame()
    return raw.sort_index()


def fetch_fred_series(series_map: dict[str, int], start: str) -> dict[str, pd.Series]:
    output = {}
    for code, lag_days in series_map.items():
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}"
        df = pd.read_csv(url, index_col=0, parse_dates=True)
        s = pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna()
        s = s[s.index >= start]
        if lag_days > 0:
            s.index = s.index + pd.DateOffset(days=lag_days)
        output[code] = s
    return output


def run_etl() -> None:
    print("Descargando precios de ETFs y proxies desde Yahoo Finance...")
    all_yf = list(dict.fromkeys(ETFS + MARKET_PROXIES))
    prices = fetch_yahoo_prices(all_yf, START_DATE)

    # Retornos semanales (viernes a viernes) del universo invertible
    weekly_prices = prices[ETFS].resample("W-FRI").last()
    weekly_returns = weekly_prices.pct_change().dropna(how="all")

    print("Descargando indicadores adelantados desde FRED...")
    fred = fetch_fred_series(FRED_SERIES, START_DATE)

    # Construcción de señales en frecuencia nativa antes de alinear a viernes
    vix_level = prices["^VIX"].resample("W-FRI").last()
    vix_term = (prices["^VIX"] / prices["^VIX3M"]).resample("W-FRI").last()
    breadth_4w = (prices["RSP"] / prices["SPY"]).resample("W-FRI").last().pct_change(4)
    infl_exp_4w = (prices["TIP"] / prices["IEF"]).resample("W-FRI").last().pct_change(4)
    copper_gold_4w = (prices["CPER"] / prices["GLD"]).resample("W-FRI").last().pct_change(4)

    dgs2_chg_4w = fred["DGS2"].resample("W-FRI").last().diff(4)
    curve_10y3m = fred["T10Y3M"].resample("W-FRI").last()
    hy_spread_4w = fred["BAMLH0A0HYM2"].resample("W-FRI").last().diff(4)
    nfci_level = fred["NFCI"].resample("W-FRI").last().ffill()

    # ICSA: desvío % frente a su media móvil de 12 semanas (invertido: menos reclamos = mejor)
    icsa_w = fred["ICSA"].resample("W-FRI").last().ffill()
    claims_signal = -((icsa_w / icsa_w.rolling(12).mean()) - 1.0)

    signals = pd.DataFrame({
        "vix_level": vix_level,
        "vix_term_structure": vix_term,
        "market_breadth_4w": breadth_4w,
        "infl_breakeven_4w": infl_exp_4w,
        "copper_gold_4w": copper_gold_4w,
        "dgs2_change_4w": dgs2_chg_4w,
        "curve_10y3m": curve_10y3m,
        "hy_spread_chg_4w": hy_spread_4w,
        "nfci_conditions": nfci_level,
        "jobless_claims_rel": claims_signal,
    }).ffill()

    # Filtramos desde que la mayoría de señales tienen historia válida (2008 en adelante)
    valid_idx = signals.dropna(thresh=8).index.intersection(weekly_returns.index)
    weekly_returns = weekly_returns.loc[valid_idx]
    signals = signals.loc[valid_idx]

    weekly_returns.to_csv(DATA_DIR / "etf_returns.csv")
    
        # Descargar Benchmark: Russell 3000 (IWV - Total Return)
    iwv_raw = yf.download("IWV", start=START_DATE, auto_adjust=True, progress=False)["Close"]
    if isinstance(iwv_raw, pd.DataFrame):
        iwv_raw = iwv_raw.squeeze()
    iwv_weekly = iwv_raw.resample("W-FRI").last().pct_change().dropna()
    iwv_weekly.name = "IWV"
    iwv_weekly.to_csv(DATA_DIR / "benchmark_returns.csv")

    signals.to_csv(DATA_DIR / "leading_signals.csv")
    print(f"ETL completado: {len(signals)} semanas guardadas en /data.")


if __name__ == "__main__":
    run_etl()
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize

DATA_DIR = Path("data")

# Parámetros estructurales y de gobernanza
Z_WINDOW = 156          # Ventana móvil de 3 años para Z-scores
MIN_TRAIN_WEEKS = 108   # Mínimo de ~2 años para iniciar regresión móvil
HORIZON = 4             # Horizonte de predicción: 4 semanas (filtra ruido semanal)
HALF_LIFE = 26.0        # Vida media (en semanas) para ponderación exponencial
RIDGE_ALPHA = 80.0      # Regularización L2 para estabilizar betas
MAX_WEIGHT = 0.18       # Tope máximo por instrumento (18%)
BASE_RISK_AVERSION = 2.8
SMOOTHING_ALPHA = 0.20  # Ajuste semanal gradual (20% hacia el objetivo nuevo)
REBALANCE_BAND = 0.015  # Banda mínima de rebalanceo: 1.5% por ETF
TC_BPS = 0.0010         # Costo de transacción: 10 bps por rotación

ASSET_CLASSES = {
    "XLK": "Renta Variable", "XLY": "Renta Variable", "XLF": "Renta Variable",
    "XLI": "Renta Variable", "XLB": "Renta Variable", "XLE": "Renta Variable",
    "XLRE": "Renta Variable", "XLP": "Renta Variable", "XLV": "Renta Variable",
    "XLU": "Renta Variable", "XLC": "Renta Variable",
    "GLD": "Commodities", "DBC": "Commodities",
    "SHY": "Renta Fija", "IEF": "Renta Fija", "TLT": "Renta Fija", "LQD": "Renta Fija",
}

STRESS_COLS = ["vix_level", "vix_term_structure", "hy_spread_chg_4w", "nfci_conditions"]


def compute_rolling_zscores(signals: pd.DataFrame) -> pd.DataFrame:
    roll_mean = signals.rolling(Z_WINDOW, min_periods=52).mean()
    roll_std = signals.rolling(Z_WINDOW, min_periods=52).std().replace(0.0, np.nan)
    z = (signals - roll_mean) / roll_std
    return z.clip(-3.0, 3.0).fillna(0.0)


def ewma_weights(n: int, half_life: float) -> np.ndarray:
    ages = np.arange(n - 1, -1, -1, dtype=float)
    w = np.power(0.5, ages / half_life)
    return w * (n / w.sum())


def estimate_expected_returns_and_cov(
    X_hist: np.ndarray,
    Y_fwd4_hist: np.ndarray,
    Y_1w_hist: np.ndarray,
    x_current: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_reg, k = X_hist.shape
    w_reg = ewma_weights(n_reg, HALF_LIFE)
    w_reg_norm = w_reg / w_reg.sum()

    x_mean = w_reg_norm @ X_hist
    y_mean = w_reg_norm @ Y_fwd4_hist
    Xc = X_hist - x_mean
    Yc = Y_fwd4_hist - y_mean

    Xw = Xc * w_reg[:, None]
    gram = Xw.T @ Xc + RIDGE_ALPHA * np.eye(k)
    betas = np.linalg.solve(gram, Xw.T @ Yc)

    mu_4w = y_mean + (x_current - x_mean) @ betas
    mu_macro_ann = mu_4w * (52.0 / HORIZON)

    w_cov = ewma_weights(len(Y_1w_hist), HALF_LIFE)
    w_cov_norm = w_cov / w_cov.sum()
    Yc_1w = Y_1w_hist - (w_cov_norm @ Y_1w_hist)
    cov_ann = ((Yc_1w * w_cov_norm[:, None]).T @ Yc_1w) * 52.0
    cov_shrunk = 0.75 * cov_ann + 0.25 * np.diag(np.diag(cov_ann))

    vol_ann = np.sqrt(np.diag(cov_shrunk))
    mu_prior = 0.35 * vol_ann
    mu_blended = 0.55 * mu_macro_ann + 0.45 * mu_prior

    return mu_blended, cov_shrunk, betas


def optimize_weights(
    mu: np.ndarray,
    cov: np.ndarray,
    prev_w: np.ndarray,
    risk_aversion: float,
) -> np.ndarray:
    n_assets = len(mu)
    cap = max(MAX_WEIGHT, 1.0 / n_assets + 0.02)

    def objective(w: np.ndarray) -> float:
        port_ret = w @ mu
        port_var = w @ cov @ w
        turnover_pen = 0.25 * np.sum((w - prev_w) ** 2)
        return -(port_ret - 0.5 * risk_aversion * port_var - turnover_pen)

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bounds = [(0.0, cap) for _ in range(n_assets)]
    init_w = prev_w if np.isclose(prev_w.sum(), 1.0) else np.full(n_assets, 1.0 / n_assets)

    res = minimize(
        objective,
        init_w,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 300, "ftol": 1e-8},
    )
    if not res.success:
        return init_w
    w_opt = np.clip(res.x, 0.0, cap)
    return w_opt / w_opt.sum()


def apply_rebalance_band(
    w_candidate: np.ndarray,
    prev_w: np.ndarray,
    band: float,
    cap: float,
    emergency: bool = False,
) -> np.ndarray:
    if emergency or not np.isclose(prev_w.sum(), 1.0):
        return w_candidate

    diffs = np.abs(w_candidate - prev_w)
    trade_mask = diffs >= band

    # Si ningún ETF supera la banda mínima, mantener posiciones intactas
    if not np.any(trade_mask):
        return prev_w.copy()

    w_final = prev_w.copy()
    frozen_sum = float(w_final[~trade_mask].sum())
    rem_budget = max(0.0, 1.0 - frozen_sum)

    sub_cand = w_candidate[trade_mask].copy()
    if sub_cand.sum() > 0:
        sub_alloc = sub_cand * (rem_budget / sub_cand.sum())
    else:
        sub_alloc = np.full(trade_mask.sum(), rem_budget / trade_mask.sum())

    # Asegurar que ningún activo ajustado exceda el tope máximo
    for _ in range(5):
        over = sub_alloc > cap
        if not np.any(over):
            break
        excess = float((sub_alloc[over] - cap).sum())
        sub_alloc[over] = cap
        under = ~over
        if np.any(under) and sub_alloc[under].sum() > 0:
            sub_alloc[under] += excess * (sub_alloc[under] / sub_alloc[under].sum())

    w_final[trade_mask] = sub_alloc
    return w_final / w_final.sum()


def run_model() -> None:
    EVAL_START_DATE = "2026-10-01"
    
    returns = pd.read_csv(DATA_DIR / "etf_returns.csv", index_col=0, parse_dates=True)
    signals = pd.read_csv(DATA_DIR / "leading_signals.csv", index_col=0, parse_dates=True)
    bench_series = pd.read_csv(DATA_DIR / "benchmark_returns.csv", index_col=0, parse_dates=True)["IWV"]


    common_idx = returns.index.intersection(signals.index)
    returns = returns.loc[common_idx]
    signals = signals.loc[common_idx]

    z_signals = compute_rolling_zscores(signals)
    fwd4_returns = returns.rolling(HORIZON).sum().shift(-HORIZON)

    assets = list(returns.columns)
    n_total = len(returns)

    weights_records = []
    dates_records = []
    strat_returns = []
    bench_returns = []
    turnovers = []
    stress_scores = []

    prev_weights = pd.Series(0.0, index=assets)
    latest_betas_df = pd.DataFrame(0.0, index=signals.columns, columns=assets)
    latest_mu = pd.Series(0.0, index=assets)
    latest_vol = pd.Series(0.0, index=assets)

    for t in range(MIN_TRAIN_WEEKS, n_total - 1):
        date_t = returns.index[t]

        hist_fwd4 = fwd4_returns.iloc[1 : t - HORIZON + 1]
        valid_counts = hist_fwd4.notna().sum()
        active_assets = valid_counts[valid_counts >= 52].index.tolist()

        sub_fwd4 = hist_fwd4[active_assets].dropna()
        sub_1w = returns.iloc[1 : t + 1][active_assets].dropna()

        X_hist = z_signals.loc[sub_fwd4.index].values
        Y_fwd4_hist = sub_fwd4.values
        Y_1w_hist = sub_1w.values
        x_curr = z_signals.loc[date_t].values

        mu_ann, cov_shrunk, betas = estimate_expected_returns_and_cov(
            X_hist, Y_fwd4_hist, Y_1w_hist, x_curr
        )

        stress_z = float(z_signals.loc[date_t, STRESS_COLS].mean())
        dyn_gamma = BASE_RISK_AVERSION * np.exp(0.35 * max(0.0, stress_z))

        is_first_step = prev_weights.sum() == 0
        prev_active = prev_weights[active_assets].values
        if prev_active.sum() > 0:
            prev_active = prev_active / prev_active.sum()
        else:
            prev_active = np.full(len(active_assets), 1.0 / len(active_assets))

        w_target = optimize_weights(mu_ann, cov_shrunk, prev_active, dyn_gamma)
        w_cand = SMOOTHING_ALPHA * w_target + (1.0 - SMOOTHING_ALPHA) * prev_active
        w_cand = w_cand / w_cand.sum()

        cap = max(MAX_WEIGHT, 1.0 / len(active_assets) + 0.02)
        w_final = apply_rebalance_band(
            w_cand,
            prev_active,
            band=REBALANCE_BAND,
            cap=cap,
            emergency=(is_first_step or stress_z > 1.5),
        )

        full_w = pd.Series(0.0, index=assets)
        full_w[active_assets] = w_final

        next_ret = returns.iloc[t + 1][active_assets].fillna(0.0)
        turnover = float(np.abs(full_w - prev_weights).sum())
        gross_ret = float(w_final @ next_ret.values)
        net_ret = gross_ret - turnover * TC_BPS
        next_date = returns.index[t + 1]
        bench_ret = float(bench_series.get(next_date, 0.0))

        dates_records.append(date_t)
        weights_records.append(full_w.values)
        strat_returns.append(net_ret)
        bench_returns.append(bench_ret)
        turnovers.append(turnover)
        stress_scores.append(stress_z)

        if t == n_total - 2:
            latest_betas_df = pd.DataFrame(0.0, index=signals.columns, columns=assets)
            latest_betas_df[active_assets] = betas
            latest_mu[active_assets] = mu_ann
            latest_vol[active_assets] = np.sqrt(np.diag(cov_shrunk))

        prev_weights = full_w

    weights_df = pd.DataFrame(weights_records, index=dates_records, columns=assets)
    weights_df = weights_df.loc[EVAL_START_DATE:]
    weights_df.to_csv(DATA_DIR / "weekly_weights.csv")

    bt_df = pd.DataFrame({
        "strategy_ret": strat_returns,
        "benchmark_ret": bench_returns,
        "turnover": turnovers,
        "stress_z": stress_scores,
    }, index=dates_records)
    bt_df = bt_df.loc[EVAL_START_DATE:]
    bt_df["strategy_cum"] = (1.0 + bt_df["strategy_ret"]).cumprod()
    bt_df["benchmark_cum"] = (1.0 + bt_df["benchmark_ret"]).cumprod()
    bt_df["strategy_dd"] = bt_df["strategy_cum"] / bt_df["strategy_cum"].cummax() - 1.0
    bt_df["benchmark_dd"] = bt_df["benchmark_cum"] / bt_df["benchmark_cum"].cummax() - 1.0
    bt_df.to_csv(DATA_DIR / "backtest_results.csv")


    curr_w = weights_df.iloc[-1]
    prev_w = weights_df.iloc[-2]
    diff_w = curr_w - prev_w
    alloc_df = pd.DataFrame({
        "clase_activo": [ASSET_CLASSES[a] for a in assets],
        "accion": np.where(np.abs(diff_w) >= 1e-4, "REBALANCEAR", "MANTENER"),
        "peso_actual": curr_w.values,
        "peso_anterior": prev_w.values,
        "cambio_semanal": diff_w.values,
        "ret_esperado_anual": latest_mu.values,
        "volatilidad_anual": latest_vol.values,
    }, index=assets)
    alloc_df.to_csv(DATA_DIR / "current_allocation.csv")
    latest_betas_df.to_csv(DATA_DIR / "latest_betas.csv")

    ann_ret = (1.0 + bt_df["strategy_ret"].mean()) ** 52 - 1.0
    ann_vol = bt_df["strategy_ret"].std() * np.sqrt(52)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
    max_dd = bt_df["strategy_dd"].min()
    rebal_weeks = (bt_df["turnover"] > 1e-4).mean()

    b_ret = (1.0 + bt_df["benchmark_ret"].mean()) ** 52 - 1.0
    b_vol = bt_df["benchmark_ret"].std() * np.sqrt(52)
    b_sharpe = b_ret / b_vol if b_vol > 0 else 0.0
    b_dd = bt_df["benchmark_dd"].min()

    print("\n--- RESULTADOS BACKTEST CON BANDA DE REBALANCEO (1.5%) ---")
    print(f"Estrategia Dinámica -> Retorno Anual: {ann_ret:.2%} | Vol: {ann_vol:.2%} | Sharpe: {sharpe:.2f} | Max DD: {max_dd:.2%}")
    print(f"Benchmark (Russell 3000)     -> Retorno Anual: {b_ret:.2%} | Vol: {b_vol:.2%} | Sharpe: {b_sharpe:.2f} | Max DD: {b_dd:.2%}")
    print(f"Rotación semanal promedio: {bt_df['turnover'].mean():.2%} | Semanas con operación: {rebal_weeks:.1%}")


if __name__ == "__main__":
    run_model()

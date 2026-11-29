import inspect
import os
import uuid
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import scipy.stats as stats
from scipy.special import gammaln
import streamlit as st
import streamlit.components.v1 as components

# ==============================================================================
# 1. PAGE CONFIG, COMPATIBILITY HELPERS & SESSION STATE
# ==============================================================================
st.set_page_config(
    page_title="Victoria 3 Macroeconomics & Bayesian Lab",
    page_icon="🌍",
    layout="wide",
)

_USE_NEW_WIDTH = "width" in inspect.signature(st.button).parameters
STRETCH_KW = {"width": "stretch"} if _USE_NEW_WIDTH else {"use_container_width": True}
PLOT_STRETCH = (
    {"width": "stretch"}
    if "width" in inspect.signature(st.plotly_chart).parameters
    else {"use_container_width": True}
)

FUSO_BR = timezone(timedelta(hours=-3))

for _k, _v in [
    ("bookmarks", []),
    ("bm_form_ver", 0),
    ("tab_jump_target", None),
    ("bookmark_notice", ""),
]:
    if _k not in st.session_state:
        st.session_state[_k] = _v


def ensure_select(key, options, default_val):
    if not options:
        return None
    if key not in st.session_state or st.session_state[key] not in options:
        st.session_state[key] = default_val if default_val in options else options[0]
    return st.session_state[key]


def ensure_multiselect(key, options, default_vals):
    if key not in st.session_state:
        st.session_state[key] = [v for v in default_vals if v in options]
    else:
        valid = [v for v in st.session_state[key] if v in options]
        st.session_state[key] = valid if valid else [v for v in default_vals if v in options]
    return st.session_state[key]


def ensure_slider_range(key, min_yr, max_yr):
    if min_yr >= max_yr:
        st.session_state[key] = (min_yr, max_yr)
        return (min_yr, max_yr)
    if (
        key not in st.session_state
        or not isinstance(st.session_state[key], (tuple, list))
        or len(st.session_state[key]) != 2
    ):
        st.session_state[key] = (min_yr, max_yr)
    else:
        lo, hi = st.session_state[key]
        lo = max(min_yr, min(int(lo), max_yr))
        hi = max(lo, min(int(hi), max_yr))
        st.session_state[key] = (lo, hi)
    return st.session_state[key]


def renumber_bookmarks():
    for idx, bm in enumerate(st.session_state["bookmarks"], start=1):
        bm["id"] = idx


def save_bookmark(tab_name, tab_idx, note, file_label, summary_metrics, snapshot):
    bm_id = len(st.session_state["bookmarks"]) + 1
    now_str = datetime.now(FUSO_BR).strftime("%H:%M:%S")
    bm = {
        "uid": uuid.uuid4().hex,
        "id": bm_id,
        "time": now_str,
        "tab_name": tab_name,
        "tab_idx": tab_idx,
        "note": note.strip() if note else "",
        "file": file_label,
        "summary": summary_metrics,
        "snapshot": dict(snapshot),
    }
    st.session_state["bookmarks"].append(bm)
    renumber_bookmarks()
    label = f" [{bm['note']}]" if bm["note"] else ""
    st.toast(f"🔖 Bookmark #{bm_id} saved ({tab_name}{label})!")


def cb_load_bookmark(uid):
    for bm in st.session_state["bookmarks"]:
        if bm["uid"] == uid:
            for k, v in bm["snapshot"].items():
                st.session_state[k] = v
            st.session_state["tab_jump_target"] = int(bm["tab_idx"])
            note_txt = f" — *{bm['note']}*" if bm["note"] else ""
            st.session_state["bookmark_notice"] = (
                f"🔖 Loaded **Bookmark #{bm['id']}** ({bm['tab_name']}{note_txt}): `{bm['summary']}`"
            )
            break


def cb_discrete_post_to_prior(post_vals):
    for idx, val in enumerate(post_vals):
        st.session_state[f"t5_disc_p_{idx}"] = round(float(val), 4)


if st.session_state.get("tab_jump_target") is not None:
    _jump_idx = int(st.session_state["tab_jump_target"])
    st.session_state["tab_jump_target"] = None
    components.html(
        f"""
        <script>
        (function() {{
            const doc = window.parent.document;
            const tabs = doc.querySelectorAll('button[data-baseweb="tab"]');
            if (tabs && tabs.length > {_jump_idx}) {{
                tabs[{_jump_idx}].click();
                window.parent.scrollTo({{ top: 0, behavior: 'smooth' }});
            }}
        }})();
        </script>
        """,
        height=0,
    )


# ==============================================================================
# 2. CONSTANTS, TAGS & PLOTLY STYLING
# ==============================================================================
VIC3_TAGS = {
    "GBR": "Great Britain", "FRA": "France", "USA": "United States", "GER": "Germany", "PRU": "Prussia",
    "NGF": "North German Federation", "SGF": "South German Federation", "HRE": "Central Europe",
    "RUS": "Russia", "ITA": "Italy", "SPA": "Spain", "IBE": "Iberia", "POR": "Portugal",
    "AUS": "Austria", "KUK": "Austria-Hungary", "TUR": "Ottoman Empire", "BYZ": "Byzantium",
    "SWE": "Sweden", "NOR": "Norway", "DEN": "Denmark", "FIN": "Finland", "SCA": "Scandinavia",
    "BEL": "Belgium", "NET": "Netherlands", "SWI": "Switzerland", "POL": "Poland", "PLC": "Poland-Lithuania",
    "JAP": "Japan", "CHI": "China", "QIN": "Qing", "EIC": "East India Company", "BIC": "British Raj",
    "KOR": "Korea", "DAI": "Dai Nam", "SIA": "Siam", "SIK": "Sikh Empire", "PER": "Persia", "AFG": "Afghanistan",
    "BRM": "Burma", "TIB": "Tibet", "MGL": "Mongolia",
    "BRZ": "Brazil", "PNI": "Riograndense Republic", "MEX": "Mexico", "CAN": "Canada", "HBC": "Hudson Bay Co.",
    "TEX": "Texas", "CSA": "Confederate States", "CUB": "Cuba", "HAI": "Haiti",
    "ARG": "Argentina", "RPL": "Rio de la Plata", "CHL": "Chile", "PEU": "Peru", "PBC": "Peru-Bolivia",
    "COL": "Colombia", "GCO": "Gran Colombia", "NGR": "New Granada", "VNZ": "Venezuela", "ECU": "Ecuador",
    "BOL": "Bolivia", "PAR": "Paraguay", "URU": "Uruguay", "FND": "Federation of the Americas",
    "SAR": "Sardinia-Piedmont", "SIC": "Two Sicilies", "PAP": "Papal States", "TUS": "Tuscany",
    "BAV": "Bavaria", "SAX": "Saxony", "WUR": "Württemberg", "HAN": "Hanover",
    "GRE": "Greece", "SER": "Serbia", "YUG": "Yugoslavia", "ROM": "Romania", "BUL": "Bulgaria",
    "HUN": "Hungary", "UKR": "Ukraine",
    "EGY": "Egypt", "MOR": "Morocco", "ETH": "Ethiopia", "SOK": "Sokoto", "ZUL": "Zulu",
    "SAF": "South Africa", "ORA": "Oranje", "TRN": "Transvaal", "MAD": "Madagascar",
    "DEI": "Dutch East Indies", "JAV": "Java", "AST": "Australia", "PHI": "Philippines",
}

PALETTE = [
    "#2E86AB", "#E84855", "#2A9D8F", "#F4A261", "#9B5DE5",
    "#E76F51", "#00BBF9", "#00F5D4", "#D62828", "#003049",
]


def tag_label(tag):
    return f"{tag} - {VIC3_TAGS.get(tag, tag)}"


def country_pretty(tag):
    return VIC3_TAGS.get(tag, tag)


def infer_played_tag(file_label):
    clean = file_label.replace("☁️ ", "")
    return clean.split("-")[0].upper() if "-" in clean else "UNKNOWN"


def get_scale_menu():
    return [
        dict(
            type="buttons",
            direction="right",
            active=0,
            x=0.0,
            xanchor="left",
            y=1.18,
            yanchor="top",
            bgcolor="rgba(128, 128, 128, 0.15)",
            bordercolor="rgba(128, 128, 128, 0.4)",
            font=dict(size=12),
            buttons=[
                dict(label="Linear", method="relayout", args=[{"yaxis.type": "linear"}]),
                dict(label="Log", method="relayout", args=[{"yaxis.type": "log"}]),
            ],
        )
    ]


# ==============================================================================
# 3. DATA ENGINE & ECONOMETRIC / BAYESIAN TIME-SERIES CORE
# ==============================================================================
@st.cache_data
def load_data(file_source):
    if hasattr(file_source, "seek"):
        file_source.seek(0)
    df_raw = pd.read_csv(file_source)
    df_raw["date"] = pd.to_datetime(df_raw["date"])
    df_raw["gdpc"] = df_raw["gdpc"] / 100000.0
    safe_gdpc = df_raw["gdpc"].replace(0, np.nan)
    df_raw["population"] = df_raw["gdp"] / safe_gdpc
    df_raw["year"] = df_raw["date"].dt.year

    df = df_raw.sort_values("date").groupby(["country", "year"]).last().reset_index()

    for lvl_col, gr_col, log_col in [
        ("gdp", "gdpGrowth", "logGdpGrowth"),
        ("gdpc", "gdpcGrowth", "logGdpcGrowth"),
        ("population", "popGrowth", "logPopGrowth"),
        ("sol", "solGrowth", "logSolGrowth"),
    ]:
        clean_lvl = df[lvl_col].where(df[lvl_col] > 0)
        df[gr_col] = clean_lvl.groupby(df["country"]).pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
        df[log_col] = np.log1p(df[gr_col].where(df[gr_col] > -0.999)).replace([np.inf, -np.inf], np.nan)
    return df


def safe_cagr(start_val, end_val, periods):
    if pd.notnull(start_val) and pd.notnull(end_val) and start_val > 0 and end_val > 0 and periods > 1:
        return (end_val / start_val) ** (1.0 / (periods - 1)) - 1.0
    return np.nan


def rolling_cagr(series, window):
    return series.rolling(window=window, min_periods=1).apply(
        lambda x: np.prod(1.0 + x) ** (1.0 / len(x)) - 1.0 if (np.isfinite(x).all() and (1.0 + x > 0).all()) else np.nan,
        raw=True,
    )


def hp_filter(y, lamb=6.25):
    """Hodrick-Prescott filter (Ravn-Uhlig annual default lambda=6.25)."""
    y_arr = np.asarray(y, dtype=float)
    n = len(y_arr)
    if n < 4 or not np.isfinite(y_arr).all():
        return y_arr.copy(), np.zeros_like(y_arr)
    d = np.zeros((n - 2, n))
    for i in range(n - 2):
        d[i, i], d[i, i + 1], d[i, i + 2] = 1.0, -2.0, 1.0
    trend = np.linalg.solve(np.eye(n) + lamb * (d.T @ d), y_arr)
    return trend, y_arr - trend


def detect_crises(df_country, min_drawdown=0.0):
    df_c = df_country.dropna(subset=["gdp"]).sort_values("year").reset_index(drop=True)
    if df_c.empty:
        return pd.DataFrame(), pd.DataFrame()
    df_c["peak_gdp"] = df_c["gdp"].cummax()
    safe_peak = df_c["peak_gdp"].replace(0, np.nan)
    df_c["drawdown"] = ((df_c["gdp"] - df_c["peak_gdp"]) / safe_peak).fillna(0.0)

    crises, in_crisis, s_yr, min_dd, t_yr = [], False, None, 0.0, None
    for i, row in df_c.iterrows():
        yr, dd = int(row["year"]), float(row["drawdown"])
        if dd < 0:
            if not in_crisis:
                in_crisis, s_yr, min_dd, t_yr = True, (int(df_c.loc[i - 1, "year"]) if i > 0 else yr), dd, yr
            elif dd < min_dd:
                min_dd, t_yr = dd, yr
        elif dd >= 0 and in_crisis:
            in_crisis = False
            if abs(min_dd) >= min_drawdown:
                crises.append({"Peak Year": s_yr, "Trough Year": t_yr, "Recovery Year": yr, "Drawdown": min_dd, "Duration (Yrs)": yr - s_yr, "Recovered": True})
    if in_crisis and abs(min_dd) >= min_drawdown:
        crises.append({"Peak Year": s_yr, "Trough Year": t_yr, "Recovery Year": "Unrecovered", "Drawdown": min_dd, "Duration (Yrs)": max(1, int(df_c["year"].max()) - s_yr), "Recovered": False})
    return df_c, pd.DataFrame(crises)


def empirical_bayes_cagr(df_all, col="logGdpGrowth"):
    summary = []
    for tag, grp in df_all.groupby("country"):
        vals = grp[col].replace([np.inf, -np.inf], np.nan).dropna()
        if len(vals) >= 1:
            m_val = float(vals.mean())
            v_val = float(vals.var(ddof=1)) if len(vals) > 1 else np.nan
            if np.isfinite(m_val):
                summary.append({"Tag": tag, "n": len(vals), "mean": m_val, "var": v_val if (pd.notnull(v_val) and np.isfinite(v_val)) else np.nan})
    s_df = pd.DataFrame(summary)
    if s_df.empty:
        return {}, 0.02, 0.0004

    mature = s_df[(s_df["n"] >= 10) & (s_df["mean"].between(-0.4, 0.4))]
    ref = mature if len(mature) >= 5 else s_df[s_df["mean"].between(-0.5, 0.5)]
    if ref.empty:
        ref = s_df

    mu0 = float(np.average(ref["mean"], weights=ref["n"]))
    mu0 = float(np.clip(mu0, -0.25, 0.25)) if np.isfinite(mu0) else 0.02
    raw_tau2 = float(ref["mean"].var(ddof=1)) if len(ref) > 1 else 0.0004
    tau2 = float(np.clip(raw_tau2, 1e-5, 0.05)) if np.isfinite(raw_tau2) else 0.0004
    valid_vars = ref["var"].dropna()
    valid_vars = valid_vars[np.isfinite(valid_vars) & (valid_vars > 0)]
    pooled_sigma2 = float(np.clip(valid_vars.median(), 1e-5, 0.25)) if not valid_vars.empty else 0.0025

    shrunk_map = {}
    for _, r in s_df.iterrows():
        n_i = r["n"]
        sig2_i = float(r["var"]) if (pd.notnull(r["var"]) and np.isfinite(r["var"]) and n_i >= 5 and r["var"] > 1e-6) else pooled_sigma2
        post_mu = ((1.0 / tau2) * mu0 + (n_i / sig2_i) * r["mean"]) / ((1.0 / tau2) + (n_i / sig2_i))
        shrunk_map[r["Tag"]] = (np.expm1(float(np.clip(post_mu, -0.95, 2.0)))) * 100.0
    return shrunk_map, mu0, tau2


def fit_empirical_beta_prior(df_all, exclude_tag=None, threshold=0.0):
    rates = []
    for tag, grp in df_all.groupby("country"):
        if tag == exclude_tag:
            continue
        g = grp["gdpGrowth"].replace([np.inf, -np.inf], np.nan).dropna()
        if len(g) >= 15:
            rates.append(float((g < threshold).mean()))
    if len(rates) < 4:
        return 1.5, 4.5
    m = float(np.clip(np.mean(rates), 0.02, 0.98))
    v = float(np.var(rates, ddof=1))
    if not np.isfinite(v) or v <= 1e-6 or v >= m * (1.0 - m) * 0.85:
        return round(m * 10.0, 2), round((1.0 - m) * 10.0, 2)
    common = (m * (1.0 - m) / v) - 1.0
    return round(max(0.5, min(50.0, m * common)), 2), round(max(0.5, min(50.0, (1.0 - m) * common)), 2)


def nig_posterior(x, mu0, kappa0, alpha0, beta0, decay=1.0):
    """Exact discounted Normal-Inverse-Gamma conjugate update with exponential decay weights."""
    mu0 = float(mu0) if np.isfinite(mu0) else 0.02
    kappa0 = max(1e-3, float(kappa0) if np.isfinite(kappa0) else 1.0)
    alpha0 = max(1.01, float(alpha0) if np.isfinite(alpha0) else 2.5)
    beta0 = max(1e-6, float(beta0) if np.isfinite(beta0) else 0.0025)

    x_arr = np.asarray(x, dtype=float)
    x_arr = x_arr[np.isfinite(x_arr)]
    n = len(x_arr)
    if n == 0:
        return mu0, kappa0, alpha0, beta0, 0.0, np.nan, np.nan
    w = decay ** np.arange(n - 1, -1, -1, dtype=float)
    n_eff = float(np.sum(w))
    x_bar = float(np.sum(w * x_arr) / n_eff)
    ssd = float(np.sum(w * (x_arr - x_bar) ** 2))
    kappa_n = kappa0 + n_eff
    mu_n = (kappa0 * mu0 + n_eff * x_bar) / kappa_n
    alpha_n = alpha0 + 0.5 * n_eff
    beta_n = max(1e-6, beta0 + 0.5 * ssd + (kappa0 * n_eff * (x_bar - mu0) ** 2) / (2.0 * kappa_n))
    return mu_n, kappa_n, alpha_n, beta_n, n_eff, x_bar, (np.sqrt(ssd / max(n_eff - 1.0, 1.0)))


def safe_cholesky(mat):
    m = 0.5 * (mat + mat.T)
    jitter = 1e-8
    for _ in range(6):
        try:
            return np.linalg.cholesky(m + jitter * np.eye(m.shape[0]))
        except np.linalg.LinAlgError:
            jitter *= 10.0
    eigvals, eigvecs = np.linalg.eigh(m)
    eigvals = np.clip(eigvals, 1e-8, None)
    return np.linalg.cholesky((eigvecs * eigvals) @ eigvecs.T)


def fit_and_simulate_rw_nig(x_obs, last_val, horizon, mu0, decay=1.0, n_sims=2000, seed=1836):
    """Level 1: Discounted Bayesian Random Walk with Drift (NIG)."""
    mu_n, kp_n, al_n, bt_n, n_eff, x_bar, _ = nig_posterior(x_obs, mu0, 1.5, 2.5, 0.0025, decay=decay)
    rng = np.random.default_rng(seed)
    sig2 = stats.invgamma.rvs(a=max(1.01, al_n), scale=max(1e-6, bt_n), size=n_sims, random_state=rng)
    sig = np.sqrt(np.clip(sig2, 1e-8, 2.0))
    mu_draws = rng.normal(loc=mu_n, scale=sig / np.sqrt(kp_n))
    shocks = np.clip(rng.normal(loc=mu_draws[:, None], scale=sig[:, None], size=(n_sims, horizon)), -0.45, 0.45)
    paths = last_val * np.hstack([np.ones((n_sims, 1)), np.exp(np.cumsum(shocks, axis=1))])
    return {
        "paths": paths, "mu_n": mu_n, "kp_n": kp_n, "al_n": al_n, "bt_n": bt_n,
        "n_eff": n_eff, "x_bar": x_bar, "mu0": mu0, "sigma_post": float(np.sqrt(bt_n / max(al_n - 1.0, 0.5))),
        "phi": np.array([]), "alpha_int": mu_n, "long_run_mu": mu_n,
    }


def fit_and_simulate_bayesian_arp(x_obs, last_val, horizon, p_lags, mu0, decay=1.0, n_sims=2000, seed=1836):
    """Level 2: Conjugate Bayesian AR(p) on log-growth with Minnesota-style shrinkage & decay."""
    g = np.asarray(x_obs, dtype=float)
    g = g[np.isfinite(g)]
    n = len(g)
    if n <= p_lags + 3:
        return fit_and_simulate_rw_nig(g, last_val, horizon, mu0, decay=decay, n_sims=n_sims, seed=seed)

    rows_x, rows_y = [], []
    for t in range(p_lags, n):
        lags = [g[t - k] for k in range(1, p_lags + 1)]
        rows_x.append([1.0] + lags)
        rows_y.append(g[t])
    X = np.asarray(rows_x, dtype=float)
    y = np.asarray(rows_y, dtype=float)
    T = len(y)
    w = decay ** np.arange(T - 1, -1, -1, dtype=float)
    n_eff = float(np.sum(w))
    sw = np.sqrt(w)
    Xw = X * sw[:, None]
    yw = y * sw

    # Conjugate NIG regression prior: intercept centered at mu0, AR lags shrunk toward 0
    k_dim = 1 + p_lags
    m0 = np.zeros(k_dim)
    m0[0] = mu0
    v0_inv = np.diag([1.0 / 0.25] + [1.0 / (0.15 / (lag ** 2)) for lag in range(1, p_lags + 1)])
    alpha0, beta0 = 2.5, 0.0025

    vn_inv = v0_inv + Xw.T @ Xw
    Vn = np.linalg.inv(vn_inv)
    mn = Vn @ (v0_inv @ m0 + Xw.T @ yw)
    alpha_n = alpha0 + 0.5 * n_eff
    resid = yw - Xw @ mn
    beta_n = max(1e-6, beta0 + 0.5 * float(resid @ resid + (mn - m0) @ v0_inv @ (mn - m0)))

    # Posterior draws
    rng = np.random.default_rng(seed)
    L_V = safe_cholesky(Vn)
    sig2 = stats.invgamma.rvs(a=max(1.01, alpha_n), scale=beta_n, size=n_sims, random_state=rng)
    sig = np.sqrt(np.clip(sig2, 1e-8, 2.0))
    Z = rng.normal(size=(n_sims, k_dim))
    beta_draws = mn[None, :] + (Z @ L_V.T) * sig[:, None]

    # Enforce stationarity on simulated AR roots so explosive tails don't break levels
    phi_draws = beta_draws[:, 1:]
    sum_abs_phi = np.sum(np.abs(phi_draws), axis=1)
    explosive = sum_abs_phi >= 0.95
    if explosive.any():
        phi_draws[explosive] *= (0.92 / sum_abs_phi[explosive])[:, None]
    alpha_draws = beta_draws[:, 0]

    # Forward simulation starting from the last p_lags realized growth rates
    hist_lags = np.tile(g[-p_lags:][::-1], (n_sims, 1))  # col 0 = g_{T}, col 1 = g_{T-1}
    sim_g = np.zeros((n_sims, horizon))
    eps = rng.normal(size=(n_sims, horizon)) * sig[:, None]
    for h in range(horizon):
        g_next = alpha_draws + np.sum(phi_draws * hist_lags, axis=1) + eps[:, h]
        g_next = np.clip(g_next, -0.45, 0.45)
        sim_g[:, h] = g_next
        if p_lags > 1:
            hist_lags[:, 1:] = hist_lags[:, :-1]
        hist_lags[:, 0] = g_next

    paths = last_val * np.hstack([np.ones((n_sims, 1)), np.exp(np.cumsum(sim_g, axis=1))])
    phi_mean = mn[1:]
    denom = 1.0 - float(np.sum(phi_mean))
    long_run = float(mn[0] / denom) if abs(denom) > 0.08 else float(np.mean(g))

    return {
        "paths": paths, "alpha_int": float(mn[0]), "phi": phi_mean, "Vn": Vn,
        "al_n": alpha_n, "bt_n": beta_n, "n_eff": n_eff, "long_run_mu": long_run,
        "sigma_post": float(np.sqrt(beta_n / max(alpha_n - 1.0, 0.5))),
        "phi_draws": phi_draws, "alpha_draws": alpha_draws,
    }


def fit_and_simulate_bvar1(df_train, horizon, decay=1.0, n_sims=1500, seed=1836):
    """
    Level 3: Joint Conjugate Bayesian VAR(1) on [logGdpcGrowth, logPopGrowth, logSolGrowth].
    Simulates correlated shocks via Matrix Normal-Inverse-Wishart and derives Total GDP = GDP/c * Pop.
    """
    cols = ["logGdpcGrowth", "logPopGrowth", "logSolGrowth"]
    sub = df_train[["year", "gdpc", "population", "sol", "gdp"] + cols].replace([np.inf, -np.inf], np.nan).dropna()
    if len(sub) < 7:
        return None

    Y_all = sub[cols].values  # shape (N, 3)
    Y = Y_all[1:]             # t = 1..N-1
    X = np.hstack([np.ones((len(Y), 1)), Y_all[:-1]])  # [1, y_{t-1}] shape (T, 4)
    T, m_vars = Y.shape
    k_dim = X.shape[1]

    w = decay ** np.arange(T - 1, -1, -1, dtype=float)
    n_eff = float(np.sum(w))
    sw = np.sqrt(w)
    Xw = X * sw[:, None]
    Yw = Y * sw[:, None]

    # Minnesota-style conjugate Matrix Normal-Inverse-Wishart prior
    B0 = np.zeros((k_dim, m_vars))
    B0[0, :] = [0.015, 0.010, 0.008]
    V0_inv = np.diag([1.0 / 0.25, 1.0 / 0.15, 1.0 / 0.15, 1.0 / 0.15])
    nu0 = 6.0
    S0 = (nu0 - m_vars - 1.0) * np.diag([0.0025, 0.0004, 0.0008])

    Vn_inv = V0_inv + Xw.T @ Xw
    Vn = np.linalg.inv(Vn_inv)
    Bn = Vn @ (V0_inv @ B0 + Xw.T @ Yw)
    E_w = Yw - Xw @ Bn
    Sn = S0 + E_w.T @ E_w + (Bn - B0).T @ V0_inv @ (Bn - B0)
    Sn = 0.5 * (Sn + Sn.T) + 1e-7 * np.eye(m_vars)
    nu_n = nu0 + n_eff

    Sigma_post_mean = Sn / max(nu_n - m_vars - 1.0, 1.0)
    std_vec = np.sqrt(np.diag(Sigma_post_mean))
    corr_mat = Sigma_post_mean / np.outer(std_vec, std_vec)

    rng = np.random.default_rng(seed)
    L_V = safe_cholesky(Vn)
    y_last = Y_all[-1].copy()

    gdpc0 = float(sub["gdpc"].iloc[-1])
    pop0 = float(sub["population"].iloc[-1])
    sol0 = float(sub["sol"].iloc[-1])

    sim_gdpc = np.zeros((n_sims, horizon + 1))
    sim_pop = np.zeros((n_sims, horizon + 1))
    sim_sol = np.zeros((n_sims, horizon + 1))
    sim_gdpc[:, 0], sim_pop[:, 0], sim_sol[:, 0] = gdpc0, pop0, sol0

    sig_draws = stats.invwishart.rvs(df=max(m_vars + 2.0, nu_n), scale=Sn, size=n_sims, random_state=rng)
    if sig_draws.ndim == 2:
        sig_draws = sig_draws[None, :, :]

    for s in range(n_sims):
        Sig_s = 0.5 * (sig_draws[s] + sig_draws[s].T)
        L_S = safe_cholesky(Sig_s)
        B_s = Bn + L_V @ rng.normal(size=(k_dim, m_vars)) @ L_S.T
        c_s = B_s[0, :]
        A_s = B_s[1:, :].T  # y_t = c + A y_{t-1} + eps

        # Stationarity guard via spectral radius
        eig_max = float(np.max(np.abs(np.linalg.eigvals(A_s))))
        if eig_max >= 0.96:
            A_s *= (0.93 / eig_max)

        y_curr = y_last.copy()
        cum = np.zeros(m_vars)
        eps_s = rng.normal(size=(horizon, m_vars)) @ L_S.T
        for h in range(horizon):
            y_curr = np.clip(c_s + A_s @ y_curr + eps_s[h], [-0.40, -0.25, -0.25], [0.40, 0.25, 0.25])
            cum += y_curr
            sim_gdpc[s, h + 1] = gdpc0 * np.exp(cum[0])
            sim_pop[s, h + 1] = pop0 * np.exp(cum[1])
            sim_sol[s, h + 1] = sol0 * np.exp(cum[2])

    sim_gdp = sim_gdpc * sim_pop  # Exact macroeconomic identity: GDP = GDP/c * Population

    return {
        "paths_gdp": sim_gdp, "paths_gdpc": sim_gdpc, "paths_pop": sim_pop, "paths_sol": sim_sol,
        "Bn": Bn, "A1": Bn[1:, :].T, "c": Bn[0, :], "Sigma_mean": Sigma_post_mean,
        "corr_mat": corr_mat, "n_eff": n_eff, "last_year": int(sub["year"].iloc[-1]),
    }


def gamma_poisson_predictive_pmf(k_vals, alpha_post, beta_rate_post, exposure=1.0):
    p = beta_rate_post / (beta_rate_post + exposure)
    k_arr = np.asarray(k_vals, dtype=float)
    log_p = gammaln(k_arr + alpha_post) - gammaln(alpha_post) - gammaln(k_arr + 1.0) + alpha_post * np.log(p) + k_arr * np.log(1.0 - p)
    return np.exp(log_p)


def analytical_mode(kind, p1, p2):
    if kind == "beta":
        if p1 > 1.0 and p2 > 1.0:
            return (p1 - 1.0) / (p1 + p2 - 2.0)
        if p1 <= 1.0 and p2 > 1.0:
            return 0.0
        if p1 > 1.0 and p2 <= 1.0:
            return 1.0
        return np.nan
    if kind == "gamma_rate":
        return (p1 - 1.0) / p2 if p1 >= 1.0 else 0.0
    return np.nan


def get_perf_stats(series):
    g = series.replace([np.inf, -np.inf], np.nan).dropna()
    if g.empty:
        return ["N/A"] * 5
    gm = stats.gmean(1.0 + g) - 1.0 if (1.0 + g > 0).all() else np.nan
    return [f"{gm:.2%}" if pd.notnull(gm) else "N/A", f"{g.median():.2%}", f"{g.max():.2%}", f"{g.min():.2%}", f"{g.std():.2%}"]


def get_growth_decomp_summary(df_run):
    i_gdp, f_gdp = df_run["gdp"].iloc[0], df_run["gdp"].iloc[-1]
    i_gdpc, f_gdpc = df_run["gdpc"].iloc[0], df_run["gdpc"].iloc[-1]
    i_pop, f_pop = df_run["population"].iloc[0], df_run["population"].iloc[-1]
    ln_gdp = np.log(f_gdp / i_gdp) if (i_gdp > 0 and f_gdp > 0) else 0.0
    s_int = (np.log(f_gdpc / i_gdpc) / ln_gdp) if (ln_gdp != 0 and i_gdpc > 0 and f_gdpc > 0) else 0.0
    s_ext = (np.log(f_pop / i_pop) / ln_gdp) if (ln_gdp != 0 and i_pop > 0 and f_pop > 0) else 0.0
    return [f"£{i_gdp:,.2f}M → £{f_gdp:,.2f}M", f"{s_int:.1%}", f"{s_ext:.1%}"], s_int, s_ext


# ==============================================================================
# 4. REUSABLE PLOTLY VISUALIZATION SUITE
# ==============================================================================
def plot_bayesian_density_plotly(
    x_grid, pri_pdf, pos_pdf, ci_low, ci_high, ci_level,
    title, x_label, pri_name, pos_name, is_pct_axis=False, post_mean=None
):
    fig = go.Figure()
    x_fmt = ".1%" if is_pct_axis else ".3f"
    hover_x = f"%{{x:{x_fmt}}}"

    fig.add_trace(go.Scatter(x=x_grid, y=pri_pdf, mode="lines", name=f"Prior: {pri_name}", line=dict(color="#6c757d", width=2, dash="dash"), hovertemplate=f"<b>Prior</b> ({hover_x}): %{{y:.4f}}<extra></extra>"))
    fig.add_trace(go.Scatter(x=x_grid, y=pos_pdf, mode="lines", name=f"Posterior: {pos_name}", line=dict(color="#E84855", width=2.8), hovertemplate=f"<b>Posterior</b> ({hover_x}): %{{y:.4f}}<extra></extra>"))

    mask = (x_grid >= ci_low) & (x_grid <= ci_high)
    if mask.any():
        fig.add_trace(go.Scatter(
            x=np.concatenate([x_grid[mask], x_grid[mask][::-1]]),
            y=np.concatenate([pos_pdf[mask], np.zeros(mask.sum())]),
            fill="toself", fillcolor="rgba(232, 72, 85, 0.22)",
            line=dict(color="rgba(255,255,255,0)"), name=f"{int(ci_level*100)}% Credible Interval", hoverinfo="skip",
        ))
    if post_mean is not None and np.isfinite(post_mean):
        fig.add_vline(x=post_mean, line_dash="dot", line_color="#1D3557", annotation_text=f"Mean: {post_mean:{x_fmt}}", annotation_position="top right")

    fig.update_layout(
        title=dict(text=title, font=dict(size=16), x=0.5, xanchor="center"),
        xaxis=dict(title=x_label, tickformat=".0%" if is_pct_axis else None, showgrid=True, gridcolor="rgba(128,128,128,0.2)"),
        yaxis=dict(title="Density", showgrid=True, gridcolor="rgba(128,128,128,0.2)"),
        hovermode="x unified", height=410, updatemenus=get_scale_menu(),
        margin=dict(t=85, b=35, l=15, r=15),
        legend=dict(orientation="h", yanchor="bottom", y=-0.26, xanchor="center", x=0.5),
    )
    st.plotly_chart(fig, **PLOT_STRETCH)


def plot_fan_chart(hist_years, hist_vals, fut_years, paths, title, y_title, actual_years=None, actual_vals=None, color_rgb="46, 134, 171"):
    q05, q25, q50, q75, q95 = np.percentile(paths, [5, 25, 50, 75, 95], axis=0)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=hist_years, y=hist_vals, mode="lines", name="Training History",
        line=dict(color="#1D3557", width=2.8), hovertemplate="<b>History</b>: %{y:,.2f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=np.concatenate([fut_years, fut_years[::-1]]), y=np.concatenate([q95, q05[::-1]]),
        fill="toself", fillcolor=f"rgba({color_rgb}, 0.16)", line=dict(color="rgba(255,255,255,0)"),
        name="90% Credible Band", hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=np.concatenate([fut_years, fut_years[::-1]]), y=np.concatenate([q75, q25[::-1]]),
        fill="toself", fillcolor=f"rgba({color_rgb}, 0.34)", line=dict(color="rgba(255,255,255,0)"),
        name="50% Credible Band", hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=fut_years, y=q50, mode="lines", name="Median Forecast",
        line=dict(color="#E84855", width=2.5, dash="dash"), hovertemplate="<b>Median</b>: %{y:,.2f}<extra></extra>",
    ))
    if actual_years is not None and actual_vals is not None and len(actual_years) > 0:
        fig.add_trace(go.Scatter(
            x=actual_years, y=actual_vals, mode="lines+markers", name="Realized Actual (Out-of-Sample)",
            line=dict(color="#2A9D8F", width=3.0), marker=dict(size=5),
            hovertemplate="<b>Realized</b>: %{y:,.2f}<extra></extra>",
        ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=16), x=0.5, xanchor="center"),
        xaxis=dict(title="Year", showgrid=True, gridcolor="rgba(128,128,128,0.2)"),
        yaxis=dict(title=y_title, showgrid=True, gridcolor="rgba(128,128,128,0.2)"),
        hovermode="x unified", height=420, updatemenus=get_scale_menu(),
        margin=dict(t=85, b=35, l=15, r=15),
        legend=dict(orientation="h", yanchor="bottom", y=-0.26, xanchor="center", x=0.5),
    )
    st.plotly_chart(fig, **PLOT_STRETCH)
    return q05, q25, q50, q75, q95


def plot_decomp_pair(df_run, run_name, ma_window, x_range=None):
    r_start, r_end = (int(df_run["year"].min()), int(df_run["year"].max())) if not df_run.empty else ("N/A", "N/A")
    xaxis_cfg = dict(showgrid=True, gridcolor="rgba(128, 128, 128, 0.2)")
    if x_range is not None:
        xaxis_cfg["range"] = x_range

    fig1 = go.Figure()
    fig1.add_trace(go.Bar(x=df_run["year"], y=df_run["gdpcGrowth"], name="Intensive (Productivity)", marker_color="#E76F51", hovertemplate="<b>Intensive</b>: %{y:.2%}<extra></extra>"))
    fig1.add_trace(go.Bar(x=df_run["year"], y=df_run["popGrowth"], name="Extensive (Demographics)", marker_color="#2A9D8F", hovertemplate="<b>Extensive</b>: %{y:.2%}<extra></extra>"))
    fig1.add_trace(go.Scatter(x=df_run["year"], y=df_run["gdpGrowth"], mode="lines+markers", name="Total GDP Growth", line=dict(color="#1D3557", width=2.5), hovertemplate="<b>Total Growth</b>: %{y:.2%}<extra></extra>"))
    fig1.update_layout(
        barmode="relative", title=dict(text=f"{run_name} — Annual Decomposition ({r_start}-{r_end})", font=dict(size=16), x=0.5, xanchor="center"),
        yaxis=dict(title="Annual Contribution", tickformat=".1%", showgrid=True, gridcolor="rgba(128, 128, 128, 0.2)", zeroline=True, zerolinecolor="#888888", zerolinewidth=1.5),
        xaxis=xaxis_cfg, hovermode="x unified", height=390, margin=dict(t=60, b=20, l=10, r=10),
    )
    st.plotly_chart(fig1, **PLOT_STRETCH)

    fig2 = go.Figure()
    fig2.add_trace(go.Bar(x=df_run["year"], y=rolling_cagr(df_run["gdpcGrowth"], ma_window), name="Trend Intensive", marker_color="#E76F51", hovertemplate="<b>Trend Intensive</b>: %{y:.2%}<extra></extra>"))
    fig2.add_trace(go.Bar(x=df_run["year"], y=rolling_cagr(df_run["popGrowth"], ma_window), name="Trend Extensive", marker_color="#2A9D8F", hovertemplate="<b>Trend Extensive</b>: %{y:.2%}<extra></extra>"))
    fig2.add_trace(go.Scatter(x=df_run["year"], y=rolling_cagr(df_run["gdpGrowth"], ma_window), mode="lines+markers", name="Trend GDP", line=dict(color="#1D3557", width=2.5), hovertemplate="<b>Trend GDP</b>: %{y:.2%}<extra></extra>"))
    fig2.update_layout(
        barmode="relative", title=dict(text=f"{run_name} — Structural Decomposition ({ma_window}-Yr CAGR) ({r_start}-{r_end})", font=dict(size=16), x=0.5, xanchor="center"),
        yaxis=dict(title="Trend Contribution", tickformat=".1%", showgrid=True, gridcolor="rgba(128, 128, 128, 0.2)", zeroline=True, zerolinecolor="#888888", zerolinewidth=1.5),
        xaxis=xaxis_cfg, hovermode="x unified", height=390, margin=dict(t=60, b=20, l=10, r=10),
    )
    st.plotly_chart(fig2, **PLOT_STRETCH)


def render_comparison_suite(d1, d2, n1, n2, short1, short2, start_yr, end_yr, ma_win, vol_win, section_prefix=""):
    c1_hex, c2_hex = "#2E86AB", "#E84855"
    st.subheader(f"{section_prefix}Head-to-Head Trajectories")

    def plot_pair(col, title, y_title, is_pct=False):
        fig = go.Figure()
        roll1 = rolling_cagr(d1[col], ma_win) if is_pct else d1[col].rolling(window=ma_win, min_periods=1).mean()
        roll2 = rolling_cagr(d2[col], ma_win) if is_pct else d2[col].rolling(window=ma_win, min_periods=1).mean()
        t_lbl = f"{ma_win}-Yr CAGR" if is_pct else f"{ma_win}-Yr Trend"
        val_fmt = ".2%" if is_pct else ".2f"

        fig.add_trace(go.Scatter(x=d1["year"], y=roll1, mode="lines", name=f"{n1} {t_lbl}", line=dict(color=c1_hex, width=1.5, dash="dash"), hovertemplate=f"<b>{n1} {t_lbl}</b>: %{{y:{val_fmt}}}<extra></extra>"))
        fig.add_trace(go.Scatter(x=d2["year"], y=roll2, mode="lines", name=f"{n2} {t_lbl}", line=dict(color=c2_hex, width=1.5, dash="dash"), hovertemplate=f"<b>{n2} {t_lbl}</b>: %{{y:{val_fmt}}}<extra></extra>"))
        fig.add_trace(go.Scatter(x=d1["year"], y=d1[col], mode="lines", name=f"{n1} Data", line=dict(color=c1_hex, width=2.5), hovertemplate=f"<b>{n1} Data</b>: %{{y:{val_fmt}}}<extra></extra>"))
        fig.add_trace(go.Scatter(x=d2["year"], y=d2[col], mode="lines", name=f"{n2} Data", line=dict(color=c2_hex, width=2.5), hovertemplate=f"<b>{n2} Data</b>: %{{y:{val_fmt}}}<extra></extra>"))
        fig.update_layout(
            title=dict(text=f"{title} ({start_yr}-{end_yr})", font=dict(size=17), x=0.5, xanchor="center"),
            xaxis=dict(title="Year", showgrid=True, gridcolor="rgba(128, 128, 128, 0.2)"),
            yaxis=dict(title=y_title, tickformat=".1%" if is_pct else None, showgrid=True, gridcolor="rgba(128, 128, 128, 0.2)", zeroline=True, zerolinecolor="#888888", zerolinewidth=1.5),
            hovermode="x unified", height=380, updatemenus=[] if is_pct else get_scale_menu(), margin=dict(t=85, b=30, l=10, r=10),
        )
        st.plotly_chart(fig, **PLOT_STRETCH)

    col_a, col_b = st.columns(2)
    with col_a:
        plot_pair("gdp", f"Total GDP: {n1} vs {n2}", "£ Millions")
        plot_pair("gdpc", f"GDP per Capita: {n1} vs {n2}", "£")
        plot_pair("population", f"Population: {n1} vs {n2}", "Millions")
        plot_pair("sol", f"Standard of Living: {n1} vs {n2}", "Index")
    with col_b:
        plot_pair("gdpGrowth", f"GDP Growth Rate: {n1} vs {n2}", "Rate (%)", True)
        plot_pair("gdpcGrowth", f"GDP/c Growth Rate: {n1} vs {n2}", "Rate (%)", True)
        plot_pair("popGrowth", f"Population Growth Rate: {n1} vs {n2}", "Rate (%)", True)
        plot_pair("solGrowth", f"SoL Growth Rate: {n1} vs {n2}", "Rate (%)", True)

    st.divider()
    st.subheader(f"{section_prefix}Growth Accounting Comparison")
    x_rng = [start_yr - 0.5, end_yr + 0.5]
    dc1, dc2 = st.columns(2)
    with dc1:
        plot_decomp_pair(d1, n1, ma_win, x_range=x_rng)
    with dc2:
        plot_decomp_pair(d2, n2, ma_win, x_range=x_rng)

    st.divider()
    st.subheader(f"{section_prefix}Productivity Convergence & Bayesian Outgrowth Edge")
    combined = pd.DataFrame({
        "target_gdpc": d1.set_index("year")["gdpc"], "bench_gdpc": d2.set_index("year")["gdpc"],
        "target_g": d1.set_index("year")["gdpcGrowth"], "bench_g": d2.set_index("year")["gdpcGrowth"],
    }).dropna()

    conv_summary = {}
    if not combined.empty:
        c_start, c_end = int(combined.index.min()), int(combined.index.max())
        combined["catchup_ratio"] = combined["target_gdpc"] / combined["bench_gdpc"]
        combined["velocity"] = combined["target_g"] - combined["bench_g"]
        years = combined.index

        wins, n_obs = int((combined["velocity"] > 0).sum()), len(combined)
        post_beta = stats.beta(1 + wins, 1 + (n_obs - wins))
        p_outgrow, ci_lo, ci_hi = post_beta.mean(), post_beta.ppf(0.025), post_beta.ppf(0.975)

        init_r, final_r = float(combined["catchup_ratio"].iloc[0]), float(combined["catchup_ratio"].iloc[-1])
        net_spread = (final_r - init_r) * 100.0
        g1_cagr = stats.gmean(1.0 + combined["target_g"]) - 1.0 if (1.0 + combined["target_g"] > 0).all() else np.nan
        g2_cagr = stats.gmean(1.0 + combined["bench_g"]) - 1.0 if (1.0 + combined["bench_g"] > 0).all() else np.nan

        if final_r >= 1.0:
            parity_str = "Parity Reached"
        elif pd.notnull(g1_cagr) and pd.notnull(g2_cagr) and g1_cagr > g2_cagr:
            yrs_to_par = np.log(1.0 / final_r) / np.log((1.0 + g1_cagr) / (1.0 + g2_cagr))
            parity_str = f"~{yrs_to_par:.1f} yrs (by {int(c_end + np.ceil(yrs_to_par))})"
        else:
            parity_str = "Diverging / Stalled"

        conv_summary = {
            "init_r": init_r, "final_r": final_r, "net_spread": net_spread,
            "g1_cagr": g1_cagr, "g2_cagr": g2_cagr, "p_outgrow": p_outgrow,
            "ci_lo": ci_lo, "ci_hi": ci_hi, "wins": wins, "n_obs": n_obs, "parity_str": parity_str,
        }

        km1, km2, km3, km4 = st.columns(4)
        km1.metric("Final Productivity Ratio", f"{final_r:.1%}", f"{net_spread:+.1f} pp")
        km2.metric(f"Bayesian P({short1} Outgrows {short2})", f"{p_outgrow:.1%}", f"95% CI [{ci_lo:.0%}, {ci_hi:.0%}]", delta_color="off")
        km3.metric("Outperformance Years", f"{wins} / {n_obs}", f"{wins/n_obs:.0%} raw share", delta_color="off")
        km4.metric("Implied Parity Horizon", parity_str)

        fig_conv = go.Figure()
        fig_conv.add_trace(go.Scatter(x=years, y=combined["catchup_ratio"], mode="lines+markers", name=f"{n1} / {n2} Ratio", line=dict(color=c1_hex, width=2.5), hovertemplate="<b>Productivity Ratio</b>: %{y:.2%}<extra></extra>"))
        fig_conv.add_hline(y=1.0, line_dash="dash", line_color="#D62828", annotation_text="Productivity Parity (100%)", annotation_position="top right")
        fig_conv.update_layout(
            title=dict(text=f"Productivity Convergence: {n1} relative to {n2} ({c_start}-{c_end})", font=dict(size=17), x=0.5, xanchor="center"),
            xaxis=dict(title="Year", showgrid=True, gridcolor="rgba(128, 128, 128, 0.2)"),
            yaxis=dict(title="GDP/c Ratio", tickformat=".1%", showgrid=True, gridcolor="rgba(128, 128, 128, 0.2)"),
            hovermode="x unified", height=400, margin=dict(t=60, b=20, l=10, r=10),
        )
        st.plotly_chart(fig_conv, **PLOT_STRETCH)

        fig_vel = go.Figure(go.Bar(x=years, y=combined["velocity"], marker_color=np.where(combined["velocity"] >= 0, "#2A9D8F", "#E84855"), name="Catch-up Spread", hovertemplate="<b>Growth Rate Spread</b>: %{y:+.2%}<extra></extra>"))
        fig_vel.update_layout(
            title=dict(text=f"Convergence Velocity ({short1} GDP/c Growth minus {short2} GDP/c Growth) ({c_start}-{c_end})", font=dict(size=17), x=0.5, xanchor="center"),
            xaxis=dict(title="Year", showgrid=True, gridcolor="rgba(128, 128, 128, 0.2)"),
            yaxis=dict(title="Annual Spread (%)", tickformat="+.1%", showgrid=True, gridcolor="rgba(128, 128, 128, 0.2)", zeroline=True, zerolinecolor="#888888", zerolinewidth=1.5),
            hovermode="x unified", height=360, margin=dict(t=60, b=20, l=10, r=10),
        )
        st.plotly_chart(fig_vel, **PLOT_STRETCH)

    st.divider()
    st.subheader(f"{section_prefix}Comparative Macroeconomic Volatility")
    vc1, vc2 = st.columns(2)
    with vc1:
        for df_sub, lbl in [(d1, n1), (d2, n2)]:
            y0, y1 = (int(df_sub["year"].min()), int(df_sub["year"].max())) if not df_sub.empty else ("N/A", "N/A")
            fig_b = go.Figure(go.Bar(x=df_sub["year"], y=df_sub["gdpGrowth"], marker_color=np.where(df_sub["gdpGrowth"] >= 0, "#2A9D8F", "#E76F51"), name=lbl, hovertemplate=f"<b>{lbl}</b>: %{{y:.2%}}<extra></extra>"))
            fig_b.update_layout(
                title=dict(text=f"{lbl} — Expansion vs Contraction ({y0}-{y1})", font=dict(size=15), x=0.5, xanchor="center"),
                xaxis=dict(title="Year", showgrid=True, gridcolor="rgba(128, 128, 128, 0.2)", range=x_rng),
                yaxis=dict(tickformat=".1%", showgrid=True, gridcolor="rgba(128, 128, 128, 0.2)", zeroline=True, zerolinecolor="#888888", zerolinewidth=1.5),
                hovermode="x unified", height=280, margin=dict(t=50, b=20, l=10, r=10),
            )
            st.plotly_chart(fig_b, **PLOT_STRETCH)
    with vc2:
        fig_v = go.Figure()
        fig_v.add_trace(go.Scatter(x=d1["year"], y=d1["gdpGrowth"].rolling(window=vol_win, min_periods=2).std(), mode="lines+markers", name=f"{n1} Volatility", line=dict(color=c1_hex, width=2.5), hovertemplate=f"<b>{n1} Volatility</b>: %{{y:.2%}}<extra></extra>"))
        fig_v.add_trace(go.Scatter(x=d2["year"], y=d2["gdpGrowth"].rolling(window=vol_win, min_periods=2).std(), mode="lines+markers", name=f"{n2} Volatility", line=dict(color=c2_hex, width=2.5), hovertemplate=f"<b>{n2} Volatility</b>: %{{y:.2%}}<extra></extra>"))
        fig_v.update_layout(
            title=dict(text=f"Comparative Macroeconomic Volatility ({vol_win}-Yr) ({start_yr}-{end_yr})", font=dict(size=17), x=0.5, xanchor="center"),
            xaxis=dict(title="Year", showgrid=True, gridcolor="rgba(128, 128, 128, 0.2)"),
            yaxis=dict(title="Standard Deviation", tickformat=".1%", showgrid=True, gridcolor="rgba(128, 128, 128, 0.2)"),
            hovermode="x unified", height=580, margin=dict(t=60, b=20, l=10, r=10),
        )
        st.plotly_chart(fig_v, **PLOT_STRETCH)

    st.divider()
    st.subheader(f"{section_prefix}Performance & Convergence Tables")
    stats_tbl = pd.DataFrame({
        "Metric": ["CAGR", "Median", "Max", "Min", "Std Dev"],
        f"{short1} GDP Gr": get_perf_stats(d1["gdpGrowth"]), f"{short2} GDP Gr": get_perf_stats(d2["gdpGrowth"]),
        f"{short1} GDP/c Gr": get_perf_stats(d1["gdpcGrowth"]), f"{short2} GDP/c Gr": get_perf_stats(d2["gdpcGrowth"]),
        f"{short1} SoL Gr": get_perf_stats(d1["solGrowth"]), f"{short2} SoL Gr": get_perf_stats(d2["solGrowth"]),
        f"{short1} Pop Gr": get_perf_stats(d1["popGrowth"]), f"{short2} Pop Gr": get_perf_stats(d2["popGrowth"]),
    })
    decomp_1, _, _ = get_growth_decomp_summary(d1)
    decomp_2, _, _ = get_growth_decomp_summary(d2)
    decomp_tbl = pd.DataFrame({"Component": ["Total GDP Span", "Intensive Share (Productivity)", "Extensive Share (Demographics)"], n1: decomp_1, n2: decomp_2})

    tc1, tc2 = st.columns(2)
    with tc1:
        st.write(f"**Comparative Performance Statistics: {short1} vs {short2}**")
        st.dataframe(stats_tbl, hide_index=True, **STRETCH_KW)
        st.write("**Growth Accounting Decomposition Comparison**")
        st.dataframe(decomp_tbl, hide_index=True, **STRETCH_KW)
    with tc2:
        if conv_summary:
            conv_tbl = pd.DataFrame({
                "Convergence Metric": [
                    "Initial Productivity Ratio", "Final Productivity Ratio", "Net Convergence Spread",
                    f"{n1} GDP/c CAGR", f"{n2} GDP/c CAGR",
                    f"Bayesian P({short1} Outgrows {short2}) [95% CI]", "Implied Parity Horizon",
                ],
                "Result": [
                    f"{conv_summary['init_r']:.2%}", f"{conv_summary['final_r']:.2%}", f"{conv_summary['net_spread']:+.2f} percentage points",
                    f"{conv_summary['g1_cagr']:.2%}" if pd.notnull(conv_summary["g1_cagr"]) else "N/A",
                    f"{conv_summary['g2_cagr']:.2%}" if pd.notnull(conv_summary["g2_cagr"]) else "N/A",
                    f"{conv_summary['p_outgrow']:.1%} [{conv_summary['ci_lo']:.1%}, {conv_summary['ci_hi']:.1%}]",
                    conv_summary["parity_str"],
                ],
            })
            st.write(f"**Convergence Dynamics Summary: {short1} vs {short2}**")
            st.dataframe(conv_tbl, hide_index=True, **STRETCH_KW)
    return conv_summary


# ==============================================================================
# 5. SIDEBAR & FILE DISCOVERY
# ==============================================================================
st.title("🌍 Victoria 3 Macroeconomic & Bayesian Analytics Suite")

if st.session_state.get("bookmark_notice"):
    st.info(st.session_state["bookmark_notice"])
    st.session_state["bookmark_notice"] = ""

with st.sidebar:
    st.markdown("### 📂 Analyze Your Campaign")
    st.write("Upload `.csv` exports to analyze them instantly. Files stay in your browser session and are never stored on a server.")
    uploaded_files = st.file_uploader("Upload CSVs", type=["csv"], accept_multiple_files=True)

    st.divider()
    st.markdown("### ⚙️ Analytics Settings")
    default_crisis_thresh = st.slider(
        "Default Crisis Threshold (% GDP Drop):", min_value=0.0, max_value=15.0, value=2.0, step=0.5,
        help="Minimum peak-to-trough GDP drawdown required to count as a macroeconomic crisis.",
    ) / 100.0
    hp_lambda_global = st.number_input(
        "HP Filter Smoothing (λ):", min_value=1.0, max_value=1000.0, value=6.25, step=1.0,
        help="Ravn-Uhlig standard for annual macro data is 6.25 (classic textbook is 100).",
    )

    st.divider()
    st.markdown("### ☕ Support the Project")
    st.write("If this dashboard helped analyze your campaign, consider supporting its development!")
    st.markdown("[**☕ Buy me a Coffee / Ko-fi**](https://ko-fi.com/YOUR_USERNAME)")
    st.divider()
    st.write("**Chave Pix Aleatória (Brazil):**")
    st.code("1c6eff73-ffa1-4297-8eda-622ca1a57d9d", language="text")

local_csvs = sorted([f for f in os.listdir(".") if f.endswith(".csv")])
file_options = {f: f for f in local_csvs}
if uploaded_files:
    for uf in uploaded_files:
        file_options[f"☁️ {uf.name}"] = uf

if not file_options:
    st.error("No CSV files found. Please upload a campaign file in the sidebar.")
    st.stop()

csv_files = list(file_options.keys())


# ==============================================================================
# 6. MAIN TABS
# ==============================================================================
n_bm = len(st.session_state["bookmarks"])
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "🌍 1. Global Landscape",
    "🔍 2. Single Economy Dossier",
    "⚔️ 3. Bilateral & Convergence",
    "📊 4. Cross-Campaign Meta-Analysis",
    "🎲 5. Bayesian Risk Lab",
    "🔮 6. Bayesian Forecasting Studio",
    f"🔖 7. Bookmarks ({n_bm})",
])


# ==============================================================================
# TAB 1: GLOBAL LANDSCAPE
# ==============================================================================
with tab1:
    st.header("The Great Power Race")
    ensure_select("t1_file", csv_files, csv_files[0])
    selected_file_t1 = st.selectbox("Select Campaign Data:", csv_files, key="t1_file")
    played_sigla_t1 = infer_played_tag(selected_file_t1)
    df_t1 = load_data(file_options[selected_file_t1])

    latest_rank = df_t1.dropna(subset=["gdp"]).groupby("country").last().reset_index().sort_values(by="gdp", ascending=False)
    all_tags_t1 = latest_rank["country"].tolist()
    default_tags = latest_rank["country"].head(8).tolist()
    if played_sigla_t1 in all_tags_t1 and played_sigla_t1 not in default_tags:
        default_tags.append(played_sigla_t1)

    if st.session_state.get("t1_last_file") != selected_file_t1:
        st.session_state["t1_tags"] = default_tags
        st.session_state["t1_last_file"] = selected_file_t1
    ensure_multiselect("t1_tags", all_tags_t1, default_tags)

    c_t1_sel, c_t1_bm_in, c_t1_bm_btn = st.columns([3.0, 1.2, 0.8])
    with c_t1_sel:
        selected_tags = st.multiselect("Select Nations to Compare:", options=all_tags_t1, format_func=tag_label, key="t1_tags")
    with c_t1_bm_in:
        t1_note = st.text_input("Bookmark Note:", placeholder="e.g. Top 8 GPs", key="t1_bm_note")
    with c_t1_bm_btn:
        st.write("")
        st.write("")
        if st.button("🔖 Save View", key="t1_save_bm", **STRETCH_KW):
            save_bookmark(
                "1. Global Landscape", 0, t1_note, selected_file_t1,
                f"Nations: {', '.join(selected_tags[:6])}{'...' if len(selected_tags) > 6 else ''}",
                {"t1_file": selected_file_t1, "t1_last_file": selected_file_t1, "t1_tags": list(selected_tags)},
            )

    if selected_tags:
        filtered_df = df_t1[df_t1["country"].isin(selected_tags)].copy()
        g_start, g_end = int(filtered_df["year"].min()), int(filtered_df["year"].max())

        def plot_multitrace(col, title, y_title, is_indexed=False):
            fig = go.Figure()
            for i, tag in enumerate(selected_tags):
                c_data = filtered_df[filtered_df["country"] == tag].sort_values("year")
                if c_data.empty:
                    continue
                base_val = c_data[col].iloc[0]
                if is_indexed and (pd.isna(base_val) or base_val == 0):
                    continue
                y_vals = (c_data[col] / base_val * 100.0) if is_indexed else c_data[col]
                color = "#2E86AB" if tag == played_sigla_t1 else PALETTE[i % len(PALETTE)]
                trace_name = f"{'⭐ ' if tag == played_sigla_t1 else ''}{country_pretty(tag)} ({tag})"
                fig.add_trace(go.Scatter(
                    x=c_data["year"], y=y_vals, mode="lines", name=trace_name,
                    line=dict(color=color, width=3.5 if tag == played_sigla_t1 else 2.0),
                    hovertemplate=f"<b>{trace_name}</b>: %{{y:{'.1f' if is_indexed else '.2f'}}}<extra></extra>",
                ))
            fig.update_layout(
                title=dict(text=f"{title} ({g_start}-{g_end})", font=dict(size=17), x=0.5, xanchor="center"),
                xaxis=dict(title="Year", showgrid=True, gridcolor="rgba(128, 128, 128, 0.2)"),
                yaxis=dict(title=y_title, showgrid=True, gridcolor="rgba(128, 128, 128, 0.2)"),
                height=440, hovermode="x unified", updatemenus=get_scale_menu(), margin=dict(t=85, b=30, l=10, r=10),
            )
            st.plotly_chart(fig, **PLOT_STRETCH)

        col1, col2 = st.columns(2)
        with col1:
            plot_multitrace("gdp", "Total GDP", "Gross Domestic Product (£ Millions)")
            plot_multitrace("gdpc", "GDP per Capita", "GDP per Capita (£)")
            plot_multitrace("population", "Total Population", "Population (Millions)")
        with col2:
            plot_multitrace("gdp", "GDP Indexed", "Indexed GDP (100 = Base Year)", is_indexed=True)
            plot_multitrace("sol", "Standard of Living", "Standard of Living Index")
            plot_multitrace("population", "Population Indexed", "Indexed Population (100 = Base Year)", is_indexed=True)

        st.divider()
        st.subheader("Global Dataset Master Summary (with Empirical Bayes Shrinkage)")
        shrunk_cagr_map, global_mu0, _ = empirical_bayes_cagr(df_t1, col="logGdpGrowth")
        st.caption(
            f"💡 **Bayes Shrunk CAGR** pulls short-lived or hyper-volatile nations gently toward the cross-sectional baseline "
            f"(**{np.expm1(global_mu0)*100:.2f}%**) while leaving long-lived empires almost unchanged."
        )

        master_records = []
        for tag in df_t1["country"].unique():
            c_df = df_t1[(df_t1["country"] == tag) & (df_t1["gdp"].notnull())].sort_values("year")
            if len(c_df) < 2:
                continue
            yrs = len(c_df)
            master_records.append({
                "Tag": tag,
                "Country": f"⭐ {country_pretty(tag)}" if tag == played_sigla_t1 else country_pretty(tag),
                "Span": f"{int(c_df['year'].min())}-{int(c_df['year'].max())}", "Yrs": yrs,
                "Final GDP": c_df["gdp"].iloc[-1], "GDP CAGR": safe_cagr(c_df["gdp"].iloc[0], c_df["gdp"].iloc[-1], yrs) * 100.0,
                "Bayes Shrunk CAGR": shrunk_cagr_map.get(tag, np.nan),
                "Final GDP/c": c_df["gdpc"].iloc[-1], "GDP/c CAGR": safe_cagr(c_df["gdpc"].iloc[0], c_df["gdpc"].iloc[-1], yrs) * 100.0,
                "Final SoL": c_df["sol"].iloc[-1], "SoL CAGR": safe_cagr(c_df["sol"].iloc[0], c_df["sol"].iloc[-1], yrs) * 100.0,
                "Final Pop": c_df["population"].iloc[-1], "Pop CAGR": safe_cagr(c_df["population"].iloc[0], c_df["population"].iloc[-1], yrs) * 100.0,
            })

        if master_records:
            master_df = pd.DataFrame(master_records).sort_values("Final GDP", ascending=False)
            st.dataframe(
                master_df, hide_index=True,
                column_config={
                    "Final GDP": st.column_config.NumberColumn("Final GDP", format="£%.2fM"),
                    "GDP CAGR": st.column_config.NumberColumn("GDP CAGR", format="%.2f%%"),
                    "Bayes Shrunk CAGR": st.column_config.NumberColumn("Bayes Shrunk CAGR", format="%.2f%%"),
                    "Final GDP/c": st.column_config.NumberColumn("Final GDP/c", format="£%.2f"),
                    "GDP/c CAGR": st.column_config.NumberColumn("GDP/c CAGR", format="%.2f%%"),
                    "Final SoL": st.column_config.NumberColumn("Final SoL", format="%.2f"),
                    "SoL CAGR": st.column_config.NumberColumn("SoL CAGR", format="%.2f%%"),
                    "Final Pop": st.column_config.NumberColumn("Final Pop", format="%.2fM"),
                    "Pop CAGR": st.column_config.NumberColumn("Pop CAGR", format="%.2f%%"),
                },
                **STRETCH_KW,
            )


# ==============================================================================
# TAB 2: SINGLE ECONOMY DOSSIER
# ==============================================================================
with tab2:
    st.header("Single Economy Dossier")
    ensure_select("t2_file", csv_files, csv_files[0])
    selected_file_t2 = st.selectbox("Select Campaign Data:", csv_files, key="t2_file")
    played_sigla_t2 = infer_played_tag(selected_file_t2)
    df_t2 = load_data(file_options[selected_file_t2])
    available_tags_t2 = sorted(df_t2.dropna(subset=["gdp"])["country"].unique().tolist())

    if st.session_state.get("t2_last_file") != selected_file_t2:
        st.session_state["t2_target"] = played_sigla_t2 if played_sigla_t2 in available_tags_t2 else available_tags_t2[0]
        st.session_state.pop("t2_slider", None)
        st.session_state["t2_last_file"] = selected_file_t2
    ensure_select("t2_target", available_tags_t2, played_sigla_t2)

    col_t2_1, col_t2_2, col_t2_3, col_t2_4 = st.columns([1.2, 2.0, 0.9, 1.1])
    with col_t2_1:
        target_tag = st.selectbox("Target Economy:", options=available_tags_t2, format_func=tag_label, key="t2_target")

    country_df = df_t2[df_t2["country"] == target_tag].sort_values("year").reset_index(drop=True)
    min_yr, max_yr = int(country_df["year"].min()), int(country_df["year"].max())
    ensure_slider_range("t2_slider", min_yr, max_yr)

    with col_t2_2:
        start_year, end_year = st.slider("Timeline Range:", min_value=min_yr, max_value=max_yr, key="t2_slider") if min_yr < max_yr else (min_yr, max_yr)
    with col_t2_3:
        ma_window = st.number_input("Trend Window:", min_value=1, max_value=50, value=10, key="t2_ma")
        vol_window = st.number_input("Volatility Window:", min_value=2, max_value=50, value=10, key="t2_vol")
    with col_t2_4:
        t2_note = st.text_input("Bookmark Note:", placeholder="e.g. Industrial Boom", key="t2_bm_note")
        if st.button("🔖 Save Dossier", key="t2_save_bm", **STRETCH_KW):
            save_bookmark(
                "2. Single Economy Dossier", 1, t2_note, selected_file_t2,
                f"{country_pretty(target_tag)} ({target_tag}) | {start_year}-{end_year}",
                {"t2_file": selected_file_t2, "t2_last_file": selected_file_t2, "t2_target": target_tag, "t2_slider": (start_year, end_year), "t2_ma": ma_window, "t2_vol": vol_window},
            )

    p_df = country_df[(country_df["year"] >= start_year) & (country_df["year"] <= end_year)].copy().reset_index(drop=True)
    country_name = country_pretty(target_tag)

    if p_df.empty:
        st.warning("No data available for the selected timeframe.")
    else:
        p_df_dd, crises_df = detect_crises(p_df, min_drawdown=default_crisis_thresh)
        _, s_int_kpi, _ = get_growth_decomp_summary(p_df)
        gdp_cagr_kpi = safe_cagr(p_df["gdp"].iloc[0], p_df["gdp"].iloc[-1], len(p_df))
        sol_delta = p_df["sol"].iloc[-1] - p_df["sol"].iloc[0]
        max_dd_val = float(p_df_dd["drawdown"].min()) if not p_df_dd.empty else 0.0

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Final GDP", f"£{p_df['gdp'].iloc[-1]:,.2f}M", f"{gdp_cagr_kpi:.2%} CAGR" if pd.notnull(gdp_cagr_kpi) else None, delta_color="off")
        k2.metric("Final GDP per Capita", f"£{p_df['gdpc'].iloc[-1]:,.2f}", f"{s_int_kpi:.0%} Intensive Growth", delta_color="off")
        k3.metric("Final Standard of Living", f"{p_df['sol'].iloc[-1]:.2f}", f"{sol_delta:+.2f} since {start_year}")
        k4.metric(f"Crises (≥{default_crisis_thresh:.1%} drop)", f"{len(crises_df)}", f"Max DD: {max_dd_val:.1%}", delta_color="off")

        def plot_metric(y_col, title, y_title, color, is_pct=False):
            fig = go.Figure()
            roll = rolling_cagr(p_df[y_col], ma_window) if is_pct else p_df[y_col].rolling(window=ma_window, min_periods=1).mean()
            t_lbl = f"{ma_window}-Yr CAGR" if is_pct else f"{ma_window}-Yr Trend"
            val_fmt = ".2%" if is_pct else ".2f"
            fig.add_trace(go.Scatter(x=p_df["year"], y=roll, mode="lines", name=t_lbl, line=dict(color="rgba(150, 150, 150, 0.7)", width=2, dash="dash"), hovertemplate=f"<b>{t_lbl}</b>: %{{y:{val_fmt}}}<extra></extra>"))
            fig.add_trace(go.Scatter(x=p_df["year"], y=p_df[y_col], mode="lines+markers", name=title, line=dict(color=color, width=2.5), marker=dict(size=4), hovertemplate=f"<b>{title}</b>: %{{y:{val_fmt}}}<extra></extra>"))
            fig.update_layout(
                title=dict(text=f"{country_name} — {title} ({start_year}-{end_year})", font=dict(size=17), x=0.5, xanchor="center"),
                xaxis=dict(title="Year", showgrid=True, gridcolor="rgba(128, 128, 128, 0.2)"),
                yaxis=dict(title=y_title, tickformat=".1%" if is_pct else None, zeroline=True, zerolinecolor="#888888", zerolinewidth=1.5, showgrid=True, gridcolor="rgba(128, 128, 128, 0.2)"),
                hovermode="x unified", height=360, updatemenus=[] if is_pct else get_scale_menu(), margin=dict(t=85, b=30, l=10, r=10),
            )
            st.plotly_chart(fig, **PLOT_STRETCH)

        st.subheader("Macroeconomic Trajectories")
        c1, c2 = st.columns(2)
        with c1:
            plot_metric("gdp", "Total GDP", "£ Millions", "#2E86AB")
            plot_metric("gdpc", "GDP per Capita", "£", "#E84855")
            plot_metric("population", "Total Population", "Millions", "#2A9D8F")
            plot_metric("sol", "Standard of Living", "Index", "#9B5DE5")
        with c2:
            plot_metric("gdpGrowth", "Annual GDP Growth", "Rate (%)", "#F4A261", True)
            plot_metric("gdpcGrowth", "Annual GDP/c Growth", "Rate (%)", "#E76F51", True)
            plot_metric("popGrowth", "Annual Population Growth", "Rate (%)", "#264653", True)
            plot_metric("solGrowth", "Annual SoL Growth", "Rate (%)", "#8338EC", True)

        st.divider()
        st.subheader(f"Hodrick–Prescott Business Cycle Decomposition (λ = {hp_lambda_global:g})")
        valid_hp = p_df[p_df["gdp"] > 0].copy()
        if len(valid_hp) >= 6:
            hp_trend_log, hp_cycle = hp_filter(np.log(valid_hp["gdp"].values), lamb=hp_lambda_global)
            valid_hp["hp_trend_gdp"] = np.exp(hp_trend_log)
            valid_hp["output_gap"] = hp_cycle

            chp1, chp2 = st.columns(2)
            with chp1:
                fig_hpt = go.Figure()
                fig_hpt.add_trace(go.Scatter(x=valid_hp["year"], y=valid_hp["gdp"], mode="lines", name="Actual GDP", line=dict(color="#2E86AB", width=2.5), hovertemplate="<b>Actual</b>: £%{y:,.2f}M<extra></extra>"))
                fig_hpt.add_trace(go.Scatter(x=valid_hp["year"], y=valid_hp["hp_trend_gdp"], mode="lines", name="HP Potential Trend", line=dict(color="#E84855", width=2.2, dash="dash"), hovertemplate="<b>HP Trend</b>: £%{y:,.2f}M<extra></extra>"))
                fig_hpt.update_layout(
                    title=dict(text=f"{country_name} — Actual vs Potential GDP", font=dict(size=16), x=0.5, xanchor="center"),
                    xaxis=dict(title="Year", showgrid=True, gridcolor="rgba(128,128,128,0.2)"),
                    yaxis=dict(title="GDP (£ Millions)", showgrid=True, gridcolor="rgba(128,128,128,0.2)"),
                    hovermode="x unified", height=360, updatemenus=get_scale_menu(), margin=dict(t=85, b=20, l=10, r=10),
                )
                st.plotly_chart(fig_hpt, **PLOT_STRETCH)
            with chp2:
                fig_gap = go.Figure(go.Bar(x=valid_hp["year"], y=valid_hp["output_gap"], marker_color=np.where(valid_hp["output_gap"] >= 0, "#2A9D8F", "#E84855"), name="Output Gap", hovertemplate="<b>Output Gap</b>: %{y:+.2%}<extra></extra>"))
                fig_gap.update_layout(
                    title=dict(text=f"{country_name} — Cyclical Output Gap (% Deviation from Trend)", font=dict(size=16), x=0.5, xanchor="center"),
                    xaxis=dict(title="Year", showgrid=True, gridcolor="rgba(128,128,128,0.2)"),
                    yaxis=dict(title="Gap (%)", tickformat="+.1%", zeroline=True, zerolinecolor="#888", showgrid=True, gridcolor="rgba(128,128,128,0.2)"),
                    hovermode="x unified", height=360, margin=dict(t=60, b=20, l=10, r=10),
                )
                st.plotly_chart(fig_gap, **PLOT_STRETCH)

            with st.expander("📐 Formula & Intuition: Hodrick–Prescott (HP) Filter"):
                st.latex(r"\min_{\{\tau_t\}} \sum_{t=1}^{T} \left(\ln \text{GDP}_t - \tau_t\right)^2 + \lambda \sum_{t=2}^{T-1} \left[(\tau_{t+1} - \tau_t) - (\tau_t - \tau_{t-1})\right]^2")
                st.markdown(
                    f"The HP filter splits log-GDP into a smooth **Potential Trend** ($\\tau_t$) and a short-run **Output Gap** ($c_t = \\ln \\text{{GDP}}_t - \\tau_t$). "
                    f"The penalty $\\lambda = {hp_lambda_global:g}$ controls how stiff the trend is: higher $\\lambda$ makes the trend smoother and attributes larger swings to the business cycle."
                )

        st.divider()
        st.subheader("Structural Growth Accounting")
        c3, c4 = st.columns(2)
        with c3:
            fig_decomp = go.Figure()
            fig_decomp.add_trace(go.Bar(x=p_df["year"], y=p_df["gdpcGrowth"], name="Intensive (Productivity)", marker_color="#E76F51", hovertemplate="<b>Intensive</b>: %{y:.2%}<extra></extra>"))
            fig_decomp.add_trace(go.Bar(x=p_df["year"], y=p_df["popGrowth"], name="Extensive (Demographics)", marker_color="#2A9D8F", hovertemplate="<b>Extensive</b>: %{y:.2%}<extra></extra>"))
            fig_decomp.add_trace(go.Scatter(x=p_df["year"], y=p_df["gdpGrowth"], mode="lines+markers", name="Total GDP Growth", line=dict(color="#1D3557", width=2.5), hovertemplate="<b>Total Growth</b>: %{y:.2%}<extra></extra>"))
            fig_decomp.update_layout(
                barmode="relative", title=dict(text=f"{country_name} — Annual Growth Decomposition ({start_year}-{end_year})", font=dict(size=16), x=0.5, xanchor="center"),
                yaxis=dict(tickformat=".1%", showgrid=True, gridcolor="rgba(128, 128, 128, 0.2)", zeroline=True, zerolinecolor="#888888", zerolinewidth=1.5),
                xaxis=dict(showgrid=True, gridcolor="rgba(128, 128, 128, 0.2)"), hovermode="x unified", height=390, margin=dict(t=60, b=20, l=10, r=10),
            )
            st.plotly_chart(fig_decomp, **PLOT_STRETCH)
        with c4:
            fig_trend = go.Figure()
            fig_trend.add_trace(go.Bar(x=p_df["year"], y=rolling_cagr(p_df["gdpcGrowth"], ma_window), name="Trend Intensive", marker_color="#E76F51", hovertemplate="<b>Trend Intensive</b>: %{y:.2%}<extra></extra>"))
            fig_trend.add_trace(go.Bar(x=p_df["year"], y=rolling_cagr(p_df["popGrowth"], ma_window), name="Trend Extensive", marker_color="#2A9D8F", hovertemplate="<b>Trend Extensive</b>: %{y:.2%}<extra></extra>"))
            fig_trend.add_trace(go.Scatter(x=p_df["year"], y=rolling_cagr(p_df["gdpGrowth"], ma_window), mode="lines+markers", name="Trend GDP", line=dict(color="#1D3557", width=2.5), hovertemplate="<b>Trend GDP</b>: %{y:.2%}<extra></extra>"))
            fig_trend.update_layout(
                barmode="relative", title=dict(text=f"{country_name} — Structural Decomposition ({ma_window}-Yr CAGR) ({start_year}-{end_year})", font=dict(size=16), x=0.5, xanchor="center"),
                yaxis=dict(tickformat=".1%", showgrid=True, gridcolor="rgba(128, 128, 128, 0.2)", zeroline=True, zerolinecolor="#888888", zerolinewidth=1.5),
                xaxis=dict(showgrid=True, gridcolor="rgba(128, 128, 128, 0.2)"), hovermode="x unified", height=390, margin=dict(t=60, b=20, l=10, r=10),
            )
            st.plotly_chart(fig_trend, **PLOT_STRETCH)

        st.divider()
        st.subheader("Volatility & Crises")
        c5, c6 = st.columns(2)
        with c5:
            fig_boom = go.Figure(go.Bar(x=p_df["year"], y=p_df["gdpGrowth"], marker_color=np.where(p_df["gdpGrowth"] >= 0, "#2A9D8F", "#E76F51"), name="GDP Growth", hovertemplate="<b>Growth</b>: %{y:.2%}<extra></extra>"))
            fig_boom.update_layout(
                title=dict(text=f"{country_name} — Economic Expansion vs Contraction ({start_year}-{end_year})", font=dict(size=16), x=0.5, xanchor="center"),
                yaxis=dict(tickformat=".1%", showgrid=True, gridcolor="rgba(128, 128, 128, 0.2)", zeroline=True, zerolinecolor="#888888", zerolinewidth=1.5),
                xaxis=dict(showgrid=True, gridcolor="rgba(128, 128, 128, 0.2)"), hovermode="x unified", height=350, margin=dict(t=60, b=20, l=10, r=10),
            )
            st.plotly_chart(fig_boom, **PLOT_STRETCH)
        with c6:
            fig_vol = go.Figure(go.Scatter(x=p_df["year"], y=p_df["gdpGrowth"].rolling(window=vol_window, min_periods=2).std(), mode="lines+markers", name="Volatility", line=dict(color="#9B5DE5", width=2.5), hovertemplate="<b>Volatility</b>: %{y:.2%}<extra></extra>"))
            fig_vol.update_layout(
                title=dict(text=f"{country_name} — Macroeconomic Volatility ({vol_window}-Yr) ({start_year}-{end_year})", font=dict(size=16), x=0.5, xanchor="center"),
                yaxis=dict(tickformat=".1%", showgrid=True, gridcolor="rgba(128, 128, 128, 0.2)", zeroline=True, zerolinecolor="#888888", zerolinewidth=1.5),
                xaxis=dict(showgrid=True, gridcolor="rgba(128, 128, 128, 0.2)"), hovermode="x unified", height=350, margin=dict(t=60, b=20, l=10, r=10),
            )
            st.plotly_chart(fig_vol, **PLOT_STRETCH)

        st.divider()
        st.subheader("Dossier Master Tables")
        stats_df = pd.DataFrame({
            "Metric": ["CAGR", "Median", "Max", "Min", "Std. Dev"],
            "GDP Growth": get_perf_stats(p_df["gdpGrowth"]), "GDPpC Growth": get_perf_stats(p_df["gdpcGrowth"]),
            "SoL Growth": get_perf_stats(p_df["solGrowth"]), "Pop Growth": get_perf_stats(p_df["popGrowth"]),
        })
        i_gdp, f_gdp = p_df["gdp"].iloc[0], p_df["gdp"].iloc[-1]
        i_gdpc, f_gdpc = p_df["gdpc"].iloc[0], p_df["gdpc"].iloc[-1]
        i_pop, f_pop = p_df["population"].iloc[0], p_df["population"].iloc[-1]
        _, s_int, s_ext = get_growth_decomp_summary(p_df)
        decomp_df = pd.DataFrame({
            "Component": ["Total Expansion", "Intensive (Productivity)", "Extensive (Demographics)"],
            "Initial": [f"£{i_gdp:,.2f}M", f"£{i_gdpc:,.2f}", f"{i_pop:,.2f}M"],
            "Final": [f"£{f_gdp:,.2f}M", f"£{f_gdpc:,.2f}", f"{f_pop:,.2f}M"],
            "Share": ["100.0%", f"{s_int:.1%}", f"{s_ext:.1%}"],
        })
        if not crises_df.empty:
            crisis_disp = crises_df.sort_values(by="Drawdown").head(6).copy()
            crisis_disp["Drawdown"] = crisis_disp["Drawdown"].apply(lambda x: f"{x:.2%}")
            crisis_disp["Duration"] = crisis_disp.apply(lambda r: f"{r['Duration (Yrs)']} yrs" if r["Recovered"] else f">{r['Duration (Yrs)']} yrs", axis=1)
            crisis_disp = crisis_disp[["Peak Year", "Trough Year", "Recovery Year", "Drawdown", "Duration"]]
        else:
            crisis_disp = pd.DataFrame([{"Message": f"No contractions ≥ {default_crisis_thresh:.1%} detected."}])

        c7, c8 = st.columns(2)
        with c7:
            st.write("**General Performance Stats**")
            st.dataframe(stats_df, hide_index=True, **STRETCH_KW)
            st.write("**Growth Accounting Breakdown**")
            st.dataframe(decomp_df, hide_index=True, **STRETCH_KW)
        with c8:
            st.write(f"**Top Economic Crises Leaderboard (Threshold ≥ {default_crisis_thresh:.1%})**")
            st.dataframe(crisis_disp, hide_index=True, **STRETCH_KW)


# ==============================================================================
# TAB 3: BILATERAL & CONVERGENCE
# ==============================================================================
with tab3:
    st.header("Bilateral & Convergence Analysis")
    ensure_select("t3_file", csv_files, csv_files[0])
    selected_file_t3 = st.selectbox("Select Campaign Data:", csv_files, key="t3_file")
    played_sigla_t3 = infer_played_tag(selected_file_t3)
    df_t3 = load_data(file_options[selected_file_t3])
    available_tags_t3 = sorted(df_t3.dropna(subset=["gdp"])["country"].unique().tolist())

    if st.session_state.get("t3_last_file") != selected_file_t3:
        st.session_state["t3_tag1"] = played_sigla_t3 if played_sigla_t3 in available_tags_t3 else available_tags_t3[0]
        st.session_state["t3_tag2"] = "GBR" if "GBR" in available_tags_t3 else (available_tags_t3[1] if len(available_tags_t3) > 1 else available_tags_t3[0])
        st.session_state.pop("t3_slider", None)
        st.session_state["t3_last_file"] = selected_file_t3
    ensure_select("t3_tag1", available_tags_t3, played_sigla_t3)
    ensure_select("t3_tag2", available_tags_t3, "GBR")

    col_t3_1, col_t3_2, col_t3_3, col_t3_4, col_t3_5 = st.columns([1.1, 1.1, 1.8, 0.85, 1.0])
    with col_t3_1:
        tag1 = st.selectbox("Target Nation:", options=available_tags_t3, format_func=tag_label, key="t3_tag1")
    with col_t3_2:
        tag2 = st.selectbox("Benchmark / Rival:", options=available_tags_t3, format_func=tag_label, key="t3_tag2")

    df_t = df_t3[df_t3["country"] == tag1].copy().reset_index(drop=True)
    df_b = df_t3[df_t3["country"] == tag2].copy().reset_index(drop=True)
    if df_t.empty or df_b.empty:
        st.warning("Insufficient data for the selected pair.")
    else:
        min_b_yr, max_b_yr = min(int(df_t["year"].min()), int(df_b["year"].min())), max(int(df_t["year"].max()), int(df_b["year"].max()))
        ensure_slider_range("t3_slider", min_b_yr, max_b_yr)
        with col_t3_3:
            b_start, b_end = st.slider("Common Historical Range:", min_value=min_b_yr, max_value=max_b_yr, key="t3_slider") if min_b_yr < max_b_yr else (min_b_yr, max_b_yr)
        with col_t3_4:
            b_ma = st.number_input("Trend Win:", min_value=1, max_value=50, value=10, key="t3_ma")
            b_vol = st.number_input("Vol Win:", min_value=2, max_value=50, value=10, key="t3_vol")
        with col_t3_5:
            t3_note = st.text_input("Bookmark Note:", placeholder="e.g. Catch-up Era", key="t3_bm_note")
            if st.button("🔖 Save Pair", key="t3_save_bm", **STRETCH_KW):
                save_bookmark(
                    "3. Bilateral & Convergence", 2, t3_note, selected_file_t3,
                    f"{tag1} vs {tag2} | {b_start}-{b_end}",
                    {"t3_file": selected_file_t3, "t3_last_file": selected_file_t3, "t3_tag1": tag1, "t3_tag2": tag2, "t3_slider": (b_start, b_end), "t3_ma": b_ma, "t3_vol": b_vol},
                )

        d1 = df_t[(df_t["year"] >= b_start) & (df_t["year"] <= b_end)].sort_values("year").reset_index(drop=True)
        d2 = df_b[(df_b["year"] >= b_start) & (df_b["year"] <= b_end)].sort_values("year").reset_index(drop=True)
        if not d1.empty and not d2.empty:
            render_comparison_suite(d1, d2, f"{country_pretty(tag1)} ({tag1})", f"{country_pretty(tag2)} ({tag2})", tag1, tag2, b_start, b_end, b_ma, b_vol, section_prefix="Bilateral ")
        else:
            st.warning("No overlapping rows in the chosen year range.")


# ==============================================================================
# TAB 4: CROSS-CAMPAIGN META-ANALYSIS
# ==============================================================================
with tab4:
    st.header("Cross-Campaign Meta-Analysis")
    if len(csv_files) < 2:
        st.info("Cross-campaign analysis requires at least 2 CSV files. Upload another campaign in the sidebar.")
    else:
        ensure_select("t4_f1", csv_files, csv_files[0])
        ensure_select("t4_f2", csv_files, csv_files[1])
        col_t4_f1, col_t4_f2 = st.columns(2)
        with col_t4_f1:
            file_meta_1 = st.selectbox("First Campaign File (Run 1):", csv_files, key="t4_f1")
            played_t4_1 = infer_played_tag(file_meta_1)
        with col_t4_f2:
            file_meta_2 = st.selectbox("Second Campaign File (Run 2):", csv_files, key="t4_f2")
            played_t4_2 = infer_played_tag(file_meta_2)

        df_meta_1, df_meta_2 = load_data(file_options[file_meta_1]), load_data(file_options[file_meta_2])
        tags_meta_1 = sorted(df_meta_1.dropna(subset=["gdp"])["country"].unique().tolist())
        tags_meta_2 = sorted(df_meta_2.dropna(subset=["gdp"])["country"].unique().tolist())

        if st.session_state.get("t4_last_files") != (file_meta_1, file_meta_2):
            st.session_state["t4_tag1"] = played_t4_1 if played_t4_1 in tags_meta_1 else tags_meta_1[0]
            st.session_state["t4_tag2"] = played_t4_2 if played_t4_2 in tags_meta_2 else tags_meta_2[0]
            st.session_state.pop("t4_slider", None)
            st.session_state["t4_last_files"] = (file_meta_1, file_meta_2)
        ensure_select("t4_tag1", tags_meta_1, played_t4_1)
        ensure_select("t4_tag2", tags_meta_2, played_t4_2)

        col_t4_1, col_t4_2, col_t4_3, col_t4_4, col_t4_5 = st.columns([1.1, 1.1, 1.8, 0.85, 1.0])
        with col_t4_1:
            meta_tag1 = st.selectbox("Nation in Run 1:", tags_meta_1, format_func=tag_label, key="t4_tag1")
        with col_t4_2:
            meta_tag2 = st.selectbox("Nation in Run 2:", tags_meta_2, format_func=tag_label, key="t4_tag2")

        d1_m_temp = df_meta_1[df_meta_1["country"] == meta_tag1].copy().reset_index(drop=True)
        d2_m_temp = df_meta_2[df_meta_2["country"] == meta_tag2].copy().reset_index(drop=True)
        if d1_m_temp.empty or d2_m_temp.empty:
            st.warning("Insufficient data for the selected countries.")
        else:
            min_m_yr, max_m_yr = min(int(d1_m_temp["year"].min()), int(d2_m_temp["year"].min())), max(int(d1_m_temp["year"].max()), int(d2_m_temp["year"].max()))
            ensure_slider_range("t4_slider", min_m_yr, max_m_yr)
            with col_t4_3:
                m_start, m_end = st.slider("Cross-Campaign Timeline Range:", min_value=min_m_yr, max_value=max_m_yr, key="t4_slider") if min_m_yr < max_m_yr else (min_m_yr, max_m_yr)
            with col_t4_4:
                m_ma = st.number_input("Trend Win:", min_value=1, max_value=50, value=10, key="t4_ma")
                m_vol = st.number_input("Vol Win:", min_value=2, max_value=50, value=10, key="t4_vol")
            with col_t4_5:
                t4_note = st.text_input("Bookmark Note:", placeholder="e.g. LF vs Interv.", key="t4_bm_note")
                if st.button("🔖 Save Meta", key="t4_save_bm", **STRETCH_KW):
                    save_bookmark(
                        "4. Cross-Campaign Meta-Analysis", 3, t4_note, f"{file_meta_1} vs {file_meta_2}",
                        f"R1:{meta_tag1} vs R2:{meta_tag2} | {m_start}-{m_end}",
                        {"t4_f1": file_meta_1, "t4_f2": file_meta_2, "t4_last_files": (file_meta_1, file_meta_2), "t4_tag1": meta_tag1, "t4_tag2": meta_tag2, "t4_slider": (m_start, m_end), "t4_ma": m_ma, "t4_vol": m_vol},
                    )

            d1_m = d1_m_temp[(d1_m_temp["year"] >= m_start) & (d1_m_temp["year"] <= m_end)].sort_values("year").reset_index(drop=True)
            d2_m = d2_m_temp[(d2_m_temp["year"] >= m_start) & (d2_m_temp["year"] <= m_end)].sort_values("year").reset_index(drop=True)
            if not d1_m.empty and not d2_m.empty:
                g1_r, g2_r = d1_m["gdpGrowth"].dropna(), d2_m["gdpGrowth"].dropna()
                lg1, lg2 = d1_m["logGdpGrowth"].dropna(), d2_m["logGdpGrowth"].dropna()
                if len(g1_r) >= 2 and len(g2_r) >= 2 and len(lg1) >= 2 and len(lg2) >= 2:
                    k1, n1_c = int((g1_r < 0).sum()), len(g1_r)
                    k2, n2_c = int((g2_r < 0).sum()), len(g2_r)
                    b_r1, b_r2 = stats.beta(1 + k1, 1 + n1_c - k1), stats.beta(1 + k2, 1 + n2_c - k2)
                    mu1, kp1, al1, bt1, _, _, _ = nig_posterior(lg1, 0.03, 0.5, 2.0, 0.002)
                    mu2, kp2, al2, bt2, _, _, _ = nig_posterior(lg2, 0.03, 0.5, 2.0, 0.002)
                    rng = np.random.default_rng(42)
                    s1 = stats.t.rvs(df=2 * al1, loc=mu1, scale=np.sqrt(bt1 / (al1 * kp1)), size=10000, random_state=rng)
                    s2 = stats.t.rvs(df=2 * al2, loc=mu2, scale=np.sqrt(bt2 / (al2 * kp2)), size=10000, random_state=rng)
                    p_r1_beats_r2 = float(np.mean(s1 > s2))
                    p_r1_more_stable = float(np.mean(b_r1.rvs(size=10000, random_state=rng) < b_r2.rvs(size=10000, random_state=rng)))

                    with st.container(border=True):
                        st.markdown(f"##### 🎲 Head-to-Head Bayesian Comparison: R1 ({meta_tag1}) vs R2 ({meta_tag2})")
                        sq1, sq2, sq3, sq4 = st.columns(4)
                        sq1.metric(f"P(R1 {meta_tag1} Growth > R2 {meta_tag2})", f"{p_r1_beats_r2:.1%}", "NIG Structural Mean", delta_color="off")
                        sq2.metric(f"R1 ({meta_tag1}) Recession Risk", f"{b_r1.mean():.1%}", f"{k1}/{n1_c} yrs | 95% CI [{b_r1.ppf(0.025):.0%}, {b_r1.ppf(0.975):.0%}]", delta_color="off")
                        sq3.metric(f"R2 ({meta_tag2}) Recession Risk", f"{b_r2.mean():.1%}", f"{k2}/{n2_c} yrs | 95% CI [{b_r2.ppf(0.025):.0%}, {b_r2.ppf(0.975):.0%}]", delta_color="off")
                        sq4.metric(f"P(R1 {meta_tag1} More Stable)", f"{p_r1_more_stable:.1%}", "Lower Recession Risk", delta_color="off")

                render_comparison_suite(
                    d1_m, d2_m, f"Run 1: {country_pretty(meta_tag1)} ({meta_tag1})", f"Run 2: {country_pretty(meta_tag2)} ({meta_tag2})",
                    f"R1({meta_tag1})", f"R2({meta_tag2})", m_start, m_end, m_ma, m_vol, section_prefix="Cross-Campaign ",
                )


# ==============================================================================
# TAB 5: BAYESIAN RISK LAB (BETA-BINOMIAL, GAMMA-POISSON, GAMMA-EXP, DISCRETE)
# ==============================================================================
with tab5:
    st.header("🎲 Bayesian Risk & Diagnosis Lab")
    st.caption("Conjugate probability models fed directly by your Victoria 3 save files—for time-series GDP & GDP/c forecasts, see Tab 6 (Bayesian Forecasting Studio).")

    ensure_select("t5_file", csv_files, csv_files[0])
    c5_f, c5_tag, c5_sl, c5_bm = st.columns([1.3, 1.2, 1.8, 1.0])
    with c5_f:
        file_t5 = st.selectbox("Campaign File:", csv_files, key="t5_file")
    played_t5 = infer_played_tag(file_t5)
    df_t5 = load_data(file_options[file_t5])
    tags_t5 = sorted(df_t5.dropna(subset=["gdp"])["country"].unique().tolist())

    if st.session_state.get("t5_last_file") != file_t5:
        st.session_state["t5_target"] = played_t5 if played_t5 in tags_t5 else tags_t5[0]
        st.session_state.pop("t5_slider", None)
        st.session_state["t5_last_file"] = file_t5
    ensure_select("t5_target", tags_t5, played_t5)

    with c5_tag:
        tag_t5 = st.selectbox("Target Nation:", tags_t5, format_func=tag_label, key="t5_target")
    c_df_t5 = df_t5[df_t5["country"] == tag_t5].sort_values("year").reset_index(drop=True)
    min_y5, max_y5 = int(c_df_t5["year"].min()), int(c_df_t5["year"].max())
    ensure_slider_range("t5_slider", min_y5, max_y5)
    with c5_sl:
        y5_start, y5_end = st.slider("Analysis Era:", min_value=min_y5, max_value=max_y5, key="t5_slider") if min_y5 < max_y5 else (min_y5, max_y5)

    df_b5 = c_df_t5[(c_df_t5["year"] >= y5_start) & (c_df_t5["year"] <= y5_end)].copy().reset_index(drop=True)
    name_t5 = f"{country_pretty(tag_t5)} ({tag_t5})"
    with c5_bm:
        t5_note = st.text_input("Bookmark Note:", placeholder="e.g. Recession Risk", key="t5_bm_note")
        if st.button("🔖 Save Lab View", key="t5_save_bm", **STRETCH_KW):
            save_bookmark("5. Bayesian Risk Lab", 4, t5_note, file_t5, f"{name_t5} | {y5_start}-{y5_end}", {"t5_file": file_t5, "t5_last_file": file_t5, "t5_target": tag_t5, "t5_slider": (y5_start, y5_end)})

    bayes_sub = st.tabs(["📉 Beta–Binomial (Risk & Edge)", "⚡ Gamma–Poisson (Crisis Rate)", "⏱️ Gamma–Exponential (Recovery)", "🌳 Discrete Bayes Diagnosis"])

    # 5A: BETA-BINOMIAL
    with bayes_sub[0]:
        st.subheader(f"Beta–Binomial Posterior — {name_t5} ({y5_start}-{y5_end})")
        bb1, bb2, bb3, bb4 = st.columns([1.4, 1.3, 1.1, 0.9])
        bb_mode = bb1.selectbox("Binary Event to Model:", ["Annual GDP Contraction (gdpGrowth < Threshold)", "Outgrowing a Rival (GDP/c Growth > Rival)"], key="t5_bb_mode")
        prior_src = bb2.selectbox("Prior Source:", ["Empirical Global Prior (This Save)", "Custom Beta(a, b)", "Sequential Prior (Another Campaign)"], key="t5_bb_prior_src")
        ci_lvl_bb = bb3.selectbox("Credible Interval:", [0.90, 0.95, 0.99], index=1, format_func=lambda x: f"{int(x*100)}%", key="t5_bb_ci")

        if bb_mode.startswith("Annual GDP"):
            bb_thresh = bb4.number_input("Contraction < (%):", value=0.0, step=0.5, key="t5_bb_thresh") / 100.0
            valid_g = df_b5["gdpGrowth"].dropna()
            n_trials, k_events = len(valid_g), int((valid_g < bb_thresh).sum())
            event_lbl = f"Annual GDP Growth < {bb_thresh:.1%}"
        else:
            rival_opts = [t for t in tags_t5 if t != tag_t5] or tags_t5
            ensure_select("t5_bb_rival", rival_opts, "GBR" if "GBR" in rival_opts else rival_opts[0])
            rival_tag = bb4.selectbox("Rival:", rival_opts, format_func=tag_label, key="t5_bb_rival")
            paired = pd.DataFrame({"t": df_b5.set_index("year")["gdpcGrowth"], "r": df_t5[df_t5["country"] == rival_tag].set_index("year")["gdpcGrowth"]}).dropna()
            n_trials, k_events = len(paired), int((paired["t"] > paired["r"]).sum())
            event_lbl = f"{tag_t5} Outgrows {rival_tag} in GDP/c"

        if prior_src == "Empirical Global Prior (This Save)" and bb_mode.startswith("Annual GDP"):
            a0, b0 = fit_empirical_beta_prior(df_t5, exclude_tag=tag_t5, threshold=bb_thresh)
            prior_desc = f"Empirical Global Beta({a0:g}, {b0:g})"
        elif prior_src == "Sequential Prior (Another Campaign)" and len(csv_files) >= 2:
            sc1, sc2 = st.columns(2)
            other_files = [f for f in csv_files if f != file_t5] or csv_files
            ensure_select("t5_bb_prior_file", other_files, other_files[0])
            pf = sc1.selectbox("Prior Campaign (Run A):", other_files, key="t5_bb_prior_file")
            df_pf = load_data(file_options[pf])
            pf_tags = sorted(df_pf.dropna(subset=["gdp"])["country"].unique().tolist())
            ensure_select("t5_bb_prior_tag", pf_tags, tag_t5 if tag_t5 in pf_tags else pf_tags[0])
            pt = sc2.selectbox("Nation in Prior Campaign:", pf_tags, format_func=tag_label, key="t5_bb_prior_tag")
            g_pf = df_pf[df_pf["country"] == pt]["gdpGrowth"].dropna()
            if bb_mode.startswith("Annual GDP"):
                k_pf, n_pf = int((g_pf < bb_thresh).sum()), len(g_pf)
            else:
                paired_pf = pd.DataFrame({"t": df_pf[df_pf["country"] == pt].set_index("year")["gdpcGrowth"], "r": df_pf[df_pf["country"] == rival_tag].set_index("year")["gdpcGrowth"]}).dropna()
                k_pf, n_pf = int((paired_pf["t"] > paired_pf["r"]).sum()), len(paired_pf)
            a0, b0 = 1.0 + k_pf, 1.0 + max(0, n_pf - k_pf)
            prior_desc = f"Run A ({pt}: {k_pf}/{n_pf}) → Beta({a0:g}, {b0:g})"
        else:
            cp1, cp2 = st.columns(2)
            a0 = cp1.number_input("Prior α (a):", min_value=0.1, value=1.5, step=0.5, key="t5_bb_a")
            b0 = cp2.number_input("Prior β (b):", min_value=0.1, value=4.5, step=0.5, key="t5_bb_b")
            prior_desc = f"Custom Beta({a0:g}, {b0:g})"

        if n_trials == 0:
            st.warning("Not enough annual observations in this era.")
        else:
            a_post, b_post = a0 + k_events, b0 + (n_trials - k_events)
            d_pri, d_pos = stats.beta(a0, b0), stats.beta(a_post, b_post)
            tail = (1.0 - ci_lvl_bb) / 2.0
            ci_lo, ci_hi = float(d_pos.ppf(tail)), float(d_pos.ppf(1.0 - tail))
            map_pos = analytical_mode("beta", a_post, b_post)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Observed Data", f"{k_events} / {n_trials} yrs", f"{k_events/n_trials:.1%} raw rate", delta_color="off")
            m2.metric("Posterior Mean E[θ]", f"{d_pos.mean():.2%}", f"Prior: {d_pri.mean():.2%}", delta_color="off")
            m3.metric(f"{int(ci_lvl_bb*100)}% Credible Interval", f"[{ci_lo:.1%}, {ci_hi:.1%}]", f"MAP: {map_pos:.1%}" if pd.notnull(map_pos) else None, delta_color="off")
            m4.metric("Predictive P(Next Year)", f"{a_post/(a_post+b_post):.2%}", "Posterior Predictive", delta_color="off")

            col_tbl, col_plt = st.columns([1.0, 1.45])
            with col_tbl:
                bb_tbl = pd.DataFrame({
                    "Statistic": ["Distribution", "Mean E[θ]", "Median", "Mode (MAP)", "Std. Dev", "90% CI", "95% CI", "99% CI"],
                    "Prior": [f"Beta({a0:g}, {b0:g})", f"{d_pri.mean():.2%}", f"{d_pri.ppf(0.5):.2%}", f"{analytical_mode('beta', a0, b0):.2%}" if pd.notnull(analytical_mode("beta", a0, b0)) else "Boundary", f"{d_pri.std():.2%}", f"[{d_pri.ppf(0.05):.1%}, {d_pri.ppf(0.95):.1%}]", f"[{d_pri.ppf(0.025):.1%}, {d_pri.ppf(0.975):.1%}]", f"[{d_pri.ppf(0.005):.1%}, {d_pri.ppf(0.995):.1%}]"],
                    "Posterior": [f"Beta({a_post:g}, {b_post:g})", f"{d_pos.mean():.2%}", f"{d_pos.ppf(0.5):.2%}", f"{map_pos:.2%}" if pd.notnull(map_pos) else "Boundary", f"{d_pos.std():.2%}", f"[{d_pos.ppf(0.05):.1%}, {d_pos.ppf(0.95):.1%}]", f"[{d_pos.ppf(0.025):.1%}, {d_pos.ppf(0.975):.1%}]", f"[{d_pos.ppf(0.005):.1%}, {d_pos.ppf(0.995):.1%}]"],
                })
                st.dataframe(bb_tbl, hide_index=True, **STRETCH_KW)
                st.caption(f"**Event:** {event_lbl} | **Prior:** {prior_desc}")
            with col_plt:
                xg = np.linspace(0.001, 0.999, 500)
                plot_bayesian_density_plotly(xg, d_pri.pdf(xg), d_pos.pdf(xg), ci_lo, ci_hi, ci_lvl_bb, f"Beta–Binomial Update: {event_lbl}", "Latent Annual Probability θ", f"Beta({a0:g}, {b0:g})", f"Beta({a_post:g}, {b_post:g})", is_pct_axis=True, post_mean=float(d_pos.mean()))

            with st.expander("📐 Formula & Intuition: Beta–Binomial Conjugate Update"):
                st.latex(rf"\theta \sim \text{{Beta}}(a_0, b_0), \quad k \mid \theta \sim \text{{Binomial}}(n, \theta) \;\Longrightarrow\; \theta \mid k \sim \text{{Beta}}(a_0 + k,\; b_0 + n - k)")
                st.markdown(f"Here: $\\text{{Beta}}({a0:g} + {k_events},\\; {b0:g} + {n_trials - k_events}) = \\text{{Beta}}({a_post:g},\\; {b_post:g})$. Each observed contraction adds $+1$ to $a$; each non-contraction year adds $+1$ to $b$.")

    # 5B: GAMMA-POISSON
    with bayes_sub[1]:
        st.subheader(f"Gamma–Poisson Crisis Frequency — {name_t5} ({y5_start}-{y5_end})")
        gp1, gp2, gp3, gp4, gp5 = st.columns(5)
        gp_thresh = gp1.number_input("Min Drawdown (%):", min_value=0.5, max_value=30.0, value=float(default_crisis_thresh * 100.0), step=0.5, key="t5_gp_thresh") / 100.0
        gp_a0 = gp2.number_input("Prior α (shape):", min_value=0.1, value=2.0, step=0.5, key="t5_gp_a")
        gp_b0 = gp3.number_input("Prior β (rate/decades):", min_value=0.1, value=1.5, step=0.5, key="t5_gp_b")
        gp_fut = gp4.number_input("Forecast Window (Decades):", min_value=0.5, max_value=5.0, value=1.0, step=0.5, key="t5_gp_fut")
        ci_lvl_gp = gp5.selectbox("CI Level:", [0.90, 0.95, 0.99], index=1, format_func=lambda x: f"{int(x*100)}%", key="t5_gp_ci")

        _, crises_gp = detect_crises(df_b5, min_drawdown=gp_thresh)
        decades_obs, n_crises = max(0.1, (y5_end - y5_start) / 10.0), len(crises_gp)
        a_gp_post, b_gp_post = gp_a0 + n_crises, gp_b0 + decades_obs
        d_gp_pri, d_gp_pos = stats.gamma(a=gp_a0, scale=1.0 / gp_b0), stats.gamma(a=a_gp_post, scale=1.0 / b_gp_post)
        tail_gp = (1.0 - ci_lvl_gp) / 2.0
        gp_lo, gp_hi = float(d_gp_pos.ppf(tail_gp)), float(d_gp_pos.ppf(1.0 - tail_gp))
        k_grid = np.arange(0, 8)
        pred_pmf = gamma_poisson_predictive_pmf(k_grid, a_gp_post, b_gp_post, exposure=gp_fut)

        gm1, gm2, gm3, gm4 = st.columns(4)
        gm1.metric("Observed Crises", f"{n_crises} in {decades_obs:.1f} dec.", f"{n_crises/decades_obs:.2f} / decade raw", delta_color="off")
        gm2.metric("Posterior Rate E[λ]", f"{d_gp_pos.mean():.2f} / dec.", f"Prior: {d_gp_pri.mean():.2f}", delta_color="off")
        gm3.metric(f"P(0 Crises in Next {gp_fut:g} Dec.)", f"{pred_pmf[0]:.1%}", "Exact NegBin Predictive", delta_color="off")
        gm4.metric(f"P(≥2 Crises in Next {gp_fut:g} Dec.)", f"{max(0.0, 1.0 - pred_pmf[0] - pred_pmf[1]):.1%}", f"{int(ci_lvl_gp*100)}% CI [{gp_lo:.2f}, {gp_hi:.2f}]", delta_color="off")

        cgp_l, cgp_r = st.columns(2)
        with cgp_l:
            xg_gp = np.linspace(0.001, max(float(d_gp_pri.ppf(0.995)), float(d_gp_pos.ppf(0.995)), 1.0), 500)
            plot_bayesian_density_plotly(xg_gp, d_gp_pri.pdf(xg_gp), d_gp_pos.pdf(xg_gp), gp_lo, gp_hi, ci_lvl_gp, f"Posterior Crisis Rate λ (Drawdown ≥ {gp_thresh:.1%})", "Crises per Decade (λ)", f"Gamma({gp_a0:g}, rate={gp_b0:g})", f"Gamma({a_gp_post:g}, rate={b_gp_post:.2f})", post_mean=float(d_gp_pos.mean()))
        with cgp_r:
            fig_nb = go.Figure(go.Bar(x=[str(k) for k in k_grid], y=pred_pmf, marker_color="#2E86AB", text=[f"{p:.1%}" for p in pred_pmf], textposition="outside", hovertemplate="<b>%{x} crises</b>: %{y:.2%}<extra></extra>"))
            fig_nb.update_layout(title=dict(text=f"Posterior Predictive Crises in Next {gp_fut:g} Decade(s)", font=dict(size=16), x=0.5, xanchor="center"), xaxis=dict(title="Predicted Number of Crises"), yaxis=dict(title="Probability", tickformat=".0%", range=[0, min(1.05, float(pred_pmf.max()) * 1.25)], showgrid=True, gridcolor="rgba(128,128,128,0.2)"), height=410, margin=dict(t=85, b=35, l=15, r=15))
            st.plotly_chart(fig_nb, **PLOT_STRETCH)

        with st.expander("📐 Formula & Intuition: Gamma–Poisson & Negative Binomial Predictive"):
            st.latex(r"\lambda \sim \text{Gamma}(\alpha_0, \beta_0) \;\Longrightarrow\; \lambda \mid \text{data} \sim \text{Gamma}\left(\alpha_0 + K,\; \beta_0 + T_{\text{dec}}\right), \quad \tilde{K}_{\text{next}} \sim \text{NegBin}\!\left(\alpha_n,\; p = \frac{\beta_n}{\beta_n + \Delta t}\right)")
            st.markdown(f"Observed $K={n_crises}$ crises across $T_{{\\text{{dec}}}}={decades_obs:.1f}$ decades updates the crisis rate to $\\text{{Gamma}}({a_gp_post:g},\\; {b_gp_post:.2f})$. The bar chart integrates out uncertainty in $\\lambda$, giving a Negative Binomial forecast for the next $\\Delta t = {gp_fut:g}$ decade(s).")

    # 5C: GAMMA-EXPONENTIAL
    with bayes_sub[2]:
        st.subheader(f"Gamma–Exponential Resilience & Recovery — {name_t5} ({y5_start}-{y5_end})")
        ge1, ge2, ge3, ge4, ge5 = st.columns([1.3, 0.9, 0.9, 0.9, 1.0])
        ge_metric = ge1.selectbox("Duration Variable:", ["Crisis Recovery Duration (Yrs)", "Inter-Crisis Calm Spells (Yrs)"], key="t5_ge_metric")
        ge_thresh = ge2.number_input("Min Drawdown (%):", min_value=0.5, max_value=30.0, value=float(default_crisis_thresh * 100.0), step=0.5, key="t5_ge_thresh") / 100.0
        ge_a0 = ge3.number_input("Prior α:", min_value=0.1, value=2.0, step=0.5, key="t5_ge_a")
        ge_b0 = ge4.number_input("Prior β (rate/yrs):", min_value=0.1, value=6.0, step=0.5, key="t5_ge_b")
        ge_horizon = ge5.number_input("Target Window T (Yrs):", min_value=1, max_value=30, value=4, step=1, key="t5_ge_horizon")

        _, crises_ge = detect_crises(df_b5, min_drawdown=ge_thresh)
        if ge_metric.startswith("Crisis Recovery"):
            rec_only = crises_ge[crises_ge["Recovered"]] if not crises_ge.empty else pd.DataFrame()
            durations, dur_lbl = (rec_only["Duration (Yrs)"].astype(float).tolist() if not rec_only.empty else []), "Recovery Duration"
        else:
            peaks = sorted(crises_ge["Peak Year"].astype(int).tolist()) if (not crises_ge.empty and len(crises_ge) >= 2) else []
            durations, dur_lbl = [float(max(1, peaks[i + 1] - peaks[i])) for i in range(len(peaks) - 1)], "Inter-Crisis Wait Time"

        if not durations:
            st.info(f"No completed {dur_lbl.lower()} episodes found at ≥{ge_thresh:.1%}.")
        else:
            n_dur, sum_dur = len(durations), float(sum(durations))
            a_ge_post, b_ge_post = ge_a0 + n_dur, ge_b0 + sum_dur
            d_ge_pri, d_ge_pos = stats.gamma(a=ge_a0, scale=1.0 / ge_b0), stats.gamma(a=a_ge_post, scale=1.0 / b_ge_post)
            ge_lo, ge_hi = float(d_ge_pos.ppf(0.025)), float(d_ge_pos.ppf(0.975))
            p_within_T = 1.0 - (b_ge_post / (b_ge_post + ge_horizon)) ** a_ge_post
            exp_dur_pred = (b_ge_post / (a_ge_post - 1.0)) if a_ge_post > 1.0 else np.nan

            em1, em2, em3, em4 = st.columns(4)
            em1.metric("Observed Episodes", f"{n_dur}", f"Sample Mean: {np.mean(durations):.2f} yrs", delta_color="off")
            em2.metric("Posterior Hazard Rate E[λ]", f"{d_ge_pos.mean():.3f} / yr", f"95% CI [{ge_lo:.3f}, {ge_hi:.3f}]", delta_color="off")
            em3.metric("Predictive Expected Duration", f"{exp_dur_pred:.2f} yrs" if pd.notnull(exp_dur_pred) else "∞", "Lomax Predictive Mean", delta_color="off")
            em4.metric(f"P(Duration ≤ {ge_horizon} yrs)", f"{p_within_T:.1%}", "Exact Posterior Predictive", delta_color="off")

            cge1, cge2 = st.columns(2)
            with cge1:
                xg_ge = np.linspace(0.001, max(float(d_ge_pri.ppf(0.995)), float(d_ge_pos.ppf(0.995)), 0.5), 500)
                plot_bayesian_density_plotly(xg_ge, d_ge_pri.pdf(xg_ge), d_ge_pos.pdf(xg_ge), ge_lo, ge_hi, 0.95, f"Posterior Hazard Rate λ ({dur_lbl})", "Annual Hazard Rate λ", f"Gamma({ge_a0:g}, rate={ge_b0:g})", f"Gamma({a_ge_post:g}, rate={b_ge_post:.1f})", post_mean=float(d_ge_pos.mean()))
            with cge2:
                t_grid = np.linspace(0, max(15, int(ge_horizon * 2.5)), 200)
                cdf_pred = 1.0 - (b_ge_post / (b_ge_post + t_grid)) ** a_ge_post
                fig_cdf = go.Figure(go.Scatter(x=t_grid, y=cdf_pred, mode="lines", name="Predictive CDF", line=dict(color="#2A9D8F", width=2.8), fill="tozeroy", fillcolor="rgba(42,157,143,0.18)", hovertemplate="<b>≤ %{x:.1f} yrs</b>: %{y:.1%}<extra></extra>"))
                fig_cdf.add_vline(x=ge_horizon, line_dash="dash", line_color="#E84855", annotation_text=f"T={ge_horizon} yrs ({p_within_T:.1%})")
                fig_cdf.update_layout(title=dict(text=f"Posterior Predictive Cumulative Probability ({dur_lbl})", font=dict(size=16), x=0.5, xanchor="center"), xaxis=dict(title="Years (T)", showgrid=True, gridcolor="rgba(128,128,128,0.2)"), yaxis=dict(title="P(Duration ≤ T)", tickformat=".0%", range=[0, 1.02], showgrid=True, gridcolor="rgba(128,128,128,0.2)"), height=410, margin=dict(t=85, b=35, l=15, r=15))
                st.plotly_chart(fig_cdf, **PLOT_STRETCH)

            with st.expander("📐 Formula & Intuition: Gamma–Exponential & Lomax Predictive"):
                st.latex(r"\lambda \mid d_1,\dots,d_n \sim \text{Gamma}\!\left(\alpha_0 + n,\; \beta_0 + \sum_{i=1}^n d_i\right), \quad P(\tilde{D} \le T \mid \text{data}) = 1 - \left(\frac{\beta_n}{\beta_n + T}\right)^{\alpha_n}")
                st.markdown("Higher hazard rate $\\lambda$ means faster resolution (shorter recovery). Integrating over $\\lambda$ yields the Lomax (Pareto Type II) predictive curve on the right.")

    # 5D: DISCRETE BAYES DIAGNOSIS
    with bayes_sub[3]:
        st.subheader(f"Discrete Bayes Macroeconomic Regime Diagnosis — {name_t5}")
        recent_3 = df_b5.tail(3)
        if not recent_3.empty:
            st.info(f"📡 **Observed Save Signals ({int(recent_3['year'].min())}-{int(recent_3['year'].max())} avg):** GDP Growth `{recent_3['gdpGrowth'].mean():+.2%}` | GDP/c Growth `{recent_3['gdpcGrowth'].mean():+.2%}` | Pop Growth `{recent_3['popGrowth'].mean():+.2%}` | SoL Growth `{recent_3['solGrowth'].mean():+.2%}`")

        PRESETS = {
            "GDP Contraction Culprit": {"event": "GDP Contraction > 3% with Stable Population", "states": [("War / Mobilization & Convoy Shock", 0.40, 0.75), ("MAPI / Input Bottleneck (Iron/Coal)", 0.35, 0.45), ("Peasant Depletion / Wage Squeeze", 0.25, 0.20)]},
            "SoL Stagnation During GDP Boom": {"event": "GDP/c +3% while SoL Flat/Falling", "states": [("Regressive Taxation / High Consumption Taxes", 0.45, 0.70), ("Grain & Staple Goods Price Spike", 0.35, 0.65), ("Rapid Capitalist Profit Concentration", 0.20, 0.35)]},
            "Custom Hypotheses": {"event": "Observed Macro Signal (B)", "states": [("Hypothesis H1", 0.50, 0.70), ("Hypothesis H2", 0.50, 0.25)]},
        }
        cd1, cd2 = st.columns([1.4, 2.2])
        preset_name = cd1.selectbox("Scenario Preset:", list(PRESETS.keys()), key="t5_disc_preset")
        if st.session_state.get("t5_disc_last_preset") != preset_name:
            pr = PRESETS[preset_name]
            st.session_state["t5_disc_ev"], st.session_state["t5_disc_n"] = pr["event"], len(pr["states"])
            for idx, (nm, p_v, l_v) in enumerate(pr["states"]):
                st.session_state[f"t5_disc_name_{idx}"], st.session_state[f"t5_disc_p_{idx}"], st.session_state[f"t5_disc_v_{idx}"] = nm, float(p_v), float(l_v)
            st.session_state["t5_disc_last_preset"] = preset_name
        n_hyp = cd2.slider("Number of Competing Hypotheses:", min_value=2, max_value=6, key="t5_disc_n")
        for i in range(n_hyp):
            st.session_state.setdefault(f"t5_disc_name_{i}", f"Hypothesis H{i+1}")
            st.session_state.setdefault(f"t5_disc_p_{i}", round(1.0 / n_hyp, 4))
            st.session_state.setdefault(f"t5_disc_v_{i}", 0.5)

        with st.form("form_t5_discrete_bayes"):
            ev_name = st.text_input("Observed Signal / Evidence (E):", key="t5_disc_ev")
            hyps = []
            for i in range(n_hyp):
                hc1, hc2, hc3 = st.columns([2.2, 1.0, 1.0])
                hyps.append((hc1.text_input(f"Hypothesis #{i+1}:", key=f"t5_disc_name_{i}").strip() or f"H{i+1}", float(hc2.number_input(f"Prior P(H{i+1}):", min_value=0.0, max_value=1.0, step=0.05, format="%.4f", key=f"t5_disc_p_{i}")), float(hc3.number_input(f"Likelihood P(E | H{i+1}):", min_value=0.0, max_value=1.0, step=0.05, format="%.4f", key=f"t5_disc_v_{i}"))))
            st.form_submit_button("🔄 Update Posterior Probabilities", type="primary")

        sum_pri = sum(h[1] for h in hyps)
        if not np.isclose(sum_pri, 1.0, atol=0.01) and sum_pri > 0:
            st.warning(f"Priors sum to {sum_pri:.4f} (normalized to 1.0).")
            hyps = [(nm, p / sum_pri, lk) for nm, p, lk in hyps]
        p_ev = sum(p * lk for _, p, lk in hyps)
        if p_ev <= 0:
            st.error("Total evidence probability P(E) is 0.")
        else:
            post_vals = [(p * lk) / p_ev for _, p, lk in hyps]
            rows_d = [{"Hypothesis": nm, "Prior P(H)": f"{p:.2%}", "Likelihood P(E|H)": f"{lk:.2%}", "Joint": f"{p*lk:.4f}", "Posterior P(H|E)": f"{post:.2%}", "Bayes Shift": f"{post-p:+.1%}"} for (nm, p, lk), post in zip(hyps, post_vals)]
            dc_l, dc_r = st.columns([1.25, 1.15])
            with dc_l:
                st.metric(f"Total Evidence Probability P({ev_name})", f"{p_ev:.2%}")
                st.dataframe(pd.DataFrame(rows_d), hide_index=True, **STRETCH_KW)
                st.button("🔁 Use Posterior as New Prior (Chain Next Signal)", on_click=cb_discrete_post_to_prior, args=(post_vals,), key="t5_disc_seq_btn", **STRETCH_KW)
            with dc_r:
                fig_db = go.Figure()
                fig_db.add_trace(go.Bar(name="Prior", x=[h[0] for h in hyps], y=[h[1] for h in hyps], marker_color="#95a5a6", hovertemplate="<b>Prior</b>: %{y:.1%}<extra></extra>"))
                fig_db.add_trace(go.Bar(name="Posterior", x=[h[0] for h in hyps], y=post_vals, marker_color="#2E86AB", hovertemplate="<b>Posterior</b>: %{y:.1%}<extra></extra>"))
                fig_db.update_layout(barmode="group", title=dict(text=f"Belief Update Given: {ev_name}", font=dict(size=15), x=0.5, xanchor="center"), yaxis=dict(title="Probability", tickformat=".0%", range=[0, 1.05], showgrid=True, gridcolor="rgba(128,128,128,0.2)"), height=370, margin=dict(t=60, b=30, l=10, r=10))
                st.plotly_chart(fig_db, **PLOT_STRETCH)


# ==============================================================================
# TAB 6: BAYESIAN FORECASTING STUDIO (RW-NIG, BAYESIAN AR(p), JOINT BVAR)
# ==============================================================================
with tab6:
    st.header("🔮 Bayesian Forecasting Studio")
    st.caption(
        "Side-by-side probabilistic macroeconomic forecasts—progressing from a simple Bayesian Random Walk to Autoregressive momentum (AR) and a Joint Vector Autoregression (BVAR) with synchronized GDP = GDP/c × Population paths."
    )

    ensure_select("t6_file", csv_files, csv_files[0])
    f1, f2, f3, f4 = st.columns([1.3, 1.2, 1.7, 1.0])
    with f1:
        file_t6 = st.selectbox("Campaign File:", csv_files, key="t6_file")
    played_t6 = infer_played_tag(file_t6)
    df_t6 = load_data(file_options[file_t6])
    tags_t6 = sorted(df_t6.dropna(subset=["gdp"])["country"].unique().tolist())

    if st.session_state.get("t6_last_file") != file_t6:
        st.session_state["t6_target"] = played_t6 if played_t6 in tags_t6 else tags_t6[0]
        st.session_state.pop("t6_slider", None)
        st.session_state["t6_last_file"] = file_t6
    ensure_select("t6_target", tags_t6, played_t6)

    with f2:
        tag_t6 = st.selectbox("Target Nation:", tags_t6, format_func=tag_label, key="t6_target")
    c_df_t6 = df_t6[df_t6["country"] == tag_t6].sort_values("year").reset_index(drop=True)
    min_y6, max_y6 = int(c_df_t6["year"].min()), int(c_df_t6["year"].max())
    ensure_slider_range("t6_slider", min_y6, max_y6)
    with f3:
        y6_start, y6_end = st.slider("Historical Training Window:", min_value=min_y6, max_value=max_y6, key="t6_slider") if min_y6 < max_y6 else (min_y6, max_y6)

    # Model & Forecast Controls
    m1, m2, m3, m4 = st.columns([1.8, 0.9, 1.2, 1.2])
    fc_model = m1.selectbox(
        "Time-Series Model:",
        [
            "1. Bayesian Random Walk (NIG Drift)",
            "2. Bayesian AR(1) — Momentum & Mean Reversion",
            "3. Bayesian AR(2) — Business Cycle Dynamics",
            "4. Joint Bayesian VAR(1) — GDP/c + Pop + SoL",
        ],
        index=3,
        key="t6_model",
    )
    fc_horizon = int(m2.number_input("Horizon (Yrs):", min_value=5, max_value=40, value=15, step=5, key="t6_horizon"))
    fc_decay = float(m3.slider(
        "Recency Decay (δ):", min_value=0.85, max_value=1.00, value=0.97, step=0.01, key="t6_decay",
        help="1.00 = all years weighted equally. Lower values (e.g., 0.95) weight recent industrial eras more heavily than early agrarian decades.",
    ))
    backtest_on = m4.toggle("🧪 Out-of-Sample Backtest", value=False, key="t6_backtest", help="Hold back the last years of your campaign and test how well the model predicted your actual history!")

    df_era6 = c_df_t6[(c_df_t6["year"] >= y6_start) & (c_df_t6["year"] <= y6_end)].copy().reset_index(drop=True)
    name_t6 = f"{country_pretty(tag_t6)} ({tag_t6})"

    with f4:
        t6_note = st.text_input("Bookmark Note:", placeholder="e.g. BVAR 1915 Backtest", key="t6_bm_note")
        if st.button("🔖 Save Forecast", key="t6_save_bm", **STRETCH_KW):
            save_bookmark(
                "6. Bayesian Forecasting Studio", 5, t6_note, file_t6,
                f"{name_t6} | {fc_model.split('—')[0].strip()} | δ={fc_decay:.2f}",
                {
                    "t6_file": file_t6, "t6_last_file": file_t6, "t6_target": tag_t6,
                    "t6_slider": (y6_start, y6_end), "t6_model": fc_model,
                    "t6_horizon": fc_horizon, "t6_decay": fc_decay, "t6_backtest": backtest_on,
                },
            )

    # Split Training vs Backtest Holdout
    actual_df = pd.DataFrame()
    if backtest_on:
        if len(df_era6) < 12:
            st.warning("Need at least 12 years in the selected window for Backtest Mode.")
            df_train6 = df_era6.copy()
            sim_horizon = fc_horizon
        else:
            bt_min = int(df_era6["year"].iloc[7])
            bt_max = int(df_era6["year"].iloc[-3])
            default_cut = max(bt_min, min(bt_max, int(df_era6["year"].iloc[-1]) - min(15, len(df_era6) // 3)))
            if "t6_bt_cut" not in st.session_state or not (bt_min <= st.session_state["t6_bt_cut"] <= bt_max):
                st.session_state["t6_bt_cut"] = default_cut
            bt_cutoff = st.slider("🧪 Backtest Cutoff Year (Train strictly up to this year):", min_value=bt_min, max_value=bt_max, key="t6_bt_cut")
            df_train6 = df_era6[df_era6["year"] <= bt_cutoff].copy().reset_index(drop=True)
            actual_df = df_era6[df_era6["year"] >= bt_cutoff].copy().reset_index(drop=True)
            sim_horizon = max(1, int(actual_df["year"].iloc[-1]) - int(df_train6["year"].iloc[-1]))
    else:
        df_train6 = df_era6.copy()
        sim_horizon = fc_horizon

    if len(df_train6) < 6:
        st.warning("Select at least 6 years of data to run Bayesian time-series forecasting.")
    else:
        hist_tail = df_train6.tail(35)
        last_yr6 = int(df_train6["year"].iloc[-1])
        fut_years6 = np.arange(last_yr6, last_yr6 + sim_horizon + 1)

        act_yrs = actual_df["year"].values if not actual_df.empty else None
        act_gdp = actual_df["gdp"].values if not actual_df.empty else None
        act_gdpc = actual_df["gdpc"].values if not actual_df.empty else None
        act_pop = actual_df["population"].values if not actual_df.empty else None
        act_sol = actual_df["sol"].values if not actual_df.empty else None

        # ------------------------------------------------------------------
        # RUN SELECTED TIME-SERIES MODEL
        # ------------------------------------------------------------------
        if fc_model.startswith("4. Joint Bayesian VAR"):
            bvar = fit_and_simulate_bvar1(df_train6, horizon=sim_horizon, decay=fc_decay, n_sims=1500, seed=1836)
            if bvar is None:
                st.warning("Need at least 7 complete years of GDP/c, Population, and SoL data to fit the Joint BVAR(1).")
            else:
                paths_gdp, paths_gdpc = bvar["paths_gdp"], bvar["paths_gdpc"]
                paths_pop, paths_sol = bvar["paths_pop"], bvar["paths_sol"]
                n_eff_disp = bvar["n_eff"]

                # Top KPI Strip
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Effective History (N_eff)", f"{n_eff_disp:.1f} yrs", f"Raw: {len(df_train6)} yrs (δ={fc_decay:.2f})", delta_color="off")
                med_gdp_end = float(np.median(paths_gdp[:, -1]))
                med_gdpc_end = float(np.median(paths_gdpc[:, -1]))
                k2.metric(f"Median GDP ({fut_years6[-1]})", f"£{med_gdp_end:,.1f}M", f"90% [{np.percentile(paths_gdp[:, -1], 5):,.0f}, {np.percentile(paths_gdp[:, -1], 95):,.0f}]", delta_color="off")
                k3.metric(f"Median GDP/c ({fut_years6[-1]})", f"£{med_gdpc_end:,.2f}", f"90% [{np.percentile(paths_gdpc[:, -1], 5):,.1f}, {np.percentile(paths_gdpc[:, -1], 95):,.1f}]", delta_color="off")
                if act_gdp is not None and len(act_gdp) > 0:
                    real_end = float(act_gdp[-1])
                    in_90 = np.percentile(paths_gdp[:, -1], 5) <= real_end <= np.percentile(paths_gdp[:, -1], 95)
                    in_50 = np.percentile(paths_gdp[:, -1], 25) <= real_end <= np.percentile(paths_gdp[:, -1], 75)
                    verdict = "Inside 50% Band" if in_50 else ("Inside 90% Band" if in_90 else "Outside 90% Band")
                    k4.metric(f"Backtest Realized ({fut_years6[-1]})", f"£{real_end:,.1f}M", verdict, delta_color="off")
                else:
                    k4.metric("GDP/c ↔ SoL Shock Corr.", f"{bvar['corr_mat'][0, 2]:+.2f}", "Joint Covariance Σ", delta_color="off")

                # GRAPH ROW 1: Synchronized Total GDP & GDP per Capita Side-by-Side
                fc_c1, fc_c2 = st.columns(2)
                with fc_c1:
                    plot_fan_chart(hist_tail["year"], hist_tail["gdp"], fut_years6, paths_gdp, f"{name_t6} — Total GDP Fan Chart (Derived: GDP/c × Pop)", "GDP (£ Millions)", act_yrs, act_gdp, color_rgb="46, 134, 171")
                with fc_c2:
                    plot_fan_chart(hist_tail["year"], hist_tail["gdpc"], fut_years6, paths_gdpc, f"{name_t6} — GDP per Capita Fan Chart", "GDP per Capita (£)", act_yrs, act_gdpc, color_rgb="232, 72, 85")

                # FORMULA & EXPLANATION DIRECTLY BELOW ROW 1
                with st.container(border=True):
                    st.markdown("#### 📐 Model Equation & What You're Looking At: Joint Bayesian VAR(1)")
                    st.latex(r"\mathbf{y}_t = \mathbf{c} + \mathbf{A}_1 \mathbf{y}_{t-1} + \boldsymbol{\varepsilon}_t, \qquad \mathbf{y}_t = \begin{bmatrix} \Delta \ln \text{GDP/c}_t \\ \Delta \ln \text{Pop}_t \\ \Delta \ln \text{SoL}_t \end{bmatrix}, \qquad \boldsymbol{\varepsilon}_t \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma})")
                    st.latex(r"\text{GDP}_t^{(s)} = \text{GDP/c}_t^{(s)} \times \text{Pop}_t^{(s)} \quad \text{(exact accounting identity on every simulated path } s \text{)}")
                    A1 = bvar["A1"]
                    st.markdown(
                        f"- **Why it's better than two separate forecasts:** Instead of forecasting Total GDP and GDP/c independently (which can contradict each other), the BVAR simulates **productivity (`GDP/c`)**, **demographics (`Pop`)**, and **Standard of Living (`SoL`)** together with correlated shocks ($\\boldsymbol{{\\Sigma}}$), then multiplies $\\text{{GDP/c}} \\times \\text{{Pop}}$ on every single path.\n"
                        f"- **Your campaign's live estimates:** Own-year momentum is $\\phi_{{\\text{{GDP/c}}}} = {A1[0,0]:+.2f}$, $\\phi_{{\\text{{Pop}}}} = {A1[1,1]:+.2f}$, $\\phi_{{\\text{{SoL}}}} = {A1[2,2]:+.2f}$. Cross-effect from last year's SoL growth onto next year's Population growth (migration/birth effect): $a_{{\\text{{Pop}} \\leftarrow \\text{{SoL}}}} = {A1[1,2]:+.2f}$.\n"
                        f"- **Bayesian shrinkage (Matrix Normal–Inverse-Wishart):** Weak priors gently pull noisy lag parameters toward zero so short campaigns don't overfit, while exponential decay $\\delta = {fc_decay:.2f}$ compresses history into $N_{{\\text{{eff}}}} = {n_eff_disp:.1f}$ effective recent years."
                    )

                # GRAPH ROW 2: Synchronized Population & Standard of Living Side-by-Side
                st.divider()
                st.subheader("Synchronized Demographic & Living Standard Forecasts")
                fc_c3, fc_c4 = st.columns(2)
                with fc_c3:
                    plot_fan_chart(hist_tail["year"], hist_tail["population"], fut_years6, paths_pop, f"{name_t6} — Population Fan Chart", "Population (Millions)", act_yrs, act_pop, color_rgb="42, 157, 143")
                with fc_c4:
                    plot_fan_chart(hist_tail["year"], hist_tail["sol"], fut_years6, paths_sol, f"{name_t6} — Standard of Living Fan Chart", "SoL Index", act_yrs, act_sol, color_rgb="155, 93, 229")

                # GRAPH ROW 3: BVAR Structural Diagnostics (Spillover Matrix + Shock Correlation Heatmap)
                st.divider()
                st.subheader("BVAR Structural Diagnostics (Spillovers & Correlated Shocks)")
                dg1, dg2 = st.columns([1.15, 1.0])
                with dg1:
                    var_names = ["GDP/c Growth", "Pop Growth", "SoL Growth"]
                    a_df = pd.DataFrame(bvar["A1"], index=[f"Next Yr {v}" for v in var_names], columns=[f"Last Yr {v}" for v in var_names])
                    a_df.insert(0, "Intercept (c)", bvar["c"])
                    st.write("**Posterior Mean Transition Matrix ($\\mathbf{c}$ and $\\mathbf{A}_1$)**")
                    st.dataframe(a_df.style.format("{:+.4f}"), **STRETCH_KW)
                with dg2:
                    fig_hm = go.Figure(go.Heatmap(
                        z=bvar["corr_mat"], x=var_names, y=var_names, zmin=-1, zmax=1,
                        colorscale="RdBu", text=np.round(bvar["corr_mat"], 2), texttemplate="%{text:+.2f}",
                        hovertemplate="<b>%{y} × %{x}</b>: %{z:+.2f}<extra></extra>",
                    ))
                    fig_hm.update_layout(title=dict(text="Posterior Shock Correlation Matrix (from Σ)", font=dict(size=15), x=0.5, xanchor="center"), height=300, margin=dict(t=50, b=20, l=20, r=20))
                    st.plotly_chart(fig_hm, **PLOT_STRETCH)

                with st.container(border=True):
                    st.markdown(
                        "**📐 Reading these diagnostics:** Each row of $\\mathbf{A}_1$ shows how last year's growth in one variable spills over into next year's growth in another (for instance, whether a Standard of Living surge predicts higher population growth next year). The **Correlation Heatmap** shows whether unexpected shocks hit variables together in the same year—e.g., a war shock depressing both GDP/c and SoL simultaneously."
                    )

        else:
            # LEVEL 1 (Random Walk NIG) OR LEVEL 2 (Bayesian AR(1) / AR(2)) — Side-by-Side GDP & GDP/c
            _, g_mu_gdp, _ = empirical_bayes_cagr(df_t6, col="logGdpGrowth")
            _, g_mu_gdpc, _ = empirical_bayes_cagr(df_t6, col="logGdpcGrowth")
            x_gdp = df_train6["logGdpGrowth"].replace([np.inf, -np.inf], np.nan).dropna().values
            x_gdpc = df_train6["logGdpcGrowth"].replace([np.inf, -np.inf], np.nan).dropna().values
            gdp_last = float(df_train6["gdp"].iloc[-1])
            gdpc_last = float(df_train6["gdpc"].iloc[-1])

            if fc_model.startswith("1. Bayesian Random Walk"):
                res_gdp = fit_and_simulate_rw_nig(x_gdp, gdp_last, sim_horizon, g_mu_gdp, decay=fc_decay, n_sims=2000, seed=1836)
                res_gdpc = fit_and_simulate_rw_nig(x_gdpc, gdpc_last, sim_horizon, g_mu_gdpc, decay=fc_decay, n_sims=2000, seed=1936)
                p_lags = 0
            else:
                p_lags = 1 if "AR(1)" in fc_model else 2
                res_gdp = fit_and_simulate_bayesian_arp(x_gdp, gdp_last, sim_horizon, p_lags, g_mu_gdp, decay=fc_decay, n_sims=2000, seed=1836)
                res_gdpc = fit_and_simulate_bayesian_arp(x_gdpc, gdpc_last, sim_horizon, p_lags, g_mu_gdpc, decay=fc_decay, n_sims=2000, seed=1936)

            paths_gdp, paths_gdpc = res_gdp["paths"], res_gdpc["paths"]
            n_eff_disp = res_gdp["n_eff"]

            # Top KPI Strip
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Effective History (N_eff)", f"{n_eff_disp:.1f} yrs", f"Raw: {len(x_gdp)} yrs (δ={fc_decay:.2f})", delta_color="off")
            k2.metric(f"Median GDP ({fut_years6[-1]})", f"£{np.median(paths_gdp[:, -1]):,.1f}M", f"90% [{np.percentile(paths_gdp[:, -1], 5):,.0f}, {np.percentile(paths_gdp[:, -1], 95):,.0f}]", delta_color="off")
            k3.metric(f"Median GDP/c ({fut_years6[-1]})", f"£{np.median(paths_gdpc[:, -1]):,.2f}", f"90% [{np.percentile(paths_gdpc[:, -1], 5):,.1f}, {np.percentile(paths_gdpc[:, -1], 95):,.1f}]", delta_color="off")
            if act_gdp is not None and len(act_gdp) > 0:
                real_end = float(act_gdp[-1])
                in_90 = np.percentile(paths_gdp[:, -1], 5) <= real_end <= np.percentile(paths_gdp[:, -1], 95)
                in_50 = np.percentile(paths_gdp[:, -1], 25) <= real_end <= np.percentile(paths_gdp[:, -1], 75)
                verdict = "Inside 50% Band" if in_50 else ("Inside 90% Band" if in_90 else "Outside 90% Band")
                k4.metric(f"Backtest Realized ({fut_years6[-1]})", f"£{real_end:,.1f}M", verdict, delta_color="off")
            elif p_lags == 0:
                k4.metric("Posterior Long-Run GDP Growth", f"{np.expm1(res_gdp['mu_n']):.2%}", f"Vol σ ≈ {res_gdp['sigma_post']:.2%}", delta_color="off")
            else:
                phi1 = float(res_gdp["phi"][0])
                hl_str = f"Half-life: {np.log(0.5)/np.log(abs(phi1)):.1f} yrs" if 0.01 < abs(phi1) < 0.99 else "Instant decay"
                k4.metric("GDP Persistence (φ₁)", f"{phi1:+.2f}", hl_str, delta_color="off")

            # GRAPH ROW 1: Side-by-Side Total GDP & GDP per Capita Fan Charts
            fc_c1, fc_c2 = st.columns(2)
            with fc_c1:
                plot_fan_chart(hist_tail["year"], hist_tail["gdp"], fut_years6, paths_gdp, f"{name_t6} — Total GDP Fan Chart", "GDP (£ Millions)", act_yrs, act_gdp, color_rgb="46, 134, 171")
            with fc_c2:
                plot_fan_chart(hist_tail["year"], hist_tail["gdpc"], fut_years6, paths_gdpc, f"{name_t6} — GDP per Capita Fan Chart", "GDP per Capita (£)", act_yrs, act_gdpc, color_rgb="232, 72, 85")

            # FORMULA & EXPLANATION DIRECTLY BELOW ROW 1
            with st.container(border=True):
                if p_lags == 0:
                    st.markdown("#### 📐 Model Equation & What You're Looking At: Bayesian Random Walk with Drift (NIG)")
                    st.latex(r"g_t = \ln\!\left(\frac{Y_t}{Y_{t-1}}\right) = \mu + \varepsilon_t, \qquad \varepsilon_t \sim \mathcal{N}(0, \sigma^2), \qquad (\mu, \sigma^2) \sim \text{Normal–Inverse-Gamma}(\mu_n, \kappa_n, \alpha_n, \beta_n)")
                    st.latex(r"\mu \mid \text{data} \sim t_{2\alpha_n}\!\left(\mu_n,\; s = \sqrt{\frac{\beta_n}{\alpha_n \kappa_n}}\right), \qquad w_t = \delta^{T - t}")
                    st.markdown(
                        f"- **Plain English:** Every future year adds an uncertain structural growth rate $\\mu$ plus a random shock $\\varepsilon_t$. Because neither the true mean $\\mu$ nor the true volatility $\\sigma^2$ is known for sure, the Normal–Inverse-Gamma updates both together—leaving a heavy-tailed **Student-$t$** distribution for $\\mu$.\n"
                        f"- **Live campaign estimates:** Total GDP structural drift $\\hat{{\\mu}}_{{\\text{{GDP}}}} = {np.expm1(res_gdp['mu_n']):.2%}$ (vol $\\hat{{\\sigma}} \\approx {res_gdp['sigma_post']:.2%}$); GDP per capita drift $\\hat{{\\mu}}_{{\\text{{GDP/c}}}} = {np.expm1(res_gdpc['mu_n']):.2%}$ (vol $\\hat{{\\sigma}} \\approx {res_gdpc['sigma_post']:.2%}$).\n"
                        f"- **Why the bands fan out:** Both parameter uncertainty (is true growth really 4% or 6%?) and yearly shocks compound multiplicatively across the {sim_horizon}-year horizon."
                    )
                else:
                    st.markdown(f"#### 📐 Model Equation & What You're Looking At: Bayesian AR({p_lags}) Growth Model")
                    if p_lags == 1:
                        st.latex(r"g_t = \alpha + \phi_1 g_{t-1} + \varepsilon_t, \qquad \varepsilon_t \sim \mathcal{N}(0, \sigma^2), \qquad \text{Long-Run Mean } \mu_{\infty} = \frac{\alpha}{1 - \phi_1}")
                        st.markdown(
                            f"- **Plain English:** Unlike the Random Walk, **AR(1)** gives the economy short-term memory. If your save ends during a boom or war recession, the forecast starts from that momentum ($g_T$) and decays back toward long-run growth $\\mu_\\infty$ at speed $\\phi_1$.\n"
                            f"- **Live campaign estimates (Total GDP):** $\\hat{{\\alpha}} = {res_gdp['alpha_int']:+.4f}$, persistence $\\hat{{\\phi}}_1 = {res_gdp['phi'][0]:+.2f}$, implied long-run growth $\\hat{{\\mu}}_\\infty = {np.expm1(res_gdp['long_run_mu']):.2%}$. "
                            f"**(GDP/c):** $\\hat{{\\phi}}_1 = {res_gdpc['phi'][0]:+.2f}$, implied long-run growth $\\hat{{\\mu}}_\\infty = {np.expm1(res_gdpc['long_run_mu']):.2%}$."
                        )
                    else:
                        st.latex(r"g_t = \alpha + \phi_1 g_{t-1} + \phi_2 g_{t-2} + \varepsilon_t, \qquad \text{Long-Run Mean } \mu_{\infty} = \frac{\alpha}{1 - \phi_1 - \phi_2}")
                        st.markdown(
                            f"- **Plain English:** **AR(2)** looks two years back, allowing it to capture multi-year **cyclical bounce-backs** (e.g., a contraction in year $t-2$ followed by a recovery wave in year $t-1$).\n"
                            f"- **Live campaign estimates (Total GDP):** $\\hat{{\\phi}}_1 = {res_gdp['phi'][0]:+.2f}$, $\\hat{{\\phi}}_2 = {res_gdp['phi'][1]:+.2f}$, long-run growth $\\hat{{\\mu}}_\\infty = {np.expm1(res_gdp['long_run_mu']):.2%}$. "
                            f"**(GDP/c):** $\\hat{{\\phi}}_1 = {res_gdpc['phi'][0]:+.2f}$, $\\hat{{\\phi}}_2 = {res_gdpc['phi'][1]:+.2f}$, long-run growth $\\hat{{\\mu}}_\\infty = {np.expm1(res_gdpc['long_run_mu']):.2%}$."
                        )

            # GRAPH ROW 2: Posterior Parameter Densities (Side-by-Side)
            st.divider()
            st.subheader("Posterior Parameter Uncertainty (GDP vs. GDP per Capita)")
            pd1, pd2 = st.columns(2)
            if p_lags == 0:
                for col_box, r_obj, lbl in [(pd1, res_gdp, "Total GDP"), (pd2, res_gdpc, "GDP per Capita")]:
                    with col_box:
                        sc_pos = max(1e-5, float(np.sqrt(r_obj["bt_n"] / (r_obj["al_n"] * r_obj["kp_n"]))))
                        sc_pri = max(1e-5, float(np.sqrt(0.0025 / (2.5 * 1.5))))
                        d_pri = stats.t(df=5.0, loc=r_obj["mu0"], scale=sc_pri)
                        d_pos = stats.t(df=2.0 * r_obj["al_n"], loc=r_obj["mu_n"], scale=sc_pos)
                        lo, hi = float(d_pos.ppf(0.05)), float(d_pos.ppf(0.95))
                        x_sp = max(sc_pos * 5.0, sc_pri * 2.5, 0.04)
                        xg = np.linspace(r_obj["mu_n"] - x_sp, r_obj["mu_n"] + x_sp, 400)
                        plot_bayesian_density_plotly(xg, d_pri.pdf(xg), d_pos.pdf(xg), lo, hi, 0.90, f"{lbl}: Posterior Structural Growth Rate (μ)", "Annual Log-Growth (μ)", f"Prior t({r_obj['mu0']:.1%})", f"Post t({r_obj['mu_n']:.1%})", is_pct_axis=True, post_mean=r_obj["mu_n"])
            else:
                for col_box, r_obj, lbl in [(pd1, res_gdp, "Total GDP"), (pd2, res_gdpc, "GDP per Capita")]:
                    with col_box:
                        phi1_draws = r_obj["phi_draws"][:, 0]
                        fig_p = go.Figure(go.Histogram(x=phi1_draws, nbinsx=45, histnorm="probability density", marker_color="#2E86AB", opacity=0.75, name="Posterior φ₁"))
                        fig_p.add_vline(x=0.0, line_dash="dash", line_color="#888", annotation_text="0 (No Memory)")
                        fig_p.add_vline(x=float(np.mean(phi1_draws)), line_dash="dot", line_color="#E84855", annotation_text=f"Mean: {np.mean(phi1_draws):+.2f}")
                        fig_p.update_layout(title=dict(text=f"{lbl}: Posterior Persistence Parameter (φ₁)", font=dict(size=15), x=0.5, xanchor="center"), xaxis=dict(title="Autoregressive Lag φ₁", showgrid=True, gridcolor="rgba(128,128,128,0.2)"), yaxis=dict(title="Density", showgrid=True, gridcolor="rgba(128,128,128,0.2)"), height=370, margin=dict(t=60, b=30, l=15, r=15))
                        st.plotly_chart(fig_p, **PLOT_STRETCH)

            with st.container(border=True):
                if p_lags == 0:
                    st.markdown("**📐 Reading the density plots:** The dashed grey curve is the cross-sectional prior before looking at this nation; the solid red curve is your updated belief after seeing its history. A narrower red curve means higher confidence in the nation's true underlying growth rate.")
                else:
                    st.markdown("**📐 Reading $\\phi_1$:** If most of the histogram sits **above 0**, booms and recessions tend to persist across consecutive years. If it sits **near 0**, yearly shocks barely carry over. If it sits **below 0**, big up-years tend to be followed by cool-down years (mean reversion).")


# ==============================================================================
# TAB 7: CAMPAIGN BOOKMARKS & FINDINGS LOG
# ==============================================================================
with tab7:
    st.header("🔖 Campaign Bookmarks & Findings Log")
    st.caption("Save any chart configuration or forecast setup from Tabs 1–6. Rename notes, delete entries in batch, export to CSV, or jump straight back to any saved view.")

    bms = st.session_state["bookmarks"]
    if not bms:
        st.info("No bookmarks saved yet. Use the **🔖 Save View** button on any tab to log key campaign milestones.")
    else:
        bf1, bf2, bf3, bf4 = st.columns([1.6, 1.2, 1.0, 1.0])
        tab_opts = ["All"] + sorted(list({b["tab_name"] for b in bms}))
        bm_filter = bf1.selectbox("Filter by Tab:", tab_opts, key="t7_filter")
        bm_order = bf2.selectbox("Order:", ["Newest first", "Oldest first"], key="t7_order")

        bms_view = [b for b in bms if bm_filter == "All" or b["tab_name"] == bm_filter]
        if bm_order == "Newest first":
            bms_view = list(reversed(bms_view))

        export_df = pd.DataFrame([{"#": b["id"], "Time": b["time"], "Note": b["note"], "Tab": b["tab_name"], "Campaign File": b["file"], "Summary": b["summary"]} for b in bms_view])
        bf3.write("")
        bf3.write("")
        bf3.download_button("📥 Export CSV", data=export_df.to_csv(index=False).encode("utf-8-sig"), file_name="vic3_campaign_findings.csv", mime="text/csv", **STRETCH_KW)
        bf4.write("")
        bf4.write("")
        if bf4.button("🗑️ Clear All", type="primary", key="t7_del_all", **STRETCH_KW):
            st.session_state["bookmarks"] = []
            st.session_state["bm_form_ver"] += 1
            st.rerun()

        ver = st.session_state["bm_form_ver"]
        with st.form("form_bookmarks_manage"):
            st.markdown("##### 📋 Saved Findings (Edit Notes or Mark to Delete)")
            ch1, ch2, ch3, ch4, ch5, ch6 = st.columns([0.4, 0.7, 1.5, 1.6, 2.8, 0.5])
            ch1.markdown("**#**")
            ch2.markdown("**Time**")
            ch3.markdown("**🏷️ Note**")
            ch4.markdown("**Tab**")
            ch5.markdown("**Summary**")
            ch6.markdown("**🗑️**")
            st.divider()

            for b in bms_view:
                uid = b["uid"]
                r1, r2, r3, r4, r5, r6 = st.columns([0.4, 0.7, 1.5, 1.6, 2.8, 0.5])
                r1.write(f"**{b['id']}**")
                r2.write(b["time"])
                r3.text_input("Note", value=b["note"], key=f"t7_ren_{uid}_{ver}", label_visibility="collapsed")
                r4.write(b["tab_name"])
                r5.write(f"`{b['file']}` — {b['summary']}")
                r6.checkbox("Delete", value=False, key=f"t7_del_{uid}_{ver}", label_visibility="collapsed")
            sub_bm = st.form_submit_button("✅ Confirm Changes", type="primary")

        if sub_bm:
            to_del = set()
            for orig in st.session_state["bookmarks"]:
                uid = orig["uid"]
                if st.session_state.get(f"t7_del_{uid}_{ver}", False):
                    to_del.add(uid)
                    continue
                orig["note"] = str(st.session_state.get(f"t7_ren_{uid}_{ver}", orig["note"])).strip()
            if to_del:
                st.session_state["bookmarks"] = [b for b in st.session_state["bookmarks"] if b["uid"] not in to_del]
            renumber_bookmarks()
            st.session_state["bm_form_ver"] += 1
            st.rerun()

        st.markdown("##### 🔎 Restore Any Saved View")
        for b in bms_view:
            note_part = f" [{b['note']}]" if b["note"] else ""
            with st.expander(f"#{b['id']} ({b['time']}) — {b['tab_name']}{note_part} | {b['summary']}", expanded=False):
                bc1, bc2 = st.columns([3.2, 1.2])
                with bc1:
                    st.write(f"**Campaign:** `{b['file']}`")
                    st.write(f"**Details:** `{b['summary']}`")
                with bc2:
                    st.button("🔎 Load View in Tab", key=f"t7_load_{b['uid']}", on_click=cb_load_bookmark, args=(b["uid"],), **STRETCH_KW)

"""Figures (en anglais) et chiffres de la partie GARCH des slides.

Lancer depuis la racine du dépôt :
    python scripts/garch_slides.py

Entrées : data/*.csv (versionnés). Code réutilisé : load_prices (final_analysis.py),
GARCH et diagnostics (utils_garch.py). Sorties : fig/g_*.png et
results/garch_slides_numbers.json (tous les chiffres cités dans les slides).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch import arch_model
from scipy import stats
from statsmodels.tsa.stattools import acf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from final_analysis import load_prices          # noqa: E402
from utils_garch import GARCH, diagnostics      # noqa: E402

FIG, OUT = ROOT / "fig", ROOT / "results"
PINK, GREY, DARK = "#b0305c", "#8c8c8c", "#252525"
plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13,
                     "legend.fontsize": 11, "axes.grid": True, "grid.alpha": .2,
                     "axes.spines.top": False, "axes.spines.right": False})
NUM = {}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=200)
    plt.close(fig)
    print("figure :", name)


def split_returns(file, split):
    """Rendements log en %, découpés comme dans final_analysis.py."""
    r = (100 * np.log(load_prices(file)).diff()).dropna()
    return r.loc[:split], r.loc[r.index > pd.Timestamp(split)]


def fit_all(train, test):
    """Les 14 modèles de variance de utils_garch, sélection au BIC sur le train."""
    m = GARCH(train, test)
    m.select()
    names = list(m.fits)
    const_n = next(k for k in names if k.startswith("Variance constante") and m.specs[k]["dist"] == "normal")
    const_t = next(k for k in names if k.startswith("Variance constante") and m.specs[k]["dist"] == "t")
    g11_t = "GARCH(1,1) - Student"
    return m, const_n, const_t, g11_t


def acf_panel(ax, x, title, nlags=20):
    """ACF en barres ; en rose les lags hors de la bande à 95 % (±1.96/√n)."""
    rho = acf(x, nlags=nlags, fft=False)[1:]
    band = 1.96 / np.sqrt(len(x))
    lags = np.arange(1, nlags + 1)
    out = np.abs(rho) > band
    ax.bar(lags, rho, color=np.where(out, PINK, GREY), width=.6)
    ax.axhspan(-band, band, color=GREY, alpha=.15, lw=0)
    ax.axhline(0, color=DARK, lw=.8)
    ax.set(title=title, xlabel="Lag (days)", xlim=(0.3, nlags + .7))
    return int(out.sum())


def fig_acf(train, slug, label):
    e = train - train.mean()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    n1 = acf_panel(axes[0], e, "Returns  (sign + size)")
    # |r| plutôt que r² : même information (la taille du mouvement), mais r² est écrasé
    # par un seul jour extrême (12/03/2020 : -46 %) ; les tests ARCH-LM restent sur r².
    n2 = acf_panel(axes[1], e.abs(), "Absolute returns  (size only)")
    axes[0].set_ylabel("Autocorrelation")
    save(fig, f"g_acf_{slug}.png")
    NUM[f"{slug}_acf_lags_out"] = {"returns": n1, "absolute": n2}


# ---------------------------------------------------------------- données
btc_tr, btc_te = split_returns("bitcoin_2020_2026.csv", "2025-12-31")
lv_tr, lv_te = split_returns("lvmh_2025.csv", "2025-10-31")
NUM["n"] = {"btc_train": len(btc_tr), "btc_test": len(btc_te),
            "lvmh_train": len(lv_tr), "lvmh_test": len(lv_te)}

# ---------------------------------------------------------------- E1 : ACF
fig_acf(btc_tr, "btc", "Bitcoin")
fig_acf(lv_tr, "lvmh", "LVMH")
for slug, tr in (("btc", btc_tr), ("lvmh", lv_tr)):
    d = diagnostics(tr - tr.mean()).loc[10]
    NUM[f"{slug}_before_lag10"] = {"LB_returns_p": d.iloc[0], "LB_squares_p": d.iloc[1],
                                   "ARCH_LM_p": d.iloc[3]}

# ---------------------------------------------------------------- modèles
btc, b_cn, b_ct, b_g = fit_all(btc_tr, btc_te)
lv, l_cn, l_ct, l_g = fit_all(lv_tr, lv_te)
NUM["btc_selected"], NUM["lvmh_selected"] = btc.label, lv.label
p = btc.fits[b_g].params
NUM["btc_garch11_t"] = {k: float(v) for k, v in p.items()}
persist = float(p["alpha[1]"] + p["beta[1]"])
NUM["btc_persistence"] = persist
NUM["btc_half_life_days"] = float(np.log(.5) / np.log(persist)) if persist < 0.9999 else None  # alpha+beta = 1 : pas de demi-vie finie
NUM["lvmh_garch11_t"] = {k: float(v) for k, v in lv.fits[l_g].params.items()}

# ---------------------------------------------------------------- E2 : σ_t sur le train
sig = btc.fits[b_g].conditional_volatility
fig, ax = plt.subplots(figsize=(11, 3.2))
ax.plot(btc_tr.index, btc_tr, color=GREY, lw=.5, label="Daily return")
ax.fill_between(sig.index, p["mu"] - 2 * sig, p["mu"] + 2 * sig, color=PINK, alpha=.25, lw=0,
                label=r"GARCH band $\pm 2\hat\sigma_t$")
s = btc_tr.std()
for sgn in (-1, 1):
    ax.axhline(btc_tr.mean() + sgn * 2 * s, color=DARK, ls="--", lw=1.1,
               label=r"Constant band $\pm 2\hat\sigma$" if sgn > 0 else None)
ax.set(ylim=(-25, 25), ylabel="Return (%)")
low = btc_tr.idxmin()
ax.annotate(f"{low:%d %b %Y}: {btc_tr.min():.0f}% (off scale)", xy=(low, -25), xytext=(low + pd.Timedelta(days=60), -21),
            fontsize=10, color=DARK, arrowprops=dict(arrowstyle="->", color=DARK, lw=.8))
ax.legend(loc="lower center", bbox_to_anchor=(.5, .98), ncol=3, frameon=False, fontsize=13)
save(fig, "g_btc_sigma.png")

# Couverture « à 95 % » sur le train, jours calmes / agités (même seuil : médiane de sigma_t)
q_t = stats.t.ppf(.975, p["nu"]) * np.sqrt((p["nu"] - 2) / p["nu"])
in_g = (np.abs(btc_tr - p["mu"]) <= q_t * sig).values
in_c = (np.abs(btc_tr - btc_tr.mean()) <= 1.96 * btc_tr.std()).values
calm_tr = (sig <= sig.median()).values
NUM["btc_train_coverage"] = {
    "garch11_student": {"calm": 100 * in_g[calm_tr].mean(), "turbulent": 100 * in_g[~calm_tr].mean()},
    "constant_gaussian": {"calm": 100 * in_c[calm_tr].mean(), "turbulent": 100 * in_c[~calm_tr].mean()}}

# ---------------------------------------------------------------- E4 : intervalles sur le test
pi_g, pi_c = btc.intervals(b_g), btc.intervals(b_cn)
y = btc_te
calm = (pi_g["Volatilité"] <= pi_g["Volatilité"].median()).values   # info connue la veille
cov = {}
for name, pi in (("garch11_student", pi_g), ("constant_gaussian", pi_c),
                 ("constant_student", btc.intervals(b_ct))):
    inside = ((y >= pi.IP_inf) & (y <= pi.IP_sup)).values
    width = (pi.IP_sup - pi.IP_inf).values
    cov[name] = {"all": 100 * inside.mean(), "calm": 100 * inside[calm].mean(),
                 "turbulent": 100 * inside[~calm].mean(),
                 "width_all": width.mean(), "width_calm": width[calm].mean(),
                 "width_turbulent": width[~calm].mean(),
                 "misses_calm": int((~inside[calm]).sum()), "misses_turbulent": int((~inside[~calm]).sum())}
NUM["btc_test_coverage"] = cov
NUM["btc_test_groups"] = {"calm_days": int(calm.sum()), "turbulent_days": int((~calm).sum()),
                          "threshold_sigma": float(pi_g["Volatilité"].median())}

fig, ax = plt.subplots(figsize=(11, 4))
ax.fill_between(y.index, pi_g.IP_inf, pi_g.IP_sup, color=PINK, alpha=.25, lw=0,
                label="GARCH 95% interval (updated daily)")
ax.plot(y.index, pi_c.IP_inf, color=DARK, ls="--", lw=1.1, label="Constant 95% interval (ARMA)")
ax.plot(y.index, pi_c.IP_sup, color=DARK, ls="--", lw=1.1)
out_c = (y < pi_c.IP_inf) | (y > pi_c.IP_sup)
ax.plot(y.index, y, color=GREY, lw=.7)
ax.scatter(y.index[~out_c], y[~out_c], s=8, color=GREY, zorder=3, label="Daily return")
ax.scatter(y.index[out_c], y[out_c], s=30, color=DARK, marker="x", zorder=4,
           label="Outside the constant interval")
ax.set(ylabel="Return (%)")
ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=2, frameon=False, fontsize=11)
save(fig, "g_band_btc.png")

# ---------------------------------------------------------------- annexes : BIC
for slug, m in (("btc", btc), ("lvmh", lv)):
    sc = m.scores.dropna(subset=["BIC"])
    NUM[f"{slug}_bic"] = {k: float(v) for k, v in sc["BIC"].items()}
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
for ax, (slug, m, title) in zip(axes, (("btc", btc, "Bitcoin"), ("lvmh", lv, "LVMH"))):
    b = m.scores["BIC"].dropna()
    gap = (b - b.min()).sort_values()
    lab = [k.replace("Variance constante", "Constant").replace("normale", "Gauss.")
           .replace(" - ", " ") for k in gap.index]
    ax.barh(lab, gap.values, color=[PINK if i == 0 else GREY for i in range(len(gap))])
    ax.invert_yaxis()
    ax.set(title=f"{title}: BIC gap to the best model", xlabel="BIC − min BIC (lower is better)")
    ax.tick_params(axis="y", labelsize=9)
save(fig, "g_bic.png")

# ---------------------------------------------------------------- annexes : diagnostic
z = btc.fits[b_g].std_resid.dropna()
NUM["btc_after_lag10"] = {k: float(v) for k, v in diagnostics(z).loc[10].items()}
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
acf_panel(axes[0], (btc_tr - btc_tr.mean())**2, "Before: squared returns")
acf_panel(axes[1], z**2, r"After: squared $\hat z_t$")
axes[1].set_ylim(axes[0].get_ylim())
nu = float(p["nu"])
q_emp = np.sort(z.values)
pp = (np.arange(1, len(q_emp) + 1) - .5) / len(q_emp)
axes[2].scatter(stats.norm.ppf(pp), q_emp, s=6, color=GREY, label="vs Gaussian")
axes[2].scatter(stats.t.ppf(pp, nu) * np.sqrt((nu - 2) / nu), q_emp, s=6, color=PINK,
                label=f"vs Student ($\\nu$={nu:.1f})")
lim = [q_emp.min(), q_emp.max()]
axes[2].plot(lim, lim, color=DARK, lw=.8)
axes[2].set(title=r"QQ-plot of $\hat z_t$", xlabel="Theoretical quantile", ylabel="Observed quantile")
axes[2].legend(frameon=False, fontsize=10, markerscale=2)
save(fig, "g_diag_btc.png")
NUM["btc_std_resid_kurtosis"] = float(stats.kurtosis(z, fisher=False))
NUM["btc_std_resid_min"] = {"value": float(z.min()), "date": str(z.idxmin().date())}

# ---------------------------------------------------------------- annexes : origine fixe / glissant
fx, rl = btc.forecast(b_g, rolling=False), btc.forecast(b_g, rolling=True)
fig, ax = plt.subplots(figsize=(11, 3.8))
ax.plot(y.index, (y - btc_tr.mean()).abs(), color=GREY, lw=.6, label="|return − train mean|")
ax.plot(y.index, rl["Volatilité"], color=PINK, lw=1.6, label="GARCH, rolling one-step")
ax.plot(y.index, fx["Volatilité"], color=PINK, ls=":", lw=2, label="GARCH, fixed origin (1 Jan. 2026)")
ax.axhline(np.sqrt(btc.fits[b_cn].params["sigma2"]), color=DARK, ls="--", lw=1.1, label="Constant variance")
ax.set(ylabel="Volatility (%)")
ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=11)
save(fig, "g_btc_fixed_rolling.png")

# ---------------------------------------------------------------- annexes : QLIKE
ev_r, ev_f = btc.evaluate(rolling=True), btc.evaluate(rolling=False)
keep = [b_cn, b_ct, b_g]
NUM["btc_qlike"] = {k: {"rolling": float(ev_r.loc[k, "QLIKE"]), "fixed": float(ev_f.loc[k, "QLIKE"])} for k in keep}
fig, ax = plt.subplots(figsize=(7, 3.8))
xs = np.arange(len(keep))
ax.bar(xs - .18, [ev_r.loc[k, "QLIKE"] for k in keep], .36, color=PINK, label="Rolling one-step")
ax.bar(xs + .18, [ev_f.loc[k, "QLIKE"] for k in keep], .36, color=GREY, label="Fixed origin")
ax.set_xticks(xs, ["Constant\nGaussian", "Constant\nStudent", "GARCH(1,1)\nStudent"])
ax.set(ylabel="QLIKE (lower is better)", ylim=(2, 3.8))
ax.legend(frameon=False)
save(fig, "g_qlike_btc.png")

# ---------------------------------------------------------------- annexes : LVMH sur le test
pl_sel, pl_n = lv.intervals(lv.label), lv.intervals(l_cn)
NUM["lvmh_test_coverage"] = {k: float(100 * ((lv_te >= v.IP_inf) & (lv_te <= v.IP_sup)).mean())
                             for k, v in ((lv.label, pl_sel), (l_cn, pl_n))}


# ---------------------------------------------------------------- annexes : asymétrie (limites)
e = btc.fits[b_g].resid
zz = (z**2).iloc[1:].values
neg = (e.shift(1) < 0).astype(float).iloc[1:].values
ep = e.shift(1).iloc[1:].values
X = sm.add_constant(np.column_stack([neg, neg * ep, (1 - neg) * ep]))
sb = sm.OLS(zz, X).fit()
gjr = arch_model(btc_tr, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="t", rescale=False).fit(disp="off", cov_type="robust")
eg = arch_model(btc_tr, mean="Constant", vol="EGARCH", p=1, o=1, q=1, dist="t", rescale=False).fit(disp="off", cov_type="robust")
NUM["btc_asymmetry"] = {
    "sign_bias_joint_F_p": float(sb.f_pvalue),
    "sign_bias_p": [float(v) for v in sb.pvalues[1:]],
    "gjr_gamma": float(gjr.params["gamma[1]"]), "gjr_gamma_p": float(gjr.pvalues["gamma[1]"]),
    "gjr_bic": float(gjr.bic),
    "egarch_gamma": float(eg.params["gamma[1]"]), "egarch_gamma_p": float(eg.pvalues["gamma[1]"]),
    "egarch_bic": float(eg.bic), "garch11_bic": float(btc.fits[b_g].bic)}

(OUT / "garch_slides_numbers.json").write_text(json.dumps(NUM, indent=2, default=float) + "\n", encoding="utf-8")
print(json.dumps(NUM, indent=2, default=float))

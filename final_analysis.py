"""Reproducible analysis for the report. All inputs are versioned CSV files."""
from pathlib import Path
import json
import warnings
from importlib.metadata import version

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf
from utils_garch import GARCH, diagnostics

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
FIG = ROOT / "fig"


def load_prices(name):
    data = pd.read_csv(ROOT / "data" / name, index_col=0)
    zone = "Europe/Paris" if name.startswith("lvmh") else "America/Chicago" if name.startswith("vix") else "UTC"
    data.index = pd.to_datetime(data.index, utc=True).tz_convert(zone).tz_localize(None).normalize()
    assert data.index.is_unique and data.index.is_monotonic_increasing
    return data.Close.astype(float)


def metrics(y, prediction):
    error = np.asarray(y) - np.asarray(prediction)
    return dict(RMSE=float(np.sqrt(np.mean(error**2))), MAE=float(np.mean(abs(error))))


def grid(train, orders, prefix):
    rows, fits = [], {}
    for p, d, q in orders:
        trend = "t" if d else "c"
        name = f"ARIMA({p},{d},{q})" if d else f"ARMA({p},{q})"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                fit = ARIMA(np.asarray(train), order=(p, d, q), trend=trend).fit()
                ok = bool(fit.mle_retvals.get("converged", False)) and np.isfinite(fit.bic)
                rows.append(dict(model=name, p=p, d=d, q=q, AIC=fit.aic,
                                 BIC=fit.bic, converged=ok,
                                 warning="; ".join(sorted({str(w.message) for w in caught}))))
                if ok:
                    fits[(p, d, q)] = fit
            except (ValueError, np.linalg.LinAlgError) as exc:
                rows.append(dict(model=name, p=p, d=d, q=q, converged=False, warning=str(exc)))
    pd.DataFrame(rows).to_csv(OUT / f"{prefix}_candidates.csv", index=False)
    if not fits:
        raise RuntimeError(f"No converged candidates: {prefix}")
    return fits


def select(fits, family):
    candidates = {k: v for k, v in fits.items()
                  if (family == "AR" and k[2] == 0) or
                  (family == "MA" and k[0] == 0) or
                  (family == "ARMA" and k[0] <= 2 and k[2] <= 2) or
                  family == "ARIMA"}
    key = min(candidates, key=lambda k: candidates[k].bic)
    return key, candidates[key]


def line_forecast(train, test, fit, filename, title, ylabel):
    fc = fit.get_forecast(len(test))
    interval = np.asarray(fc.conf_int())
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.plot(train.iloc[-min(len(train), 160):], label="Train", color="#4a6572")
    ax.plot(test, label="Observed test", color="#252525")
    ax.plot(test.index, fc.predicted_mean, label="Fixed-origin forecast", color="#b0305c")
    ax.fill_between(test.index, interval[:, 0], interval[:, 1], alpha=.15, color="#b0305c", label="95% prediction interval")
    ax.set(title=title, ylabel=ylabel)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / filename, dpi=160)
    plt.close(fig)


def run():
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({"axes.grid": True, "grid.alpha": .2, "font.size": 10})
    lvmh = load_prices("lvmh_2025.csv")
    btc = load_prices("bitcoin_2020_2026.csv")
    vix = load_prices("vix_2021_2026.csv")
    birth_df = pd.read_csv(ROOT / "data/france_birth_rate.csv")
    birth = pd.Series(birth_df["Birth rate"].values,
                      index=pd.to_datetime(birth_df.Year.astype(str)), name="Birth rate")
    lr = (100 * np.log(lvmh).diff()).dropna()
    br = (100 * np.log(btc).diff()).dropna()
    specs = {
        "LVMH returns": (lr, "2025-10-31", 3, "lvmh", "%"),
        "Bitcoin price": (btc, "2025-12-31", 3, "btc_price", "USD"),
        "Bitcoin returns": (br, "2025-12-31", 3, "btc_returns", "%"),
        "VIX level": (vix, "2025-12-31", 10, "vix", "Index points"),
        "France birth rate": (birth, "2013-12-31", 3, "birth", "Births per 1,000 people"),
    }
    summary, mean_rows, samples, selected = {}, [], [], {}
    for label, (series, split, pmax, slug, unit) in specs.items():
        train, test = series.loc[:split], series.loc[series.index > pd.Timestamp(split)]
        assert len(test) > 0 and train.index.max() < test.index.min()
        orders = sorted({(p, 0, 0) for p in range(pmax + 1)} |
                        {(0, 0, q) for q in range(6)} |
                        {(p, 0, q) for p in range(3) for q in range(3)})
        fits = grid(train, orders, slug)
        adf = adfuller(train, autolag="AIC")
        samples.append(dict(series=label, train_start=str(train.index[0].date()),
                            train_end=str(train.index[-1].date()), n_train=len(train),
                            test_start=str(test.index[0].date()), test_end=str(test.index[-1].date()),
                            n_test=len(test), adf_stat=adf[0], adf_p=adf[1]))
        selected[slug] = {}
        for family in ["AR", "MA", "ARMA"]:
            order, fit = select(fits, family)
            fixed = fit.get_forecast(len(test))
            interval = np.asarray(fixed.conf_int())
            # Filtering uses only preceding observations; parameters are fixed on train.
            rolling = fit.apply(np.r_[train, test]).get_prediction(start=len(train)).predicted_mean
            row = dict(series=label, family=family, order=str(order), AIC=fit.aic, BIC=fit.bic,
                       coverage=100*np.mean((test.values >= interval[:, 0]) & (test.values <= interval[:, 1])),
                       **metrics(test, fixed.predicted_mean), rolling_RMSE=metrics(test, rolling)["RMSE"])
            mean_rows.append(row)
            selected[slug][family] = dict(params=dict(zip(fit.param_names, map(float, fit.params))), **row)
            pd.DataFrame(dict(observed=test, fixed=fixed.predicted_mean, rolling=rolling,
                              lower=interval[:, 0], upper=interval[:, 1])).to_csv(OUT / f"{slug}_{family}_forecast.csv")
        for name, pred in [("Mean", np.full(len(test), train.mean())),
                           ("Naive", np.full(len(test), train.iloc[-1]))]:
            rolling = np.r_[train.iloc[-1], test.values[:-1]] if name == "Naive" else pred
            mean_rows.append(dict(series=label, family=name, **metrics(test, pred),
                                  rolling_RMSE=metrics(test, rolling)["RMSE"]))
        key, best = select(fits, "AR")
        line_forecast(train, test, best, f"final_{slug}.png", label + f" - AR({key[0]})", unit)
        if slug == "birth":
            intfits = grid(train, [(p, 1, q) for p in range(3) for q in range(3)], "birth_arima")
            order, fit = select(intfits, "ARIMA")
            forecast = fit.get_forecast(len(test))
            rolling = fit.apply(np.r_[train, test]).get_prediction(start=len(train)).predicted_mean
            ci = np.asarray(forecast.conf_int())
            row = dict(series=label, family="ARIMA + drift", order=str(order), AIC=fit.aic,
                       BIC=fit.bic, **metrics(test, forecast.predicted_mean),
                       rolling_RMSE=metrics(test, rolling)["RMSE"],
                       coverage=100*np.mean((test.values >= ci[:, 0]) & (test.values <= ci[:, 1])))
            mean_rows.append(row)
            selected[slug]["ARIMA"] = row
            summary["birth_diff_adf_p"] = float(adfuller(train.diff().dropna())[1])
            line_forecast(train, test, fit, "final_birth_arima.png", "France birth rate - ARIMA with drift", unit)
            pd.DataFrame(dict(observed=test, forecast=forecast.predicted_mean,
                              lower=ci[:, 0], upper=ci[:, 1])).to_csv(OUT / "birth_arima_forecast.csv")
        print("Completed mean models:", label, flush=True)

    pd.DataFrame(samples).to_csv(OUT / "samples.csv", index=False)
    pd.DataFrame(mean_rows).to_csv(OUT / "mean_comparison.csv", index=False)
    summary["mean_models"] = selected
    summary["variance"] = {}
    for slug, series, split in [("lvmh", lr, "2025-10-31"), ("bitcoin", br, "2025-12-31")]:
        train, test = series.loc[:split], series.loc[series.index > pd.Timestamp(split)]
        model = GARCH(train, test)
        candidates = model.select()
        candidates.to_csv(OUT / f"{slug}_variance_candidates.csv")
        raw_diag = diagnostics(train-train.mean())
        raw_diag.to_csv(OUT / f"{slug}_diagnostics_before.csv")
        after = diagnostics(model.model.std_resid)
        after.to_csv(OUT / f"{slug}_diagnostics_after.csv")
        model.summary().to_csv(OUT / f"{slug}_variance_parameters.csv")
        evaluation = model.evaluate(rolling=True)
        evaluation.to_csv(OUT / f"{slug}_variance_rolling.csv")
        model.evaluate(rolling=False).to_csv(OUT / f"{slug}_variance_fixed.csv")
        normal = next(k for k in model.fits if k.startswith("Variance constante") and model.specs[k]["dist"] == "normal")
        stud = next(k for k in model.fits if k.startswith("Variance constante") and model.specs[k]["dist"] == "t")
        g11 = min((k for k in model.fits if k.startswith("GARCH(1,1)")), key=lambda k: model.fits[k].bic)
        labels = list(dict.fromkeys([normal, stud, model.label, g11]))
        cover = []
        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        for name in labels:
            pred = model.intervals(name)
            pred.to_csv(OUT / f"{slug}_variance_forecast_{list(model.fits).index(name)}.csv")
            cover.append(dict(model=name, coverage=100*np.mean((test >= pred.IP_inf) & (test <= pred.IP_sup)),
                              width=float((pred.IP_sup-pred.IP_inf).mean())))
            en = name.replace("Variance constante", "Constant variance").replace("normale", "Gaussian")
            axes[0].plot(test.index, pred.iloc[:, 2], label=en)
        pred = model.intervals()
        axes[0].set(ylabel="Volatility (%)", title=slug.upper() + " - rolling one-step forecasts")
        axes[0].legend(fontsize=8)
        axes[1].plot(test, color="#252525", lw=.7, label="Observed return")
        axes[1].fill_between(test.index, pred.IP_inf, pred.IP_sup, alpha=.25, color="#b0305c", label="Selected model: 95% PI")
        axes[1].set(ylabel="Return (%)")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / f"final_{slug}_volatility.png", dpi=160)
        plt.close(fig)
        pd.DataFrame(cover).to_csv(OUT / f"{slug}_coverage.csv", index=False)
        fig, axes = plt.subplots(1, 2, figsize=(10, 3))
        plot_acf(train-train.mean(), lags=20, zero=False, ax=axes[0], title="Returns: ACF")
        plot_acf((train-train.mean())**2, lags=20, zero=False, ax=axes[1], title="Squared centred returns: ACF")
        fig.suptitle(slug.upper() + " - training sample")
        fig.tight_layout()
        fig.savefig(FIG / f"final_{slug}_acf.png", dpi=160)
        plt.close(fig)
        # A future observation must not change its own or previous variance forecasts.
        old = model.test.copy()
        baseline = model.forecast(g11, rolling=True)
        cutoff = len(old)//2
        model.test.iloc[cutoff:] += 50
        changed = model.forecast(g11, rolling=True)
        np.testing.assert_allclose(baseline.iloc[:cutoff+1, 1], changed.iloc[:cutoff+1, 1])
        model.test = old
        np.testing.assert_allclose(model.forecast(g11, rolling=True).iloc[0, 1],
                                   model.fits[g11].forecast(horizon=1).variance.iloc[-1, 0])
        summary["variance"][slug] = dict(selected=model.label, garch11=g11,
            selected_params={k: float(v) for k,v in model.model.params.items()},
            garch11_params={k: float(v) for k,v in model.fits[g11].params.items()},
            arch_lm_p=float(raw_diag.iloc[1, -1]), after_arch_lm_p=float(after.iloc[1, -1]),
            selected_bic=float(model.model.bic), garch11_bic=float(model.fits[g11].bic),
            normal_bic=float(model.fits[normal].bic), student_bic=float(model.fits[stud].bic),
            selected_qlike=float(evaluation.loc[model.label, "QLIKE"]),
            normal_qlike=float(evaluation.loc[normal, "QLIKE"]),
            garch11_qlike=float(evaluation.loc[g11, "QLIKE"]),
            coverage=cover)
        print("Completed variance models:", slug, flush=True)
    summary["versions"] = {m: version(m) for m in ["numpy", "pandas", "matplotlib", "scipy", "statsmodels", "arch", "yfinance"]}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    run()

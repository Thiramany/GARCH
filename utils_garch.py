"""Estimation et prévision de modèles de variance à moyenne constante."""

import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch


def diagnostics(residus, lags=(5, 10, 20)):
    """Diagnostics indicatifs : les p-valeurs sont asymptotiques."""
    z = pd.Series(residus).dropna()
    rows = []
    for lag in lags:
        lb = acorr_ljungbox(z, lags=[lag], return_df=True).iloc[0]
        lb2 = acorr_ljungbox(z**2, lags=[lag], return_df=True).iloc[0]
        lm, pval, _, _ = het_arch(z, nlags=lag, ddof=0)
        rows.append([lag, lb.lb_pvalue, lb2.lb_pvalue, lm, pval])
    return pd.DataFrame(rows, columns=["Retards", "LB résidus (p)",
                                      "LB carrés (p)", "ARCH-LM", "ARCH-LM (p)"]).set_index("Retards")


class GARCH:
    """Même interface générale que ARMA dans utils.py : select, summary, forecast.

    Convention arch : p = nombre de chocs carrés, q = nombre de variances.
    Les paramètres sont estimés exclusivement sur train.
    """

    def __init__(self, train, test):
        self.train, self.test = train.astype(float), test.astype(float)
        if (len(train) < 50 or len(test) == 0 or train.index[-1] >= test.index[0]
                or not train.index.is_unique or not test.index.is_unique
                or not train.index.is_monotonic_increasing
                or not test.index.is_monotonic_increasing
                or not np.isfinite(np.r_[train, test]).all()):
            raise ValueError("Séries finies, chronologiques, disjointes et suffisamment longues requises.")
        self.fits, self.specs = {}, {}
        self.label = self.model = self.scores = None

    def select(self, orders=((1, 0), (2, 0), (5, 0), (1, 1), (1, 2), (2, 1)),
               distributions=("normal", "t"), criterion="bic"):
        if criterion not in ("aic", "bic"):
            raise ValueError("criterion doit être aic ou bic.")
        self.fits, self.specs = {}, {}
        rows = []
        candidates = [("Constant", 0, 0)] + [("GARCH", p, q) for p, q in orders]
        for vol, p, q in candidates:
            for dist in distributions:
                name = ("Variance constante" if vol == "Constant" else
                        f"ARCH({p})" if q == 0 else f"GARCH({p},{q})")
                name += " - " + ("normale" if dist == "normal" else "Student")
                spec = dict(mean="Constant", vol=vol, p=p, q=q, dist=dist, rescale=False)
                try:
                    fit = arch_model(self.train, **spec).fit(disp="off", cov_type="robust")
                    ok = fit.convergence_flag == 0 and np.isfinite([fit.aic, fit.bic]).all()
                    rows.append([name, fit.loglikelihood, fit.aic, fit.bic, ok,
                                 "" if ok else str(fit.optimization_result.message)])
                    if ok:
                        self.fits[name], self.specs[name] = fit, spec
                except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                    rows.append([name, np.nan, np.nan, np.nan, False, str(exc)])
        self.scores = pd.DataFrame(rows, columns=["Modèle", "Log-vraisemblance", "AIC", "BIC",
                                                 "Convergence", "Message"]).set_index("Modèle")
        if not self.fits:
            raise RuntimeError("Aucune estimation convergente.")
        for c in ("aic", "bic"):
            print(f"Meilleur selon le {c.upper()} : {min(self.fits, key=lambda k: getattr(self.fits[k], c))}")
        self.use(min(self.fits, key=lambda k: getattr(self.fits[k], criterion)))
        print(f"-> Modèle retenu ({criterion.upper()}) : {self.label}")
        return self.scores.sort_values(criterion.upper()).round(4)

    def use(self, label):
        self.label, self.model = label, self.fits[label]
        return self

    def summary(self):
        m = self.model
        print(f"Modèle retenu : {self.label}")
        return pd.DataFrame({"Estimation": m.params, "Écart-type robuste": m.std_err,
                             "p-valeur": m.pvalues}).round(5)

    def forecast(self, label=None, rolling=False):
        """Variance prévue à origine fixe ou à un pas, avant observation du jour.

        Le filtre glissant repart du dernier état TRAIN et ne réinitialise jamais
        sa variance avec des données test. Il couvre les modèles symétriques ci-dessus.
        """
        label = label or self.label
        m, spec = self.fits[label], self.specs[label]
        params, n = m.params, len(self.test)
        mu = float(params["mu"])
        if not rolling:
            variance = m.forecast(horizon=n, reindex=False).variance.iloc[-1].to_numpy()
        elif spec["vol"] == "Constant":
            variance = np.full(n, params["sigma2"])
        else:
            p, q = spec["p"], spec["q"]
            alpha = np.array([params[f"alpha[{i}]"] for i in range(1, p + 1)])
            beta = np.array([params[f"beta[{i}]"] for i in range(1, q + 1)])
            eps2 = list(np.asarray(m.resid)**2)
            variances = list(np.asarray(m.conditional_volatility)**2)
            variance = np.empty(n)
            for t, observed in enumerate(self.test.to_numpy()):
                v = float(params["omega"] + alpha @ np.array(eps2[-p:][::-1]))
                if q:
                    v += float(beta @ np.array(variances[-q:][::-1]))
                variance[t] = v  # Prévision enregistrée AVANT l'observation de r_t.
                variances.append(v)
                eps2.append((observed - mu)**2)
        if not np.isfinite(variance).all() or (variance <= 0).any():
            raise ValueError("Prévision de variance non valide.")
        return pd.DataFrame({"Moyenne": mu, "Variance": variance,
                             "Volatilité": np.sqrt(variance)}, index=self.test.index)

    def intervals(self, label=None):
        """Intervalles prédictifs à 95 % à UN pas, paramètres considérés connus."""
        label = label or self.label
        pred = self.forecast(label, rolling=True)
        if self.specs[label]["dist"] == "t":
            nu = float(self.fits[label].params["nu"])
            quantile = stats.t.ppf(0.975, nu) * np.sqrt((nu - 2) / nu)
        else:
            quantile = stats.norm.ppf(0.975)
        pred["IP_inf"] = pred["Moyenne"] - quantile * pred["Volatilité"]
        pred["IP_sup"] = pred["Moyenne"] + quantile * pred["Volatilité"]
        return pred

    def evaluate(self, rolling=True):
        """Même proxy de variance pour tous les modèles, moyenne fixée sur train."""
        proxy = (self.test - self.train.mean())**2
        rows = []
        for label in self.fits:
            pred = self.forecast(label, rolling=rolling)
            v = pred["Variance"]
            rows.append([label, np.mean(np.log(v) + proxy / v),
                         np.mean((proxy - v)**2), np.mean(abs(proxy - v)),
                         np.sqrt(np.mean((self.test - pred["Moyenne"])**2))])
        return pd.DataFrame(rows, columns=["Modèle", "QLIKE", "MSE variance", "MAE variance",
                                          "RMSE rendement"]).set_index("Modèle").sort_values("QLIKE")

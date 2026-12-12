"""
utils.py
--------
Outils pour le projet de séries temporelles.

Classes (toutes indépendantes, aucune n'hérite d'une autre) :
    - DataDownload : téléchargement des cours, rendements log, découpage train / test
    - AR           : sélection, estimation et prévision d'un AR(p)
    - MA           : sélection, estimation et prévision d'un MA(q)
    - ARMA         : sélection, estimation et prévision d'un ARMA(p, q)
    - ARCH         : sélection, estimation (maximum de vraisemblance) et prévision
                     de la volatilité d'un ARCH(q)
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf, pacf, adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import het_arch, acorr_ljungbox
from statsmodels.tools.numdiff import approx_hess
from scipy.optimize import minimize
from scipy.stats import norm

# Noms des séries (partagés par toutes les classes, sans dépendance entre elles)
PRICE = "Prix de clôture"
RETURN = "Rendement log (%)"


def _finish_plot(title, ylabel):
    """Mise en forme commune des graphiques."""
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel(ylabel)
    plt.legend(loc="upper left")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.show()


# ====================================================================== #
# Données
# ====================================================================== #
class DataDownload:
    """
    Télécharge l'historique d'un actif via yfinance (source="yahoo")
    ou une série de la FRED (source="fred", ex. "WPU025").
        1. download()   -> la série étudiée est le prix de clôture
        2. to_returns() -> (optionnel) la série devient 100 * ln(P_t / P_{t-1})
        3. split()      -> découpage train / test
    """

    PRICE = PRICE
    RETURN = RETURN

    FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"

    def __init__(self, ticker, start, end, source="yahoo"):
        self.ticker, self.start, self.end, self.source = ticker, start, end, source
        self.df = self.series = self.train = self.test = None

    def download(self):
        """Télécharge les cours bruts ; la série étudiée est le prix de clôture
        (pour la FRED, la valeur de la série est rangée dans la colonne "Close")."""
        if self.source == "fred":
            brut = pd.read_csv(self.FRED_URL.format(self.ticker), index_col=0, parse_dates=True)
            brut = pd.to_numeric(brut.iloc[:, 0], errors="coerce").dropna()
            self.df = brut.loc[self.start:self.end].to_frame("Close")
        else:
            self.df = yf.Ticker(self.ticker).history(start=self.start, end=self.end)
            self.df.index = self.df.index.tz_localize(None)   # dates sans fuseau horaire
        if self.df.empty:
            raise ValueError(f"Aucune donnée pour {self.ticker}.")
        self.series = self.df["Close"].rename(PRICE)
        print(f"{self.ticker} : {len(self.df)} obs. "
              f"(du {self.df.index[0].date()} au {self.df.index[-1].date()})")
        return self.df

    def to_returns(self):
        """La série étudiée devient le rendement log en % (première date retirée)."""
        self.df["Log_Return_Pct"] = 100 * np.log(self.df["Close"]).diff()
        self.df = self.df.dropna(subset=["Log_Return_Pct"])
        self.series = self.df["Log_Return_Pct"].rename(RETURN)
        return self.series

    def split(self, train_end, test_start):
        """Train = [start, train_end], test = [test_start, end]."""
        self.train = self.series.loc[:train_end]
        self.test = self.series.loc[test_start:]
        for nom, s in (("Train", self.train), ("Test ", self.test)):
            print(f"{nom} : {len(s)} obs. ({s.index[0].date()} → {s.index[-1].date()})")
        return self.train, self.test

    def adf_test(self):
        """Test de Dickey-Fuller augmenté sur le train. H0 : racine unitaire."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            stat, pval, lags, _, crit, _ = adfuller(self.train.values, autolag="AIC")
        verdict = "non stationnaire (H0 non rejetée)" if pval > 0.05 else "stationnaire (H0 rejetée)"
        print(f"ADF sur {self.train.name} : {verdict} au seuil de 5 %")
        return pd.Series({"Statistique ADF": stat, "p-valeur": pval, "Lags utilisés": lags,
                          "Valeur critique 5 %": crit["5%"]}).round(4).to_frame("ADF")

    def plot(self, title):
        """Trace la série étudiée (train / test si le découpage est fait)."""
        plt.figure(figsize=(12, 5))
        if self.train is not None:
            plt.plot(self.train, label="Train")
            plt.plot(self.test, color="tab:orange", label="Test")
            plt.axvline(self.test.index[0], color="black", linestyle=":")
        else:
            plt.plot(self.series, label=self.series.name)
        if self.series.name == RETURN:
            plt.axhline(0, color="gray", linestyle="--", linewidth=0.8)
        _finish_plot(title, self.series.name)

    def plot_peaks(self, title, k=2):
        """Trace la série avec deux droites à égale distance de la moyenne, mu ± k * sigma,
        et compte les pics (positifs / négatifs) ainsi que les pics qui s'enchaînent.
        Si les rendements étaient indépendants, un pic aurait une probabilité p d'être
        suivi d'un autre : on attendrait (n - 1) p^2 enchaînements."""
        s = self.series
        mu, sigma = s.mean(), s.std()
        haut, bas = mu + k * sigma, mu - k * sigma
        pos, neg = s > haut, s < bas
        pic = pos | neg
        enchaine = pic & pic.shift(1, fill_value=False)       # pic précédé d'un pic

        # Longueur des séquences de pics consécutifs (groupes de True successifs)
        groupes = (pic != pic.shift()).cumsum()
        longueurs = pic.groupby(groupes).sum()
        longueurs = longueurs[longueurs > 0]

        plt.figure(figsize=(13, 5))
        if self.train is not None:
            plt.plot(self.train, color="tab:blue", linewidth=0.8, label="Train")
            plt.plot(self.test, color="tab:orange", linewidth=0.8, label="Test")
            plt.axvline(self.test.index[0], color="black", linestyle=":")
        else:
            plt.plot(s, color="tab:blue", linewidth=0.8, label=s.name)
        plt.axhline(mu, color="gray", linestyle="--", linewidth=0.8, label="Moyenne")
        plt.axhline(haut, color="tab:red", linestyle="--", label=f"Moyenne ± {k} écarts-types")
        plt.axhline(bas, color="tab:red", linestyle="--")
        plt.scatter(s.index[pos], s[pos], color="tab:green", s=18, zorder=3, label="Pic positif")
        plt.scatter(s.index[neg], s[neg], color="tab:red", s=18, zorder=3, label="Pic négatif")
        plt.scatter(s.index[enchaine], s[enchaine], facecolors="none", edgecolors="black", s=70,
                    zorder=4, label="Pic enchaîné (précédé d'un pic)")
        plt.title(title)
        plt.xlabel("Date")
        plt.ylabel(s.name)
        plt.legend(loc="upper left", bbox_to_anchor=(1.01, 1))   # légende hors du graphique
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.tight_layout()
        plt.show()

        n, p = len(s), pic.mean()
        return pd.Series({
            "Seuils (bas / haut)": f"{bas:.2f} / {haut:.2f}",
            "Nombre d'observations": n,
            "Pics positifs": int(pos.sum()),
            "Pics négatifs": int(neg.sum()),
            "Pics au total": int(pic.sum()),
            "Proportion de pics (%)": round(100 * p, 2),
            "Pics enchaînés (précédés d'un pic)": int(enchaine.sum()),
            "Enchaînements attendus si indépendance": round((n - 1) * p ** 2, 2),
            "Séquences d'au moins 2 pics": int((longueurs >= 2).sum()),
            "Plus longue séquence": int(longueurs.max()) if len(longueurs) else 0,
        }).to_frame("Pics")


# ====================================================================== #
# AR(p)
# ====================================================================== #
class AR:
    """
    Modèle AR(p), ordre p (entier) :
        X_t = c + phi_1 X_{t-1} + ... + phi_p X_{t-p} + eps_t,   eps_t ~ BB(0, sigma^2)
    """

    def __init__(self, train, test):
        self.train = train
        self.test = test
        self.p = None        # ordre retenu
        self.model = None    # modèle estimé (statsmodels)
        self.scores = None   # tableau AIC / BIC

    @property
    def label(self):
        return f"AR({self.p})"

    def _fit(self, p):
        """Estime un AR(p) sur le train (= ARIMA(p, 0, 0))."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ARIMA(self.train.values, order=(p, 0, 0)).fit()

    # ------------------------------------------------------------------ #
    # Sélection de modèle
    # ------------------------------------------------------------------ #
    def plot_pacf(self, nlags=20):
        """Trace la PACF du train (identifie p) et renvoie les lags significatifs."""
        # pacf renvoie les valeurs de la PACF et leur IC à 95 %, pour les lags 0 à nlags
        valeurs, ic = pacf(self.train.values, nlags=nlags, alpha=0.05, method="ywm")
        lags = np.arange(1, nlags + 1)       # on ignore le lag 0 (toujours égal à 1)
        valeurs = valeurs[1:]
        borne = ic[1:, 1] - valeurs           # demi-largeur de l'IC, centrée en 0

        plt.figure(figsize=(10, 4))
        plt.stem(lags, valeurs)
        plt.fill_between(lags, -borne, borne, color="tab:blue", alpha=0.2, label="IC 95 %")
        plt.axhline(0, color="black", linewidth=0.8)
        plt.title("PACF de la série (train) - IC à 95 %")
        plt.xlabel("Lag")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.show()

        significatifs = [int(k) for k, v, b in zip(lags, valeurs, borne) if abs(v) > b]
        print(f"Lags significatifs (hors IC 95 %) : {significatifs or 'aucun'}")
        return significatifs

    def select(self, orders, criterion="bic"):
        """Estime un AR(p) pour chaque p de `orders` et retient celui de plus petit critère."""
        modeles = {}
        lignes = []
        for p in orders:
            modeles[p] = self._fit(p)
            lignes.append({"Modèle": f"AR({p})", "AIC": modeles[p].aic, "BIC": modeles[p].bic})
        self.scores = pd.DataFrame(lignes).set_index("Modèle").round(2)

        # idxmin() : renvoie l'index (ici le nom "AR(p)") de la plus petite valeur de la colonne
        print(f"Meilleur selon le AIC : {self.scores['AIC'].idxmin()}")
        print(f"Meilleur selon le BIC : {self.scores['BIC'].idxmin()}")

        # min(dict, key=f) : parcourt les clés p du dictionnaire et renvoie celle qui minimise f(p)
        # getattr(modele, "bic") équivaut à modele.bic (nom de l'attribut donné en texte)
        self.p = min(modeles, key=lambda p: getattr(modeles[p], criterion))
        self.model = modeles[self.p]
        print(f"-> Modèle retenu ({criterion.upper()}) : {self.label}")
        return self.scores

    def use(self, p):
        """Estime et retient directement l'AR(p)."""
        self.p = p
        self.model = self._fit(p)
        return self

    # ------------------------------------------------------------------ #
    # Modèle retenu
    # ------------------------------------------------------------------ #
    def summary(self):
        """Affiche l'équation estimée et renvoie le tableau des paramètres."""
        m = self.model
        mu = m.params[0]                   # statsmodels estime la moyenne mu (et non c)
        sigma2 = m.params[-1]              # variance du bruit
        c = mu * (1 - m.arparams.sum())    # constante de l'équation

        equation = f"X_t = {c:.4f}"
        for i, phi in enumerate(m.arparams, start=1):
            signe = "+" if phi >= 0 else "-"
            equation += f" {signe} {abs(phi):.4f} X_(t-{i})"

        unite = " %" if self.train.name == RETURN else ""
        print(f"Modèle retenu : {self.label}")
        print(f"  {equation} + eps_t,   eps_t ~ N(0, {sigma2:.4f})")
        print(f"  Moyenne mu = c / (1 - sum phi_i) = {mu:.4f}{unite}")
        print(f"  Écart-type du bruit sigma = {np.sqrt(sigma2):.4f}{unite}\n")

        noms = [n.replace("const", "mu (const)").replace("ar.L", "phi_") for n in m.param_names]
        return pd.DataFrame({"Estimation": m.params, "Écart-type": m.bse, "p-valeur": m.pvalues},
                            index=noms).round(4)

    def roots(self):
        """Racines du polynôme Phi(z) (toutes de module > 1 : stationnaire)."""
        racines = self.model.arroots
        return pd.DataFrame({"Racine": racines, "Module": np.abs(racines)}).round(4)

    # ------------------------------------------------------------------ #
    # Prévision
    # ------------------------------------------------------------------ #
    def forecast(self):
        """Prévision sur toute la période de test, avec IC à 95 %."""
        fc = self.model.get_forecast(steps=len(self.test))
        ic = fc.conf_int(alpha=0.05)
        return pd.DataFrame({"Prévision": fc.predicted_mean, "IC_inf": ic[:, 0], "IC_sup": ic[:, 1]},
                            index=self.test.index)

    def plot_forecast(self, title, n_train_last=60):
        """Trace la fin du train, le test réel et la prévision avec son IC."""
        pred = self.forecast()
        plt.figure(figsize=(13, 5))
        plt.plot(self.train.iloc[-n_train_last:], color="tab:blue", alpha=0.8, label="Train (réel)")
        plt.plot(self.test, color="tab:gray", label="Test (réel)")
        plt.plot(pred["Prévision"], color="tab:red", linewidth=2.2, label=f"Prévision {self.label}")
        plt.fill_between(pred.index, pred["IC_inf"], pred["IC_sup"], color="tab:red", alpha=0.12,
                         label="IC 95 %")
        plt.axvline(pred.index[0], color="black", linestyle=":")
        _finish_plot(title, self.train.name)

    def one_step(self):
        """Prévision glissante à 1 pas sur le test (paramètres du train, non ré-estimés)."""
        serie_complete = np.concatenate([self.train.values, self.test.values])
        # apply() : réutilise les paramètres estimés sur le train, sur une nouvelle série
        modele = self.model.apply(serie_complete)
        # get_prediction(start=...) : prévision de X_t sachant les vraies valeurs jusqu'à t-1
        pred = modele.get_prediction(start=len(self.train)).predicted_mean
        return pd.Series(pred, index=self.test.index, name="Prévision 1 pas")

    def plot_rolling(self, title):
        """Trace la prévision glissante à 1 pas contre le test réel."""
        plt.figure(figsize=(13, 5))
        plt.plot(self.test, color="tab:gray", label="Test (réel)")
        plt.plot(self.one_step(), color="tab:red", linewidth=1.5, label=f"Prévision 1 pas {self.label}")
        plt.axhline(self.model.params[0], color="black", linestyle="--", linewidth=0.8, label="mu estimé")
        _finish_plot(title, self.train.name)

    # ------------------------------------------------------------------ #
    # Résultats
    # ------------------------------------------------------------------ #
    def evaluate(self):
        """RMSE, MAE, couverture de l'IC et dispersion de la prévision."""
        pred = self.forecast()
        y = self.test.values
        erreur = y - pred["Prévision"].values
        couverture = np.mean((y >= pred["IC_inf"]) & (y <= pred["IC_sup"]))
        return pd.Series({
            "RMSE": np.sqrt(np.mean(erreur ** 2)),
            "MAE": np.mean(np.abs(erreur)),
            "Couverture IC 95 % (%)": 100 * couverture,
            "Prévision min": pred["Prévision"].min(),
            "Prévision max": pred["Prévision"].max(),
            "Écart-type de la prévision": pred["Prévision"].std(),
            "Moyenne empirique du train": self.train.mean(),
        }).round(4).to_frame(self.label)

    def compare_naive(self):
        """Compare la prévision du modèle au naïf (dernière valeur du train répétée)."""
        y = self.test.values
        prev_modele = self.forecast()["Prévision"].values
        prev_naive = np.full(len(y), self.train.iloc[-1])

        resultats = {}
        for nom, prev in [(self.label, prev_modele), ("Naïf (dernière valeur)", prev_naive)]:
            resultats[nom] = {
                "RMSE": np.sqrt(np.mean((y - prev) ** 2)),
                "MAE": np.mean(np.abs(y - prev)),
                "Prévision finale": prev[-1],
                "Valeur réelle finale": y[-1],
            }
        return pd.DataFrame(resultats).round(2)

    def rolling_forecast(self):
        """RMSE et % de bon sens de variation : prévision 1 pas vs constante mu
        (et vs naïf X_{t-1} pour une série de prix)."""
        y = self.test.values
        veille = np.concatenate([[self.train.iloc[-1]], y[:-1]])   # X_{t-1} pour chaque t du test
        est_rendement = self.train.name == RETURN
        # Sens de variation : signe du rendement, ou hausse / baisse par rapport à la veille
        reference = 0.0 if est_rendement else veille

        def scores(prev):
            bon_sens = np.sign(prev - reference) == np.sign(y - reference)
            return {"RMSE": np.sqrt(np.mean((y - prev) ** 2)),
                    "Bon sens de variation (%)": 100 * np.mean(bon_sens)}

        resultats = {
            f"{self.label} glissant 1 pas": scores(self.one_step().values),
            "Constante mu": scores(np.full(len(y), self.model.params[0])),
        }
        if not est_rendement:
            resultats["Naïf (veille)"] = scores(veille)
            resultats["Naïf (veille)"]["Bon sens de variation (%)"] = np.nan   # sans objet
        return pd.DataFrame(resultats).round(4)

    def plot_price_from_returns(self, data, title, n_train_last=365):
        """Modèle sur rendements log (%) : reconstruit le prix prévu
        P_T * exp(somme cumulée des prévisions / 100) et le compare au prix réel.
        `data` est l'objet DataDownload d'origine (prix dans data.df["Close"])."""
        prix = data.df["Close"]
        prix_train = prix.loc[:self.train.index[-1]]
        prix_test = prix.loc[self.test.index]
        # cumsum() : somme cumulée des rendements prévus
        prix_prevu = prix_train.iloc[-1] * np.exp(self.forecast()["Prévision"].cumsum() / 100)

        plt.figure(figsize=(13, 5))
        plt.plot(prix_train.iloc[-n_train_last:], color="tab:blue", alpha=0.8, label="Prix train (réel)")
        plt.plot(prix_test, color="tab:gray", label="Prix test (réel)")
        plt.plot(prix_prevu, color="tab:red", linewidth=2.2, label=f"Prix reconstruit depuis {self.label}")
        plt.axvline(prix_prevu.index[0], color="black", linestyle=":")
        _finish_plot(title, PRICE)
        print(f"Prix final prévu : {prix_prevu.iloc[-1]:,.0f} | Prix final réel : {prix_test.iloc[-1]:,.0f}")


# ====================================================================== #
# MA(q)
# ====================================================================== #
class MA:
    """
    Modèle MA(q), ordre q (entier) :
        X_t = mu + eps_t + theta_1 eps_{t-1} + ... + theta_q eps_{t-q},   eps_t ~ BB(0, sigma^2)
    """

    def __init__(self, train, test):
        self.train, self.test = train, test
        self.q = self.model = self.scores = None

    @property
    def label(self):
        return f"MA({self.q})"

    def _fit(self, q):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ARIMA(self.train.values, order=(0, 0, q)).fit()

    # ------------------------------------------------------------------ #
    # Sélection de modèle
    # ------------------------------------------------------------------ #
    def plot_acf(self, nlags=20):
        """ACF empirique du train (identifie q) ; renvoie les lags significatifs."""
        fig, ax = plt.subplots(figsize=(10, 4))
        plot_acf(self.train.values, lags=nlags, ax=ax, zero=False)
        ax.set_title("ACF de la série (train) - IC à 95 %")
        ax.grid(True, linestyle="--", alpha=0.6)
        plt.show()
        val, ic = acf(self.train.values, nlags=nlags, alpha=0.05)
        lags = [k for k in range(1, nlags + 1) if abs(val[k]) > ic[k, 1] - val[k]]
        print(f"Lags significatifs (hors IC 95 %) : {lags or 'aucun'}")
        return lags

    def select(self, orders, criterion="bic"):
        """Estime chaque MA(q), renvoie AIC / BIC et retient le minimum de `criterion`."""
        fits = {q: self._fit(q) for q in orders}
        self.scores = pd.DataFrame({"AIC": [f.aic for f in fits.values()],
                                    "BIC": [f.bic for f in fits.values()]},
                                   index=pd.Index([f"MA({q})" for q in fits], name="Modèle")).round(2)
        for c in ("aic", "bic"):
            best = min(fits, key=lambda q: getattr(fits[q], c))
            print(f"Meilleur selon le {c.upper()} : MA({best})")
        self.q = min(fits, key=lambda q: getattr(fits[q], criterion))
        self.model = fits[self.q]
        print(f"-> Modèle retenu ({criterion.upper()}) : {self.label}")
        return self.scores

    def use(self, q):
        """Estime et retient le MA(q)."""
        self.q, self.model = q, self._fit(q)
        return self

    # ------------------------------------------------------------------ #
    # Modèle retenu
    # ------------------------------------------------------------------ #
    def summary(self):
        """Équation estimée et tableau des paramètres."""
        m = self.model
        mu, sigma2 = m.params[0], m.params[-1]
        terms = "".join(f" {'+' if v >= 0 else '-'} {abs(v):.4f} eps_(t-{i})"
                        for i, v in enumerate(m.maparams, 1))

        unit = " %" if self.train.name == RETURN else ""
        print(f"Modèle retenu : {self.label}")
        print(f"  X_t = {mu:.4f} + eps_t{terms},   eps_t ~ BB(0, {sigma2:.4f})")
        print(f"  Moyenne mu = {mu:.4f}{unit}")
        print(f"  Écart-type du bruit sigma = {np.sqrt(sigma2):.4f}{unit}\n")

        names = [n.replace("const", "mu (const)").replace("ma.L", "theta_") for n in m.param_names]
        return pd.DataFrame({"Estimation": m.params, "Écart-type": m.bse, "p-valeur": m.pvalues},
                            index=names).round(4)

    # ------------------------------------------------------------------ #
    # Prévision
    # ------------------------------------------------------------------ #
    def forecast(self, alpha=0.05):
        """Prévision sur tout le test avec IC à (1 - alpha).
        Au-delà de q pas, la prévision d'un MA(q) vaut mu."""
        fc = self.model.get_forecast(steps=len(self.test))
        ic = fc.conf_int(alpha=alpha)
        return pd.DataFrame({"Prévision": fc.predicted_mean, "IC_inf": ic[:, 0], "IC_sup": ic[:, 1]},
                            index=self.test.index)

    def plot_forecast(self, title, n_train_last=60):
        """Fin du train, test réel et prévision avec son IC."""
        pred = self.forecast()
        plt.figure(figsize=(13, 5))
        plt.plot(self.train.iloc[-n_train_last:], color="tab:blue", alpha=0.8, label="Train (réel)")
        plt.plot(self.test, color="tab:gray", label="Test (réel)")
        plt.plot(pred["Prévision"], color="tab:red", linewidth=2.2, label=f"Prévision {self.label}")
        plt.fill_between(pred.index, pred["IC_inf"], pred["IC_sup"], color="tab:red", alpha=0.12,
                         label="IC 95 %")
        plt.axvline(pred.index[0], color="black", linestyle=":")
        _finish_plot(title, self.train.name)

    # ------------------------------------------------------------------ #
    # Résultats
    # ------------------------------------------------------------------ #
    def evaluate(self):
        """RMSE, MAE, couverture de l'IC et dispersion de la prévision."""
        pred, y = self.forecast(), self.test.values
        err = y - pred["Prévision"].values
        couverture = ((y >= pred["IC_inf"]) & (y <= pred["IC_sup"])).mean()
        return pd.Series({
            "RMSE": np.sqrt(np.mean(err ** 2)),
            "MAE": np.mean(np.abs(err)),
            "Couverture IC 95 % (%)": 100 * couverture,
            "Prévision min": pred["Prévision"].min(),
            "Prévision max": pred["Prévision"].max(),
            "Écart-type de la prévision": pred["Prévision"].std(),
            "Moyenne empirique du train": self.train.mean(),
        }).round(4).to_frame(self.label)


# ====================================================================== #
# ARMA(p, q)
# ====================================================================== #
class ARMA:
    """
    Modèle ARMA(p, q), ordre k = (p, q) :
        X_t = c + sum_i phi_i X_{t-i} + eps_t + sum_j theta_j eps_{t-j},   eps_t ~ BB(0, sigma^2)
    """

    def __init__(self, train, test):
        self.train, self.test = train, test
        self.k = self.model = self.scores = None

    @property
    def label(self):
        return f"ARMA({self.k[0]},{self.k[1]})"

    def _fit(self, k):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ARIMA(self.train.values, order=(k[0], 0, k[1])).fit()

    # ------------------------------------------------------------------ #
    # Sélection de modèle
    # ------------------------------------------------------------------ #
    def plot_acf(self, nlags=20):
        """ACF empirique du train ; renvoie les lags significatifs."""
        fig, ax = plt.subplots(figsize=(10, 4))
        plot_acf(self.train.values, lags=nlags, ax=ax, zero=False)
        ax.set_title("ACF de la série (train) - IC à 95 %")
        ax.grid(True, linestyle="--", alpha=0.6)
        plt.show()
        val, ic = acf(self.train.values, nlags=nlags, alpha=0.05)
        lags = [k for k in range(1, nlags + 1) if abs(val[k]) > ic[k, 1] - val[k]]
        print(f"Lags significatifs (hors IC 95 %) : {lags or 'aucun'}")
        return lags

    def plot_pacf(self, nlags=20):
        """PACF empirique du train ; renvoie les lags significatifs."""
        fig, ax = plt.subplots(figsize=(10, 4))
        plot_pacf(self.train.values, lags=nlags, ax=ax, zero=False, method="ywm")
        ax.set_title("PACF de la série (train) - IC à 95 %")
        ax.grid(True, linestyle="--", alpha=0.6)
        plt.show()
        val, ic = pacf(self.train.values, nlags=nlags, alpha=0.05, method="ywm")
        lags = [k for k in range(1, nlags + 1) if abs(val[k]) > ic[k, 1] - val[k]]
        print(f"Lags significatifs (hors IC 95 %) : {lags or 'aucun'}")
        return lags

    def select(self, orders, criterion="bic"):
        """Estime chaque ARMA(p, q), renvoie AIC / BIC et retient le minimum de `criterion`."""
        fits = {k: self._fit(k) for k in orders}
        self.scores = pd.DataFrame({"AIC": [f.aic for f in fits.values()],
                                    "BIC": [f.bic for f in fits.values()]},
                                   index=pd.Index([f"ARMA({p},{q})" for p, q in fits], name="Modèle")).round(2)
        for c in ("aic", "bic"):
            p, q = min(fits, key=lambda k: getattr(fits[k], c))
            print(f"Meilleur selon le {c.upper()} : ARMA({p},{q})")
        self.k = min(fits, key=lambda k: getattr(fits[k], criterion))
        self.model = fits[self.k]
        print(f"-> Modèle retenu ({criterion.upper()}) : {self.label}")
        return self.scores

    def use(self, k):
        """Estime et retient l'ARMA d'ordre k = (p, q)."""
        self.k, self.model = k, self._fit(k)
        return self

    # ------------------------------------------------------------------ #
    # Modèle retenu
    # ------------------------------------------------------------------ #
    def summary(self):
        """Équation estimée et tableau des paramètres."""
        m = self.model
        mu, sigma2 = m.params[0], m.params[-1]
        c = mu * (1 - m.arparams.sum())

        def terms(coefs, var):
            return "".join(f" {'+' if v >= 0 else '-'} {abs(v):.4f} {var}_(t-{i})"
                           for i, v in enumerate(coefs, 1))

        unit = " %" if self.train.name == RETURN else ""
        print(f"Modèle retenu : {self.label}")
        print(f"  X_t = {c:.4f}{terms(m.arparams, 'X')} + eps_t{terms(m.maparams, 'eps')},"
              f"   eps_t ~ BB(0, {sigma2:.4f})")
        print(f"  Moyenne mu = {mu:.4f}{unit}")
        print(f"  Écart-type du bruit sigma = {np.sqrt(sigma2):.4f}{unit}\n")

        names = [n.replace("const", "mu (const)").replace("ar.L", "phi_").replace("ma.L", "theta_")
                 for n in m.param_names]
        return pd.DataFrame({"Estimation": m.params, "Écart-type": m.bse, "p-valeur": m.pvalues},
                            index=names).round(4)

    def roots(self):
        """Racines des polynômes AR et MA (module > 1 : stationnaire / inversible)."""
        rows = [("AR  Phi(z)", r) for r in self.model.arroots] + \
               [("MA  Theta(z)", r) for r in self.model.maroots]
        df = pd.DataFrame(rows, columns=["Polynôme", "Racine"])
        df["Module"] = df["Racine"].abs()
        return df.round(4)

    # ------------------------------------------------------------------ #
    # Prévision
    # ------------------------------------------------------------------ #
    def forecast(self, alpha=0.05):
        """Prévision sur tout le test avec IC à (1 - alpha)."""
        fc = self.model.get_forecast(steps=len(self.test))
        ic = fc.conf_int(alpha=alpha)
        return pd.DataFrame({"Prévision": fc.predicted_mean, "IC_inf": ic[:, 0], "IC_sup": ic[:, 1]},
                            index=self.test.index)

    def plot_forecast(self, title, n_train_last=60):
        """Fin du train, test réel et prévision avec son IC."""
        pred = self.forecast()
        plt.figure(figsize=(13, 5))
        plt.plot(self.train.iloc[-n_train_last:], color="tab:blue", alpha=0.8, label="Train (réel)")
        plt.plot(self.test, color="tab:gray", label="Test (réel)")
        plt.plot(pred["Prévision"], color="tab:red", linewidth=2.2, label=f"Prévision {self.label}")
        plt.fill_between(pred.index, pred["IC_inf"], pred["IC_sup"], color="tab:red", alpha=0.12,
                         label="IC 95 %")
        plt.axvline(pred.index[0], color="black", linestyle=":")
        _finish_plot(title, self.train.name)

    # ------------------------------------------------------------------ #
    # Résultats
    # ------------------------------------------------------------------ #
    def evaluate(self):
        """RMSE, MAE, couverture de l'IC et dispersion de la prévision."""
        pred, y = self.forecast(), self.test.values
        err = y - pred["Prévision"].values
        couverture = ((y >= pred["IC_inf"]) & (y <= pred["IC_sup"])).mean()
        return pd.Series({
            "RMSE": np.sqrt(np.mean(err ** 2)),
            "MAE": np.mean(np.abs(err)),
            "Couverture IC 95 % (%)": 100 * couverture,
            "Prévision min": pred["Prévision"].min(),
            "Prévision max": pred["Prévision"].max(),
            "Écart-type de la prévision": pred["Prévision"].std(),
            "Moyenne empirique du train": self.train.mean(),
        }).round(4).to_frame(self.label)


# ====================================================================== #
# ARCH(q)
# ====================================================================== #
class ARCH:
    """
    Modèle ARCH(q) (Engle, 1982), ordre q (entier), sur des rendements r_t :
        r_t = mu + X_t,   X_t = sigma_t eps_t,   eps_t iid N(0, 1)
        sigma_t^2 = alpha_0 + alpha_1 X_{t-1}^2 + ... + alpha_q X_{t-q}^2
    avec alpha_0 > 0, alpha_i >= 0 et alpha_1 + ... + alpha_q < 1 (stationnarité).
    q = 0 donne le modèle homoscédastique r_t = mu + sigma eps_t (référence).

    Estimation par maximum de vraisemblance gaussienne. Les q valeurs X^2 antérieures
    au début de la série sont remplacées par la variance empirique (« backcast »),
    si bien que tous les ordres sont estimés sur les mêmes n observations
    et que leurs AIC / BIC sont comparables.
    """

    def __init__(self, train, test):
        self.train, self.test = train, test
        self.q = self.model = self.scores = None

    @property
    def label(self):
        return f"ARCH({self.q})"

    # ------------------------------------------------------------------ #
    # Vraisemblance et estimation
    # ------------------------------------------------------------------ #
    @staticmethod
    def _sigma2(x, alpha0, alphas, backcast):
        """Variance conditionnelle sigma_t^2 pour t = 0..n-1 (X^2 avant t = 0 : backcast)."""
        q = len(alphas)
        x2 = np.concatenate([np.full(q, backcast), x ** 2])
        sigma2 = np.full(len(x), alpha0)
        for i, a in enumerate(alphas, start=1):
            sigma2 = sigma2 + a * x2[q - i: q - i + len(x)]   # alpha_i X_{t-i}^2
        return sigma2

    def _neg_loglik(self, theta, r, q, backcast):
        mu, alpha0, alphas = theta[0], theta[1], theta[2:2 + q]
        sigma2 = self._sigma2(r - mu, alpha0, alphas, backcast)
        if np.any(sigma2 <= 0):
            return 1e10
        return 0.5 * np.sum(np.log(2 * np.pi) + np.log(sigma2) + (r - mu) ** 2 / sigma2)

    def _fit(self, q):
        """Estime un ARCH(q) sur le train ; renvoie un dictionnaire de résultats."""
        r = self.train.values
        var, backcast = r.var(), np.mean((r - r.mean()) ** 2)
        a_init = np.full(q, 0.1 / max(q, 1)) if q else np.array([])
        theta0 = np.concatenate([[r.mean(), var * (1 - a_init.sum())], a_init])
        bornes = [(None, None), (1e-8 * var, None)] + [(0.0, 1.0)] * q
        contraintes = [{"type": "ineq", "fun": lambda th: 0.9999 - np.sum(th[2:])}] if q else []

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = minimize(self._neg_loglik, theta0, args=(r, q, backcast), method="SLSQP",
                           bounds=bornes, constraints=contraintes,
                           options={"maxiter": 1000, "ftol": 1e-10})
            # Écarts-types : inverse de la hessienne de -log L au maximum
            hess = approx_hess(res.x, self._neg_loglik, args=(r, q, backcast))
            try:
                se = np.sqrt(np.diag(np.linalg.inv(hess)))
            except np.linalg.LinAlgError:
                se = np.full(len(res.x), np.nan)

        k, n, loglik = len(res.x), len(r), -res.fun
        noms = ["mu", "alpha_0"] + [f"alpha_{i}" for i in range(1, q + 1)]
        return {"params": pd.Series(res.x, index=noms), "se": pd.Series(se, index=noms),
                "loglik": loglik, "aic": -2 * loglik + 2 * k, "bic": -2 * loglik + k * np.log(n),
                "backcast": backcast, "converged": res.success}

    # ------------------------------------------------------------------ #
    # Sélection de modèle
    # ------------------------------------------------------------------ #
    def _serie(self, squared):
        """Rendements centrés, ou leurs carrés (squared=True)."""
        x = self.train - self.train.mean()
        return (x ** 2).rename("Rendements centrés au carré") if squared else x

    def plot_acf(self, nlags=20, squared=False):
        """ACF des rendements (squared=False) ou de leurs carrés (squared=True) ;
        renvoie les lags significatifs."""
        x = self._serie(squared).values
        quoi = "des rendements au carré X_t²" if squared else "des rendements X_t"
        fig, ax = plt.subplots(figsize=(10, 4))
        plot_acf(x, lags=nlags, ax=ax, zero=False)
        ax.set_title(f"ACF {quoi} (train) - IC à 95 %")
        ax.grid(True, linestyle="--", alpha=0.6)
        plt.show()
        val, ic = acf(x, nlags=nlags, alpha=0.05)
        lags = [k for k in range(1, nlags + 1) if abs(val[k]) > ic[k, 1] - val[k]]
        print(f"Lags significatifs (hors IC 95 %) : {lags or 'aucun'}")
        return lags

    def plot_pacf(self, nlags=20, squared=False):
        """PACF des rendements ou de leurs carrés. Pour un ARCH(q), X_t² est un AR(q) :
        la PACF de X_t² s'annule au-delà du lag q."""
        x = self._serie(squared).values
        quoi = "des rendements au carré X_t²" if squared else "des rendements X_t"
        fig, ax = plt.subplots(figsize=(10, 4))
        plot_pacf(x, lags=nlags, ax=ax, zero=False, method="ywm")
        ax.set_title(f"PACF {quoi} (train) - IC à 95 %")
        ax.grid(True, linestyle="--", alpha=0.6)
        plt.show()
        val, ic = pacf(x, nlags=nlags, alpha=0.05, method="ywm")
        lags = [k for k in range(1, nlags + 1) if abs(val[k]) > ic[k, 1] - val[k]]
        print(f"Lags significatifs (hors IC 95 %) : {lags or 'aucun'}")
        return lags

    def arch_test(self, nlags=(1, 5, 10)):
        """Test ARCH-LM d'Engle : régression de X_t² sur X_{t-1}², ..., X_{t-m}².
        H0 : pas d'effet ARCH (tous les coefficients nuls). Statistique n R² ~ chi2(m)."""
        lignes = {}
        for m in nlags:
            stat, pval, _, _ = het_arch(self._serie(False).values, nlags=m)
            lignes[f"m = {m}"] = {"Statistique LM": stat, "p-valeur": pval,
                                  "Effet ARCH (5 %)": "oui" if pval < 0.05 else "non"}
        return pd.DataFrame(lignes).T

    def select(self, orders, criterion="bic"):
        """Estime chaque ARCH(q), renvoie AIC / BIC et retient le minimum de `criterion`."""
        fits = {q: self._fit(q) for q in orders}
        self.scores = pd.DataFrame({"Log-vraisemblance": [f["loglik"] for f in fits.values()],
                                    "AIC": [f["aic"] for f in fits.values()],
                                    "BIC": [f["bic"] for f in fits.values()]},
                                   index=pd.Index([f"ARCH({q})" for q in fits], name="Modèle")).round(2)
        for c in ("aic", "bic"):
            best = min(fits, key=lambda q: fits[q][c])
            print(f"Meilleur selon le {c.upper()} : ARCH({best})")
        self.q = min(fits, key=lambda q: fits[q][criterion])
        self.model = fits[self.q]
        print(f"-> Modèle retenu ({criterion.upper()}) : {self.label}")
        return self.scores

    def use(self, q):
        """Estime et retient l'ARCH(q)."""
        self.q, self.model = q, self._fit(q)
        return self

    # ------------------------------------------------------------------ #
    # Modèle retenu
    # ------------------------------------------------------------------ #
    @property
    def mu(self):
        return self.model["params"]["mu"]

    @property
    def alpha0(self):
        return self.model["params"]["alpha_0"]

    @property
    def alphas(self):
        return self.model["params"].iloc[2:].values

    def summary(self):
        """Équation estimée, variance non conditionnelle et tableau des paramètres."""
        a = self.alphas
        termes = "".join(f" + {v:.4f} X_(t-{i})²" for i, v in enumerate(a, 1))
        persistance = a.sum()
        var_inf = self.alpha0 / (1 - persistance)
        unite = " %" if self.train.name == RETURN else ""

        print(f"Modèle retenu : {self.label}")
        print(f"  r_t = {self.mu:.4f} + X_t,   X_t = sigma_t eps_t,   eps_t ~ N(0, 1)")
        print(f"  sigma_t² = {self.alpha0:.4f}{termes}")
        print(f"  Persistance  sum alpha_i = {persistance:.4f}  (< 1 : stationnaire)")
        print(f"  Variance non conditionnelle alpha_0 / (1 - sum alpha_i) = {var_inf:.4f}"
              f"  -> écart-type {np.sqrt(var_inf):.4f}{unite}")
        print(f"  (écart-type empirique du train : {self.train.std():.4f}{unite})")
        if self.q == 1 and 3 * a[0] ** 2 < 1:
            kurt = 3 * (1 - a[0] ** 2) / (1 - 3 * a[0] ** 2)
            print(f"  Kurtosis théorique 3(1 - a²)/(1 - 3a²) = {kurt:.2f}"
                  f"  (empirique : {self.train.kurt() + 3:.2f})")
        print()
        p, se = self.model["params"], self.model["se"]
        z = p / se
        return pd.DataFrame({"Estimation": p, "Écart-type": se,
                             "p-valeur": 2 * (1 - norm.cdf(np.abs(z)))}).round(4)

    def conditional_volatility(self, serie=None):
        """sigma_t (paramètres du train) sur `serie` (par défaut : le train)."""
        serie = self.train if serie is None else serie
        s2 = self._sigma2(serie.values - self.mu, self.alpha0, self.alphas, self.model["backcast"])
        return pd.Series(np.sqrt(s2), index=serie.index, name="Volatilité conditionnelle")

    def plot_volatility(self, title):
        """Volatilité conditionnelle estimée sur le train, comparée à |r_t - mu|."""
        vol = self.conditional_volatility()
        plt.figure(figsize=(13, 5))
        plt.plot((self.train - self.mu).abs(), color="tab:gray", alpha=0.6, linewidth=0.8,
                 label="|r_t - mu|")
        plt.plot(vol, color="tab:red", linewidth=1.3, label=f"sigma_t estimée ({self.label})")
        plt.axhline(self.train.std(), color="black", linestyle="--", linewidth=0.8,
                    label="Écart-type empirique (constant)")
        _finish_plot(title, "Volatilité (%)")

    def check_residuals(self, nlags=(5, 10, 20)):
        """Résidus standardisés z_t = (r_t - mu) / sigma_t : si le modèle a capté
        l'hétéroscédasticité, z_t² ne doit plus être autocorrélé (Ljung-Box)."""
        z = (self.train - self.mu) / self.conditional_volatility()
        lb_brut = acorr_ljungbox((self.train - self.mu) ** 2, lags=list(nlags))
        lb_z = acorr_ljungbox(z ** 2, lags=list(nlags))
        return pd.DataFrame({"p-valeur LB sur X_t²": lb_brut["lb_pvalue"].values,
                             "p-valeur LB sur z_t²": lb_z["lb_pvalue"].values},
                            index=[f"lag {m}" for m in nlags]).round(4)

    # ------------------------------------------------------------------ #
    # Prévision
    # ------------------------------------------------------------------ #
    def forecast(self, alpha=0.05):
        """Prévision à h pas depuis la fin du train, pour tout le test.
        Rendement : E[r_{T+h} | F_T] = mu (aucune information sur le signe).
        Variance : sigma²_{T+h|T} = alpha_0 + sum_i alpha_i E[X²_{T+h-i} | F_T],
        avec E[X²_{T+j} | F_T] = X²_{T+j} si j <= 0 et sigma²_{T+j|T} sinon.
        Elle converge vers alpha_0 / (1 - sum alpha_i)."""
        h_max, q = len(self.test), self.q
        passe = list(((self.train.values - self.mu) ** 2)[-q:]) if q else []
        var = []
        for _ in range(h_max):
            s2 = self.alpha0 + sum(a * passe[-i] for i, a in enumerate(self.alphas, 1))
            var.append(s2)
            passe.append(s2)
        vol = np.sqrt(var)
        z = norm.ppf(1 - alpha / 2)
        return pd.DataFrame({"Prévision": self.mu, "Volatilité prévue": vol,
                             "IC_inf": self.mu - z * vol, "IC_sup": self.mu + z * vol},
                            index=self.test.index)

    def plot_forecast(self, title, n_train_last=60):
        """Fin du train, test réel et prévision (moyenne mu et IC à 95 %)."""
        pred = self.forecast()
        plt.figure(figsize=(13, 5))
        plt.plot(self.train.iloc[-n_train_last:], color="tab:blue", alpha=0.8, label="Train (réel)")
        plt.plot(self.test, color="tab:gray", label="Test (réel)")
        plt.plot(pred["Prévision"], color="tab:red", linewidth=2.2, label=f"Prévision {self.label}")
        plt.fill_between(pred.index, pred["IC_inf"], pred["IC_sup"], color="tab:red", alpha=0.12,
                         label="IC 95 %")
        plt.axvline(pred.index[0], color="black", linestyle=":")
        _finish_plot(title, self.train.name)

    def one_step(self):
        """Volatilité prévue à 1 pas sur le test, sigma_{t|t-1}, calculée avec les vraies
        valeurs passées et les paramètres du train (non ré-estimés)."""
        complet = pd.concat([self.train, self.test])
        return self.conditional_volatility(complet).loc[self.test.index].rename("Volatilité 1 pas")

    def plot_rolling(self, title, alpha=0.05):
        """Test réel avec l'IC glissant à 1 pas mu ± z sigma_{t|t-1}, comparé à l'IC
        constant d'un modèle homoscédastique (écart-type du train)."""
        z = norm.ppf(1 - alpha / 2)
        vol = self.one_step()
        sd = self.train.std()
        plt.figure(figsize=(13, 5))
        plt.plot(self.test, color="tab:gray", linewidth=0.8, label="Test (réel)")
        plt.fill_between(vol.index, self.mu - z * vol, self.mu + z * vol, color="tab:red", alpha=0.2,
                         label=f"IC 95 % glissant {self.label}")
        plt.axhline(self.train.mean() + z * sd, color="black", linestyle="--", linewidth=0.9,
                    label="IC 95 % constant (variance constante)")
        plt.axhline(self.train.mean() - z * sd, color="black", linestyle="--", linewidth=0.9)
        _finish_plot(title, self.train.name)

    # ------------------------------------------------------------------ #
    # Résultats
    # ------------------------------------------------------------------ #
    def evaluate(self, alpha=0.05):
        """Compare, sur le test, la variance prévue à 1 pas par l'ARCH à la variance
        constante du train :
          - couverture de l'IC à 95 % (idéal : 95 %), et part des sorties par le haut / bas ;
          - RMSE entre variance prévue et proxy de la variance réalisée (r_t - mu)² ;
          - QLIKE = moyenne de ln(sigma²) + (r - mu)² / sigma² (plus petit = meilleur)."""
        z = norm.ppf(1 - alpha / 2)
        y = self.test.values
        modeles = {
            f"{self.label} glissant 1 pas": (self.mu, self.one_step().values),
            "Variance constante (train)": (self.train.mean(), np.full(len(y), self.train.std())),
        }
        resultats = {}
        for nom, (m, vol) in modeles.items():
            e2 = (y - m) ** 2
            resultats[nom] = {
                "Couverture IC 95 % (%)": 100 * np.mean(np.abs(y - m) <= z * vol),
                "Sorties par le haut (%)": 100 * np.mean(y > m + z * vol),
                "Sorties par le bas (%)": 100 * np.mean(y < m - z * vol),
                "RMSE variance": np.sqrt(np.mean((e2 - vol ** 2) ** 2)),
                "QLIKE": np.mean(np.log(vol ** 2) + e2 / vol ** 2),
            }
        return pd.DataFrame(resultats).round(4)

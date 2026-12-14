"""
garch-slides-v2.py
==================
Regime-switching GARCH on the sugar price during the Trente Glorieuses (1945-1975).

What the script does
    1. loads the monthly sugar price index (FRED WPU025, 1945-1975),
    2. turns it into monthly log returns (in %),
    3. splits it: train 1945-1967, test 1968-1975,
    4. fits a regime-switching GARCH with two regimes ("calm" and "turbulent"),
       each regime having its own GARCH(1,1),
    5. builds one-step-ahead 95% prediction intervals on the train and on the test,
    6. compares them with a constant variance, an ARCH(2) and a GARCH(1,1),
    7. saves the figures and a small LaTeX file with the numbers used in the slides.

How to run
    python garch-slides-v2.py                       # downloads WPU025 from FRED
    python garch-slides-v2.py data/sugar_wpu025.csv # or reads a local CSV (date, value)

Outputs (folder fig/)
    sugar_rs_train.png      returns 1945-1967 with the 95% band, coloured by regime
    sugar_rs_test.png       returns 1968-1975 with the one-step 95% band + P(turbulent)
    sugar_rs_numbers.tex    \newcommand macros with the estimated parameters and scores
    sugar_rs_results.csv    the comparison table (coverage, exits, width, QLIKE)

The model (Haas, Mittnik and Paolella, 2004)
    r_t = mu + e_t
    regime S_t in {1 = calm, 2 = turbulent}, a Markov chain with
        P(S_t = 1 | S_{t-1} = 1) = p11,   P(S_t = 2 | S_{t-1} = 2) = p22
    each regime k runs its own GARCH(1,1) on the same shocks:
        sigma2_{k,t} = omega_k + alpha_k * e_{t-1}^2 + beta_k * sigma2_{k,t-1}
    given S_t = k:  e_t ~ Normal(0, sigma2_{k,t})
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy import optimize, stats
from arch import arch_model

# ----------------------------------------------------------------------------- settings
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=WPU025"
START, END = "1945-01-01", "1975-12-31"
TRAIN_END, TEST_START = "1967-12-31", "1968-01-01"
LEVEL = 0.95                       # level of the prediction intervals
OUT = Path("fig")

# colours of the slides
FRAMBOISE, GREY_BLUE, DARK, LIGHT = "#B0305C", "#5B6B82", "#3a3a3a", "#e6e6e6"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#777777", "axes.labelcolor": DARK,
                     "xtick.color": "#555555", "ytick.color": "#555555",
                     "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.03})


# ============================================================================= 1. data
def load_sugar(csv_path=None):
    """Load the monthly sugar price index (FRED series WPU025) between START and END.

    Input : csv_path (str or None) - a local CSV whose first column is the date and the
            second column the index value; if None, the series is downloaded from FRED.
    Output: pandas Series of prices, indexed by month (DatetimeIndex).
    """
    source = csv_path if csv_path else FRED_URL
    df = pd.read_csv(source, index_col=0, parse_dates=True)
    prices = pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna()
    return prices.loc[START:END]


def to_log_returns(prices):
    """Turn prices into log returns in percent: r_t = 100 * ln(P_t / P_{t-1}).

    Input : prices (Series).
    Output: Series of log returns (one observation shorter).
    """
    return (100 * np.log(prices).diff()).dropna()


def split_train_test(returns):
    """Split the returns into a train sample (to fit) and a test sample (to evaluate).

    Input : returns (Series).
    Output: (train, test), two Series: train up to TRAIN_END, test from TEST_START.
    """
    return returns.loc[:TRAIN_END], returns.loc[TEST_START:]


# ============================================================================= 2. the model
def unpack(theta):
    """Turn the vector of parameters into a readable dictionary.

    Input : theta = [mu, omega1, alpha1, beta1, omega2, alpha2, beta2, p11, p22].
    Output: dict with the same names.
    """
    names = ["mu", "omega1", "alpha1", "beta1", "omega2", "alpha2", "beta2", "p11", "p22"]
    return dict(zip(names, theta))


def ms_garch_filter(theta, r, sigma2_start):
    """Run the regime-switching GARCH through the data, one month after the other.

    For each month t it computes, using only the data up to t-1:
      - the variance of each regime, sigma2_{1,t} and sigma2_{2,t},
      - the probability of each regime, P(S_t = k | data up to t-1) ("predicted"),
    then, once r_t is observed, the updated probability P(S_t = k | data up to t)
    (Hamilton filter) and the log-likelihood of r_t.

    Input : theta (array of 9 parameters, see unpack), r (array of returns),
            sigma2_start (float, variance used to start both GARCH recursions).
    Output: dict with
            sigma2    (T x 2) variance of each regime,
            prob_pred (T x 2) P(S_t = k | data up to t-1),
            prob_filt (T x 2) P(S_t = k | data up to t),
            loglik    total log-likelihood (float).
    """
    p = unpack(theta)
    P = np.array([[p["p11"], 1 - p["p11"]],          # row = regime today, column = tomorrow
                  [1 - p["p22"], p["p22"]]])
    omega = np.array([p["omega1"], p["omega2"]])
    alpha = np.array([p["alpha1"], p["alpha2"]])
    beta = np.array([p["beta1"], p["beta2"]])
    e = np.asarray(r) - p["mu"]
    T = len(e)

    sigma2 = np.empty((T, 2)); prob_pred = np.empty((T, 2)); prob_filt = np.empty((T, 2))
    # start: both variances at sigma2_start, regime probabilities at their long-run values
    sigma2[0] = sigma2_start
    prob = np.array([1 - p["p22"], 1 - p["p11"]]) / (2 - p["p11"] - p["p22"])
    loglik = 0.0
    for t in range(T):
        if t > 0:
            sigma2[t] = omega + alpha * e[t - 1] ** 2 + beta * sigma2[t - 1]
            prob = prob_filt[t - 1] @ P                      # predicted probabilities
        prob_pred[t] = prob
        dens = stats.norm.pdf(e[t], scale=np.sqrt(sigma2[t]))   # density of r_t in each regime
        lik = prob @ dens + 1e-300
        prob_filt[t] = prob * dens / lik                     # updated probabilities
        loglik += np.log(lik)
    return {"sigma2": sigma2, "prob_pred": prob_pred, "prob_filt": prob_filt, "loglik": loglik}


def fit_ms_garch(r_train, n_starts=20, seed=0):
    """Estimate the 9 parameters by maximum likelihood on the train sample.

    Several random starting points are tried (the likelihood has local maxima) and the
    best one is kept. Regime 1 is then set to be the calm one (lower long-run variance).

    Input : r_train (Series of returns), n_starts (int), seed (int).
    Output: (params, theta, loglik) - dict of parameters, the vector, the log-likelihood.
    """
    r = r_train.values
    s2 = r.var()
    bounds = [(-2, 2),                                        # mu
              (1e-4, 5 * s2), (0, 0.99), (0, 0.99),           # calm GARCH
              (1e-4, 50 * s2), (0, 0.99), (0, 0.99),          # turbulent GARCH
              (0.5, 0.999), (0.5, 0.999)]                     # p11, p22
    rng = np.random.default_rng(seed)

    def objective(theta):
        if theta[2] + theta[3] >= 0.999 or theta[5] + theta[6] >= 0.999:
            return 1e10                                       # keep alpha + beta < 1 in each regime
        return -ms_garch_filter(theta, r, s2)["loglik"]

    best = None
    for _ in range(n_starts):
        start = [r.mean(), 0.2 * s2, 0.1, 0.5, 3 * s2, 0.2, 0.5, 0.95, 0.8]
        start = [np.clip(v * rng.uniform(0.5, 1.5), lo + 1e-6, hi - 1e-6)
                 for v, (lo, hi) in zip(start, bounds)]
        res = optimize.minimize(objective, start, method="L-BFGS-B", bounds=bounds)
        if best is None or res.fun < best.fun:
            best = res
    theta = best.x.copy()
    # label switching: regime 1 must be the calm one
    lr = lambda w, a, b: w / (1 - a - b)
    if lr(*theta[1:4]) > lr(*theta[4:7]):
        theta = np.r_[theta[0], theta[4:7], theta[1:4], theta[8], theta[7]]
    return unpack(theta), theta, -best.fun


# ============================================================================= 3. intervals
def mixture_interval(mu, sigma2, prob, level=LEVEL):
    """Prediction interval of a mixture of two normal laws (one per regime).

    The return of month t follows: with probability prob_k, a Normal(mu, sigma2_k).
    The bounds are the quantiles (1-level)/2 and (1+level)/2 of this mixture.

    Input : mu (float), sigma2 (T x 2), prob (T x 2), level (float).
    Output: (low, high), two arrays of length T.
    """
    lo_q, hi_q = (1 - level) / 2, (1 + level) / 2
    low, high = np.empty(len(prob)), np.empty(len(prob))
    for t in range(len(prob)):
        sd = np.sqrt(sigma2[t])
        cdf = lambda x: prob[t] @ stats.norm.cdf(x, loc=mu, scale=sd)
        a, b = mu - 10 * sd.max(), mu + 10 * sd.max()
        low[t] = optimize.brentq(lambda x: cdf(x) - lo_q, a, b)
        high[t] = optimize.brentq(lambda x: cdf(x) - hi_q, a, b)
    return low, high


def benchmark_rolling(train, full, kind):
    """One-step-ahead 95% intervals of a benchmark model, parameters fixed on the train.

    Input : train (Series), full (Series train + test), kind in {"constant", "ARCH(2)", "GARCH(1,1)"}.
    Output: DataFrame indexed like `full` with columns mu, var, low, high.
    """
    z = stats.norm.ppf((1 + LEVEL) / 2)
    if kind == "constant":
        mu, var = train.mean(), np.full(len(full), train.var())
    else:
        spec = dict(vol="ARCH", p=2) if kind == "ARCH(2)" else dict(vol="GARCH", p=1, q=1)
        params = arch_model(train, mean="Constant", dist="normal", **spec).fit(disp="off").params
        fixed = arch_model(full, mean="Constant", dist="normal", **spec).fix(params)
        mu, var = params["mu"], fixed.conditional_volatility.values ** 2
    sd = np.sqrt(var)
    return pd.DataFrame({"mu": mu, "var": var, "low": mu - z * sd, "high": mu + z * sd}, index=full.index)


def evaluate(r, low, high, var, mu):
    """Scores of a set of prediction intervals on observed returns.

    Input : r (array of observed returns), low / high (interval bounds),
            var (predicted variance), mu (predicted mean).
    Output: dict with coverage (%), exits above (%), exits below (%), mean width (points)
            and QLIKE = mean(log var + (r - mu)^2 / var), lower is better.
    """
    r, low, high, var = map(np.asarray, (r, low, high, var))
    return {"coverage (%)": 100 * np.mean((r >= low) & (r <= high)),
            "exits above (%)": 100 * np.mean(r > high),
            "exits below (%)": 100 * np.mean(r < low),
            "mean width (pts)": np.mean(high - low),
            "QLIKE": np.mean(np.log(var) + (r - mu) ** 2 / var)}


# ============================================================================= 4. figures
def plot_bands(ax, r, low, high, turbulent):
    """Draw the returns and the 95% band, the band coloured by the most likely regime.

    Input : ax (matplotlib axis), r (Series), low / high (arrays),
            turbulent (boolean array: True when the turbulent regime is the most likely).
    Output: none (draws on ax).
    """
    x = r.index
    colours = np.where(turbulent, FRAMBOISE, GREY_BLUE)
    ax.bar(x, high - low, bottom=low, width=31, color=colours, alpha=0.28, lw=0)  # one bar per month
    outside = (r.values < low) | (r.values > high)
    ax.plot(x, r.values, color=DARK, lw=0.7)
    ax.scatter(x[outside], r.values[outside], s=20, color=FRAMBOISE, zorder=4, marker="x")
    ax.set_ylabel("return (%)")


def figure_train(r, low, high, turbulent, path):
    """Figure of slide 13: train 1945-1967, returns + 95% band coloured by regime.

    Input : r (Series), low / high (arrays), turbulent (bool array), path (output file).
    Output: saves the PNG at `path`.
    """
    fig, ax = plt.subplots(figsize=(10, 3.4))
    plot_bands(ax, r, low, high, turbulent)
    ax.text(0.01, 1.02, "band of the calm GARCH", color=GREY_BLUE, transform=ax.transAxes,
            fontsize=11, fontweight="bold", va="bottom")
    ax.text(0.30, 1.02, "band of the turbulent GARCH", color=FRAMBOISE, transform=ax.transAxes,
            fontsize=11, fontweight="bold", va="bottom")
    ax.text(0.99, 1.02, "x  outside the 95% band", color=FRAMBOISE, transform=ax.transAxes,
            fontsize=10, ha="right", va="bottom")
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.savefig(path); plt.close(fig)


def figure_test(r, low, high, turbulent, p_turb, const_low, const_high, path):
    """Figure of slide 14: test 1968-1975, one-step 95% band coloured by regime,
    constant band in dashed lines, and below the predicted probability of the turbulent regime.

    Input : r (Series), low / high (arrays), turbulent (bool array), p_turb (array),
            const_low / const_high (arrays of the constant band), path (output file).
    Output: saves the PNG at `path`.
    """
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1.1], "hspace": 0.08})
    plot_bands(ax, r, low, high, turbulent)
    ax.plot(r.index, const_low, color=DARK, ls="--", lw=1); ax.plot(r.index, const_high, color=DARK, ls="--", lw=1)
    ax.text(0.01, 1.02, "calm GARCH", color=GREY_BLUE, transform=ax.transAxes, fontsize=11,
            fontweight="bold", va="bottom")
    ax.text(0.17, 1.02, "turbulent GARCH", color=FRAMBOISE, transform=ax.transAxes, fontsize=11,
            fontweight="bold", va="bottom")
    ax.text(0.99, 1.02, "dashed: constant band   x  outside the band", color=DARK,
            transform=ax.transAxes, fontsize=10, ha="right", va="bottom")
    ax2.bar(r.index, p_turb, width=31, color=FRAMBOISE, alpha=0.45, lw=0)
    ax2.axhline(0.5, color="#999999", lw=0.8, ls=":")
    ax2.set_ylim(0, 1); ax2.set_yticks([0, 0.5, 1]); ax2.set_ylabel("P(turbulent)")
    ax2.xaxis.set_major_locator(mdates.YearLocator(1))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.savefig(path); plt.close(fig)


def write_numbers_tex(params, scores, n_train, n_test, path):
    """Write the numbers of the slides as LaTeX macros (\\rsAlphaCalm, \\rsCovRS, ...).

    Input : params (dict), scores (DataFrame from the comparison), n_train / n_test (int),
            path (output .tex file).
    Output: saves the .tex file; the slides read it with \\input{fig/sugar_rs_numbers.tex}.
    """
    half_life = lambda a, b: np.log(0.5) / np.log(a + b)
    lr_vol = lambda w, a, b: np.sqrt(w / (1 - a - b))
    m = {"rsMu": f"{params['mu']:.2f}",
         "rsOmegaCalm": f"{params['omega1']:.2f}", "rsAlphaCalm": f"{params['alpha1']:.2f}",
         "rsBetaCalm": f"{params['beta1']:.2f}", "rsVolCalm": f"{lr_vol(params['omega1'], params['alpha1'], params['beta1']):.1f}",
         "rsOmegaTurb": f"{params['omega2']:.2f}", "rsAlphaTurb": f"{params['alpha2']:.2f}",
         "rsBetaTurb": f"{params['beta2']:.2f}", "rsVolTurb": f"{lr_vol(params['omega2'], params['alpha2'], params['beta2']):.1f}",
         "rsPcalm": f"{params['p11']:.3f}", "rsPturb": f"{params['p22']:.3f}",
         "rsDurCalm": f"{1 / (1 - params['p11']):.0f}", "rsDurTurb": f"{1 / (1 - params['p22']):.0f}",
         "rsHalfCalm": f"{half_life(params['alpha1'], params['beta1']):.1f}",
         "rsHalfTurb": f"{half_life(params['alpha2'], params['beta2']):.1f}",
         "rsNtrain": str(n_train), "rsNtest": str(n_test)}
    keys = {"constant": "Const", "ARCH(2)": "Arch", "GARCH(1,1)": "Garch", "RS-GARCH": "RS"}
    for model, key in keys.items():
        row = scores.loc[model]
        m[f"rsCov{key}"] = f"{row['coverage (%)']:.1f}"
        m[f"rsUp{key}"] = f"{row['exits above (%)']:.1f}"
        m[f"rsDown{key}"] = f"{row['exits below (%)']:.1f}"
        m[f"rsWidth{key}"] = f"{row['mean width (pts)']:.1f}"
        m[f"rsQlike{key}"] = f"{row['QLIKE']:.2f}"
    # factual summary sentence for the last slide: two GARCH vs the best single GARCH
    single = min(["ARCH(2)", "GARCH(1,1)"], key=lambda k: scores.loc[k, "QLIKE"])
    a, b = scores.loc["RS-GARCH"], scores.loc[single]
    m["rsConclusion"] = (f"two GARCH vs the best single model ({single}): QLIKE {a['QLIKE']:.2f} vs {b['QLIKE']:.2f}, "
                         f"coverage {a['coverage (%)']:.1f}\\,\\% vs {b['coverage (%)']:.1f}\\,\\%, "
                         f"mean width {a['mean width (pts)']:.1f} vs {b['mean width (pts)']:.1f} points")
    with open(path, "w") as f:
        f.write("% generated by garch-slides-v2.py - do not edit by hand\n")
        for k, v in m.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")


# ============================================================================= 5. main
def main(csv_path=None):
    """Run the whole pipeline and save the figures and the numbers in fig/.

    Input : csv_path (str or None), passed to load_sugar.
    Output: none (prints the parameters and the comparison table, writes the files).
    """
    OUT.mkdir(exist_ok=True)
    returns = to_log_returns(load_sugar(csv_path))
    train, test = split_train_test(returns)
    print(f"train: {train.index[0]:%Y-%m} to {train.index[-1]:%Y-%m} ({len(train)} months), "
          f"test: {test.index[0]:%Y-%m} to {test.index[-1]:%Y-%m} ({len(test)} months)")

    # 1. fit the regime-switching GARCH on the train
    params, theta, ll = fit_ms_garch(train)
    print("RS-GARCH parameters:", {k: round(v, 3) for k, v in params.items()}, "loglik:", round(ll, 1))
    print("BIC RS-GARCH:", round(-2 * ll + 9 * np.log(len(train)), 1))

    # 2. run it on train + test with the parameters fixed: every month only uses the past
    full = pd.concat([train, test])
    out = ms_garch_filter(theta, full.values, train.var())
    low, high = mixture_interval(params["mu"], out["sigma2"], out["prob_pred"])
    var_mix = (out["prob_pred"] * out["sigma2"]).sum(axis=1)
    turbulent = out["prob_pred"][:, 1] > 0.5
    n = len(train)

    # 3. benchmarks and comparison on the test
    rows = {}
    bench = {k: benchmark_rolling(train, full, k) for k in ["constant", "ARCH(2)", "GARCH(1,1)"]}
    for k, b in bench.items():
        bt = b.iloc[n:]
        rows[k] = evaluate(test, bt["low"], bt["high"], bt["var"], bt["mu"])
    rows["RS-GARCH"] = evaluate(test, low[n:], high[n:], var_mix[n:], params["mu"])
    scores = pd.DataFrame(rows).T
    print(scores.round(2))

    # 4. figures and numbers
    figure_train(train, low[:n], high[:n], turbulent[:n], OUT / "sugar_rs_train.png")
    cst = bench["constant"].iloc[n:]
    figure_test(test, low[n:], high[n:], turbulent[n:], out["prob_pred"][n:, 1],
                cst["low"].values, cst["high"].values, OUT / "sugar_rs_test.png")
    scores.round(3).to_csv(OUT / "sugar_rs_results.csv")
    write_numbers_tex(params, scores, len(train), len(test), OUT / "sugar_rs_numbers.tex")
    print("saved in", OUT.resolve())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

"""Create the readable notebook entry point for the final offline analysis."""
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell
n = nbf.v4.new_notebook()
n.metadata.kernelspec = dict(display_name="Python 3", language="python", name="python3")
n.cells = [
    md("""# From ARMA to GARCH: final numerical analysis

This notebook is the numerical reference for `Garch_report.tex`. It preserves the original assets and adds the Bitcoin variance comparison and France birth-rate analysis. All inputs are versioned CSV snapshots. Run all cells from the repository root; no network access is needed for the calculations.

1. Reproduce candidate fits and forecasts
2. Compare conditional-mean models
3. Examine squared-return dependence
4. Compare variance models and prediction intervals
5. Inspect boundary estimates and limitations

The original `projet.ipynb` remains available as the historical exploration. The final protocol excludes non-converged fits and selects all financial return mean orders by BIC."""),
    code("""from pathlib import Path
import json
import pandas as pd
from IPython.display import display, Image
from final_analysis import run

ROOT = Path.cwd()
assert (ROOT / 'data').is_dir(), 'Run from the repository root.'
summary = run()
print('Offline analysis completed. Forecast causality checks passed.')"""),
    md("""## Data and conditional mean

Train/test splits are chronological. ADF tests use only train. Fixed-origin forecasts have no access to the test observations. Rolling one-step forecasts update the state with previous observations, keeping parameters fixed. Financial RMSE is in price/index units or return percentage points; the birth-rate unit is births per 1,000 people. Errors across different units are not directly comparable."""),
    code("""display(pd.read_csv('results/samples.csv'))
display(pd.read_csv('results/mean_comparison.csv').round(4))"""),
    md("""### Mean-model interpretation

Both return series select ARMA(0,0). VIX selects AR(2). Bitcoin price remains a nonstationary-level illustration: its rolling forecast is close to the naive previous price. Non-converged MA(4) and MA(5) price fits are excluded; candidate CSV files retain warnings.

For France, the ADF test does not reject a unit root in levels but does in first differences. ARIMA(1,1,0) with drift improves test errors over the level AR(2) and the naive benchmark. Selection occurs within the differenced grid, not by comparing raw BIC across differencing orders. This is a retrospective evaluation on revised historical estimates, not a causal demographic model."""),
    code("""for filename in ['final_vix.png', 'final_birth_arima.png']:
    display(Image(filename=str(ROOT / 'fig' / filename)))"""),
    md("""## Variance diagnostics and selection

Each asset uses a constant mean, consistent with the mean-model selection. Fourteen variance/distribution candidates are fitted on train. ARCH-LM and Ljung-Box are exploratory asymptotic diagnostics at lags 5, 10 and 20. A failure to reject is not proof of correct specification."""),
    code("""for slug in ['lvmh', 'bitcoin']:
    print(slug.upper())
    display(pd.read_csv(f'results/{slug}_diagnostics_before.csv').round(6))
    display(pd.read_csv(f'results/{slug}_variance_candidates.csv'))
    display(pd.read_csv(f'results/{slug}_variance_parameters.csv'))
    display(pd.read_csv(f'results/{slug}_diagnostics_after.csv').round(6))
    display(Image(filename=str(ROOT / 'fig' / f'final_{slug}_acf.png')))"""),
    md("""### Persistence and moments

LVMH selects constant Student variance; its illustrative GARCH(1,1) has a zero shock coefficient. Bitcoin selects GARCH(1,1)-Student, with persistence on the unit boundary. No finite unconditional variance or finite half-life is inferred for that fit. Both Student degrees-of-freedom estimates are below four, so finite fourth moments cannot be assumed. The finite-horizon conditional forecasts still exist from finite initialized states."""),
    code("""for slug, values in summary['variance'].items():
    p = values['garch11_params']
    print(slug, 'selected:', values['selected'])
    print('GARCH(1,1) persistence:', p['alpha[1]'] + p['beta[1]'], 'Student df:', p['nu'])"""),
    md("""## Forecast evaluation

The variance proxy is `(test return - training mean)**2`, identical across candidates for each asset. QLIKE is `mean(log(forecast variance) + proxy / forecast variance)`; lower is better. The proxy is noisy and retains mean-estimation error. The one-step Student interval uses variance-one scaling. Model parameters are treated as known in these intervals.

Training BIC determines selection; test losses do not change it. Bitcoin's selected model improves rolling QLIKE and interval calibration relative to constant Gaussian variance, but Gaussian GARCH has a lower realized QLIKE. LVMH's selected Student model does not beat constant Gaussian variance on test QLIKE. Forty test observations and 100% interval coverage limit conclusions there."""),
    code("""for slug in ['lvmh', 'bitcoin']:
    print(slug.upper(), 'fixed-origin loss')
    display(pd.read_csv(f'results/{slug}_variance_fixed.csv').round(4))
    print('Rolling one-step loss')
    display(pd.read_csv(f'results/{slug}_variance_rolling.csv').round(4))
    display(pd.read_csv(f'results/{slug}_coverage.csv').round(4))
    display(Image(filename=str(ROOT / 'fig' / f'final_{slug}_volatility.png')))"""),
    md("""## Reproducibility and limits

Data sources and download dates are in `data/SOURCES.md`. Candidate warnings are retained in `results/`. `final_analysis.py` checks that future observations cannot change current or earlier GARCH forecasts, and checks the first rolling forecast against the analytical one-step result. Small samples, revised data, structural changes, parameter uncertainty and a noisy variance proxy remain limitations.

The final report uses the tables generated below. A fresh kernel execution of this notebook is the integration check."""),
    code("""from scripts.build_tables import run as build_tables
build_tables()
display(pd.Series(summary['versions'], name='Version').to_frame())"""),
]
nbf.write(n, ROOT / "projet_final.ipynb")

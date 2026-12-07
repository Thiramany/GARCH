"""Generate LaTeX tables directly from the final analysis outputs."""
from pathlib import Path
import ast
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"


def table(name, headers, rows, align):
    text = "\\begin{tabular}{" + align + "}\n\\toprule\n"
    text += " & ".join(headers) + " \\\\\n\\midrule\n"
    text += "".join(" & ".join(map(str, row)) + " \\\\\n" for row in rows)
    text += "\\bottomrule\n\\end{tabular}\n"
    (OUT / (name + ".tex")).write_text(text, encoding="utf-8")


def model_name(family, order):
    p, d, q = ast.literal_eval(order)
    if family == "AR": return f"AR({p})"
    if family == "MA": return f"MA({q})"
    if d: return f"ARIMA({p},{d},{q})"
    return f"ARMA({p},{q})"


def run():
    mean = pd.read_csv(OUT / "mean_comparison.csv")
    samples = pd.read_csv(OUT / "samples.csv")
    s = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    rows = []
    for _, row in samples.iterrows():
        rows.append([row.series, f"{row.train_start[:4]}--{row.train_end[:4]}", row.n_train,
                     f"{row.test_start[:4]}--{row.test_end[:4]}", row.n_test,
                     "$<10^{-5}$" if row.adf_p < 1e-5 else f"{row.adf_p:.3f}"])
    table("sample_table", ["Series", "Train years", "$n$", "Test years", "$m$", "ADF $p$"], rows, "lrrrrr")
    rows = []
    for label in samples.series:
        subset = mean[mean.series == label].set_index("family")
        rows.append([label] + [model_name(f, subset.loc[f, "order"]) for f in ["AR", "MA", "ARMA"]]
                    + [f"{subset.loc['AR','RMSE']:.2f}", f"{subset.loc['Naive','RMSE']:.2f}"])
    table("mean_table", ["Series", "AR", "MA", "ARMA", "AR RMSE", "Naive RMSE"], rows, "llllrr")
    rows=[]
    for _, row in mean[mean.series == "France birth rate"].iterrows():
        if row.family in ["MA", "ARMA", "Mean"]: continue
        name = row.family if row.family == "Naive" else model_name(row.family,row.order)
        rows.append([name, f"{row.RMSE:.3f}",f"{row.MAE:.3f}",f"{row.rolling_RMSE:.3f}"])
    table("birth_table", ["Model", "Fixed RMSE", "Fixed MAE", "One-step RMSE"],rows,"lrrr")
    rows=[]
    for name in ["lvmh", "bitcoin"]:
        v=s['variance'][name]
        rows.append([name.upper(), f"{v['normal_bic']:.2f}",f"{v['student_bic']:.2f}",f"{v['garch11_bic']:.2f}"])
    table("bic_table",["Series","Constant Gaussian","Constant Student","GARCH(1,1) Student"],rows,"lrrr")
    rows=[]
    for name in ["lvmh", "bitcoin"]:
        p=s['variance'][name]['garch11_params']
        rows.append([name.upper()]+[f"{p[k]:.4f}" for k in ['mu','omega','alpha[1]','beta[1]','nu']]
                    +[f"{p['alpha[1]']+p['beta[1]']:.4f}"])
    table("garch_parameters",["Series",r"$\mu$",r"$\omega$",r"$\alpha$",r"$\beta$",r"$\nu$",r"$\alpha+\beta$"],rows,"lrrrrrr")
    rows=[]
    for slug in ['lvmh','bitcoin']:
        ev=pd.read_csv(OUT/f'{slug}_variance_rolling.csv',index_col=0)
        fixed=pd.read_csv(OUT/f'{slug}_variance_fixed.csv',index_col=0)
        cover=pd.read_csv(OUT/f'{slug}_coverage.csv',index_col=0)
        for label in cover.index:
            name=label.replace('Variance constante','Constant').replace('normale','Gaussian')
            rows.append([slug.upper(), name, f"{fixed.loc[label,'QLIKE']:.3f}",f"{ev.loc[label,'QLIKE']:.3f}",
                         f"{cover.loc[label,'coverage']:.2f}", f"{cover.loc[label,'width']:.2f}"])
    table('forecast_table',['Series','Model','Fixed QLIKE','Rolling QLIKE','PI cover. (\%)','Width'],rows,'llrrrr')


if __name__ == '__main__':
    run()

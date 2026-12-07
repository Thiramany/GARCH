"""Export historical outputs without modifying the source notebook."""
import base64
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "fig"
FIG.mkdir(exist_ok=True)
notebook = json.loads((ROOT / "projet.ipynb").read_text(encoding="utf-8"))
# Indices refer to the unchanged historical notebook at commit a820bbe.
SOURCES = {"lvmh_rendements.png": 6, "pacf_lvmh.png": 10,
           "lvmh_prevision.png": 18, "btc_prix_ar1.png": 69,
           "btc_prix_reconstruit.png": 85, "vix_prevision.png": 103,
           "vix_glissant.png": 104}
for name, index in SOURCES.items():
    images = [o["data"]["image/png"] for o in notebook["cells"][index].get("outputs", [])
              if "image/png" in o.get("data", {})]
    if len(images) != 1:
        raise ValueError(f"Expected one image in cell {index} for {name}")
    (FIG / name).write_bytes(base64.b64decode("".join(images[0])))
data = pd.read_csv(ROOT / "data" / "lvmh_2025.csv", index_col=0)
data.index = pd.to_datetime(data.index, utc=True).tz_convert("Europe/Paris")
train = (100 * np.log(data["Close"]).diff()).dropna().loc[:"2025-10-31"]
fig, ax = plt.subplots(figsize=(10, 4))
plot_acf(train, lags=20, zero=False, ax=ax)
ax.set_title("LVMH - ACF des rendements, train janvier-octobre 2025")
fig.tight_layout()
fig.savefig(FIG / "acf_lvmh.png", dpi=150)
plt.close(fig)
print(f"Exported {len(SOURCES) + 1} figures to {FIG}")

# Independent check: recompute the key answers with separate, simple code (no helper functions
# from assignment.py) and compare them with results/key_answers.csv.
import numpy as np, pandas as pd
from pathlib import Path
B = "https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/"
ROOT = Path(__file__).resolve().parent.parent
wdi = pd.read_csv(B + "wdi_multi.csv"); mpd = pd.read_csv(B + "mpd2023.csv")
ind = ["gdppc_ppp", "life_exp", "u5mr", "ter_gross", "internet", "lfp_female", "fertility", "urban"]

# Q1: latest value 2019-2024 for each indicator, loop over countries
rows = {}
for iso, g in wdi[wdi.year.between(2019, 2024)].sort_values("year").groupby("iso3"):
    vals = [g[i].dropna().iloc[-1] if g[i].notna().any() else None for i in ind]
    if None not in vals: rows[iso] = dict(zip(ind, vals))
cs = pd.DataFrame(rows).T.astype(float)
clip = lambda x: np.minimum(np.maximum(x, 0), 1)
sc = pd.DataFrame({"a": clip((np.log(cs.gdppc_ppp) - np.log(100)) / (np.log(75000) - np.log(100))),
                   "b": clip((cs.life_exp - 20) / 65), "c": clip((200 - cs.u5mr) / 200),
                   "d": clip(cs.ter_gross / 100), "e": clip(cs.internet / 100), "f": clip(cs.lfp_female / 100)})
I1 = sc[list("abcde")].mean(axis=1); I2 = np.prod(sc[list("abcde")].values, axis=1) ** 0.2; I3 = sc.mean(axis=1)
I2 = pd.Series(I2, index=sc.index)
rank = lambda s: int((s > s["GBR"]).sum() + 1)
# Q3
uk = mpd[(mpd.countrycode == "GBR") & mpd.year.between(1950, 2022)].set_index("year").gdppc
growth = 100 * (np.log(uk[2022]) - np.log(uk[1950])) / 72
# Q4
p = mpd[mpd.year.between(1950, 2022)]
full = [c for c, g in p.groupby("countrycode") if g.gdppc.notna().sum() == 73 and c not in ("RUS", "SUN", "CSK", "YUG")]
w = p[p.countrycode.isin(full)].pivot(index="year", columns="countrycode", values="gdppc")
dbl = next(y for y in w.index if w.loc[y, "GBR"] >= 2 * w.loc[1950, "GBR"])
six = ["GBR", "ZWE", "QAT", "CHN", "IRL", "PAK"]
sd = lambda y: np.log(w.loc[y, six]).std()

mine = {"n_countries_Q1_Q2": len(cs), "n_countries_Q3_Q4": w.shape[1], "UK_rank_I1": rank(I1), "UK_rank_I2": rank(I2),
        "UK_rank_I3": rank(I3), "UK_avg_annual_growth_pct": round(growth, 2), "UK_doubling_year": dbl,
        "sd_six_1950": round(sd(1950), 2), "sd_six_2022": round(sd(2022), 2)}
saved = pd.read_csv(ROOT / "results" / "key_answers.csv", index_col=0)["value"]
ok = True
for k, v in mine.items():
    match = abs(float(saved[k]) - float(v)) < 1e-9
    ok &= match; print(f"{k:28s} check={v}  saved={saved[k]}  {'OK' if match else 'MISMATCH'}")
print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")

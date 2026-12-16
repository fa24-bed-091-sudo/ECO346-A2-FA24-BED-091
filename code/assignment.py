# ECO346 Assignment 2 (Fall 2026) - Data Visualization Techniques for Economists
# Registration No: FA24-BED-091 | Section A | COMSATS University Islamabad, Lahore Campus
# Countries: United Kingdom (focus), Zimbabwe, Qatar, China, Ireland + Pakistan (benchmark)
# Works in Google Colab / Jupyter (run top to bottom) or as a normal script.

# %% ---------------------------------------------------------------- Setup
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from statsmodels.tsa.filters.hp_filter import hpfilter

# Folders: if run as code/assignment.py, save in the repo root; in a notebook, save in the current folder
try:
    ROOT = Path(__file__).resolve().parent.parent
except NameError:
    ROOT = Path(os.getcwd())
FIG = ROOT / "figures"; RES = ROOT / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)

BASE = "https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/"
wdi = pd.read_csv(BASE + "wdi_multi.csv")
countries = pd.read_csv(BASE + "countries.csv")
mpd = pd.read_csv(BASE + "mpd2023.csv")

# My six countries (focus country first, Pakistan = common benchmark)
MY = ["GBR", "ZWE", "QAT", "CHN", "IRL", "PAK"]
NAMES = {"GBR": "United Kingdom", "ZWE": "Zimbabwe", "QAT": "Qatar",
         "CHN": "China", "IRL": "Ireland", "PAK": "Pakistan"}
COL = {"GBR": "#1f3b8c", "ZWE": "#2a9d3f", "QAT": "#8c1c3d",
       "CHN": "#e63946", "IRL": "#f08a00", "PAK": "#6a4c93"}

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "figure.dpi": 100})

def save(fig, name):
    fig.savefig(FIG / name, format="svg", bbox_inches="tight")
    plt.close(fig)
    print("saved figures/" + name)

def spread_labels(ypos, min_gap):
    """Move label positions apart so text does not overlap (simple helper)."""
    order = np.argsort(ypos); y = np.array(ypos, float)[order]
    for i in range(1, len(y)):
        if y[i] - y[i-1] < min_gap:
            y[i] = y[i-1] + min_gap
    # shift the block back so it stays centred on the original positions
    y -= (y.mean() - np.array(ypos, float).mean())
    out = np.empty_like(y); out[order] = y
    return out

# %% ---------------------------------------------------------------- Cross-section (Q1-Q2)
IND = ["gdppc_ppp", "life_exp", "u5mr", "ter_gross", "internet", "lfp_female", "fertility", "urban"]
sub = wdi[(wdi.year >= 2019) & (wdi.year <= 2024)].sort_values("year")
# latest non-missing value of each indicator between 2019 and 2024, for each country
cs = sub.groupby("iso3")[IND].agg(lambda s: s.dropna().iloc[-1] if s.notna().any() else np.nan)
cs = cs.dropna()                       # keep countries with all eight values
cs = cs.join(countries.set_index("iso3")["country"])
assert len(cs) == 137, f"expected 137 countries, got {len(cs)}"
assert all(c in cs.index for c in MY)
print("Cross-section countries:", len(cs))

# %% ---------------------------------------------------------------- Question 1
# Scores with fixed goalposts: (x - min)/(max - min), cut at 0 and 1
def score(x, lo, hi):
    return ((x - lo) / (hi - lo)).clip(0, 1)

S = pd.DataFrame(index=cs.index)
S["gdp"]   = score(np.log(cs.gdppc_ppp), np.log(100), np.log(75000))   # GDP in logs
S["life"]  = score(cs.life_exp, 20, 85)
S["u5mr"]  = score(cs.u5mr, 200, 0)                                   # reversed: lower is better
S["ter"]   = score(cs.ter_gross, 0, 100)
S["net"]   = score(cs.internet, 0, 100)
S["lfp"]   = score(cs.lfp_female, 0, 100)
five = ["gdp", "life", "u5mr", "ter", "net"]

S["I1"] = S[five].mean(axis=1)                                         # arithmetic mean, 5 scores
S["I2"] = np.exp(np.log(S[five].where(S[five] > 0)).mean(axis=1)).where((S[five] > 0).all(axis=1), 0.0)  # geometric mean (0 if any score is 0)
S["I3"] = S[five + ["lfp"]].mean(axis=1)                               # arithmetic mean, 6 scores

R = pd.DataFrame({k: S[k].rank(ascending=False, method="min").astype(int) for k in ["I1", "I2", "I3"]})
R["change_I1_to_I2"] = R.I2 - R.I1
R["change_I1_to_I3"] = R.I3 - R.I1
my_rank = R.loc[MY].copy(); my_rank.insert(0, "country", [NAMES[c] for c in MY])
my_scores = S.loc[MY, ["I1", "I2", "I3"]].round(4)
print(my_rank); print(my_scores)

# average absolute rank move for my six countries, and for the whole world
move12 = my_rank.change_I1_to_I2.abs().mean(); move13 = my_rank.change_I1_to_I3.abs().mean()
w12 = R.change_I1_to_I2.abs().mean(); w13 = R.change_I1_to_I3.abs().mean()
print(f"Mean |rank change| my six: I1->I2 {move12:.2f}, I1->I3 {move13:.2f}; world: {w12:.2f}, {w13:.2f}")

S.round(4).join(R.add_prefix("rank_")).join(cs["country"]).to_csv(RES / "q1_scores_indices_ranks_all137.csv")
my_rank.to_csv(RES / "q1_my_countries_ranks.csv")

# Figure 1: slopegraph
fig, ax = plt.subplots(figsize=(9, 7))
xs = [0, 1, 2]
for c in MY:
    r = R.loc[c, ["I1", "I2", "I3"]].values
    ax.plot(xs, r, "-o", color=COL[c], lw=2.5 if c == "GBR" else 1.8, ms=6)
for xi, idx, side in [(0, "I1", -1), (2, "I3", 1)]:
    ranks = [R.loc[c, idx] for c in MY]
    ypos = spread_labels(ranks, 4.0)
    for c, rk, yp in zip(MY, ranks, ypos):
        ax.annotate(f"{NAMES[c]} ({rk})", (xi, rk), xytext=(xi + side * 0.08, yp),
                    ha="right" if side < 0 else "left", va="center", color=COL[c],
                    fontweight="bold" if c == "GBR" else "normal",
                    arrowprops=dict(arrowstyle="-", color=COL[c], lw=0.6))
for c in MY:   # show the I2 rank above or below each middle point (so labels do not touch other lines)
    up = c in ("IRL", "CHN", "PAK")
    ax.annotate(f"{R.loc[c,'I2']}", (1, R.loc[c, "I2"]), xytext=(0, 9 if up else -9), textcoords="offset points",
                ha="center", va="center", fontsize=8, color=COL[c], fontweight="bold")
ax.set_xticks(xs); ax.set_xticklabels(["I1\nArithmetic mean\n(5 scores)", "I2\nGeometric mean\n(5 scores)", "I3\nArithmetic mean\n(6 scores, + women's LFP)"])
ax.set_xlim(-0.9, 2.9); ax.invert_yaxis(); ax.set_ylabel("World rank (1 = highest, out of 137)")
ax.set_title("Figure 1. World ranks of my six countries under three indices")
ax.spines["left"].set_visible(True); ax.grid(axis="y", alpha=0.25)
save(fig, "fig1_ranking_slopegraph.svg")

# %% ---------------------------------------------------------------- Question 2
# Fig 2a: Spearman correlations of the eight indicators (GDP in logs; ranks are unaffected by logs)
X = cs[IND].copy(); X["gdppc_ppp"] = np.log(X["gdppc_ppp"])
X = X.rename(columns={"gdppc_ppp": "ln_gdppc_ppp"})
corr = X.corr(method="spearman")
# reorder: hierarchical clustering on distance = 1 - correlation so similar indicators sit together
dist = 1 - corr.values; np.fill_diagonal(dist, 0)
order = leaves_list(linkage(squareform(dist, checks=False), method="average"))
corr_o = corr.iloc[order, order]
corr.round(3).to_csv(RES / "q2_spearman_correlation_matrix.csv")
corr_o.round(3).to_csv(RES / "q2_spearman_correlation_matrix_reordered.csv")

# which indicator is least correlated with the others? (mean absolute correlation)
mean_abs = (corr.abs().sum() - 1) / (len(IND) - 1)
mean_abs = mean_abs.sort_values(); mean_abs.round(3).to_csv(RES / "q2_mean_abs_correlation.csv", header=["mean_abs_rho"])
print(corr_o.round(2)); print(mean_abs.round(3))

fig, ax = plt.subplots(figsize=(8, 6.5))
im = ax.imshow(corr_o.values, cmap="RdBu_r", vmin=-1, vmax=1)     # diverging palette centred on 0
ax.set_xticks(range(8)); ax.set_xticklabels(corr_o.columns, rotation=45, ha="right")
ax.set_yticks(range(8)); ax.set_yticklabels(corr_o.index)
for i in range(8):
    for j in range(8):
        v = corr_o.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(v) > 0.6 else "black")
cb = fig.colorbar(im, ax=ax, shrink=0.8); cb.set_label("Spearman rank correlation")
ax.set_title("Figure 2a. Spearman correlations among eight indicators\n(137 countries, indicators reordered by clustering)")
for s in ax.spines.values(): s.set_visible(False)
save(fig, "fig2a_correlation_heatmap.svg")

# Fig 2b: small multiples, one panel per country, six goalpost scores (world median as grey marker)
labels = ["GDP\n(log)", "Life\nexp.", "Under-5\nsurvival", "Tertiary\nenrol.", "Internet", "Women\nLFP"]
cols6 = ["gdp", "life", "u5mr", "ter", "net", "lfp"]
med = S[cols6].median()
fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharey=True)
for ax, c in zip(axes.ravel(), MY):
    ax.bar(range(6), S.loc[c, cols6].values, color=COL[c], width=0.65, label=NAMES[c])
    ax.plot(range(6), med.values, "k_", ms=18, mew=2, label="_nolegend_")
    ax.set_xticks(range(6)); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1.05); ax.set_title(NAMES[c])
    for i, v in enumerate(S.loc[c, cols6].values):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=7)
for ax in axes[:, 0]: ax.set_ylabel("Goalpost score (0-1)")
fig.legend([plt.Line2D([0],[0],color="k",marker="_",ms=14,mew=2,ls="")], ["World median of the 137 countries"], loc="lower center", frameon=False, fontsize=9)
fig.suptitle("Figure 2b. Profiles of my six countries on the six goalpost scores (small multiples)", fontweight="bold")
fig.tight_layout(rect=(0, 0.04, 1, 1))
save(fig, "fig2b_country_profiles.svg")
S.loc[MY, cols6].round(3).assign(country=[NAMES[c] for c in MY]).to_csv(RES / "q2_my_countries_six_scores.csv")
print(S.loc[MY, cols6].round(3)); print("World median:\n", med.round(3))

# %% ---------------------------------------------------------------- Panel (Q3-Q4)
p = mpd[(mpd.year >= 1950) & (mpd.year <= 2022)]
n_obs = p.groupby("countrycode")["gdppc"].apply(lambda s: s.notna().sum())
keep = [c for c in n_obs[n_obs == 73].index if c not in ["RUS", "SUN", "CSK", "YUG"]]
panel = p[p.countrycode.isin(keep)].pivot(index="year", columns="countrycode", values="gdppc")  # rows = years
assert panel.shape == (73, 141), panel.shape
assert all(c in panel.columns for c in MY)
print("Panel countries:", panel.shape[1])

# %% ---------------------------------------------------------------- Question 3 (United Kingdom)
uk = panel["GBR"]; yrs = uk.index.values
BASE_YEAR = 1950                                    # base year chosen: first year of the sample
idx = 100 * uk / uk.loc[BASE_YEAR]
lny = np.log(uk)
ma5 = lny.rolling(5, center=True).mean()            # centred 5-year moving average (needs 2 years each side)
cycle, trend = hpfilter(lny, lamb=100)              # HP filter, lambda = 100
growth = 100 * (lny.loc[2022] - lny.loc[1950]) / 72 # exact formula from the PDF
print(f"UK GDPpc 1950={uk.loc[1950]:.0f}, 2022={uk.loc[2022]:.0f}; avg annual growth = {growth:.2f}%")
print("Last years: log MA5 / HP trend")
print(pd.DataFrame({"actual": lny, "MA5": ma5, "HP": trend}).loc[2016:2022].round(4))
pd.DataFrame({"gdppc": uk, "index_base1950": idx, "ln_gdppc": lny, "ma5_ln": ma5, "hp_trend_ln": trend}).round(4).to_csv(RES / "q3_uk_series.csv")

fig, axs = plt.subplots(2, 2, figsize=(12, 8.5))
c = COL["GBR"]
axs[0, 0].plot(yrs, uk, color=c, lw=2); axs[0, 0].set_title("(a) Level, linear axis"); axs[0, 0].set_ylabel("GDP per capita (2011 US$)")
axs[0, 1].plot(yrs, uk, color=c, lw=2); axs[0, 1].set_yscale("log"); axs[0, 1].set_title("(b) Level, log axis"); axs[0, 1].set_ylabel("GDP per capita (2011 US$, log scale)")
axs[0, 1].set_yticks([10000, 20000, 40000]); axs[0, 1].set_yticklabels(["10,000", "20,000", "40,000"]); axs[0, 1].minorticks_off()
axs[1, 0].plot(yrs, idx, color=c, lw=2); axs[1, 0].axhline(100, color="grey", ls="--", lw=0.8)
axs[1, 0].set_title(f"(c) Index, base year {BASE_YEAR} = 100"); axs[1, 0].set_ylabel(f"Index ({BASE_YEAR} = 100)")
axs[1, 1].plot(yrs, lny, color="lightgrey", lw=3, label="Log GDP per capita")
axs[1, 1].plot(yrs, ma5, color="#e63946", lw=1.8, label="Centred 5-year moving average")
axs[1, 1].plot(yrs, trend, color="black", lw=1.8, ls="--", label="HP trend (λ = 100)")
axs[1, 1].set_title("(d) Log level with moving average and HP trend"); axs[1, 1].set_ylabel("ln(GDP per capita)")
axs[1, 1].legend(frameon=False, fontsize=8, loc="upper left")
for a in axs.ravel(): a.set_xlabel("Year"); a.grid(alpha=0.25)
fig.suptitle("Figure 3. United Kingdom: GDP per capita, 1950-2022 (Maddison Project 2023)", fontweight="bold")
fig.tight_layout()
save(fig, "fig3_uk_four_views.svg")

# %% ---------------------------------------------------------------- Question 4
lnp = np.log(panel)

# Fig 4a: all 141 countries (grey) with six countries highlighted and labelled at right-hand end
fig, ax = plt.subplots(figsize=(10, 7))
for cc in panel.columns:
    if cc not in MY: ax.plot(panel.index, panel[cc], color="lightgrey", lw=0.6, zorder=1)
for cc in MY: ax.plot(panel.index, panel[cc], color=COL[cc], lw=2.2, zorder=3)
end = np.log10([panel.loc[2022, cc] for cc in MY])
ypos = spread_labels(end, 0.075)
for cc, e, yp in zip(MY, end, ypos):
    ax.annotate(NAMES[cc], (2022, 10 ** e), xytext=(2025, 10 ** yp), va="center", color=COL[cc], fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=COL[cc], lw=0.6), annotation_clip=False)
ax.set_yscale("log"); ax.set_xlim(1950, 2022); ax.set_xlabel("Year"); ax.set_ylabel("GDP per capita (2011 US$, log scale)")
ax.set_yticks([500, 1000, 2000, 5000, 10000, 20000, 50000, 100000]); ax.set_yticklabels(["500", "1,000", "2,000", "5,000", "10,000", "20,000", "50,000", "100,000"]); ax.minorticks_off()
ax.set_title("Figure 4a. GDP per capita of 141 countries, 1950-2022 (my six countries highlighted)"); ax.grid(alpha=0.2)
save(fig, "fig4a_world_trajectories.svg")

# Doubling year: first year GDPpc >= 2 x its 1950 value
dbl = {}
for cc in MY:
    hit = panel.index[panel[cc] >= 2 * panel.loc[1950, cc]]
    dbl[cc] = int(hit[0]) if len(hit) else None
dbl_df = pd.DataFrame({"country": [NAMES[c] for c in MY], "doubling_year": [dbl[c] for c in MY],
                       "gdppc_1950": [panel.loc[1950, c] for c in MY], "gdppc_2022": [panel.loc[2022, c] for c in MY]}, index=MY).round(1)
dbl_df.to_csv(RES / "q4_doubling_years.csv"); print(dbl_df)

# Fig 4b: event time, index = 100 at t = 0, t = -10 ... +25 (or the last available year)
fig, ax = plt.subplots(figsize=(9, 6))
for cc in MY:
    t0 = dbl[cc]
    years = [y for y in range(t0 - 10, t0 + 26) if 1950 <= y <= 2022]   # stay inside the data
    ind = 100 * panel.loc[years, cc] / panel.loc[t0, cc]
    ax.plot([y - t0 for y in years], ind.values, color=COL[cc], lw=2.2, label=f"{NAMES[cc]} (t=0: {t0})")
ax.axvline(0, color="grey", ls="--", lw=0.8); ax.axhline(100, color="grey", ls="--", lw=0.8)
ax.set_xlabel("Years relative to doubling year (t = 0)"); ax.set_ylabel("GDP per capita index (t = 0 equals 100)")
ax.set_title("Figure 4b. Event time around the first doubling of 1950 GDP per capita"); ax.legend(frameon=False, fontsize=9); ax.grid(alpha=0.25)
save(fig, "fig4b_event_time_doubling.svg")

# Fig 4c: sigma convergence = std. dev. of log GDPpc across countries, each year (sample std, n-1)
sd6 = lnp[MY].std(axis=1, ddof=1); sd141 = lnp.std(axis=1, ddof=1)
sd6_pop = lnp[MY].std(axis=1, ddof=0); sd141_pop = lnp.std(axis=1, ddof=0)
sig = pd.DataFrame({"sd_six": sd6, "sd_141": sd141, "sd_six_ddof0": sd6_pop, "sd_141_ddof0": sd141_pop}).round(4)
sig.to_csv(RES / "q4_sigma_convergence.csv")
print(sig.loc[[1950, 2022]]); print("min/max sd6 year:", sd6.idxmin(), sd6.min().round(2), sd6.idxmax(), sd6.max().round(2))
fig, ax = plt.subplots(figsize=(9, 5.5))
ax.plot(sd6.index, sd6, color="#e63946", lw=2.4, label="My six countries")
ax.plot(sd141.index, sd141, color="black", lw=2.4, label="All 141 countries")
ax.set_xlabel("Year"); ax.set_ylabel("Standard deviation of log GDP per capita")
ax.set_title("Figure 4c. Sigma convergence, 1950-2022"); ax.legend(frameon=False); ax.grid(alpha=0.25)
save(fig, "fig4c_sigma_convergence.svg")

# %% ---------------------------------------------------------------- Key answers
ans = {
 "n_countries_Q1_Q2": len(cs), "n_countries_Q3_Q4": panel.shape[1],
 "UK_rank_I1": int(R.loc["GBR", "I1"]), "UK_rank_I2": int(R.loc["GBR", "I2"]), "UK_rank_I3": int(R.loc["GBR", "I3"]),
 "least_correlated_indicator": mean_abs.index[0],
 "UK_base_year": BASE_YEAR, "UK_avg_annual_growth_pct": float(round(growth, 2)),
 "UK_doubling_year": dbl["GBR"],
 "sd_six_1950": float(round(sd6.loc[1950], 2)), "sd_six_2022": float(round(sd6.loc[2022], 2)),
 "sd_141_1950": float(round(sd141.loc[1950], 2)), "sd_141_2022": float(round(sd141.loc[2022], 2)),
}
pd.Series(ans).to_csv(RES / "key_answers.csv", header=["value"]); print(ans)
print("Figures:", sorted(os.listdir(FIG)))

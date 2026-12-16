# ECO346 Assignment 2 (Fall 2026): Data Visualization Techniques for Economists

**COMSATS University Islamabad, Lahore Campus** | Registration No: **FA24-BED-091** | Section **A** | Language: **Python** (Google Colab / Jupyter)

**My countries:** United Kingdom (GBR, focus), Zimbabwe (ZWE), Qatar (QAT), China (CHN), Ireland (IRL), and Pakistan (PAK, common benchmark).

**Data (read directly from the course repository, no local copies):** `wdi_multi.csv`, `countries.csv`, `mpd2023.csv`.
**Sample checks (done in the code with `assert`):** 137 countries in the cross-section (Q1-Q2) and 141 countries in the panel (Q3-Q4). All six of my countries are in both samples.

## Summary of key results
| Item | Result |
|---|---|
| UK world rank under I1 / I2 / I3 | **20 / 20 / 18** |
| Least correlated indicator | **lfp_female** (women's labour force participation, mean absolute Spearman rho = 0.04) |
| UK base year (Fig. 3c) | **1950** |
| UK average annual growth, 1950-2022 | **1.73%** |
| UK doubling year | **1985** |
| Std. dev. of log GDP per capita, six countries, 1950 / 2022 | **1.64 / 1.64** |
| Std. dev. of log GDP per capita, all 141 countries, 1950 / 2022 | 0.94 / 1.27 |

## Repository structure
```
ECO346-A2-FA24-BED-091/
├── code/assignment.py        # full solution, organised by question
├── code/check_results.py     # independent re-calculation of the key answers
├── ECO346-A2-FA24-BED-091.ipynb   # same code as a Google Colab notebook
├── figures/                  # the seven SVG figures
├── results/                  # calculated tables (CSV) and console output
├── requirements.txt
└── README.md
```
**How to run:** open the notebook in Google Colab and choose *Runtime > Run all* (or run `python code/assignment.py`). It needs pandas, numpy, matplotlib, scipy and statsmodels. Figures are saved to `figures/` and tables to `results/`. `python code/check_results.py` re-checks the key answers (output saved in `results/verification_output.txt`).

---
## Question 1: Ranking the world three ways
**What I did.** I took each country's latest value from 2019-2024 on the eight indicators (137 complete countries). I scored six indicators with the fixed goalposts (GDP in logs, under-5 mortality reversed, scores cut at 0 and 1). I1 is the arithmetic mean of the first five scores, I2 is the geometric mean of the same five, and I3 is the arithmetic mean of all six. Rank 1 is the highest. Full table for all 137 countries: `results/q1_scores_indices_ranks_all137.csv`.

| Country | Rank I1 | Rank I2 | Rank I3 |
|---|---|---|---|
| United Kingdom | 20 | 20 | 18 |
| Zimbabwe | 128 | 127 | 125 |
| Qatar | 44 | 52 | 39 |
| China | 43 | 39 | 36 |
| Ireland | 13 | 16 | 14 |
| Pakistan | 116 | 117 | 128 |

**World ranks of the focus country (United Kingdom): I1 = 20, I2 = 20, I3 = 18.**

![Figure 1](figures/fig1_ranking_slopegraph.svg)

**Answer (119 words).** Changing the indicators moved my countries more than changing the formula. The average rank change was 5.0 places for I1 to I3 but only 2.8 places for I1 to I2. Pakistan fell 12 places (116 to 128) when women's labour force participation was added, because its score there is only 0.24. Qatar fell 8 places under the geometric mean because its tertiary score (0.43) is low. The first five indicators are strongly correlated (rho about 0.7 to 0.9), so countries good on one are usually good on all, and the type of mean matters little. Women's participation is almost uncorrelated with them, so it adds new information. Caveat: a league table shows order, not the size of the gaps.

---
## Question 2: How the indicators move together, and where my countries break the pattern
**What I did.** I calculated Spearman rank correlations among the eight indicators (GDP in logs) for the 137 countries. Figure 2a reorders the indicators with hierarchical clustering (distance = 1 - correlation) and uses a red-blue diverging palette centred on zero. Figure 2b uses small multiples with one panel per country, showing the six goalpost scores and the world median.

![Figure 2a](figures/fig2a_correlation_heatmap.svg)
![Figure 2b](figures/fig2b_country_profiles.svg)

**Least correlated indicator: women's labour force participation (`lfp_female`)**, mean absolute Spearman correlation 0.04.

**Answer (128 words).** (i) Women's labour force participation is the least correlated indicator: its average absolute correlation with the other seven is only 0.04. So it does not measure the same thing as income or health. Adding it to an index brings in a different dimension, and it can reorder countries for reasons unrelated to development, as it did for Pakistan. (ii) Qatar departs from the pattern. Its GDP score is the top (1.00), but its tertiary enrollment score is only 0.43, below the world median of 0.54, even though GDP and tertiary enrollment have a correlation of 0.76. (iii) I chose small multiples. They make each country's own shape easy to see against the world median. They make direct comparison between countries harder, because the bars sit in separate panels.

---
## Question 3: One country, four views (United Kingdom, 1950-2022)
**What I did.** Figure 3 shows UK GDP per capita as (a) a linear level, (b) a log-axis level, (c) an index with 1950 = 100, and (d) log GDP per capita with a centred 5-year moving average and an HP trend with lambda = 100.

![Figure 3](figures/fig3_uk_four_views.svg)

- **Base year:** 1950 (index = 100)
- **Average annual growth of GDP per capita, 1950-2022** = 100 x (ln y2022 - ln y1950) / 72 = **1.73%** (y1950 = 11,061; y2022 = 38,407, in 2011 US$)

**Answer (156 words).** (i) Panel (b), the log axis, gives the truer picture. A straight line on a log axis means a constant growth rate, while panel (a) makes growth look like it is speeding up. Panel (b) shows the slope became flatter: growth was about 2.39% a year in 1950-73 but only about 0.28% a year in 2007-22. (ii) I chose 1950 because it is the first year, so the index shows total growth since then: 2022 is 347, about 3.5 times the 1950 level. A base year of 2019 would make 2022 look like a fall (98), and 1973 would give 200. The shape stays the same but the story changes. (iii) The moving average dips slightly in 2019 and is flat in 2020 because the 2020 fall enters its window, and it has no values for 2021-22. The HP trend keeps rising smoothly to 2022, since it uses all years, but its end-point is less reliable.

---
## Question 4: My countries among the world's trajectories
**What I did.** Figure 4a plots all 141 countries on a log axis with my six highlighted. Figure 4b finds each country's doubling year (first year with GDP per capita at least twice its 1950 value), sets it to t = 0 and plots an index (100 at t = 0) from t = -10 to t = +25, or to 2022 if the data end earlier. Figure 4c plots the standard deviation of log GDP per capita each year for my six countries and for all 141.

![Figure 4a](figures/fig4a_world_trajectories.svg)
![Figure 4b](figures/fig4b_event_time_doubling.svg)
![Figure 4c](figures/fig4c_sigma_convergence.svg)

| Country | Doubling year | GDPpc 1950 | GDPpc 2022 |
|---|---|---|---|
| United Kingdom | 1985 | 11061.0 | 38406.5 |
| Zimbabwe | 1972 | 1117.0 | 1703.5 |
| Qatar | 2007 | 48436.0 | 149171.1 |
| China | 1978 | 799.0 | 19238.2 |
| Ireland | 1974 | 5504.0 | 60257.1 |
| Pakistan | 1983 | 1025.0 | 5531.7 |

- **Focus country (United Kingdom) doubling year: 1985.**
- Qatar doubled in 2007, so its line ends at t = +15 (2022), the last available year.
- **Std. dev. of log GDP per capita, six countries:** 1950 = **1.64**, 2022 = **1.64**. All 141 countries: 1950 = 0.94, 2022 = 1.27.
- The standard deviation uses the sample formula (n - 1). The population formula (n) gives 1.49 for the six countries in both years.

**Answer (144 words).** (i) My six countries did not converge overall. The standard deviation of log GDP per capita was 1.64 in 1950 and 1.64 in 2022. It fell to 1.08 in 1986, mainly because Qatar's income dropped a lot, but then rose to about 1.70 in 2008 as Ireland, China and Qatar pulled away from Zimbabwe and Pakistan. The world as a whole diverged: its standard deviation rose from 0.94 to 1.27. (ii) Figure 4b lines countries up at the same event, so growth after doubling is easy to compare. China and Ireland passed 300 within 25 years, but Zimbabwe stayed near 100. Figure 4a hides this because the countries doubled in different years. (iii) Six countries are not a random sample. Qatar and Zimbabwe sit at opposite ends, and one country can move the result a lot, so this cannot be generalised to the world.

# COVID-19 Global Impact Analysis

Analyzes the global impact of COVID-19 by merging three public sources: Johns Hopkins case and death time series, Our World in Data vaccinations, and the Oxford Government Response Tracker (policy stringency). Covers time series analysis, multi-source data merging and public health insights.

![Cases by country over time](visualization/cases_by_country_over_time.png)

## Key findings

Full write-up in [SUMMARY.md](SUMMARY.md).

- Deaths per 100k follow case surges with a lag of about 2–4 weeks.
- Countries with higher vaccination rates per capita generally show lower deaths per 100k in later periods.
- Stronger, earlier policy responses tend to precede falling case rates, with diminishing returns at very high stringency.

## Data sources

- [Johns Hopkins CSSE COVID-19 time series](https://github.com/CSSEGISandData/COVID-19)
- [Our World in Data](https://ourworldindata.org/coronavirus) (vaccinations)
- [Oxford COVID-19 Government Response Tracker](https://github.com/OxCGRT/covid-policy-tracker)

`covid_analysis.py` downloads the source CSVs itself.

## How to run

```bash
git clone https://github.com/MoAJ-ML/covid19-global-impact-analysis.git
cd covid19-global-impact-analysis
pip install -r requirements.txt
python covid_analysis.py
```

## Outputs

Saved in `visualization/`:

- `cases_by_country_over_time.png`: cases and deaths over time for the most affected countries
- `deaths_vs_vaccination.png`: deaths per 100k vs vaccination rates
- `policy_vs_outcomes.png`: policy stringency vs outcomes
- `heatmap_correlation.png`: correlation matrix

## Project structure

```
.
├── covid_analysis.py   # download, merge, analyze, plot
├── SUMMARY.md          # key insights
├── requirements.txt
└── visualization/      # output charts
```

# Global Conflict Risk & Casualty Forecasting

A Streamlit decision-support dashboard that maps armed-conflict clusters, estimates conflict-related deaths for a country-year, compares input scenarios, and benchmarks Pandas against Apache Spark.

↗ [Live Demo](https://global-conflict-risks.streamlit.app/) · [Source Code](https://github.com/haninhammoud01/prediksi-konflik-app)

```
> Course       : Big Data Analysis
> Program      : Informatics Engineering
> Project type : Final project
> Application  : Streamlit
> Status       : Deployed
```

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20Application-FF4B4B?logo=streamlit&logoColor=white)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B)](https://prediksi-konflik-app-3m3pxy5qzjitqupgcyh5vb.streamlit.app/)

## Screenshots

**Conflict map and clusters**

![Conflict map and clusters](docs/map.png)

**Casualty estimation**

![Casualty estimation](docs/prediction.png)

**Scenario analysis**

![Scenario analysis](docs/scenarios.png)

**Pandas vs Apache Spark benchmark**

![Benchmark](docs/benchmark.png)

## Features

1. Conflict Map and DBSCAN Clusters
2. Casualty Estimation and Risk Tier
3. Comparative Scenario Analysis
4. Pandas vs Apache Spark Benchmark

## Data and Method

- **Data:** UCDP Georeferenced Event Dataset v26.1 (417,968 events, 1989-2025) and World Bank indicators (GDP per capita, unemployment, inflation).
- **Model:** Random Forest Regressor on `log1p(total_deaths)`, trained on years before 2020 and tested on 2020 onward. R² 0.7540 (log scale), MAE 2,395.35 deaths, median error 59.79 deaths. A previous-year baseline has a lower MAE (2,213.81), so treat large-conflict estimates with caution.
- **Clustering:** DBSCAN (haversine, eps 100 km, minimum 500 events) on 0.1 degree grid cells, chosen over K-Means after comparison.
- **Benchmark:** four identical operations on both engines at 1x, 5x and 10x data size, run on Google Colab.

The estimates are statistical outputs learned from historical data. They are not predictions that a conflict will occur or escalate.

## Tech Stack

Python · Streamlit · Pandas · NumPy · Scikit-learn · Plotly · Apache Spark (benchmark only)

## Getting Started

```bash
git clone https://github.com/haninhammoud01/prediksi-konflik-app.git
cd prediksi-konflik-app
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Optional scripts (the raw UCDP file is not stored in this repository):

```bash
python train_model.py --save                            # retrain the model
python build_geo_data.py --ged GEDEvent_v26_1.csv       # rebuild map and cluster tables
python benchmark_spark.py --data ged_slim.csv --out data  # needs Java 17+ and pyspark, psutil
```

## Contributors

| Name | Student ID | GitHub |
|---|---|---|
| TBD | TBD | [@chakko-183](https://github.com/chakko-183) |
| TBD | TBD | [@haninhammoud01](https://github.com/haninhammoud01) |
| TBD | TBD | TBD |

## Data Credits

Sundberg, R., & Melander, E. (2013). Introducing the UCDP Georeferenced Event Dataset. *Journal of Peace Research, 50*(4), 523-532. Economic indicators from the World Bank.

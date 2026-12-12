# Docket

**Predicting resolution times and finding complaint hotspots in NYC 311 data.**

Docket analyzes NYC 311 service requests to answer practical questions
a city service team would ask: How long will this complaint take to
resolve? Where are problems concentrated? Which open issues deserve
attention first?

> **Status:** Under active development. Results will be added as each module is completed.

## Modules

| Module                     | Goal                                      | Status  |
| -------------------------- | ----------------------------------------- | ------- |
| Data pipeline and EDA      | Reproducible download, cleaning, analysis | Planned |
| Resolution-time prediction | Regression with chronological split       | Planned |
| Hotspot detection          | DBSCAN clustering on coordinates          | Planned |
| Complaint classification   | Predict agency or grouped category        | Planned |
| Prioritization             | Transparent, explainable scoring          | Planned |
| Duplicate detection        | Location, time and category similarity    | Planned |
| API and dashboard          | FastAPI backend, React frontend           | Planned |

## Data

[NYC 311 Service Requests (2020 to Present)](https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2020-to-Present/erm2-nwe9)
from NYC Open Data. A 2024 sample is used for development. Data is not
committed to this repo.

## Findings so far

- Illegal Parking and Residential Noise are the most common complaints in the sample.
- Resolution time is heavily skewed: the median is 7.3 hours, the mean is 323 hours.
- Agency is a strong signal: NYPD closes in minutes, TLC takes about 1,800 hours (median).

![Top complaint types](reports/figures/top_complaint_types.png)
![Resolution by agency](reports/figures/resolution_by_agency.png)
![Resolution distribution](reports/figures/resolution_distribution.png)

![Interactive hotspot map (screenshot)](reports/figures/hotspots_map.png)

## Getting started

    git clone https://github.com/Shivansh0072/Docket.git
    cd Docket
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    python src/data/download.py

## Project structure

    data/         raw and processed data (not committed)
    notebooks/    EDA and experiments
    src/          data pipeline and model code
    api/          FastAPI backend (later)
    reports/      figures and evaluation results

## Design notes

- Only information available at complaint creation is used as model
  input, to avoid data leakage.
- Models are evaluated on a chronological split, not a random one.
- Open complaints are excluded from resolution-time training.

## Limitations

Data is a sample of about 560 requests per day for 2024 (205k rows), not the full dataset.

## Author

Shivansh Sharma, [LinkedIn](https://linkedin.com/in/your-profile)

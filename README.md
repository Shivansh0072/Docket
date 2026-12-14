# Docket

Machine learning on NYC 311 service requests: predicting how long a complaint
takes to close, finding where complaints cluster, classifying them by type,
ranking open complaints and flagging likely duplicate reports.

The project uses real public data, so it deals with sampling, messy timestamps,
leakage and honest evaluation. Every model is compared against a simple
baseline, and the limits of each result are stated next to it.

> **Status:** all modelling work, the API and the dashboard are complete.

> **Live demo:** https://docket-311.streamlit.app
> (the free host puts the app to sleep after inactivity, so the first load can
> take up to a minute)
> Remaining: deployment, an architecture diagram and a demo video.

![Python](https://img.shields.io/badge/python-3.11-blue)
![License](https://img.shields.io/badge/license-MIT-green)

## Contents

- [Key results](#key-results)
- [Architecture](#architecture)
- [Progress](#progress)
- [Data](#data)
- [Exploratory analysis](#exploratory-analysis)
- [Resolution-time prediction](#resolution-time-prediction)
- [Hotspot detection](#hotspot-detection)
- [Complaint classification](#complaint-classification)
- [Prioritization](#prioritization)
- [Duplicate detection](#duplicate-detection)
- [API](#api)
- [Dashboard](#dashboard)
- [Remaining work](#remaining-work)
- [Tech stack](#tech-stack)
- [Running the project](#running-the-project)
- [Repository layout](#repository-layout)
- [Design decisions](#design-decisions)
- [Limitations](#limitations)

## Key results

| Module                     | Method                                  | Result                                                 |
| -------------------------- | --------------------------------------- | ------------------------------------------------------ |
| Resolution-time prediction | LightGBM on log(1 + hours)              | 8% lower MAE than the baseline on unseen months        |
| Hotspot detection          | DBSCAN (haversine), 150 m, 25 points    | 122 clusters; about 51% persist across half-years      |
| Complaint classification   | LightGBM, grouped categories            | Macro F1 0.743 on the test months                      |
| Prioritization             | Weighted score with explanations        | Top 100 keeps 96% of members under ±20% weight changes |
| Duplicate detection        | Distance, time and attribute similarity | About 0.92 precision at a 0.85 cutoff (rule-labelled)  |
| API and dashboard          | FastAPI, Streamlit, pytest              | 4 endpoints, 6 passing tests, 4-tab dashboard          |

## Architecture

```mermaid
flowchart LR
    A[NYC Open Data API] -->|download.py| B[Raw sample<br/>Parquet]
    B -->|clean.py| C[Clean data<br/>Parquet]
    C --> D[Notebooks 01-06<br/>EDA and experiments]
    D --> E[Model files<br/>resolution and classifier]
    D --> F[Result files<br/>top100_priority.csv]
    E --> G[FastAPI service]
    F --> G
    E --> H[Streamlit dashboard]
    F --> H
    C --> H
    G --> I[Swagger docs<br/>and tests]
```

Data flows from the public API through cleaning into the notebooks. The
notebooks save the trained models and result tables, which the API and the
dashboard both read.

## Progress

| Part                       | Goal                                         | Status |
| -------------------------- | -------------------------------------------- | ------ |
| Data pipeline and EDA      | Reproducible download, cleaning and analysis | Done   |
| Resolution-time prediction | Regression with a chronological split        | Done   |
| Hotspot detection          | DBSCAN clustering of complaint coordinates   | Done   |
| Complaint classification   | Predict a grouped complaint category         | Done   |
| Prioritization             | Transparent, explainable scoring             | Done   |
| Duplicate detection        | Location, time and category similarity       | Done   |
| API                        | FastAPI service serving the models           | Done   |
| Dashboard                  | Streamlit app with map, predictor, rankings  | Done   |

## Data

**Source:** [NYC 311 Service Requests, 2020 to present](https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2020-to-Present/erm2-nwe9)
(NYC Open Data).

**Sample used:** 2024, about 560 requests per day, 204,960 rows. The rows are
spread across every day of the year. My first download took the lowest IDs of
each month, which only covered the first few days, so I replaced it with
per-day sampling.

**Fields used:** complaint type, descriptor, agency, status, borough, ZIP,
location type, latitude, longitude, created and closed timestamps.

The dataset has no free-text complaint description, only structured fields.
That limits which tasks are worth modelling, and it is why the classification
task below is framed the way it is.

**Cleaning** (`src/data/clean.py`)

- Dates and coordinates converted from text to proper types.
- Duplicate IDs removed (none found).
- 66 rows had a closing time earlier than the creation time. Their durations
  are set to missing rather than dropping the rows.
- No coordinates fell outside the NYC bounding box.
- Missing descriptor, location type and ZIP are filled with "Unknown".
- Hour, weekday and month are derived from the creation time.
- 201,085 rows are usable for resolution-time training (closed, valid duration).

Raw and processed data are not committed. `src/data/download.py` rebuilds them.
A processed copy of the sample (`deploy/clean.parquet`) and the trained model
files are committed in `deploy/` only so that the live demo can run.

## Exploratory analysis

Notebook: `notebooks/01_eda.ipynb`

- The most frequent complaints are Illegal Parking (29,445 rows) and
  Residential Noise (23,017). The distribution is very uneven, so classification
  is scored with macro F1 instead of accuracy.
- About 99% of complaints are closed, so there is plenty of data to learn
  resolution time from.
- Resolution time is heavily skewed: median 7.3 hours, mean 322.7 hours,
  75th percentile 84.3 hours, maximum over 24,000 hours.
- Agency is a strong signal. NYPD and DHS close complaints within hours, while
  the median for TLC is about 1,800 hours.
- The log-scale distribution has two humps: quick closures (minutes to hours)
  and slower ones (days). Two different kinds of complaint are mixed together.

![Top complaint types](reports/figures/top_complaint_types.png)
![Median resolution time by agency](reports/figures/resolution_by_agency.png)
![Resolution time distribution (log scale)](reports/figures/resolution_distribution.png)

## Resolution-time prediction

Notebook: `notebooks/02_resolution.ipynb`

**Goal:** estimate how many hours a complaint will take to close.

**Approach**

- Target: log(1 + hours), because of the skew.
- Inputs: only what is known at creation (agency, complaint type, descriptor,
  location type, borough, hour, weekday, month). Closing date and status are
  never used.
- Split by time: train January to September, validate October, test November
  and December.
- Baseline: the median resolution time for the complaint type.
- Models compared: Ridge regression, Random Forest, LightGBM.

**Validation results (October)**

| Model                    | MAE (hours) | Median AE (hours) | R² (log) |
| ------------------------ | ----------- | ----------------- | -------- |
| Baseline: median by type | 192.9       | 4.11              | 0.718    |
| Ridge                    | 189.5       | 4.09              | 0.767    |
| Random Forest            | 165.1       | 4.18              | 0.763    |
| LightGBM                 | 162.1       | 3.61              | 0.777    |

**Test results (November to December, used once)**

| Model                    | MAE (hours) | Median AE (hours) | R² (log) |
| ------------------------ | ----------- | ----------------- | -------- |
| Baseline: median by type | 250.4       | 8.74              | 0.645    |
| LightGBM                 | 230.8       | 8.05              | 0.708    |

**Takeaways**

- LightGBM beats a strong baseline on months it never saw, by about 8% on MAE
  and median error.
- Complaint type accounts for about 86% of feature importance and the
  descriptor for about 9%. Borough, hour and weekday contribute almost nothing.
- Error is higher on the test months than on October, which suggests the data
  drifts over time.

**Limitations**

- No complaint text, and no information about staffing or backlog.
- A small number of complaints that take months dominate the MAE, so the
  median error is reported alongside it.

![Feature importance](reports/figures/resolution_feature_importance.png)
![Predicted vs actual on the test set](reports/figures/resolution_pred_vs_actual.png)

## Hotspot detection

Notebook: `notebooks/03_hotspots.ipynb`

**Goal:** find places where one kind of complaint is concentrated.

**Approach**

- DBSCAN with haversine distance on Illegal Parking coordinates.
- Radius and minimum cluster size were chosen from a grid of settings,
  judged by noise share, cluster count and the size of the largest cluster.

**Parameter comparison**

| Radius | Min points | Clusters | Noise | Largest cluster |
| ------ | ---------- | -------- | ----- | --------------- |
| 100 m  | 25         | 75       | 85%   | 340             |
| 150 m  | 15         | 294      | 57%   | 887             |
| 150 m  | 25         | 122      | 74%   | 519             |
| 250 m  | 25         | 166      | 41%   | 1,918           |
| 400 m  | 10         | 69       | 3%    | 16,838          |

I used 150 m with at least 25 points. A stricter run (150 m, 40 points) gives
44 clusters and 85% noise, which is useful for showing only the top hotspots.

**Stability check:** clustering January to June and July to December
separately gave 45 and 30 hotspots. About 51% of the first-half hotspots have
a second-half hotspot within 300 m.

**Takeaways**

- At 400 m nearly all points merge into one cluster, so large radii say little.
- About half of the hotspots persist across the year. The rest may be
  genuine changes or an effect of halving the data.
- Settings depend on data density. Rodent complaints (about 2,400 rows) are too
  sparse in this sample to form clusters at 150 m.

**Limitations**

- Because the data is a sample, absolute counts per hotspot are lower than in
  the full dataset.
- Results are sensitive to radius and density settings.

![DBSCAN hotspots, Illegal Parking](reports/figures/hotspots_static.png)
![Interactive map (screenshot)](reports/figures/hotspots_map.png)

## Complaint classification

Notebook: `notebooks/04_classification.ipynb`

**Goal:** predict a grouped category (Housing, Parking, Noise, Sanitation,
Street and traffic, Other). I defined the groups by hand from complaint types.

**Why not predict the complaint type from the descriptor?** The descriptor
almost determines the type. That version scores a macro F1 of 1.0 and shows
nothing, so I kept it only as a sanity check. The real model uses location
type, borough, hour, weekday and month.

**Validation results (October)**

| Model               | Accuracy | Macro F1 |
| ------------------- | -------- | -------- |
| Majority class      | 0.221    | 0.060    |
| Logistic Regression | 0.762    | 0.720    |
| LightGBM            | 0.772    | 0.736    |

**Test results (November to December):** accuracy 0.803, macro F1 0.743.

| Group              | Precision | Recall | F1    |
| ------------------ | --------- | ------ | ----- |
| Housing            | 0.949     | 0.980  | 0.964 |
| Parking            | 0.825     | 0.892  | 0.857 |
| Noise              | 0.837     | 0.842  | 0.839 |
| Sanitation         | 0.557     | 0.815  | 0.662 |
| Other              | 0.857     | 0.441  | 0.582 |
| Street and traffic | 0.424     | 0.809  | 0.556 |

**Feature ablation (validation)**

| Features              | Accuracy | Macro F1 |
| --------------------- | -------- | -------- |
| All features          | 0.772    | 0.736    |
| Without location type | 0.355    | 0.282    |
| Location type only    | 0.756    | 0.726    |

**Takeaways**

- Almost all of the signal comes from location type. Without it, the model
  barely beats guessing.
- The model mostly learns how "where the problem is" relates to "what kind of
  problem it is". It is not finding hidden patterns in time or borough.
- Test performance is slightly higher than validation, so there is no sign of
  overfitting.

**Limitations**

- "Other" is a mixture of unrelated types. Only 44% of it is recovered, and 26%
  is mistaken for Street and traffic.
- Street and traffic has low precision (0.42), partly because class weights
  push the model toward small groups.
- The grouping was chosen by me, so scores depend on those choices.

![Confusion matrix](reports/figures/classification_confusion.png)

## Prioritization

Notebook: `notebooks/05_prioritization.ipynb`

**Goal:** rank open complaints and show why each one ranked where it did.

**Approach**

- Pool: the 2,222 complaints in the sample that are not closed. "Today" is
  set to 2024-12-31, the end of the sample.
- Score (0 to 100) = weighted sum of four factors, each scaled to 0-1 (capped at
  the 99th percentile): expected resolution time (from the resolution-time
  model), age, recurrence, and category impact.
- Recurrence: same-type complaints within 500 m in the previous 60 days,
  excluding the same day.
- Weights: duration 0.10, age 0.30, recurrence 0.30, impact 0.30.
- Impact values per complaint type are my own judgement, not learned from data.
- Each row carries the points contributed by every factor.

**Changes made after inspecting early results**

- Expected duration at equal weight ranked tree requests and food vendor
  complaints first, simply because they are slow by nature. I cut its weight
  to 0.10.
- Counting same-day neighbours let one incident reported many times inflate
  recurrence. They are now excluded.

**Sensitivity**

- Random ±20% weight changes: the top 100 keeps 96% of its members on
  average (minimum 81%).
- Large changes to a single factor alter the list more (top-100 overlap of
  0.55 to 0.74 for age, recurrence and impact).

**Limitations**

- Weights and impact values are assumptions. There are no labels saying which
  complaints were truly urgent, so the score is a decision aid, not a validated
  predictor.
- With about 560 requests per day, recurrence is low for most complaints.
- Repeat reports of one event still raise recurrence for some types
  (helicopter noise). The duplicate detection module flags such repeats, but
  its output is not yet fed back into the score.

![Top 10 open complaints](reports/figures/prioritization_top10.png)

## Duplicate detection

Notebook: `notebooks/06_duplicates.ipynb`

**Goal:** flag pairs of complaints that probably describe the same incident.
Pairs are suggested for human review, never merged automatically.

**Approach**

- Candidates: same complaint type, within 100 m, created within 24 hours.
- Similarity score (0 to 1): distance 0.4, time gap 0.3, same descriptor 0.2,
  same location type 0.1. The weights are my assumptions.
- The data has no text and no street address, so matching uses only
  structured fields.

**Evaluation**

I labelled 100 pairs, 25 from each score band. A pair counted as a
duplicate if it was within 50 m and 6 hours, with the same descriptor and
location type.

| Score band  | Pairs in data | Labelled | Duplicate share |
| ----------- | ------------- | -------- | --------------- |
| 0 to 0.5    | 1,719         | 25       | 0.00            |
| 0.5 to 0.7  | 4,931         | 25       | 0.00            |
| 0.7 to 0.85 | 79,456        | 25       | 0.00            |
| 0.85 to 1.0 | 382,477       | 25       | 0.92            |

A cutoff of 0.85 gives about 0.92 precision (25 pairs, so the real value
could be roughly 0.75 to 0.98).

**Findings**

- 468,583 candidate pairs, 94% of them Noise - Residential. Many flats in
  a building share one coordinate, so every pair inside a building matches.

**Limitations**

- The labelling rule uses the same features as the score, so the precision
  shows agreement with the rule, not with real duplicates.
- Recall is not measured, because pairs outside the candidate rules were
  never reviewed.
- Same-building noise complaints cannot be separated from true repeats.
- The sample has about 560 requests per day, so many real duplicates are
  missing from it.

![Score distribution](reports/figures/duplicates_score_hist.png)

## API

Code: `api/main.py`. Tests: `tests/test_api.py`.

A FastAPI service that serves the trained models and the priority list.

| Endpoint                   | Purpose                                             |
| -------------------------- | --------------------------------------------------- |
| `GET /health`              | Check that the service is running                   |
| `POST /predict/resolution` | Expected hours to close for a new complaint         |
| `POST /predict/category`   | Predicted group with class probabilities            |
| `GET /priority/top`        | Top-ranked open complaints, optional borough filter |

- Inputs are validated, and a missing field returns a 422 error.
- Values not seen in training are listed in an `unseen_values` field instead
  of causing an error.
- Each response carries a short note on the model's limits.

Model files are created by the notebooks and are not committed, so run
`02_resolution.ipynb` and `04_classification.ipynb` first. Then:

```bash
uvicorn api.main:app --reload
python -m pytest tests -v
```

Interactive docs are at `http://127.0.0.1:8000/docs`.

![API docs](reports/figures/api_docs.png)
![Category prediction response](reports/figures/api_response.png)

## Dashboard

Code: `dashboard/app.py`

A Streamlit app with four tabs:

- **Overview:** complaint counts, median resolution time, most common types
  and resolution time by agency.
- **Hotspots:** DBSCAN on any of the 15 most common complaint types, with
  sliders for radius and minimum size.
- **Predictor:** expected time to close and group probabilities for a new
  complaint.
- **Priority list:** ranked open complaints and the points each factor added.

```bash
streamlit run dashboard/app.py
```

It uses the same model files as the API, so the notebooks must be run first.

![Hotspots tab](reports/figures/dashboard_hotspots.png)
![Predictor tab](reports/figures/dashboard_predictor.png)

## Remaining work

- Deploy the dashboard to a public host.
- Add an architecture diagram.
- Record a short demo video.
- Add unit tests for the data pipeline (the API already has tests).

## Tech stack

| Area          | Tools                                |
| ------------- | ------------------------------------ |
| Language      | Python 3.11                          |
| Data          | pandas, NumPy, PyArrow (Parquet)     |
| Modelling     | scikit-learn, LightGBM               |
| Geospatial    | DBSCAN, BallTree (haversine), folium |
| Visualisation | matplotlib, seaborn                  |
| API and app   | FastAPI, Streamlit, pytest           |

## Running the project

```bash
git clone https://github.com/Shivansh0072/Docket.git
cd Docket
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/data/download.py
python src/data/clean.py
```

The download script can use a free NYC Open Data app token. Save it in a `.env`
file as `NYC_APP_TOKEN=your_token`. It works without one, but requests are
slower and time out more often.

Then run the notebooks in `notebooks/` in numerical order. They create the
model files in `models/` that the API and dashboard need. After that:

```bash
uvicorn api.main:app --reload        # API
streamlit run dashboard/app.py       # dashboard
python -m pytest tests -v            # tests
```

## Repository layout

```
data/          raw and processed data (not committed)
notebooks/     01_eda, 02_resolution, 03_hotspots,
               04_classification, 05_prioritization, 06_duplicates
src/data/      download and cleaning scripts
api/           FastAPI service
dashboard/     Streamlit app
tests/         API tests
reports/       figures and result tables
docs/          original project requirements
```

## Design decisions

- Models only use information available when a complaint is created.
- Evaluation uses a chronological split, not a random one.
- Complaints without a valid closing time are excluded from resolution training.
- Every model is compared against a simple baseline.
- Test sets are used once, after model choices are made on validation data.
- Scores that depend on assumptions (weights, impact values) are labelled as
  assumptions and tested for sensitivity.

## Limitations

- The data is a 2024 sample of about 560 requests per day, not the full dataset.
- There is no complaint text, so models depend on structured fields.
- Results describe NYC in 2024 and may not carry over to other years or cities.
- Several evaluations rest on assumptions I made (groupings, weights, duplicate
  labels), which are stated in each section.

## License

MIT. See [LICENSE](LICENSE).

## Author

Shivansh Sharma

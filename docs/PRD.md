# PRODUCT REQUIREMENTS DOCUMENT (PRD)

# CivicSignal

### ML-Powered Civic Complaint Intelligence & Prioritization Platform

**Version:** 1.0  
**Document Status:** Initial Development Specification  
**Project Category:** Machine Learning | NLP | Data Science | Full-Stack Development  
**Primary Dataset:** NYC 311 Service Requests  
**Development Approach:** Data-driven, modular and ML-first

---

# 1. Executive Summary

CivicSignal is a machine-learning-powered civic intelligence platform designed to analyze public service complaints, identify recurring infrastructure problems, detect potentially duplicate reports, predict complaint resolution times, and assist in prioritizing civic issues.

Municipal authorities receive large volumes of complaints concerning public infrastructure and essential services. These complaints may include road damage, garbage accumulation, water supply interruptions, drainage problems, broken streetlights and other public service issues.

Managing these complaints efficiently becomes challenging when information is scattered across departments, similar complaints are repeatedly submitted, and authorities lack sufficient analytical insights into recurring problems.

CivicSignal aims to address these challenges by transforming historical civic complaint records into actionable intelligence through machine learning, natural language processing, statistical analysis and geospatial clustering.

The platform will initially use publicly available NYC 311 Service Requests data to develop and evaluate its machine learning modules.

The final product will consist of an ML processing pipeline, a backend API, a database and an interactive analytics dashboard.

# 2. Problem Statement

Existing civic complaint management systems primarily focus on complaint registration, assignment and status tracking.

However, large-scale complaint datasets contain valuable information that can be used to identify patterns and improve decision-making.

Several important challenges remain:

1. Complaint classification: Different types of complaints must be correctly categorized and assigned to appropriate departments.
2. Duplicate reporting: Multiple citizens may report the same underlying problem independently.
3. Recurring infrastructure problems: Authorities may struggle to identify areas experiencing repeated civic issues.
4. Resolution-time uncertainty: Historical records contain information that can help estimate how long different categories of complaints may take to resolve.
5. Complaint prioritization: Authorities need a consistent way to identify complaints that may require earlier attention.
6. Departmental workload: Understanding complaint volumes and resolution performance across departments can improve resource planning.

CivicSignal will use machine learning and historical data analysis to address these challenges.

# 3. Product Vision

To develop an intelligent civic analytics platform that converts large-scale public complaint datasets into meaningful insights, helping authorities identify recurring problems, understand service performance and make more informed decisions.

## 3.1 Product Objectives

- Automate the classification of civic complaints.
- Identify potentially duplicate complaint records.
- Discover geographical concentrations of recurring civic problems.
- Estimate complaint resolution times.
- Develop transparent complaint prioritization scores.
- Provide actionable visual insights through an interactive dashboard.
- Build a modular ML architecture that can incorporate additional public datasets in the future.

## 3.2 Target Users

**Primary users**

- Municipal administrators.
- Civic service departments.
- Public infrastructure management teams.
- Urban planning and analytics teams.

**Secondary users**

- Researchers studying urban infrastructure.
- Data scientists.
- Students and developers working with civic datasets.
- Citizens interested in public service performance.

The initial prototype is an analytical and decision-support system, not an officially integrated municipal complaint portal.

# 4. Scope of the Product

## 4.1 In-Scope Features

The initial product will contain five major intelligence modules.

1. Complaint classification.
2. Duplicate complaint detection.
3. Civic hotspot detection.
4. Resolution-time prediction.
5. Complaint prioritization.

It will also include:

- Data preprocessing pipeline.
- Historical complaint analytics.
- Backend APIs.
- Database integration.
- Interactive dashboard.
- Model evaluation and reporting.

## 4.2 Out-of-Scope Features

The initial version will not include:

- Real-time GPS tracking.
- Physical sensors or IoT devices.
- Automatic dispatch of municipal personnel.
- Integration with private government databases.
- Autonomous decisions about emergency response.
- Direct communication with government departments.
- Guaranteed identification of the exact physical infrastructure defect.

These features may be considered in future versions if appropriate data and integrations become available.

# 5. Dataset Requirements

## 5.1 Primary Dataset

**NYC 311 Service Requests (2020–Present)**

Official source:

https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2020-to-Present/erm2-nwe9

This dataset contains historical service requests submitted through New York City's 311 system.

It provides information about complaint categories, responsible agencies, timestamps, geographical information and resolution status.

## 5.2 Required Dataset Attributes

| Attribute          | Description                       | Usage                        |
| ------------------ | --------------------------------- | ---------------------------- |
| Unique Key         | Complaint identifier              | Record identification        |
| Created Date       | Complaint creation timestamp      | Temporal analysis            |
| Closed Date        | Complaint closure timestamp       | Resolution prediction target |
| Problem            | Primary complaint category        | Classification               |
| Problem Detail     | Specific complaint category       | Detailed classification      |
| Agency             | Responsible department code       | Department analytics         |
| Agency Name        | Department name                   | Department analytics         |
| Status             | Current complaint status          | Status analysis              |
| Incident Zip       | Postal code                       | Geographical analysis        |
| Latitude           | Geographic latitude               | Spatial clustering           |
| Longitude          | Geographic longitude              | Spatial clustering           |
| Additional Details | Available descriptive information | Text analysis, where present |

Actual field availability and completeness must be verified during dataset exploration.

## 5.3 Dataset Preparation Strategy

The initial development dataset should contain approximately 100,000–200,000 records.

Recommended approach:

- Select a manageable period from 2023–2026.
- Inspect missing values and inconsistent records.
- Remove invalid timestamps and geographical coordinates.
- Standardize complaint categories.
- Identify incomplete records.
- Check for duplicate identifiers.
- Create separate datasets for individual ML experiments.

The entire 23-million-plus-record dataset is not required for initial development.

## 5.4 Important Data Limitation

The NYC 311 dataset primarily contains structured service-request information. It does not guarantee a full natural-language complaint description for every record.

Consequently:

- Initial classification will use structured complaint fields.
- Semantic duplicate detection will require suitable text fields or an additional compatible public dataset.
- If descriptive text is unavailable, duplicate detection will initially use category, location and time similarity.
- The project must clearly distinguish actual duplicate complaints from similar complaints occurring independently.

# 6. Functional Requirements and ML Modules

# MODULE 1: Complaint Classification Engine

### Objective

Automatically categorize incoming civic complaints into appropriate complaint categories using machine learning.

### Example

Input:

"There is garbage accumulating near a residential street."

Expected output:

- Category: Sanitation
- Subcategory: Garbage accumulation
- Predicted confidence: Model-dependent probability

### Functional Requirements

FR-01: The system shall accept structured complaint information and available text descriptions.

FR-02: The system shall preprocess the input data.

FR-03: The system shall predict the most likely complaint category.

FR-04: The system shall return a prediction confidence score.

FR-05: The system shall support multiple complaint categories.

### Proposed Algorithms

Baseline models:

- Logistic Regression.
- Multinomial Naive Bayes.
- Random Forest.

Advanced approaches:

- TF-IDF feature extraction.
- Sentence Transformers, if suitable text is available.
- Gradient boosting for structured features.

### Evaluation Metrics

- Accuracy.
- Precision.
- Recall.
- Macro F1-score.
- Confusion matrix.

### Expected Deliverable

A trained and evaluated classification model that can categorize civic complaint records.

# MODULE 2: Duplicate Complaint Detection

### Objective

Identify potentially duplicate complaints that may describe the same underlying civic issue.

### Example

Complaint A:
"Garbage has not been collected near the main road."

Complaint B:
"Trash is still lying outside the residential street."

The system should identify these as potentially similar reports if their location and reporting times also support that interpretation.

### Functional Requirements

FR-06: The system shall compare incoming complaints against relevant historical records.

FR-07: The system shall identify potential duplicate records.

FR-08: The system shall generate similarity scores.

FR-09: The system shall consider available geographical and temporal information.

FR-10: The system shall present possible matches for human review.

### Proposed Techniques

Initial approach:

- TF-IDF.
- Cosine similarity.
- Category matching.
- Location proximity.
- Time-window matching.

Advanced approach:

- Sentence Transformers.
- Semantic embeddings.
- Approximate nearest-neighbour search.

### Evaluation Metrics

- Precision.
- Recall.
- F1-score.
- Precision@K.

A manually reviewed subset of records will be required to establish reliable duplicate-detection evaluation labels.

### Expected Deliverable

A duplicate detection engine that identifies potentially related complaints without automatically merging them.

# MODULE 3: Civic Hotspot Detection

### Objective

Identify geographical areas experiencing repeated civic complaints.

### Example

Suppose multiple road damage complaints are reported within a particular geographical area.

The system should identify this area as a potential road-damage hotspot.

### Functional Requirements

FR-11: The system shall process complaint coordinates.

FR-12: The system shall group geographically concentrated complaints.

FR-13: The system shall identify recurring complaint categories within geographical clusters.

FR-14: The system shall generate geographical visualizations.

FR-15: The system shall support filtering by complaint category and time period.

### Proposed Algorithms

- DBSCAN.
- K-Means.
- Spatial aggregation.
- Geographical density analysis.

DBSCAN is a suitable initial algorithm because it can identify geographically dense clusters without requiring a predetermined number of clusters.

### Evaluation Metrics

- Silhouette score, where applicable.
- Cluster size distribution.
- Spatial density.
- Temporal consistency.
- Manual validation of selected hotspots.

### Expected Deliverable

An interactive geographical analytics module showing areas with concentrated or recurring complaints.

# MODULE 4: Resolution-Time Prediction

### Objective

Estimate the expected time required to resolve a civic complaint using historical complaint records.

### Example

Input:

- Complaint category: Streetlight.
- Responsible agency: Relevant department.
- Complaint registration time: Available timestamp.
- Historical workload indicators: Available features.

Output:

- Estimated resolution time: Model-generated estimate.
- Prediction uncertainty: Where supported by the model.

### Functional Requirements

FR-16: The system shall calculate historical resolution durations.

FR-17: The system shall identify appropriate input features.

FR-18: The system shall train regression models.

FR-19: The system shall estimate resolution duration for new eligible records.

FR-20: The system shall display prediction results and limitations.

### Target Variable

Resolution Duration:

Resolution Duration = Closed Date − Created Date

The resulting value will be represented in hours or days.

### Proposed Algorithms

Baseline:

- Linear Regression.
- Decision Tree Regressor.

Advanced:

- Random Forest Regressor.
- XGBoost Regressor.

### Evaluation Metrics

- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- R² Score.
- Prediction error distribution.

### Data Leakage Prevention

Only information available at complaint registration should be used as predictive input.

Closed Date, final status and future information must not be used as input features.

Open and unresolved complaints should not be assigned fabricated resolution durations.

### Expected Deliverable

A regression model capable of estimating likely complaint resolution durations based on historical patterns.

# MODULE 5: Complaint Prioritization Engine

### Objective

Develop an explainable scoring mechanism to help identify complaints that may deserve earlier attention.

### Proposed Inputs

- Complaint category.
- Historical recurrence.
- Geographical concentration.
- Complaint age.
- Available service-impact indicators.
- Historical department workload.
- Other validated indicators.

### Proposed Output

A priority score accompanied by the factors contributing to that score.

### Functional Requirements

FR-21: The system shall calculate a priority score.

FR-22: The system shall consider relevant historical and contextual information.

FR-23: The system shall provide an explanation for the generated score.

FR-24: The system shall allow filtering and sorting by priority.

FR-25: The system shall not automatically make emergency-response decisions.

### Initial Implementation

Use a transparent weighted scoring framework.

Example conceptual formula:

Priority Score =

w1(Category Impact) + w2(Complaint Age) + w3(Recurrence) + w4(Geographical Concentration)

Where each input is normalized and each weight is documented.

The weights will be established through a reasoned methodology and sensitivity testing, not selected arbitrarily.

A later version may investigate supervised ranking models if reliable historical priority labels become available.

### Expected Deliverable

An explainable complaint ranking system that supports human decision-making.

# 7. System Architecture

The proposed architecture follows a modular machine-learning pipeline.

### Layer 1: Data Acquisition

Responsibilities:

- Retrieve public datasets.
- Store raw records.
- Validate dataset structure.
- Track dataset versions.

### Layer 2: Data Processing

Responsibilities:

- Handle missing values.
- Standardize categories.
- Process timestamps.
- Validate geographical coordinates.
- Generate derived features.

### Layer 3: ML Processing

Contains five independent modules:

1. Classification Engine.
2. Duplicate Detection Engine.
3. Hotspot Detection Engine.
4. Resolution Prediction Engine.
5. Prioritization Engine.

### Layer 4: Backend Services

FastAPI will expose the trained models through REST APIs.

Responsibilities:

- Accept incoming requests.
- Validate input.
- Execute model inference.
- Return predictions.
- Manage historical records.
- Communicate with the database.

### Layer 5: Database

PostgreSQL will store:

- Complaint records.
- Prediction results.
- Model metadata.
- Department information.
- Analytical summaries.

### Layer 6: Frontend

React will provide an interactive user interface.

The dashboard will display:

- Complaint statistics.
- Classification results.
- Duplicate candidates.
- Geographical hotspots.
- Resolution predictions.
- Priority rankings.

# 8. Technology Stack

| Component            | Technology                           |
| -------------------- | ------------------------------------ |
| Programming Language | Python                               |
| Data Processing      | Pandas, NumPy                        |
| Data Visualization   | Matplotlib, Seaborn, Plotly          |
| ML Framework         | Scikit-learn                         |
| Advanced ML          | XGBoost                              |
| NLP                  | Sentence Transformers                |
| Geospatial Analysis  | GeoPandas, DBSCAN                    |
| Backend              | FastAPI                              |
| Database             | PostgreSQL                           |
| Frontend             | React                                |
| Maps                 | Leaflet or MapLibre                  |
| Version Control      | Git and GitHub                       |
| Experiment Tracking  | MLflow (optional)                    |
| Deployment           | Docker and a suitable cloud platform |

# 9. User Interface Requirements

The final dashboard will contain the following sections.

### 9.1 Overview Dashboard

Display:

- Total complaints.
- Resolved complaints.
- Pending complaints.
- Resolution statistics.
- Most frequently reported categories.
- Departmental workload.

### 9.2 Complaint Intelligence

Display:

- Complaint classification.
- Predicted category.
- Confidence score.
- Potential duplicate records.
- Similarity scores.

### 9.3 Geographical Analytics

Display:

- Complaint distribution map.
- Category-specific hotspots.
- Complaint concentration.
- Time-based geographical comparisons.

### 9.4 Prediction Centre

Display:

- Estimated resolution time.
- Model-generated prediction.
- Prediction uncertainty, where available.
- Relevant historical comparisons.

### 9.5 Priority Management

Display:

- Priority scores.
- Ranked complaints.
- Contributing factors.
- Filtering and sorting capabilities.

# 10. Non-Functional Requirements

### Performance

- The application should support efficient processing of the selected development dataset.
- Model inference should be reasonably responsive.
- Large dataset processing should use memory-efficient techniques.

### Reliability

- Invalid records should be handled safely.
- Failed predictions should return meaningful error messages.
- Model versions should be identifiable.

### Scalability

- Each ML module should operate independently.
- Additional datasets should be incorporable without redesigning the entire application.
- Backend services should support future expansion.

### Security

- API input validation.
- Secure database configuration.
- No unnecessary storage of personal information.
- Environment variables for credentials.
- Proper handling of uploaded data.

### Explainability

- Display relevant prediction confidence or uncertainty.
- Explain priority scores.
- Document model limitations.
- Avoid presenting predictions as guaranteed outcomes.

# 11. Data Science and Model Evaluation Strategy

The project must demonstrate actual model performance rather than simply displaying predictions.

Each ML module will have an independent experimental workflow.

### Classification

Compare:

- Logistic Regression.
- Naive Bayes.
- Random Forest.

Select the best-performing model using appropriate validation metrics, particularly macro F1-score for imbalanced classes.

### Duplicate Detection

Compare:

- TF-IDF similarity.
- Semantic similarity.
- Combined text, location and time-based similarity.

Use a manually validated test set.

### Hotspot Detection

Compare:

- DBSCAN.
- K-Means.
- Spatial aggregation.

Evaluate geographical coherence and stability over time.

### Resolution Prediction

Compare:

- Linear Regression.
- Random Forest.
- XGBoost.

Use chronological train/validation/test splitting.

### Prioritization

Evaluate:

- Score consistency.
- Sensitivity to weights.
- Agreement with independently defined review criteria.
- Usefulness in identifying potentially important recurring issues.

All models should have documented limitations and reproducible experiments.

# 12. Development Roadmap

The development process will be divided into six phases.

### Phase 1: Data Acquisition and Exploration

Tasks:

- Set up development environment.
- Download NYC 311 dataset.
- Understand dataset schema.
- Perform exploratory data analysis.
- Handle missing and invalid records.
- Generate visualizations.

Deliverable: Cleaned dataset and EDA notebook.

### Phase 2: Core Machine Learning

Tasks:

- Develop complaint classification.
- Develop duplicate detection.
- Implement geographical clustering.
- Develop resolution-time prediction.
- Implement prioritization logic.
- Compare model performance.

Deliverable: Five working intelligence modules, with documented evaluation.

### Phase 3: Backend Development

Tasks:

- Learn FastAPI.
- Build API endpoints.
- Integrate trained models.
- Implement database connectivity.
- Validate API responses.

Deliverable: Functional backend.

### Phase 4: Frontend Development

Tasks:

- Develop React interface.
- Create analytics dashboard.
- Implement interactive maps.
- Integrate backend APIs.
- Display model predictions.

Deliverable: Functional web application.

### Phase 5: Testing and Optimization

Tasks:

- Test individual ML modules.
- Test API endpoints.
- Check data consistency.
- Evaluate performance.
- Improve error handling.
- Document limitations.

Deliverable: Tested application.

### Phase 6: Deployment and Documentation

Tasks:

- Organize GitHub repository.
- Write technical documentation.
- Create architecture diagrams.
- Deploy the application.
- Prepare project demonstration.

Deliverable: Portfolio-ready CivicSignal project.

# 13. Project Success Criteria

CivicSignal will be considered successfully developed when:

1. The dataset is successfully processed through a reproducible pipeline.
2. The complaint classification model demonstrates measurable performance on unseen data.
3. The duplicate detection engine identifies candidate duplicates with evaluated precision and recall.
4. The hotspot detection module produces interpretable geographical clusters.
5. The resolution prediction model demonstrates measurable predictive performance.
6. The prioritization engine provides transparent and explainable scores.
7. The backend successfully serves the ML modules.
8. The frontend displays actual outputs from the backend.
9. The complete application is documented and accessible through a GitHub repository.
10. Model limitations, data limitations and evaluation results are clearly communicated.

No arbitrary accuracy target will be treated as proof of success without a suitable validation methodology.

# 14. Risks and Limitations

| Risk                           | Mitigation                                                    |
| ------------------------------ | ------------------------------------------------------------- |
| Missing dataset values         | Data validation and cleaning                                  |
| Class imbalance                | Appropriate sampling and evaluation                           |
| Lack of complaint descriptions | Structured-data fallback or supplementary dataset             |
| False duplicate detection      | Human review and conservative thresholds                      |
| Geographical inaccuracies      | Coordinate validation                                         |
| Data leakage                   | Chronological splitting and feature auditing                  |
| Biased historical records      | Document sampling and reporting limitations                   |
| Unreliable priority labels     | Explainable scoring rather than unsupported supervised labels |
| Large dataset size             | Sampling, Parquet and incremental processing                  |

# 15. Future Scope

Potential extensions include:

- Integrating additional municipal open datasets.
- Supporting multiple cities.
- Adding multilingual complaint classification.
- Introducing image-based infrastructure damage classification when suitable public image datasets are available.
- Developing temporal forecasting of civic complaint volumes.
- Incorporating weather and environmental information.
- Developing comparative municipal performance analytics.
- Building a citizen-facing complaint submission interface.

These extensions are outside the initial MVP scope.

# 16. Final Project Deliverables

The completed project should include:

**Machine Learning**

- Five independent ML intelligence modules.
- Data preprocessing pipeline.
- Training and evaluation notebooks.
- Saved model artifacts.
- Model performance reports.

**Backend**

- FastAPI application.
- REST API documentation.
- PostgreSQL integration.
- Model inference endpoints.

**Frontend**

- Interactive analytics dashboard.
- Geographical visualization.
- Prediction interface.
- Complaint intelligence interface.

**Documentation**

- Project README.
- PRD.
- System architecture.
- Dataset documentation.
- Model evaluation report.
- Installation instructions.
- Demonstration video.

# 17. Final Product Definition

CivicSignal is an ML-driven civic intelligence platform that transforms public service complaint data into structured insights through automated classification, potential duplicate detection, geographical hotspot identification, resolution-time prediction and explainable complaint prioritization.

Its primary purpose is to demonstrate how machine learning and data science can be applied to real-world urban service management challenges.

The project will be developed using publicly available datasets, reproducible ML experiments and a modular software architecture.

**Core Development Philosophy:**

Data first. Machine learning second. Backend third. Product interface fourth.

The objective is not merely to build a dashboard that displays information, but to develop a functional, measurable and technically defensible machine-learning product.

---

**END OF PRODUCT REQUIREMENTS DOCUMENT**

**Project:** CivicSignal  
**Version:** 1.0  
**Status:** Ready for Initial Development Planning

# Supply Chain Performance Analytics

**End-to-End Data Engineering, Business Analytics & Machine Learning with Databricks**

## Project Overview

This project develops an end-to-end analytics workflow to investigate supply chain performance and identify patterns associated with late deliveries.

Using the DataCo SMART SUPPLY CHAIN dataset, the project applies a Medallion Architecture (Bronze, Silver, and Gold) in Databricks, followed by business analytics and a Machine Learning classification model.

The main objective is to transform raw operational data into meaningful insights that can support supply chain monitoring and data-driven decision-making.

## Business Problem

Late deliveries can affect customer satisfaction, operational efficiency, and supply chain performance.

This project explores:

- Which shipping modes are associated with higher late delivery rates?
- How does delivery performance vary across markets and product categories?
- Can historical order information help identify potential late delivery risk?

## Technology Stack

- **Platform:** Databricks Free Edition
- **Data Engineering:** Apache Spark, PySpark, Delta Lake
- **Data Analysis:** Python, SQL
- **Machine Learning:** Spark MLlib, Logistic Regression
- **Data Visualization:** Matplotlib
- **Architecture:** Medallion Architecture (Bronze, Silver, Gold)

## Data Architecture

The project follows a Medallion Architecture:

1. **Bronze:** Raw data ingestion and initial data profiling.
2. **Silver:** Data cleaning, type conversion, validation, and preparation.
3. **Gold:** Business-oriented datasets and aggregated performance metrics.
4. **Machine Learning:** Feature engineering, model training, evaluation, and interpretation.

## Key Findings

### Business Analytics

- Analyzed 172,765 non-canceled order-item records.
- Identified an overall late delivery rate of 57.29%.
- First Class shipments showed a 100% late delivery rate.
- Standard Class shipments showed a 39.77% late delivery rate.
- Identified differences in delivery performance across markets and product categories.

### Machine Learning

A Logistic Regression baseline was developed to estimate late delivery risk.

**Validation results at a 0.50 classification threshold:**

| Metric | Result |
|---|---:|
| ROC-AUC | 0.7423 |
| Accuracy | 71.59% |
| Precision (Late Delivery) | 88.66% |
| Recall (Late Delivery) | 57.49% |
| F1-score (Late Delivery) | 69.75% |

The model identified shipping mode as the strongest group of features associated with late delivery risk.

## Model Validation Strategy

A temporal data split was used to reduce the risk of information leakage between training and evaluation datasets.

- Training: 2015–2016
- Validation: 2017
- Testing: January 2018

Orders were kept within a single partition to avoid splitting items belonging to the same order across datasets.

## Important Limitations

The target variable, `late_delivery_risk`, is defined by comparing actual shipping duration against scheduled shipping duration.

Actual shipping duration and other post-delivery information were excluded from the model features. However, shipping mode and scheduled shipping duration are related to the target definition.

Therefore, the model should be interpreted as an exploratory predictive baseline rather than a production-ready early-warning system.

The test dataset also covers only January 2018, which limits the generalizability of the final evaluation.

## Repository Structure

- `notebooks/`: Data engineering, analytics, and machine learning notebooks.
- `images/`: Architecture diagrams and analytical visualizations.
- `docs/`: Project methodology and data documentation.

## Dataset

DataCo SMART SUPPLY CHAIN dataset.

Original dataset source: [Add the original dataset reference here]

## Project Status

**Current status:** Initial end-to-end implementation completed. Further model comparison and validation are planned.

## Author

**Moisés Jaber**

Mechatronics Engineer | Data Analytics | Data Science | Manufacturing & Supply Chain

[Portfolio](https://jabermoises.github.io/Portfolio/)

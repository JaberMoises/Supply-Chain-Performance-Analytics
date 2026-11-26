# Project Methodology

## 1. Project Overview

Supply Chain Performance Analytics is an end-to-end data engineering, business analytics, and machine learning project developed using Databricks.

The project analyzes historical supply chain data to identify delivery performance patterns and investigate factors associated with late deliveries.

The workflow combines data preparation, analytical modeling, and machine learning using Apache Spark and PySpark.

## 2. Technology Stack

| Technology | Purpose |
|---|---|
| Databricks | Data engineering and machine learning environment |
| Apache Spark | Distributed data processing |
| PySpark | Data transformation and analysis |
| Delta Lake | Storage and management of analytical tables |
| Python | Data analysis and visualization |
| SQL | Data exploration and validation |
| Spark MLlib | Machine learning pipeline |
| Matplotlib | Data visualization |

## 3. Data Architecture

The project follows the Medallion Architecture.

### Bronze Layer - Data Ingestion

Notebook: `01_Data_Ingestion_Bronze`

The original CSV dataset was ingested into Databricks.

Main activities:

- Read the source CSV file.
- Preserved original source fields.
- Added ingestion metadata.
- Normalized column names.
- Stored the data as a Delta table.

Output:

`workspace.default.bronze_supply_chain`

### Silver Layer - Data Transformation

Notebook: `03_Data_Transformation_Silver`

The Bronze dataset was cleaned and transformed into an analytical dataset.

Main activities:

- Selected relevant business attributes.
- Excluded personal customer information and low-utility fields.
- Corrected text encoding.
- Converted dates and numeric fields to appropriate data types.
- Validated identifiers and missing values.
- Retained source and ingestion metadata.

Output:

`workspace.default.silver_supply_chain`

### Gold Layer - Business Analytics

Notebooks:

- `04_Gold_Business_Analytics`
- `05_Gold_Analytics_by_Market`

The Gold layer provides business-oriented datasets for delivery performance analysis.

Canceled shipments were excluded from delivery performance calculations.

Main activities:

- Calculated late delivery rates.
- Analyzed performance by shipping mode.
- Compared performance across geographic markets.
- Evaluated product category performance.
- Aggregated operational metrics.

Main analytical dataset:

`workspace.default.gold_delivery_base`

## 4. Machine Learning Methodology

The machine learning workflow was designed to estimate late delivery risk using information available at order registration.

### 4.1 Target Definition

Target variable:

`late_delivery_risk`

- 0 = Not late
- 1 = Late

The target is derived from the comparison between actual and scheduled shipping duration.

### 4.2 Feature Engineering

The selected features include:

**Categorical features:**

- `shipping_mode`
- `market`
- `order_region`
- `category_name`
- `department_name`

**Numerical features:**

- `days_for_shipment_scheduled`
- `order_item_quantity`
- `order_item_product_price`
- `order_item_discount_rate`
- `order_year`
- `order_month`
- `order_day_of_week`
- `order_hour`

The original order date was transformed into temporal features.

Identifiers and post-delivery information were excluded from the model inputs.

### 4.3 Data Splitting Strategy

A temporal split was implemented to evaluate the model using historical periods.

| Dataset | Period | Records |
|---|---|---:|
| Training | 2015–2016 | 119,880 |
| Validation | 2017 | 50,848 |
| Testing | January 2018 | 2,037 |

Orders were assigned to a single partition to prevent items belonging to the same order from appearing in different datasets.

### 4.4 Model Training

A Logistic Regression classifier was implemented using Spark MLlib.

The preprocessing pipeline included:

1. StringIndexer for categorical variables.
2. OneHotEncoder for categorical feature encoding.
3. VectorAssembler to combine numerical and categorical features.
4. StandardScaler for feature scaling.
5. Logistic Regression for binary classification.

The trained pipeline was persisted in a Databricks Volume for reuse in subsequent notebooks.

## 5. Model Evaluation

The model was evaluated using the validation dataset.

Evaluation metrics included:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

Threshold analysis was also performed to evaluate the trade-off between precision and recall.

At the default classification threshold of 0.50, the model achieved:

| Metric | Result |
|---|---:|
| ROC-AUC | 0.7423 |
| Accuracy | 71.59% |
| Precision (Late Delivery) | 88.66% |
| Recall (Late Delivery) | 57.49% |
| F1-score (Late Delivery) | 69.75% |

## 6. Model Interpretation

Model interpretation focused on Logistic Regression coefficients and Odds Ratios.

The analysis identified shipping mode as the strongest group of features associated with late delivery risk.

The results were compared with the descriptive analysis performed in the Gold layer to identify consistent patterns.

Coefficients and Odds Ratios were interpreted as statistical associations rather than causal effects.

## 7. Data Quality and Leakage Prevention

Several controls were implemented throughout the workflow:

- Validated record counts and unique order-item identifiers.
- Checked missing values and data types.
- Excluded canceled shipments from delivery performance analysis.
- Excluded actual shipping duration and delivery status from model features.
- Prevented order-level overlap across training, validation, and test partitions.

## 8. Limitations

The project has several limitations:

- The target variable is directly derived from actual and scheduled shipping duration.
- Shipping mode and scheduled shipping duration are related to the target definition.
- The January 2018 test dataset contains only 2,037 records.
- The model represents an exploratory baseline and has not been validated in a production environment.
- The results describe associations within the available historical dataset.

## 9. Future Improvements

Potential next steps include:

- Comparing Logistic Regression with Random Forest and Gradient-Boosted Trees.
- Evaluating feature selection and correlated variables.
- Testing additional classification thresholds based on operational requirements.
- Expanding temporal validation using additional historical periods.
- Developing dashboards to monitor supply chain performance.

## 10. Conclusion

This methodology demonstrates an end-to-end workflow combining data engineering, analytical processing, and machine learning.

The project transforms raw supply chain data into structured analytical datasets and uses machine learning to investigate delivery risk patterns.

The implementation provides a foundation for further experimentation and demonstrates the application of Databricks, PySpark, Delta Lake, and Spark MLlib to a supply chain analytics problem.

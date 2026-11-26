# Databricks notebook source
# MAGIC %md
# MAGIC # 04 - ML Model Interpretation
# MAGIC
# MAGIC ## Objective
# MAGIC
# MAGIC The objective of this notebook is to interpret the trained Logistic Regression model and identify which features have the strongest influence on late delivery predictions.
# MAGIC
# MAGIC The analysis focuses on:
# MAGIC
# MAGIC - Understanding the direction and magnitude of model coefficients.
# MAGIC - Identifying relevant categorical and numerical features.
# MAGIC - Translating model behavior into potential business insights.
# MAGIC - Recognizing model limitations and potential data dependencies.
# MAGIC
# MAGIC The goal is to understand how the model makes predictions and evaluate its potential usefulness for supply chain performance monitoring.

# COMMAND ----------

from pyspark.ml import PipelineModel

model_path = "/Volumes/workspace/default/supply_chain_models/lr_baseline"

lr_model = PipelineModel.load(model_path)

print("Model loaded successfully")
print("Number of pipeline stages:", len(lr_model.stages))

# COMMAND ----------

lr_classifier = lr_model.stages[-1]

print("Model type:", type(lr_classifier).__name__)
print("Number of coefficients:", len(lr_classifier.coefficients))
print("Intercept:", lr_classifier.intercept)

# COMMAND ----------

indexer_model = lr_model.stages[0]
encoder_model = lr_model.stages[1]
scaler_model = lr_model.stages[3]

print("Categorical columns:")
print(indexer_model.getInputCols())

print("\nCategories per column:")
for col_name, labels in zip(
    indexer_model.getInputCols(),
    indexer_model.labelsArray
):
    print(f"{col_name}: {list(labels)}")

print("\nOneHotEncoder category sizes:")
print(encoder_model.categorySizes)

print("\nScaler standard deviations:")
print(scaler_model.std)

# COMMAND ----------

encoder_model = lr_model.stages[1]
assembler_model = lr_model.stages[2]

print("OneHotEncoder configuration:")
print("Drop last:", encoder_model.getDropLast())
print("Handle invalid:", encoder_model.getHandleInvalid())

print("\nEncoder input columns:")
print(encoder_model.getInputCols())

print("\nEncoder output columns:")
print(encoder_model.getOutputCols())

print("\nAssembler input columns:")
print(assembler_model.getInputCols())

print("\nNumber of coefficients:")
print(len(lr_classifier.coefficients))

print("\nNumber of scaler standard deviations:")
print(len(scaler_model.std))

# COMMAND ----------

# MAGIC %md
# MAGIC Verificación de dimensiones

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.ml.functions import vector_to_array

df_sample = spark.table(
    "workspace.default.ml_train"
).limit(1)

df_sample_transformed = lr_model.transform(df_sample)

# COMMAND ----------

encoded_columns = [
    "shipping_mode_encoded",
    "market_encoded",
    "order_region_encoded",
    "category_name_encoded",
    "department_name_encoded"
]

for col_name in encoded_columns:
    vector_size = (
        df_sample_transformed
        .select(F.size(vector_to_array(F.col(col_name))).alias("size"))
        .first()["size"]
    )

    print(f"{col_name}: {vector_size} dimensions")

# COMMAND ----------

df_sample_transformed.select(
    F.size(vector_to_array("features_unscaled")).alias("features_unscaled_size"),
    F.size(vector_to_array("features")).alias("features_size")
).show()

# COMMAND ----------

# MAGIC %md
# MAGIC Tabla de coeficientes

# COMMAND ----------

# 1. Definir variables numéricas
numeric_columns = [
    "days_for_shipment_scheduled",
    "order_item_quantity",
    "order_item_product_price",
    "order_item_discount_rate",
    "order_year",
    "order_month",
    "order_day_of_week",
    "order_hour"
]

# 2. Recuperar nombres de las categorías
feature_names = numeric_columns.copy()
categorical_columns = indexer_model.getInputCols()

for col_name, labels, dimensions in zip(
    categorical_columns,
    indexer_model.labelsArray,
    encoder_model.categorySizes
):
    labels = list(labels)

    # La dimensión adicional corresponde a valores no vistos
    category_names = labels + ["__INVALID__"]

    if len(category_names) != dimensions:
        raise ValueError(
            f"Dimension mismatch in {col_name}: "
            f"{len(category_names)} names vs {dimensions} dimensions"
        )

    feature_names.extend([
        f"{col_name.replace('_index', '')}={category}"
        for category in category_names
    ])

# 3. Recuperar coeficientes y desviaciones estándar
coefficients = list(lr_classifier.coefficients)
standard_deviations = list(scaler_model.std)

# 4. Validar dimensiones
assert len(feature_names) == len(coefficients) == len(standard_deviations)

# 5. Construir registros
rows = []

for name, coefficient, std in zip(
    feature_names,
    coefficients,
    standard_deviations
):
    # Convertir el coeficiente a la escala original
    original_coefficient = (
        coefficient / std if std > 0 else None
    )

    feature_type = (
        "Numerical" if name in numeric_columns else "Categorical"
    )

    rows.append((
        name,
        feature_type,
        float(coefficient),
        float(std),
        float(original_coefficient) if original_coefficient is not None else None
    ))

# 6. Crear tabla Spark
df_coefficients = spark.createDataFrame(
    rows,
    [
        "feature",
        "feature_type",
        "coefficient_scaled",
        "standard_deviation",
        "coefficient_original_scale"
    ]
)

display(
    df_coefficients.orderBy(
        F.abs(F.col("coefficient_original_scale")).desc_nulls_last()
    )
)

# COMMAND ----------

from pyspark.sql import functions as F

df_odds_ratio = (
    df_coefficients
    .filter(
        (F.col("feature_type") == "Categorical") &
        (F.col("standard_deviation") > 0)
    )
    .withColumn(
        "odds_ratio",
        F.exp(F.col("coefficient_original_scale"))
    )
    .orderBy(
        F.abs(F.col("coefficient_original_scale")).desc()
    )
)

display(df_odds_ratio.select(
    "feature",
    "coefficient_original_scale",
    "odds_ratio"
))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10. Model Interpretation - Key Findings
# MAGIC
# MAGIC The Logistic Regression model provides insights into the variables associated with late delivery risk.
# MAGIC
# MAGIC The analysis of model coefficients and Odds Ratios indicates that shipping mode is the most influential group of features in the model.
# MAGIC
# MAGIC ### 10.1 Shipping Mode
# MAGIC
# MAGIC Shipping mode shows the strongest associations with late delivery risk.
# MAGIC
# MAGIC | Shipping Mode | Coefficient | Odds Ratio | Interpretation |
# MAGIC |---|---:|---:|---|
# MAGIC | First Class | 2.364 | 10.63 | Higher estimated odds of late delivery |
# MAGIC | Same Day | -1.929 | 0.15 | Lower estimated odds of late delivery |
# MAGIC | Standard Class | -0.989 | 0.37 | Lower estimated odds of late delivery |
# MAGIC | Second Class | 0.166 | 1.18 | Slightly higher estimated odds |
# MAGIC
# MAGIC First Class has an Odds Ratio of 10.63, indicating approximately 10.63 times the estimated odds of late delivery compared with the reference shipping category, holding other model features constant.
# MAGIC
# MAGIC Same Day has an Odds Ratio of 0.15, indicating substantially lower estimated odds compared with the reference category.
# MAGIC
# MAGIC These results are consistent with the descriptive analysis performed in the Gold layer, where First Class presented a 100% late delivery rate, while Same Day and Standard Class showed lower late delivery rates.
# MAGIC
# MAGIC ### 10.2 Product Categories and Geographic Regions
# MAGIC
# MAGIC Some product categories and geographic regions also show associations with late delivery risk.
# MAGIC
# MAGIC Notable examples include:
# MAGIC
# MAGIC - Lacrosse: Odds Ratio of 1.51, indicating higher estimated odds of late delivery.
# MAGIC - Hunting & Shooting: Odds Ratio of 1.19.
# MAGIC - Fitness Accessories: Odds Ratio of 1.16.
# MAGIC - Canada: Odds Ratio of 0.71, indicating lower estimated odds compared with the reference region.
# MAGIC
# MAGIC However, most product category and geographic coefficients are relatively close to zero, suggesting weaker associations than those observed for shipping mode.
# MAGIC
# MAGIC These findings should be interpreted carefully, particularly for categories or regions with limited representation in the dataset.
# MAGIC
# MAGIC ### 10.3 Numerical Features
# MAGIC
# MAGIC The numerical features show smaller coefficient magnitudes compared with shipping mode.
# MAGIC
# MAGIC The most relevant observations are:
# MAGIC
# MAGIC - Scheduled shipping duration has a negative coefficient (-0.313), indicating an association with lower estimated odds of late delivery as the scheduled duration increases.
# MAGIC - Discount rate has a small positive coefficient (0.089).
# MAGIC - Order year has a small positive coefficient (0.025).
# MAGIC - Order hour has a small positive coefficient (0.017).
# MAGIC - Order item quantity has a small negative coefficient (-0.008).
# MAGIC
# MAGIC The negative association of scheduled shipping duration is consistent with the target definition, since late delivery is determined by comparing actual shipping duration against scheduled shipping duration.
# MAGIC
# MAGIC ### 10.4 Business Interpretation
# MAGIC
# MAGIC The model suggests that shipping mode is an important variable for identifying delivery risk.
# MAGIC
# MAGIC From an operational perspective, the results suggest several areas for further investigation:
# MAGIC
# MAGIC - Review the planning and execution of First Class shipments.
# MAGIC - Investigate whether the scheduled delivery commitments for different shipping modes are realistic.
# MAGIC - Monitor product categories and geographic regions with higher observed late delivery rates.
# MAGIC - Use predictive scores to prioritize shipments that may require additional monitoring.
# MAGIC
# MAGIC These findings can support supply chain performance monitoring and help identify areas where operational improvements may be needed.
# MAGIC
# MAGIC ---
# MAGIC
# MAGIC ## 11. Model Limitations
# MAGIC
# MAGIC Several limitations should be considered when interpreting the results:
# MAGIC
# MAGIC - **Target dependency:** The target variable `late_delivery_risk` is derived from the comparison between actual and scheduled shipping duration.
# MAGIC - **Feature relationship:** Shipping mode and scheduled shipping duration are closely related and may contain overlapping information.
# MAGIC - **Association versus causation:** Model coefficients and Odds Ratios represent statistical associations, not causal effects.
# MAGIC - **Categorical reference groups:** OneHotEncoder excludes a reference category. Therefore, categorical coefficients must be interpreted relative to the omitted category.
# MAGIC - **Dataset representation:** Some product categories and geographic regions have relatively few observations, which may affect the stability of their estimated coefficients.
# MAGIC - **Temporal test size:** The test dataset contains only January 2018 records, limiting the ability to generalize evaluation results across longer periods.
# MAGIC - **Prediction timing:** Actual shipping duration and post-order delivery information must not be used as predictors when estimating risk at order registration.
# MAGIC
# MAGIC ### Conclusion
# MAGIC
# MAGIC The Logistic Regression model provides an interpretable baseline for analyzing late delivery risk.
# MAGIC
# MAGIC The strongest associations are observed in shipping mode, while product categories, geographic regions, and numerical order characteristics show comparatively smaller associations.
# MAGIC
# MAGIC Although the model demonstrates useful predictive performance, its results should be interpreted in the context of the dataset's target definition and feature dependencies.
# MAGIC
# MAGIC Further improvements could include feature selection, comparison with tree-based models, and additional validation using a larger temporal test dataset.
# MAGIC

# COMMAND ----------

import matplotlib.pyplot as plt
import pandas as pd

# Convertir resultados a Pandas
pdf_coefficients = df_coefficients.toPandas()

# Excluir variables sin variación
pdf_coefficients = pdf_coefficients.dropna(
    subset=["coefficient_original_scale"]
)

# Seleccionar las 15 características con mayor magnitud
pdf_top_features = (
    pdf_coefficients
    .assign(
        absolute_coefficient=lambda x:
            x["coefficient_original_scale"].abs()
    )
    .nlargest(15, "absolute_coefficient")
    .sort_values("coefficient_original_scale")
)

# Crear visualización
plt.figure(figsize=(10, 7))

plt.barh(
    pdf_top_features["feature"],
    pdf_top_features["coefficient_original_scale"]
)

plt.axvline(x=0, linewidth=0.8)

plt.title("Top 15 Features - Logistic Regression Coefficients")
plt.xlabel("Coefficient (Original Scale)")
plt.ylabel("Feature")

plt.tight_layout()
plt.show()

# COMMAND ----------


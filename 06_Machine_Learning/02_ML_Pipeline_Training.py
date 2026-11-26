# Databricks notebook source
# MAGIC %md
# MAGIC # 02 - ML Pipeline Training
# MAGIC
# MAGIC ## Project Objective
# MAGIC
# MAGIC The objective of this notebook is to develop a machine learning
# MAGIC pipeline to predict late delivery risk using historical supply
# MAGIC chain data.
# MAGIC
# MAGIC The model will use order-related information available at the
# MAGIC time of order registration to estimate the probability of
# MAGIC delivery delays.
# MAGIC
# MAGIC ## Target Variable
# MAGIC
# MAGIC - late_delivery_risk
# MAGIC   - 0: No late delivery risk
# MAGIC   - 1: Late delivery risk
# MAGIC
# MAGIC ## Initial Model
# MAGIC
# MAGIC Logistic Regression will be used as the baseline classification
# MAGIC model.[](url)

# COMMAND ----------

from pyspark.sql import functions as F

df_train_model = spark.table("workspace.default.ml_train")
df_validation_model = spark.table("workspace.default.ml_validation")
df_test_model = spark.table("workspace.default.ml_test")

# COMMAND ----------

for name, df in [
    ("Train", df_train_model),
    ("Validation", df_validation_model),
    ("Test", df_test_model)
]:
    print(f"{name}: {df.count()} records")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2. Feature and Target Definition
# MAGIC
# MAGIC The objective is to predict whether a delivery will be late using information available when an order is placed.
# MAGIC
# MAGIC The target variable is `late_delivery_risk`, while the input features include shipping information, market, product characteristics, and order date components.
# MAGIC
# MAGIC Post-delivery variables and identifiers are excluded to prevent data leakage and ensure the model uses only information available at prediction time.

# COMMAND ----------

categorical_columns = [
    "shipping_mode",
    "market",
    "order_region",
    "category_name",
    "department_name"
]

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

target_column = "late_delivery_risk"

# COMMAND ----------

required_columns = (
    categorical_columns
    + numeric_columns
    + [target_column]
)

for column_name in required_columns:
    if column_name not in df_train_model.columns:
        print(f"Missing column: {column_name}")

print("Feature columns:", len(categorical_columns) + len(numeric_columns))
print("Target column:", target_column)

# COMMAND ----------

df_train_model = df_train_model.withColumn(
    target_column,
    F.col(target_column).cast("double")
)

df_validation_model = df_validation_model.withColumn(
    target_column,
    F.col(target_column).cast("double")
)

df_test_model = df_test_model.withColumn(
    target_column,
    F.col(target_column).cast("double")
)

# COMMAND ----------

df_train_model.select(
    target_column
).groupBy(
    target_column
).count().orderBy(
    target_column
).show()

# COMMAND ----------

# MAGIC %md
# MAGIC Procesamiento de variables categoricas

# COMMAND ----------

from pyspark.ml.feature import (
    StringIndexer,
    OneHotEncoder,
    VectorAssembler,
    StandardScaler
)

from pyspark.ml.classification import LogisticRegression
from pyspark.ml import Pipeline

# COMMAND ----------

indexer = StringIndexer(
    inputCols=categorical_columns,
    outputCols=[
        f"{column}_index"
        for column in categorical_columns
    ],
    handleInvalid="keep"
)

# COMMAND ----------

encoder = OneHotEncoder(
    inputCols=[
        f"{column}_index"
        for column in categorical_columns
    ],
    outputCols=[
        f"{column}_encoded"
        for column in categorical_columns
    ],
    handleInvalid="keep"
)

# COMMAND ----------

print("Categorical features:", len(categorical_columns))
print("Numeric features:", len(numeric_columns))

print("\nIndexer input columns:")
print(indexer.getInputCols())

print("\nEncoder input columns:")
print(encoder.getInputCols())

# COMMAND ----------

assembler = VectorAssembler(
    inputCols=(
        numeric_columns
        + [
            f"{column}_encoded"
            for column in categorical_columns
        ]
    ),
    outputCol="features_unscaled",
    handleInvalid="keep"
)

# COMMAND ----------

scaler = StandardScaler(
    inputCol="features_unscaled",
    outputCol="features",
    withStd=True,
    withMean=False
)

# COMMAND ----------

print("Assembler input columns:")
print(assembler.getInputCols())

print("\nAssembler output column:")
print(assembler.getOutputCol())

print("\nScaler input column:")
print(scaler.getInputCol())

print("\nScaler output column:")
print(scaler.getOutputCol())

# COMMAND ----------

lr = LogisticRegression(
    featuresCol="features",
    labelCol=target_column,
    maxIter=50,
    regParam=0.01,
    elasticNetParam=0.0
)

# COMMAND ----------

pipeline = Pipeline(
    stages=[
        indexer,
        encoder,
        assembler,
        scaler,
        lr
    ]
)

# COMMAND ----------

lr_model = pipeline.fit(df_train_model)

# COMMAND ----------

print("Model training completed.")
print("Pipeline stages:", len(lr_model.stages))

# COMMAND ----------

df_validation_predictions = lr_model.transform(
    df_validation_model
)

# COMMAND ----------

display(
    df_validation_predictions.select(
        target_column,
        "prediction",
        "probability"
    ).limit(10)
)

# COMMAND ----------

print(
    "Validation records:",
    df_validation_predictions.count()
)

print(
    "Predictions generated:",
    df_validation_predictions.filter(
        F.col("prediction").isNotNull()
    ).count()
)

# COMMAND ----------

df_validation_predictions.groupBy(
    target_column,
    "prediction"
).count().orderBy(
    target_column,
    "prediction"
).show()

# COMMAND ----------

df_validation_predictions.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable("workspace.default.ml_validation_predictions")

# COMMAND ----------

df_saved_predictions = spark.table(
    "workspace.default.ml_validation_predictions"
)

print("Saved predictions:", df_saved_predictions.count())

# COMMAND ----------

display(spark.sql("""
    SHOW VOLUMES IN workspace.default
"""))

# COMMAND ----------

spark.sql("""
    CREATE VOLUME workspace.default.supply_chain_models
""")

# COMMAND ----------

display(spark.sql("""
    SHOW VOLUMES IN workspace.default
"""))

# COMMAND ----------

model_path = "/Volumes/workspace/default/supply_chain_models/lr_baseline"

lr_model.write().overwrite().save(model_path)

print("Model saved successfully:", model_path)

# COMMAND ----------


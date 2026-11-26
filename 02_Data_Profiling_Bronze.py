# Databricks notebook source

from pyspark.sql import functions as F

df_bronze = spark.table("workspace.default.bronze_supply_chain")

# Revisar nulos y cadenas vacías en todas las columnas
quality_expressions = [
    F.sum(
        F.when(
            F.col(c).isNull() | (F.trim(F.col(c)) == ""),
            1
        ).otherwise(0)
    ).alias(c)
    for c in df_bronze.columns
]

quality_result = df_bronze.agg(*quality_expressions).collect()[0]

# Mostrar únicamente las columnas con problemas
quality_issues = [
    (column, quality_result[column])
    for column in df_bronze.columns
    if quality_result[column] > 0
]

if quality_issues:
    display(
        spark.createDataFrame(
            quality_issues,
            ["column_name", "missing_values"]
        )
    )
else:
    print("No se encontraron valores nulos o vacíos.")


# COMMAND ----------


description_path = (
    "/Volumes/workspace/default/supply_chain_raw/"
    "DescriptionDataCoSupplyChain.csv"
)

df_description = (
    spark.read
    .format("csv")
    .option("header", "true")
    .option("inferSchema", "false")
    .option("mode", "PERMISSIVE")
    .load(description_path)
)

print("Registros:", df_description.count())
print("Columnas:", df_description.columns)

display(df_description)


# COMMAND ----------


quality_decisions = [
    ("customer_lname", "Exclude", "Personal information"),
    ("customer_zipcode", "Exclude", "Not required for main analysis"),
    ("order_zipcode", "Exclude", "86.24% missing values"),
    ("product_description", "Exclude", "100% missing values"),
    ("customer_email", "Exclude", "Personal information"),
    ("customer_fname", "Exclude", "Personal information"),
    ("customer_street", "Exclude", "Personal information"),
    ("customer_password", "Exclude", "Sensitive information"),
]

df_quality_decisions = spark.createDataFrame(
    quality_decisions,
    ["column_name", "decision", "reason"]
)

display(df_quality_decisions)



# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SELECT
# MAGIC     order_date_dateorders,
# MAGIC     shipping_date_dateorders,
# MAGIC     days_for_shipping_real,
# MAGIC     days_for_shipment_scheduled,
# MAGIC     late_delivery_risk,
# MAGIC     delivery_status,
# MAGIC     shipping_mode
# MAGIC FROM workspace.default.bronze_supply_chain
# MAGIC LIMIT 15;
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SELECT
# MAGIC     delivery_status,
# MAGIC     late_delivery_risk,
# MAGIC     COUNT(*) AS total_records
# MAGIC FROM workspace.default.bronze_supply_chain
# MAGIC GROUP BY
# MAGIC     delivery_status,
# MAGIC     late_delivery_risk
# MAGIC ORDER BY
# MAGIC     delivery_status,
# MAGIC     late_delivery_risk;
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     COUNT(*) AS total_records,
# MAGIC
# MAGIC     SUM(
# MAGIC         CASE
# MAGIC             WHEN CAST(days_for_shipping_real AS INT)
# MAGIC                > CAST(days_for_shipment_scheduled AS INT)
# MAGIC             THEN 1 ELSE 0
# MAGIC         END
# MAGIC     ) AS calculated_late_records,
# MAGIC
# MAGIC     SUM(
# MAGIC         CASE
# MAGIC             WHEN CAST(late_delivery_risk AS INT) = 1
# MAGIC             THEN 1 ELSE 0
# MAGIC         END
# MAGIC     ) AS reported_late_records,
# MAGIC
# MAGIC     SUM(
# MAGIC         CASE
# MAGIC             WHEN (
# MAGIC                 CASE
# MAGIC                     WHEN CAST(days_for_shipping_real AS INT)
# MAGIC                        > CAST(days_for_shipment_scheduled AS INT)
# MAGIC                     THEN 1 ELSE 0
# MAGIC                 END
# MAGIC             ) <> CAST(late_delivery_risk AS INT)
# MAGIC             THEN 1 ELSE 0
# MAGIC         END
# MAGIC     ) AS risk_mismatches
# MAGIC
# MAGIC FROM workspace.default.bronze_supply_chain
# MAGIC WHERE delivery_status <> 'Shipping canceled';

# COMMAND ----------

# MAGIC %sql
# MAGIC WITH date_analysis AS (
# MAGIC     SELECT
# MAGIC         TO_TIMESTAMP(
# MAGIC             order_date_dateorders,
# MAGIC             'M/d/yyyy H:mm'
# MAGIC         ) AS order_timestamp,
# MAGIC
# MAGIC         TO_TIMESTAMP(
# MAGIC             shipping_date_dateorders,
# MAGIC             'M/d/yyyy H:mm'
# MAGIC         ) AS shipping_timestamp,
# MAGIC
# MAGIC         CAST(days_for_shipping_real AS INT) AS actual_days
# MAGIC
# MAGIC     FROM workspace.default.bronze_supply_chain
# MAGIC )
# MAGIC
# MAGIC SELECT
# MAGIC     COUNT(*) AS total_records,
# MAGIC
# MAGIC     SUM(
# MAGIC         CASE
# MAGIC             WHEN order_timestamp IS NULL
# MAGIC               OR shipping_timestamp IS NULL
# MAGIC             THEN 1 ELSE 0
# MAGIC         END
# MAGIC     ) AS invalid_dates,
# MAGIC
# MAGIC     SUM(
# MAGIC         CASE
# MAGIC             WHEN DATEDIFF(
# MAGIC                 TO_DATE(shipping_timestamp),
# MAGIC                 TO_DATE(order_timestamp)
# MAGIC             ) <> actual_days
# MAGIC             THEN 1 ELSE 0
# MAGIC         END
# MAGIC     ) AS date_mismatches
# MAGIC
# MAGIC FROM date_analysis;

# COMMAND ----------


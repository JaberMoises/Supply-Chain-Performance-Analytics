# Databricks notebook source
## Carga de silver

from pyspark.sql import functions as F

df_silver = spark.table("workspace.default.silver_supply_chain")

df_delivery = df_silver.filter(
    F.col("delivery_status") != "Shipping canceled"
)

print("Total non-cancelled records:", df_delivery.count())

# COMMAND ----------

# MAGIC %md
# MAGIC KPIs por Market
# MAGIC
# MAGIC - Total de registros de envío.
# MAGIC - Número de registros tardíos.
# MAGIC - Número de registros no tardíos.
# MAGIC - Late Delivery Rate.
# MAGIC - Non-late Delivery Rate.
# MAGIC - Promedio de días reales de envío.
# MAGIC - Promedio de días programados.
# MAGIC - Promedio de días de retraso entre registros tardíos.

# COMMAND ----------

df_gold_market = (
    df_delivery
    .groupBy("market")
    .agg(
        F.count("*").alias("total_shipments"),

        F.sum(
            F.when(F.col("late_delivery_risk") == 1, 1)
            .otherwise(0)
        ).alias("late_shipments"),

        F.sum(
            F.when(F.col("late_delivery_risk") == 0, 1)
            .otherwise(0)
        ).alias("non_late_shipments"),

        F.round(
            F.avg("days_for_shipping_real"), 2
        ).alias("avg_actual_shipping_days"),

        F.round(
            F.avg("days_for_shipment_scheduled"), 2
        ).alias("avg_scheduled_shipping_days"),

        F.round(
            F.avg(
                F.when(
                    F.col("late_delivery_risk") == 1,
                    F.col("days_for_shipping_real") -
                    F.col("days_for_shipment_scheduled")
                )
            ), 2
        ).alias("avg_delay_days_late_shipments")
    )
    .withColumn(
        "late_delivery_rate",
        F.round(
            F.col("late_shipments") * 100 /
            F.col("total_shipments"), 2
        )
    )
    .withColumn(
        "non_late_delivery_rate",
        F.round(
            F.col("non_late_shipments") * 100 /
            F.col("total_shipments"), 2
        )
    )
    .orderBy(F.desc("late_delivery_rate"))
)

display(df_gold_market)

# COMMAND ----------

## Guardado de tabla Gold

(
    df_gold_market.write
    .format("delta")
    .mode("overwrite")
    .saveAsTable("workspace.default.gold_market_performance")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Market-Level Delivery Performance Analysis
# MAGIC
# MAGIC The market-level analysis shows that late delivery rates are relatively consistent across all five markets, ranging from 56.84% to 57.69%.
# MAGIC
# MAGIC Europe presents the highest late delivery rate (57.69%), while Africa has the lowest (56.84%). However, the difference between these markets is less than one percentage point.
# MAGIC
# MAGIC LATAM accounts for the highest shipment volume, with 49,309 records and 28,044 late shipments. This makes it particularly relevant when evaluating the operational impact in terms of the absolute number of delayed deliveries.
# MAGIC
# MAGIC Average actual shipping time is also consistent across markets, ranging from 3.49 to 3.51 days. Similarly, average delay among late shipments is approximately 1.60 to 1.62 days.
# MAGIC
# MAGIC **Key takeaway:** Delivery delays appear to be a widespread issue across markets rather than a problem isolated to a specific geographic region. Further analysis should investigate other operational dimensions, such as shipping mode, product category, and order characteristics.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Análiss por categoría de producto

# COMMAND ----------

df_gold_category = (
    df_delivery
    .withColumn(
        "category_name",
        F.trim(F.col("category_name"))
    )
    .groupBy("category_name")
    .agg(
        F.count("*").alias("total_shipments"),

        F.sum(
            F.when(F.col("late_delivery_risk") == 1, 1)
            .otherwise(0)
        ).alias("late_shipments"),

        F.round(
            F.avg("days_for_shipping_real"), 2
        ).alias("avg_actual_shipping_days"),

        F.round(
            F.avg(
                F.when(
                    F.col("late_delivery_risk") == 1,
                    F.col("days_for_shipping_real")
                    - F.col("days_for_shipment_scheduled")
                )
            ), 2
        ).alias("avg_delay_days_late_shipments")
    )
    .withColumn(
        "late_delivery_rate",
        F.round(
            F.col("late_shipments") * 100
            / F.col("total_shipments"), 2
        )
    )
    .orderBy(F.desc("late_delivery_rate"))
)

display(df_gold_category)

# COMMAND ----------

df_gold_category.agg(
    F.sum("total_shipments").alias("total_records"),
    F.sum("late_shipments").alias("total_late_shipments")
).display()

# COMMAND ----------

## Guardado de tabla Gold

(
    df_gold_category.write
    .format("delta")
    .mode("overwrite")
    .saveAsTable("workspace.default.gold_category_performance")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Análisis: Mercado + Modalidad de envío

# COMMAND ----------

df_gold_market_shipping = (
    df_delivery
    .groupBy("market", "shipping_mode")
    .agg(
        F.count("*").alias("total_shipments"),

        F.sum(
            F.when(F.col("late_delivery_risk") == 1, 1)
            .otherwise(0)
        ).alias("late_shipments"),

        F.round(
            F.avg("days_for_shipping_real"), 2
        ).alias("avg_actual_shipping_days"),

        F.round(
            F.avg("days_for_shipment_scheduled"), 2
        ).alias("avg_scheduled_shipping_days")
    )
    .withColumn(
        "late_delivery_rate",
        F.round(
            F.col("late_shipments") * 100
            / F.col("total_shipments"), 2
        )
    )
    .orderBy("market", F.desc("late_delivery_rate"))
)

display(df_gold_market_shipping)

# COMMAND ----------

## Guardado de tabla Gold

(
    df_gold_market_shipping.write
    .format("delta")
    .mode("overwrite")
    .saveAsTable("workspace.default.gold_market_shipping")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Distribución de días programados por modalidad de envío

# COMMAND ----------

display(
    df_delivery
    .groupBy("shipping_mode", "days_for_shipment_scheduled")
    .agg(
        F.count("*").alias("total_records"),
        F.sum(
            F.when(F.col("late_delivery_risk") == 1, 1)
            .otherwise(0)
        ).alias("late_records")
    )
    .withColumn(
        "late_rate",
        F.round(
            F.col("late_records") * 100 /
            F.col("total_records"), 2
        )
    )
    .orderBy("shipping_mode", "days_for_shipment_scheduled")
)

# COMMAND ----------

df_delay_distribution = (
    df_delivery
    .groupBy("shipping_mode", "days_for_shipping_real")
    .agg(
        F.count("*").alias("total_records"),
        F.sum(
            F.when(F.col("late_delivery_risk") == 1, 1)
            .otherwise(0)
        ).alias("late_records")
    )
    .withColumn(
        "late_rate",
        F.round(
            F.col("late_records") * 100 /
            F.col("total_records"), 2
        )
    )
    .orderBy("shipping_mode", "days_for_shipping_real")
)

display(df_delay_distribution)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Delivery Risk Validation and Target Leakage Investigation
# MAGIC
# MAGIC The analysis of actual shipping days against scheduled shipping days revealed a consistent relationship across all shipping modes.
# MAGIC
# MAGIC Records are classified as late when actual shipping days exceed scheduled shipping days. Conversely, records are classified as non-late when actual shipping days are equal to or lower than the scheduled delivery time.
# MAGIC
# MAGIC Examples:
# MAGIC
# MAGIC - First Class: 1 scheduled day versus 2 actual days — 100% late.
# MAGIC - Second Class: 2 scheduled days versus 2 actual days — 0% late.
# MAGIC - Standard Class: 4 scheduled days versus 4 actual days — 0% late.
# MAGIC - Same Day: 0 scheduled days versus 1 actual day — 100% late.
# MAGIC
# MAGIC This finding confirms that `late_delivery_risk` is directly associated with the comparison between actual and scheduled shipping duration.
# MAGIC
# MAGIC **Machine Learning implication:** `days_for_shipping_real` must be excluded from predictive features when the objective is to estimate delivery risk at order creation time. Using this variable would introduce target leakage because it contains information that is unavailable at the prediction point.

# COMMAND ----------

df_label_validation = (
    df_delivery
    .withColumn(
        "calculated_late_risk",
        F.when(
            F.col("days_for_shipping_real") >
            F.col("days_for_shipment_scheduled"),
            1
        ).otherwise(0)
    )
    .groupBy("late_delivery_risk", "calculated_late_risk")
    .count()
    .orderBy("late_delivery_risk", "calculated_late_risk")
)

display(df_label_validation)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Predictive Modeling – Problem Definition
# MAGIC
# MAGIC **Business Problem**
# MAGIC
# MAGIC Late deliveries represent a significant operational challenge in the supply chain dataset, affecting 57.29% of non-cancelled records.
# MAGIC
# MAGIC The objective is to develop a predictive model capable of estimating the risk of late delivery using information available at the time an order is placed.
# MAGIC
# MAGIC **Target Variable**
# MAGIC
# MAGIC `late_delivery_risk`
# MAGIC
# MAGIC - 1: Late delivery
# MAGIC - 0: Non-late delivery
# MAGIC
# MAGIC **Prediction Point**
# MAGIC
# MAGIC Order creation / order registration.
# MAGIC
# MAGIC **Potential Predictors**
# MAGIC
# MAGIC - Shipping mode
# MAGIC - Scheduled shipping duration
# MAGIC - Market
# MAGIC - Region
# MAGIC - Order country
# MAGIC - Product category
# MAGIC - Department
# MAGIC - Order date and derived temporal features
# MAGIC - Order characteristics available at registration
# MAGIC
# MAGIC **Excluded Variables**
# MAGIC
# MAGIC - Actual shipping duration
# MAGIC - Delivery status
# MAGIC - Shipping date, unless its availability at the prediction point is established
# MAGIC - Any variables derived from the actual delivery outcome
# MAGIC
# MAGIC **Evaluation Considerations**
# MAGIC
# MAGIC The dataset has a class distribution of approximately 57.29% late records and 42.71% non-late records. Model evaluation should include precision, recall, F1-score, ROC-AUC and a confusion matrix, rather than accuracy alone.
# MAGIC
# MAGIC The objective is to identify potentially risky orders early enough to support operational decisions.

# COMMAND ----------

df_silver.printSchema()

# COMMAND ----------

display(
    df_silver.limit(5)
)

# COMMAND ----------

df_delivery.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable("workspace.default.gold_delivery_base")

# COMMAND ----------

df_delivery_saved = spark.table(
    "workspace.default.gold_delivery_base"
)

print("Total records:", df_delivery_saved.count())
print(
    "Unique order items:",
    df_delivery_saved.select("order_item_id").distinct().count()
)

# COMMAND ----------


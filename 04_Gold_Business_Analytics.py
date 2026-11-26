# Databricks notebook source
from pyspark.sql import functions as F

df_silver = spark.table("workspace.default.silver_supply_chain")

print("Total records:", df_silver.count())

display(df_silver.limit(5))

# COMMAND ----------

# Excluir envíos cancelados del análisis de desempeño de entregas
df_delivery = df_silver.filter(
    F.col("delivery_status") != "Shipping canceled"
)

print("Records included in delivery analysis:", df_delivery.count())
print("Canceled records:", df_silver.filter(
    F.col("delivery_status") == "Shipping canceled"
).count())

# COMMAND ----------

# MAGIC %md
# MAGIC Calculo de metricas (KPIs) Late Dellivery Rate y Non-Late Delivery Rate 

# COMMAND ----------

df_gold_kpi = df_delivery.agg(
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
    ).alias("avg_scheduled_shipping_days")
)

df_gold_kpi = (
    df_gold_kpi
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
)

display(df_gold_kpi)

# COMMAND ----------

(
    df_gold_kpi.write
    .format("delta")
    .mode("overwrite")
    .saveAsTable("workspace.default.gold_delivery_kpi")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Comparativa por shipping_mode

# COMMAND ----------


df_gold_shipping_mode = (
    df_delivery
    .groupBy("shipping_mode")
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

display(df_gold_shipping_mode)


# COMMAND ----------

# MAGIC %md
# MAGIC ### Analysis: Delivery Performance by Shipping Mode
# MAGIC
# MAGIC **Objective:** Evaluate delivery performance across shipping modes to identify differences in late delivery rates, shipment volumes, and the magnitude of delays.
# MAGIC
# MAGIC **Key findings:**
# MAGIC
# MAGIC - **First Class:** Recorded a 100% late delivery rate across 26,513 non-cancelled shipment records. The average actual shipping time was 2 days, compared with 1 scheduled day.
# MAGIC - **Second Class:** Recorded a 79.83% late delivery rate across 33,806 records. Late shipments exceeded their scheduled shipping duration by an average of 2.50 days, the highest among the four shipping modes.
# MAGIC - **Same Day:** Recorded a 47.93% late delivery rate across 9,293 records. The average actual shipping time was 0.48 days.
# MAGIC - **Standard Class:** Recorded the lowest late delivery rate (39.77%) across 103,153 records. However, it accounted for 41,023 late shipment records, the largest absolute volume among the four shipping modes.
# MAGIC
# MAGIC **Business interpretation:**
# MAGIC
# MAGIC Delivery performance varies considerably across shipping modes. First Class and Second Class exhibit the highest late delivery rates, while Standard Class has the lowest rate but the largest volume of late shipments.
# MAGIC
# MAGIC These results suggest that both delivery rate and shipment volume should be considered when prioritizing operational investigations. Further analysis is required to assess whether these differences are associated with geographic distribution, order characteristics, scheduling practices, or other operational factors.
# MAGIC
# MAGIC **Limitation:** This analysis identifies associations in the dataset and does not establish causal relationships between shipping mode and delivery delays.

# COMMAND ----------

## Guardado de tabla Gold

(
    df_gold_shipping_mode.write
    .format("delta")
    .mode("overwrite")
    .saveAsTable("workspace.default.gold_shipping_mode")
)

# COMMAND ----------


# Databricks notebook source
from pyspark.sql import functions as F

from pyspark.ml.evaluation import (
    MulticlassClassificationEvaluator,
    BinaryClassificationEvaluator
)

# COMMAND ----------

df_validation_predictions = spark.table(
    "workspace.default.ml_validation_predictions"
)

# COMMAND ----------

print(
    "Validation records:",
    df_validation_predictions.count()
)

df_validation_predictions.printSchema()

# COMMAND ----------

df_confusion_matrix = (
    df_validation_predictions
    .groupBy(
        "late_delivery_risk",
        "prediction"
    )
    .count()
    .orderBy(
        "late_delivery_risk",
        "prediction"
    )
)

display(df_confusion_matrix)

# COMMAND ----------

evaluator_accuracy = MulticlassClassificationEvaluator(
    labelCol="late_delivery_risk",
    predictionCol="prediction",
    metricName="accuracy"
)

evaluator_precision = MulticlassClassificationEvaluator(
    labelCol="late_delivery_risk",
    predictionCol="prediction",
    metricName="weightedPrecision"
)

evaluator_recall = MulticlassClassificationEvaluator(
    labelCol="late_delivery_risk",
    predictionCol="prediction",
    metricName="weightedRecall"
)

evaluator_f1 = MulticlassClassificationEvaluator(
    labelCol="late_delivery_risk",
    predictionCol="prediction",
    metricName="f1"
)

# COMMAND ----------

accuracy = evaluator_accuracy.evaluate(df_validation_predictions)
precision = evaluator_precision.evaluate(df_validation_predictions)
recall = evaluator_recall.evaluate(df_validation_predictions)
f1 = evaluator_f1.evaluate(df_validation_predictions)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")

# COMMAND ----------

tp = 16650
fp = 2130
fn = 12314
tn = 19754

precision_late = tp / (tp + fp)
recall_late = tp / (tp + fn)

f1_late = (
    2 * precision_late * recall_late
    / (precision_late + recall_late)
)

print(f"Late Delivery Precision: {precision_late:.4f}")
print(f"Late Delivery Recall:    {recall_late:.4f}")
print(f"Late Delivery F1-score:  {f1_late:.4f}")


# COMMAND ----------

evaluator_auc = BinaryClassificationEvaluator(
    labelCol="late_delivery_risk",
    rawPredictionCol="rawPrediction",
    metricName="areaUnderROC"
)

roc_auc = evaluator_auc.evaluate(
    df_validation_predictions
)

print(f"ROC-AUC: {roc_auc:.4f}")

# COMMAND ----------

from pyspark.ml.functions import vector_to_array

df_threshold = (
    df_validation_predictions
    .withColumn(
        "late_probability",
        vector_to_array("probability")[1]
    )
    .select(
        "late_delivery_risk",
        "prediction",
        "late_probability"
    )
)

display(df_threshold.limit(10))


# COMMAND ----------

thresholds = [
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60
]

threshold_results = []

for threshold in thresholds:

    df_scored = df_threshold.withColumn(
        "threshold_prediction",
        F.when(
            F.col("late_probability") >= threshold,
            1.0
        ).otherwise(0.0)
    )

    tp = df_scored.filter(
        (F.col("late_delivery_risk") == 1) &
        (F.col("threshold_prediction") == 1)
    ).count()

    fp = df_scored.filter(
        (F.col("late_delivery_risk") == 0) &
        (F.col("threshold_prediction") == 1)
    ).count()

    fn = df_scored.filter(
        (F.col("late_delivery_risk") == 1) &
        (F.col("threshold_prediction") == 0)
    ).count()

    tn = df_scored.filter(
        (F.col("late_delivery_risk") == 0) &
        (F.col("threshold_prediction") == 0)
    ).count()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0 else 0
    )

    threshold_results.append((
        threshold,
        precision,
        recall,
        f1,
        tp,
        fp,
        fn,
        tn
    ))

df_threshold_results = spark.createDataFrame(
    threshold_results,
    [
        "threshold",
        "precision",
        "recall",
        "f1_score",
        "true_positives",
        "false_positives",
        "false_negatives",
        "true_negatives"
    ]
)

display(df_threshold_results.orderBy("threshold"))

# COMMAND ----------

threshold_results_extended = (
    df_threshold_results
    .withColumn(
        "specificity",
        F.col("true_negatives") /
        (F.col("true_negatives") + F.col("false_positives"))
    )
    .withColumn(
        "accuracy",
        (
            F.col("true_positives") +
            F.col("true_negatives")
        ) /
        (
            F.col("true_positives") +
            F.col("false_positives") +
            F.col("false_negatives") +
            F.col("true_negatives")
        )
    )
    .withColumn(
        "predicted_late_rate",
        (
            F.col("true_positives") +
            F.col("false_positives")
        ) / 50848
    )
)

display(
    threshold_results_extended.orderBy("threshold")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Threshold Analysis — Results and Business Interpretation
# MAGIC
# MAGIC The threshold analysis revealed a clear trade-off between detecting late deliveries and generating false positive alerts.
# MAGIC
# MAGIC At the default threshold of 0.50, the model achieved 88.66% precision and 57.49% recall for late deliveries. Reducing the threshold to 0.40 increased recall to 84.90%, but also increased the proportion of orders flagged as potentially late to 78.27%.
# MAGIC
# MAGIC A threshold of 0.45 was identified as a preliminary operational candidate. It achieved 76.02% precision and 64.14% recall, with approximately 48.06% of orders flagged for potential intervention.
# MAGIC
# MAGIC This threshold provides an intermediate balance between identifying late deliveries and limiting unnecessary operational alerts.
# MAGIC
# MAGIC The final threshold selection would require additional information about the operational cost of false positive alerts, undetected delays, and available intervention capacity.
# MAGIC
# MAGIC The threshold analysis was performed using the validation dataset. The test dataset remains reserved for final model evaluation.

# COMMAND ----------

(
    threshold_results_extended
    .write
    .format("delta")
    .mode("overwrite")
    .saveAsTable("workspace.default.ml_threshold_analysis")
)

# COMMAND ----------

spark.table(
    "workspace.default.ml_threshold_analysis"
).orderBy("threshold").show()

# COMMAND ----------


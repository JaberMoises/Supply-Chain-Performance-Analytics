# Databricks notebook source
from pyspark.sql import functions as F

df_delivery = spark.table(
    "workspace.default.gold_delivery_base"
)

# COMMAND ----------

from pyspark.sql import functions as F

candidate_columns = [
    "shipping_mode",
    "days_for_shipment_scheduled",
    "market",
    "order_region",
    "category_name",
    "department_name",
    "order_item_quantity",
    "order_item_product_price",
    "order_item_discount_rate",
    "order_date"
]

profile_results = []

for column_name in candidate_columns:
    profile = df_delivery.agg(
        F.count("*").alias("total_records"),
        F.count(
            F.when(F.col(column_name).isNull(), 1)
        ).alias("null_records"),
        F.countDistinct(column_name).alias("distinct_values")
    ).first()

    profile_results.append((
        column_name,
        profile["total_records"],
        profile["null_records"],
        profile["distinct_values"]
    ))

df_feature_profile = spark.createDataFrame(
    profile_results,
    [
        "column_name",
        "total_records",
        "null_records",
        "distinct_values"
    ]
)

display(df_feature_profile)

# COMMAND ----------

df_ml_base = (
    df_delivery
    .select(
        "order_item_id",
        "order_id",
        "late_delivery_risk",
        "shipping_mode",
        "days_for_shipment_scheduled",
        "market",
        "order_region",
        "category_name",
        "department_name",
        "order_item_quantity",
        "order_item_product_price",
        "order_item_discount_rate",
        "order_date"
    )
    .withColumn(
        "order_year",
        F.year("order_date")
    )
    .withColumn(
        "order_month",
        F.month("order_date")
    )
    .withColumn(
        "order_day_of_week",
        F.dayofweek("order_date")
    )
    .withColumn(
        "order_hour",
        F.hour("order_date")
    )
)

display(df_ml_base.limit(10))

# COMMAND ----------

print("Total records:", df_ml_base.count())

print(
    "Unique order items:",
    df_ml_base.select("order_item_id").distinct().count()
)

print(
    "Unique orders:",
    df_ml_base.select("order_id").distinct().count()
)

print(
    "Null values:",
    df_ml_base.select([
        F.count(
            F.when(F.col(c).isNull(), c)
        ).alias(c)
        for c in df_ml_base.columns
    ]).first().asDict()
)

# COMMAND ----------

df_order_check = (
    df_ml_base
    .groupBy("order_id")
    .agg(
        F.count("*").alias("items_per_order"),
        F.countDistinct("order_date").alias("distinct_order_dates"),
        F.countDistinct("late_delivery_risk").alias("distinct_target_values"),
        F.min("order_date").alias("first_order_date"),
        F.max("order_date").alias("last_order_date")
    )
)

df_order_check.agg(
    F.count("*").alias("total_orders"),
    F.sum(
        F.when(F.col("distinct_order_dates") > 1, 1).otherwise(0)
    ).alias("orders_with_multiple_dates"),
    F.sum(
        F.when(F.col("distinct_target_values") > 1, 1).otherwise(0)
    ).alias("orders_with_multiple_targets"),
    F.max("items_per_order").alias("max_items_per_order")
).display()

# COMMAND ----------

df_ml_base.groupBy("order_year").agg(
    F.count("*").alias("total_records"),
    F.countDistinct("order_id").alias("unique_orders"),
    F.sum(
        F.when(F.col("late_delivery_risk") == 1, 1).otherwise(0)
    ).alias("late_records"),
    F.round(
        F.avg("late_delivery_risk") * 100, 2
    ).alias("late_delivery_rate")
).orderBy("order_year").display()

# COMMAND ----------

df_ml_base.agg(
    F.min("order_date").alias("first_order_date"),
    F.max("order_date").alias("last_order_date")
).display()

# COMMAND ----------

# MAGIC %md
# MAGIC Separación
# MAGIC
# MAGIC - Train : 2015 - 216
# MAGIC - Validation : 2017
# MAGIC - Test : Enero 2018

# COMMAND ----------

df_train = df_ml_base.filter( 
    F.col("order_year").isin(2015, 2016)
)

df_validation = df_ml_base.filter(
    F.col("order_year") == 2017
)

df_test = df_ml_base.filter(
    F.col("order_year") == 2018
)

# COMMAND ----------

def summarize_dataset(df, dataset_name):
    return (
        df.agg(
            F.count("*").alias("total_records"),
            F.countDistinct("order_id").alias("unique_orders"),
            F.round(
                F.avg("late_delivery_risk") * 100, 2
            ).alias("late_delivery_rate")
        )
        .withColumn("dataset", F.lit(dataset_name))
    )

df_split_summary = (
    summarize_dataset(df_train, "Train")
    .unionByName(summarize_dataset(df_validation, "Validation"))
    .unionByName(summarize_dataset(df_test, "Test"))
)

display(df_split_summary)

# COMMAND ----------

train_orders = df_train.select("order_id").distinct()
validation_orders = df_validation.select("order_id").distinct()
test_orders = df_test.select("order_id").distinct()

train_validation_overlap = train_orders.join(
    validation_orders, "order_id", "inner"
).count()

train_test_overlap = train_orders.join(
    test_orders, "order_id", "inner"
).count()

validation_test_overlap = validation_orders.join(
    test_orders, "order_id", "inner"
).count()

print("Train - Validation:", train_validation_overlap)
print("Train - Test:", train_test_overlap)
print("Validation - Test:", validation_test_overlap)

# COMMAND ----------

# MAGIC %md
# MAGIC Preparación Features

# COMMAND ----------

feature_columns = [
    "shipping_mode",
    "days_for_shipment_scheduled",
    "market",
    "order_region",
    "category_name",
    "department_name",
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

# MAGIC %md
# MAGIC Creación de DataFrames finales

# COMMAND ----------

df_train_model = df_train.select(
    *feature_columns,
    target_column
)

df_validation_model = df_validation.select(
    *feature_columns,
    target_column
)

df_test_model = df_test.select(
    *feature_columns,
    target_column
)

# COMMAND ----------

df_train_model.printSchema()

# COMMAND ----------

categorical_columns = [
    "shipping_mode",
    "market",
    "order_region",
    "category_name",
    "department_name"
]

for column_name in categorical_columns:
    print(f"\nVariable: {column_name}")
    display(
        df_train_model
        .groupBy(column_name)
        .count()
        .orderBy(F.desc("count"))
    )

# COMMAND ----------

categorical_columns = [
    "shipping_mode",
    "market",
    "order_region",
    "category_name",
    "department_name"
]

from pyspark.sql import functions as F

def clean_ml_features(df):
    for column_name in categorical_columns:
        df = df.withColumn(
            column_name,
            F.regexp_replace(
                F.trim(F.col(column_name)),
                r"\s+",
                " "
            )
        )
    return df

df_train_model = clean_ml_features(df_train_model)
df_validation_model = clean_ml_features(df_validation_model)
df_test_model = clean_ml_features(df_test_model)

# COMMAND ----------

numeric_decimal_columns = [
    "order_item_product_price",
    "order_item_discount_rate"
]

def cast_numeric_features(df):
    for column_name in numeric_decimal_columns:
        df = df.withColumn(
            column_name,
            F.col(column_name).cast("double")
        )
    return df

df_train_model = cast_numeric_features(df_train_model)
df_validation_model = cast_numeric_features(df_validation_model)
df_test_model = cast_numeric_features(df_test_model)

# COMMAND ----------

for column_name in categorical_columns:
    print(f"\nVariable: {column_name}")

    display(
        df_train_model
        .groupBy(column_name)
        .count()
        .orderBy(F.desc("count"))
    )

    print(
        "Categorías únicas:",
        df_train_model.select(column_name).distinct().count()
    )

# COMMAND ----------

df_train_model.printSchema()

# COMMAND ----------

for name, df in [
    ("Train", df_train_model),
    ("Validation", df_validation_model),
    ("Test", df_test_model)
]:
    null_count = df.select(
        F.sum(
            F.when(
                F.col("late_delivery_risk").isNull(),
                1
            ).otherwise(0)
        ).alias("null_targets")
    ).first()["null_targets"]

    print(
        name,
        "| Records:", df.count(),
        "| Null targets:", null_count
    )

# COMMAND ----------

# MAGIC %md
# MAGIC # Save Machine Learning Datasets
# MAGIC
# MAGIC Persist the prepared training, validation, and test datasets
# MAGIC as Delta tables to make them reusable across notebooks.

# COMMAND ----------

df_train_model.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable("workspace.default.ml_train")

df_validation_model.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable("workspace.default.ml_validation")

df_test_model.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable("workspace.default.ml_test")

# COMMAND ----------


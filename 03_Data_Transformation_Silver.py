# Databricks notebook source

from pyspark.sql import functions as F
from pyspark.sql.types import DecimalType
import re

# 1. Definir función para normalizar nombres de columnas
def normalize_column_name(name):
    name = name.strip().lower()
    name = re.sub(r"[^a-zA-Z0-9]+", "_", name)
    name = re.sub(r"_+", "_", name)
    return name.strip("_")


# 2. Leer el CSV original con la codificación correcta
main_file = "/Volumes/workspace/default/supply_chain_raw/DataCoSupplyChainDataset.csv"

df_raw_latin1 = (
    spark.read.format("csv")
    .option("header", "true")
    .option("inferSchema", "false")
    .option("encoding", "ISO-8859-1")
    .option("mode", "PERMISSIVE")
    .option("quote", '"')
    .option("escape", '"')
    .load(main_file)
)


# 3. Normalizar los nombres de las columnas
df_normalized = df_raw_latin1

for old_name in df_raw_latin1.columns:
    new_name = normalize_column_name(old_name)
    df_normalized = df_normalized.withColumnRenamed(
        old_name, new_name
    )


# 4. Definir columnas necesarias para el análisis
selected_columns = [
    "type",
    "days_for_shipping_real",
    "days_for_shipment_scheduled",
    "benefit_per_order",
    "sales_per_customer",
    "delivery_status",
    "late_delivery_risk",
    "category_id",
    "category_name",
    "department_id",
    "department_name",
    "market",
    "order_city",
    "order_country",
    "order_customer_id",
    "order_date_dateorders",
    "order_id",
    "order_item_cardprod_id",
    "order_item_discount",
    "order_item_discount_rate",
    "order_item_id",
    "order_item_product_price",
    "order_item_profit_ratio",
    "order_item_quantity",
    "sales",
    "order_item_total",
    "order_profit_per_order",
    "order_region",
    "order_state",
    "order_status",
    "product_card_id",
    "product_category_id",
    "product_name",
    "product_price",
    "product_status",
    "shipping_date_dateorders",
    "shipping_mode"
]


# 5. Seleccionar las columnas del CSV
df_silver = df_normalized.select(*selected_columns)


# 6. Recuperar metadatos de la tabla Bronze
df_bronze_metadata = (
    spark.table("workspace.default.bronze_supply_chain")
    .select(
        "order_item_id",
        "_source_file",
        "_ingested_at"
    )
)

df_silver = df_silver.join(
    df_bronze_metadata,
    on="order_item_id",
    how="left"
)


# 7. Comprobar resultado
print("Columnas seleccionadas:", len(df_silver.columns))
print("Registros:", df_silver.count())

display(df_silver.limit(5))


# COMMAND ----------


# Convertir fechas a timestamp
df_silver = (
    df_silver
    .withColumn(
        "order_date",
        F.to_timestamp("order_date_dateorders", "M/d/yyyy H:mm")
    )
    .withColumn(
        "shipping_date",
        F.to_timestamp("shipping_date_dateorders", "M/d/yyyy H:mm")
    )
)

# Convertir variables numéricas
integer_columns = [
    "days_for_shipping_real",
    "days_for_shipment_scheduled",
    "late_delivery_risk",
    "category_id",
    "department_id",
    "order_item_quantity",
    "order_item_id",
    "product_status"
]

for column in integer_columns:
    df_silver = df_silver.withColumn(
        column,
        F.col(column).cast("int")
    )

decimal_columns = [
    "benefit_per_order",
    "sales_per_customer",
    "order_item_discount",
    "order_item_discount_rate",
    "order_item_product_price",
    "order_item_profit_ratio",
    "sales",
    "order_item_total",
    "order_profit_per_order",
    "product_price"
]

for column in decimal_columns:
    df_silver = df_silver.withColumn(
        column,
        F.col(column).cast(DecimalType(18, 4))
    )

# Eliminar las columnas originales de fecha en formato string
df_silver = df_silver.drop(
    "order_date_dateorders",
    "shipping_date_dateorders"
)

display(df_silver.limit(5))


# COMMAND ----------


# Revisar esquema
df_silver.printSchema()

# Revisar fechas que no pudieron convertirse
date_validation = df_silver.agg(
    F.sum(
        F.when(F.col("order_date").isNull(), 1).otherwise(0)
    ).alias("invalid_order_dates"),
    F.sum(
        F.when(F.col("shipping_date").isNull(), 1).otherwise(0)
    ).alias("invalid_shipping_dates")
)

display(date_validation)


# COMMAND ----------


from pyspark.sql import functions as F

main_file = (
    "/Volumes/workspace/default/supply_chain_raw/"
    "DataCoSupplyChainDataset.csv"
)

# Leer nuevamente el CSV usando ISO-8859-1
df_latin1 = (
    spark.read
    .format("csv")
    .option("header", "true")
    .option("inferSchema", "false")
    .option("encoding", "ISO-8859-1")
    .option("mode", "PERMISSIVE")
    .option("quote", '"')
    .option("escape", '"')
    .load(main_file)
)

# Comparar algunos campos geográficos
display(
    df_latin1.select(
        "Order Country",
        "Order State",
        "Order City"
    ).limit(25)
)


# COMMAND ----------


numeric_columns = integer_columns + decimal_columns

cast_validation = []

for column in numeric_columns:
    cast_validation.append(
        F.sum(
            F.when(F.col(column).isNull(), 1).otherwise(0)
        ).alias(column)
    )

df_cast_quality = df_silver.agg(*cast_validation)

display(df_cast_quality)


# COMMAND ----------


import re

def normalize_column_name(name):
    name = name.strip().lower()
    name = re.sub(r"[^a-zA-Z0-9]+", "_", name)
    name = re.sub(r"_+", "_", name)
    name = name.strip("_")
    return name

print("Función normalize_column_name definida correctamente")


# COMMAND ----------


from pyspark.sql import functions as F
from pyspark.sql.types import DecimalType

# Leer CSV con la codificación correcta
df_raw_latin1 = (
    spark.read
    .format("csv")
    .option("header", "true")
    .option("inferSchema", "false")
    .option("encoding", "ISO-8859-1")
    .option("mode", "PERMISSIVE")
    .option("quote", '"')
    .option("escape", '"')
    .load(main_file)
)

# Normalizar nombres de columnas
df_normalized = df_raw_latin1

for old_name in df_raw_latin1.columns:
    new_name = normalize_column_name(old_name)
    df_normalized = df_normalized.withColumnRenamed(
        old_name, new_name
    )

# Seleccionar columnas de análisis
df_silver = df_normalized.select(*selected_columns)

# Convertir fechas
df_silver = (
    df_silver
    .withColumn(
        "order_date",
        F.to_timestamp("order_date_dateorders", "M/d/yyyy H:mm")
    )
    .withColumn(
        "shipping_date",
        F.to_timestamp("shipping_date_dateorders", "M/d/yyyy H:mm")
    )
)

# Convertir columnas enteras
for column in integer_columns:
    df_silver = df_silver.withColumn(
        column,
        F.col(column).cast("int")
    )

# Convertir columnas decimales
for column in decimal_columns:
    df_silver = df_silver.withColumn(
        column,
        F.col(column).cast(DecimalType(18, 4))
    )

# Eliminar fechas originales en formato string
df_silver = df_silver.drop(
    "order_date_dateorders",
    "shipping_date_dateorders"
)

print("Registros:", df_silver.count())
print("Columnas:", len(df_silver.columns))

display(df_silver.limit(10))


# COMMAND ----------


# Recuperar los metadatos de Bronze
df_bronze_metadata = (
    spark.table("workspace.default.bronze_supply_chain")
    .select(
        "order_item_id",
        "_source_file",
        "_ingested_at"
    )
)

# Incorporar los metadatos mediante order_item_id
df_silver = df_silver.join(
    df_bronze_metadata,
    on="order_item_id",
    how="left"
)

# Comprobar las columnas
print("Total de columnas:", len(df_silver.columns))
print("_source_file:", "_source_file" in df_silver.columns)
print("_ingested_at:", "_ingested_at" in df_silver.columns)


# COMMAND ----------


from pyspark.sql import functions as F

df_silver.agg(
    F.count("*").alias("total_records"),
    F.countDistinct("order_item_id").alias("unique_order_items"),
    F.sum(
        F.when(F.col("_source_file").isNull(), 1).otherwise(0)
    ).alias("missing_source_file"),
    F.sum(
        F.when(F.col("_ingested_at").isNull(), 1).otherwise(0)
    ).alias("missing_ingestion_date"),
    F.sum(
        F.when(F.col("order_date").isNull(), 1).otherwise(0)
    ).alias("missing_order_date"),
    F.sum(
        F.when(F.col("shipping_date").isNull(), 1).otherwise(0)
    ).alias("missing_shipping_date")
).display()


# COMMAND ----------


(
    df_silver.write
    .format("delta")
    .mode("overwrite")
    .saveAsTable("workspace.default.silver_supply_chain")
)

print("Tabla Silver guardada correctamente")


# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SELECT
# MAGIC     COUNT(*) AS total_records,
# MAGIC     COUNT(DISTINCT order_item_id) AS unique_order_items,
# MAGIC     MIN(order_date) AS first_order_date,
# MAGIC     MAX(order_date) AS last_order_date
# MAGIC FROM workspace.default.silver_supply_chain;
# MAGIC

# COMMAND ----------


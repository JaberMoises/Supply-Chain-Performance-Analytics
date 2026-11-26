# Databricks notebook source
# MAGIC %sql
# MAGIC
# MAGIC CREATE VOLUME IF NOT EXISTS workspace.default.supply_chain_raw;

# COMMAND ----------


# Definir ruta del almacenamiento
volume_path = "/Volumes/workspace/default/supply_chain_raw"

# Listar archivos
files = dbutils.fs.ls(volume_path)

# Mostrar nombre y tamaño
for file in files:
    print(f"Archivo: {file.name}")
    print(f"Tamaño: {file.size:,} bytes")
    print("-" * 40)


# COMMAND ----------


# Ruta del dataset principal
main_file = f"{volume_path}/DataCoSupplyChainDataset.csv"

# Leer CSV
df_raw = (
    spark.read
    .format("csv")
    .option("header", "true")
    .option("inferSchema", "false")
    .option("mode", "PERMISSIVE")
    .option("quote", '"')
    .option("escape", '"')
    .load(main_file)
)

# Mostrar primeras 10 filas
display(df_raw.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Revisión de estructura

# COMMAND ----------


# Dimensiones
print("Total de registros:", df_raw.count())
print("Total de columnas:", len(df_raw.columns))

# Tipos de datos
df_raw.printSchema()

# Nombres de columnas
print(df_raw.columns)


# COMMAND ----------

# MAGIC %md
# MAGIC ## Guardado de datos en Bronze (Delta Lake)

# COMMAND ----------


import re
from pyspark.sql.functions import col

# Función para normalizar nombres de columnas
def normalize_column_name(name):
    name = name.strip().lower()
    name = re.sub(r"[^a-zA-Z0-9]+", "_", name)
    name = re.sub(r"_+", "_", name)
    name = name.strip("_")
    return name

# Renombrar columnas
df_normalized = df_raw

for old_name in df_raw.columns:
    new_name = normalize_column_name(old_name)
    df_normalized = df_normalized.withColumnRenamed(
        old_name, new_name
    )

# Revisar nombres resultantes
print(df_normalized.columns)

# COMMAND ----------


from pyspark.sql.functions import current_timestamp, col

df_bronze = (
    df_normalized
    .withColumn("_source_file", col("_metadata.file_path"))
    .withColumn("_ingested_at", current_timestamp())
)

# COMMAND ----------


(
    df_bronze.write
    .format("delta")
    .mode("overwrite")
    .saveAsTable("workspace.default.bronze_supply_chain")
)

print("Bronze table creada correctamente")


# COMMAND ----------

# MAGIC %md
# MAGIC ### Validación de tabla

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC SELECT
# MAGIC     COUNT(*) AS total_records,
# MAGIC     COUNT(DISTINCT order_id) AS unique_orders,
# MAGIC     COUNT(DISTINCT order_item_id) AS unique_order_items
# MAGIC FROM workspace.default.bronze_supply_chain;
# MAGIC

# COMMAND ----------

# MAGIC %sql
# MAGIC
# MAGIC DESCRIBE workspace.default.bronze_supply_chain;

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     COUNT(*) AS total_records,
# MAGIC     COUNT(DISTINCT order_item_id) AS unique_order_items,
# MAGIC     COUNT(*) - COUNT(DISTINCT order_item_id) AS possible_duplicates
# MAGIC FROM workspace.default.bronze_supply_chain;

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     COUNT(*) AS total_records,
# MAGIC     SUM(CASE WHEN order_id IS NULL OR TRIM(order_id) = '' THEN 1 ELSE 0 END) AS null_order_id,
# MAGIC     SUM(CASE WHEN order_item_id IS NULL OR TRIM(order_item_id) = '' THEN 1 ELSE 0 END) AS null_order_item_id,
# MAGIC     SUM(CASE WHEN order_date_dateorders IS NULL OR TRIM(order_date_dateorders) = '' THEN 1 ELSE 0 END) AS null_order_date,
# MAGIC     SUM(CASE WHEN shipping_date_dateorders IS NULL OR TRIM(shipping_date_dateorders) = '' THEN 1 ELSE 0 END) AS null_shipping_date,
# MAGIC     SUM(CASE WHEN late_delivery_risk IS NULL OR TRIM(late_delivery_risk) = '' THEN 1 ELSE 0 END) AS null_late_delivery_risk
# MAGIC FROM workspace.default.bronze_supply_chain;

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     late_delivery_risk,
# MAGIC     COUNT(*) AS total_records,
# MAGIC     ROUND(
# MAGIC         COUNT(*) * 100.0 /
# MAGIC         (SELECT COUNT(*) FROM workspace.default.bronze_supply_chain),
# MAGIC         2
# MAGIC     ) AS percentage
# MAGIC FROM workspace.default.bronze_supply_chain
# MAGIC GROUP BY late_delivery_risk
# MAGIC ORDER BY late_delivery_risk;

# COMMAND ----------


from pyspark.sql import functions as F

df_bronze = spark.table("workspace.default.bronze_supply_chain")

# Calcular distribución del riesgo
df_risk = (
    df_bronze
    .groupBy("late_delivery_risk")
    .agg(F.count("*").alias("total_records"))
)

# Calcular porcentaje
total_records = df_bronze.count()

df_risk = (
    df_risk
    .withColumn(
        "percentage",
        F.round(
            F.col("total_records") * 100 / total_records,
            2
        )
    )
    .orderBy("late_delivery_risk")
)

display(df_risk)


# COMMAND ----------


import matplotlib.pyplot as plt

# Convertir resultados de Spark a Pandas
pdf_risk = df_risk.toPandas()

# Etiquetas
labels = [
    "No delivery risk (0)",
    "Delivery risk (1)"
]

# Valores
values = pdf_risk["total_records"]

# Crear gráfica
plt.figure(figsize=(8, 6))

plt.pie(
    values,
    labels=labels,
    autopct="%1.2f%%",
    startangle=90
)

plt.title("Distribution of Late Delivery Risk")
plt.axis("equal")

plt.show()


# COMMAND ----------

# MAGIC %md
# MAGIC
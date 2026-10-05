import time
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, udf, unix_timestamp
from pyspark.sql.types import DoubleType

spark = (
    SparkSession.builder
    .appName("UDF_Microbenchmark")
    .master("local[*]")
    .config("spark.driver.memory", "4g")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")

# Actual Taxi data — first 1M rows
df = (
    spark.read.parquet("data/*.parquet")
    .select("trip_distance", "tpep_pickup_datetime", "tpep_dropoff_datetime")
    .limit(1_000_000)
)

df = df.withColumn(
    "duration_hours",
    (
        unix_timestamp("tpep_dropoff_datetime")
        - unix_timestamp("tpep_pickup_datetime")
    ) / 3600.0
).filter(
    (col("trip_distance") >= 0) &
    (col("duration_hours") > 0)
).cache()

n = df.count()
print(f"\nRows benchmarked: {n:,}")

# ---------------- UDF ----------------
def average_speed(distance, duration):
    if distance is None or duration is None or duration <= 0:
        return None
    return float(distance / duration)

speed_udf = udf(average_speed, DoubleType())

start = time.time()
df.withColumn(
    "speed",
    speed_udf(col("trip_distance"), col("duration_hours"))
).agg({"speed": "sum"}).collect()
udf_time = time.time() - start

# ---------------- Native Spark ----------------
start = time.time()
df.withColumn(
    "speed",
    col("trip_distance") / col("duration_hours")
).agg({"speed": "sum"}).collect()
native_time = time.time() - start

print("\n========== RESULTS ==========")
print(f"Spark Python UDF:       {udf_time:.3f} seconds")
print(f"Spark native expression: {native_time:.3f} seconds")
print(f"UDF / Native ratio:     {udf_time / native_time:.2f}x")

spark.stop()

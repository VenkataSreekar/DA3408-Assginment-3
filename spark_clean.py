from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    to_timestamp,
    unix_timestamp,
    udf,
    broadcast
)
from pyspark.sql.types import DoubleType

import time


# ============================================================
# 1. Create Spark Session
# ============================================================

spark = (
    SparkSession.builder
    .appName("NYC_Taxi_Cleaning_Spark")
    .master("spark://10.149.11.59:7077")
    .config("spark.driver.memory", "3g")
    .config("spark.executor.memory", "1g")
    .config("spark.sql.shuffle.partitions", "64")
    .config("spark.local.dir", "/home/sreekar/spark_tmp")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


# ============================================================
# 2. Paths
# ============================================================

DATA_PATH = "data/*.parquet"
ZONE_PATH = "data/taxi_zone_lookup.csv"
OUTPUT_PATH = "output/spark_cleaned"


# ============================================================
# 3. Start overall timer
# ============================================================

start_time = time.time()


# ============================================================
# 4. INGESTION
# ============================================================

print("\n========== INGESTION ==========")

ingestion_start = time.time()

trips = spark.read.parquet(DATA_PATH)

print("Number of columns:", len(trips.columns))
print("Columns:")
print(trips.columns)

print("Dataset successfully loaded.")

ingestion_end = time.time()

print(f"Ingestion configuration time: "
      f"{ingestion_end - ingestion_start:.2f} seconds")


# ============================================================
# 5. CLEANSING
# ============================================================

print("\n========== CLEANSING ==========")

cleansing_start = time.time()


# ------------------------------------------------------------
# 5.1 Remove rows containing null values in required columns
# ------------------------------------------------------------

required_columns = [
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "trip_distance",
    "PULocationID",
    "DOLocationID"
]

trips = trips.dropna(
    subset=required_columns
)

print("Null removal configured.")


# ------------------------------------------------------------
# 5.2 Remove duplicate trips
# ------------------------------------------------------------

trips = trips.dropDuplicates([
    "VendorID",
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "PULocationID",
    "DOLocationID",
    "trip_distance",
    "total_amount"
])

print("Duplicate removal configured.")


# ------------------------------------------------------------
# 5.3 Convert timestamps
# ------------------------------------------------------------

trips = (
    trips
    .withColumn(
        "pickup_timestamp",
        to_timestamp(col("tpep_pickup_datetime"))
    )
    .withColumn(
        "dropoff_timestamp",
        to_timestamp(col("tpep_dropoff_datetime"))
    )
)


# ------------------------------------------------------------
# 5.4 Calculate trip duration
# ------------------------------------------------------------

trips = trips.withColumn(
    "trip_duration_hours",
    (
        unix_timestamp("dropoff_timestamp")
        - unix_timestamp("pickup_timestamp")
    ) / 3600.0
)


# ------------------------------------------------------------
# 5.5 Remove invalid trips
# ------------------------------------------------------------

trips = trips.filter(
    (col("trip_distance") >= 0) &
    (col("trip_duration_hours") > 0)
)

print("Invalid-trip filtering configured.")


cleansing_end = time.time()

print(
    f"Cleansing configuration time: "
    f"{cleansing_end - cleansing_start:.2f} seconds"
)


# ============================================================
# 6. PYTHON UDF — AVERAGE SPEED
# ============================================================

print("\n========== PYTHON UDF ==========")


# ------------------------------------------------------------
# Custom Python function
# ------------------------------------------------------------

def calculate_average_speed(distance, duration):
    """
    Calculate average speed in miles per hour.

    Parameters
    ----------
    distance : float
        Trip distance in miles.

    duration : float
        Trip duration in hours.

    Returns
    -------
    float or None
        Average speed in miles per hour.
    """

    if distance is None or duration is None:
        return None

    if duration <= 0:
        return None

    return float(distance / duration)


# ------------------------------------------------------------
# Register Python UDF
# ------------------------------------------------------------

average_speed_udf = udf(
    calculate_average_speed,
    DoubleType()
)


# ------------------------------------------------------------
# Apply Python UDF
# ------------------------------------------------------------

udf_start = time.time()

trips = trips.withColumn(
    "average_speed_mph",
    average_speed_udf(
        col("trip_distance"),
        col("trip_duration_hours")
    )
)

print("Python UDF configured.")

udf_end = time.time()

print(
    f"Python UDF configuration time: "
    f"{udf_end - udf_start:.2f} seconds"
)


# ============================================================
# 7. LOCATION ZONE TABLE
# ============================================================

print("\n========== ZONE TABLE ==========")

zones = spark.read.csv(
    ZONE_PATH,
    header=True,
    inferSchema=True
)

zones.printSchema()
zones.show(5)


# ============================================================
# 8. JOIN WITH LOCATION TABLE
# ============================================================

print("\n========== JOIN ==========")

join_start = time.time()


# ------------------------------------------------------------
# Pickup location table
# ------------------------------------------------------------

pickup_zones = zones.select(
    col("LocationID").alias("PULocationID"),
    col("Borough").alias("PU_Borough"),
    col("Zone").alias("PU_Zone"),
    col("service_zone").alias("PU_service_zone")
)


# ------------------------------------------------------------
# Dropoff location table
# ------------------------------------------------------------

dropoff_zones = zones.select(
    col("LocationID").alias("DOLocationID"),
    col("Borough").alias("DO_Borough"),
    col("Zone").alias("DO_Zone"),
    col("service_zone").alias("DO_service_zone")
)


# ------------------------------------------------------------
# Pickup join
# ------------------------------------------------------------

trips = trips.join(
    broadcast(pickup_zones),
    on="PULocationID",
    how="left"
)


# ------------------------------------------------------------
# Dropoff join
# ------------------------------------------------------------

trips = trips.join(
    broadcast(dropoff_zones),
    on="DOLocationID",
    how="left"
)

print("Pickup and dropoff zone joins configured.")

join_end = time.time()

print(
    f"Join configuration time: "
    f"{join_end - join_start:.2f} seconds"
)


# ============================================================
# 9. SELECT FINAL COLUMNS
# ============================================================

print("\n========== FINAL DATA ==========")

final_columns = [
    "VendorID",
    "pickup_timestamp",
    "dropoff_timestamp",
    "passenger_count",
    "trip_distance",
    "trip_duration_hours",
    "average_speed_mph",
    "PULocationID",
    "PU_Borough",
    "PU_Zone",
    "PU_service_zone",
    "DOLocationID",
    "DO_Borough",
    "DO_Zone",
    "DO_service_zone",
    "payment_type",
    "fare_amount",
    "tip_amount",
    "total_amount"
]

result = trips.select(*final_columns)


# ------------------------------------------------------------
# Show schema
# ------------------------------------------------------------

result.printSchema()


# ============================================================
# 10. EXPORT TO PARQUET
# ============================================================

print("\n========== EXPORT ==========")

export_start = time.time()

result.write \
    .mode("overwrite") \
    .parquet(OUTPUT_PATH)

export_end = time.time()

print(
    f"Export time: "
    f"{export_end - export_start:.2f} seconds"
)


# ============================================================
# 11. TOTAL EXECUTION TIME
# ============================================================

end_time = time.time()

total_time = end_time - start_time

print("\n======================================")
print("Spark pipeline completed successfully")
print("======================================")

print(f"Total execution time: {total_time:.2f} seconds")
print(f"Output: {OUTPUT_PATH}")

print("======================================")


# ============================================================
# 12. Stop Spark
# ============================================================

spark.stop()
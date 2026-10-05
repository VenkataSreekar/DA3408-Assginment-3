import time
import pandas as pd
import ray

# Connect to the existing Ray cluster
ray.init(address="auto")

DATA_DIR = "data"

# Read actual NYC Taxi data
ds = ray.data.read_parquet(
    DATA_DIR,
    columns=[
        "trip_distance",
        "tpep_pickup_datetime",
        "tpep_dropoff_datetime",
    ],
    override_num_blocks=16,
)

# Prepare duration
def prepare_batch(df):
    df = df.dropna(
        subset=[
            "trip_distance",
            "tpep_pickup_datetime",
            "tpep_dropoff_datetime",
        ]
    ).copy()

    df["tpep_pickup_datetime"] = pd.to_datetime(
        df["tpep_pickup_datetime"],
        errors="coerce",
    )
    df["tpep_dropoff_datetime"] = pd.to_datetime(
        df["tpep_dropoff_datetime"],
        errors="coerce",
    )

    duration = (
        df["tpep_dropoff_datetime"]
        - df["tpep_pickup_datetime"]
    ).dt.total_seconds() / 3600.0

    df["trip_duration_hours"] = duration

    df = df[
        (df["trip_distance"] >= 0)
        & (df["trip_duration_hours"] > 0)
    ]

    return df[
        ["trip_distance", "trip_duration_hours"]
    ]


ds = ds.map_batches(
    prepare_batch,
    batch_format="pandas",
    batch_size=25_000,
)

# Materialize prepared data so preparation isn't included
# in either benchmark.
ds = ds.materialize()

rows = ds.count()

print()
print("=" * 45)
print(f"Rows benchmarked: {rows:,}")
print("=" * 45)


# ---------------------------------------------------------
# 1. Python row-wise function
# ---------------------------------------------------------
def python_speed(df):
    df = df.copy()

    df["average_speed_mph"] = [
        float(distance / duration)
        if duration > 0 else None
        for distance, duration in zip(
            df["trip_distance"],
            df["trip_duration_hours"],
        )
    ]

    return df


start = time.time()

result = ds.map_batches(
    python_speed,
    batch_format="pandas",
    batch_size=25_000,
)

# Force execution
result.count()

python_time = time.time() - start


# ---------------------------------------------------------
# 2. Pandas vectorized expression
# ---------------------------------------------------------
def vectorized_speed(df):
    df = df.copy()

    df["average_speed_mph"] = (
        df["trip_distance"]
        / df["trip_duration_hours"]
    )

    return df


start = time.time()

result = ds.map_batches(
    vectorized_speed,
    batch_format="pandas",
    batch_size=25_000,
)

# Force execution
result.count()

vectorized_time = time.time() - start


# ---------------------------------------------------------
# Results
# ---------------------------------------------------------
print()
print("=" * 45)
print("RAY UDF / NATIVE BENCHMARK")
print("=" * 45)

print(
    f"Ray Python row-wise:       {python_time:.3f} seconds"
)

print(
    f"Ray vectorized expression: {vectorized_time:.3f} seconds"
)

print(
    f"Python / Vectorized ratio:  "
    f"{python_time / vectorized_time:.2f}x"
)

print("=" * 45)

ray.shutdown()
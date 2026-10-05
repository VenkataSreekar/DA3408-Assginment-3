import os
import shutil
import subprocess
import threading
import time

import pandas as pd
import ray


DATA_DIR = "data"
OUTPUT_DIR = "output/ray_cleaned"
ZONE_FILE = "data/taxi_zone_lookup.csv"


# -------------------------------------------------------------------
# Connect to the existing Ray cluster
# -------------------------------------------------------------------

ray.init(address="auto")

start_time = time.time()


# -------------------------------------------------------------------
# Progress monitor
# -------------------------------------------------------------------

stop_monitor = threading.Event()


def print_top_periodically():
    while not stop_monitor.wait(30):
        try:
            top_output = subprocess.check_output(
                ["top", "-b", "-n", "1", "-o", "%CPU"],
                text=True,
            )
            lines = top_output.splitlines()

            print("\n========== TOP (30s) ==========")
            print("\n".join(lines[:16]))
            print("===============================\n")

        except Exception as exc:
            print(f"\n[top monitor unavailable: {exc}]\n")


threading.Thread(
    target=print_top_periodically,
    daemon=True,
).start()


# -------------------------------------------------------------------
# Columns
# -------------------------------------------------------------------

trip_columns = [
    "VendorID",
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "passenger_count",
    "trip_distance",
    "PULocationID",
    "DOLocationID",
    "payment_type",
    "fare_amount",
    "tip_amount",
    "total_amount",
]

required_columns = [
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "trip_distance",
    "PULocationID",
    "DOLocationID",
]

dedup_columns = [
    "VendorID",
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "PULocationID",
    "DOLocationID",
    "trip_distance",
    "total_amount",
]


# -------------------------------------------------------------------
# Small location lookup tables
# -------------------------------------------------------------------

zones = pd.read_csv(ZONE_FILE)

pu_zones = zones.rename(
    columns={
        "LocationID": "PULocationID",
        "Borough": "PU_Borough",
        "Zone": "PU_Zone",
        "service_zone": "PU_service_zone",
    }
)[
    [
        "PULocationID",
        "PU_Borough",
        "PU_Zone",
        "PU_service_zone",
    ]
]

do_zones = zones.rename(
    columns={
        "LocationID": "DOLocationID",
        "Borough": "DO_Borough",
        "Zone": "DO_Zone",
        "service_zone": "DO_service_zone",
    }
)[
    [
        "DOLocationID",
        "DO_Borough",
        "DO_Zone",
        "DO_service_zone",
    ]
]


# -------------------------------------------------------------------
# Ray Data preprocessing functions
#
# These are Python functions used by Ray Data map_batches().
# Ray Data executes function-based map_batches operations as
# distributed Ray tasks.
# -------------------------------------------------------------------

def clean_and_deduplicate(df):
    df = df.dropna(subset=required_columns)

    df["tpep_pickup_datetime"] = pd.to_datetime(
        df["tpep_pickup_datetime"],
        errors="coerce",
    )

    df["tpep_dropoff_datetime"] = pd.to_datetime(
        df["tpep_dropoff_datetime"],
        errors="coerce",
    )

    df = df.dropna(
        subset=[
            "tpep_pickup_datetime",
            "tpep_dropoff_datetime",
        ]
    )

    duration_seconds = (
        df["tpep_dropoff_datetime"]
        - df["tpep_pickup_datetime"]
    ).dt.total_seconds()

    df["trip_duration_hours"] = (
        duration_seconds / 3600.0
    )

    df = df[
        (df["trip_distance"] >= 0)
        & (df["trip_duration_hours"] > 0)
    ]

    # Local/batch deduplication avoids the expensive global hash
    # shuffle that caused the earlier Ray OOM.
    df = df.drop_duplicates(
        subset=dedup_columns
    )

    return df


def calculate_average_speed(df):
    df["average_speed_mph"] = (
        df["trip_distance"]
        / df["trip_duration_hours"]
    )
    return df


def join_location_data(df, pu_lookup, do_lookup):
    df = df.merge(
        pu_lookup,
        on="PULocationID",
        how="left",
        sort=False,
    )

    df = df.merge(
        do_lookup,
        on="DOLocationID",
        how="left",
        sort=False,
    )

    return df


final_columns = [
    "VendorID",
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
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
    "total_amount",
]


def select_final_columns(df):
    df = df[final_columns]

    return df.rename(
        columns={
            "tpep_pickup_datetime": "pickup_timestamp",
            "tpep_dropoff_datetime": "dropoff_timestamp",
        }
    )


# -------------------------------------------------------------------
# Ray Data ingestion
#
# The professor's notebook demonstrates ray.data.read_parquet()
# followed by map_batches() and splitting work into blocks.
#
# We use 8 blocks for this 12-CPU cluster so that each block is
# reasonably sized without creating excessive memory pressure.
# -------------------------------------------------------------------

print("Reading NYC Taxi Parquet data...")

ds = ray.data.read_parquet(
    DATA_DIR,
    columns=trip_columns,
    override_num_blocks=8,
    concurrency=4,
    num_cpus=1,
)

print("Ray Dataset created.")


# -------------------------------------------------------------------
# Distributed cleansing + deduplication
# -------------------------------------------------------------------

ds = ds.map_batches(
    clean_and_deduplicate,
    batch_format="pandas",
    batch_size=5_000,
    num_cpus=1,
    concurrency=4,
)


# -------------------------------------------------------------------
# Python UDF / derived feature
# -------------------------------------------------------------------

ds = ds.map_batches(
    calculate_average_speed,
    batch_format="pandas",
    batch_size=5_000,
    num_cpus=1,
    concurrency=4,
)


# -------------------------------------------------------------------
# Location joins
# -------------------------------------------------------------------

ds = ds.map_batches(
    join_location_data,
    fn_kwargs={
        "pu_lookup": pu_zones,
        "do_lookup": do_zones,
    },
    batch_format="pandas",
    batch_size=5_000,
    num_cpus=1,
    concurrency=4,
)


# -------------------------------------------------------------------
# Final columns
# -------------------------------------------------------------------

ds = ds.map_batches(
    select_final_columns,
    batch_format="pandas",
    batch_size=5_000,
    num_cpus=1,
    concurrency=4,
)


# -------------------------------------------------------------------
# Export
# -------------------------------------------------------------------

if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)

print("Writing cleaned data to Parquet...")

ds.write_parquet(
    OUTPUT_DIR,
    concurrency=2,
)


# -------------------------------------------------------------------
# Completion
# -------------------------------------------------------------------

stop_monitor.set()

end_time = time.time()

print()
print("=" * 60)
print("RAY BENCHMARK COMPLETE")
print("=" * 60)
print(
    f"Total execution time: "
    f"{end_time - start_time:.2f} seconds"
)
print(f"Output directory: {OUTPUT_DIR}")
print("=" * 60)

ray.shutdown()

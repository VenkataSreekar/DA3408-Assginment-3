# DA3408 Assignment 3 — Spark vs Ray

Comparison of an NYC Taxi preprocessing pipeline using Apache Spark and Ray Data.

## Files

- `spark_clean.py` — Spark implementation
- `ray_clean.py` — Ray Data implementation
- `data/` — input Taxi data
- `output/` — generated Parquet output

## Run

### Spark
```bash
python spark_clean.py
```

### Ray
Start a Ray head + 2 workers, then:
```bash
python ray_clean.py
```

Ray Dashboard:
`http://10.149.11.59:8265`

Spark Master:
`http://10.149.11.59:8080`

## Pipeline

1. Read Taxi Parquet data
2. Remove nulls and invalid trips
3. Convert timestamps and calculate duration
4. Remove duplicates
5. Calculate average speed using Python
6. Join pickup/dropoff zone data
7. Export to Parquet

## Results

| Framework | Time |
|---|---:|
| Spark | 156.13 s |
| Ray | 1398.33 s |

Spark was faster in this experiment.

Ray output: 108,095,409 rows  
Spark output: 108,095,408 rows

The 1-row difference is due to Ray's batch-local deduplication versus Spark's global `dropDuplicates()`.

## Notes

- Benchmarks are from actual runs.
- Ray experienced significant memory pressure on the available laptop.
- Generated `output/` files should not be committed to GitHub.

"""Pandas vs Apache Spark benchmark on UCDP GED event data.

Both engines run the same four operations on the same CSV, with the data held
in memory before each timed operation:

    load              read the CSV into memory
    agg_country_year  group by country, region, year (events, deaths); the model's training table
    agg_grid          filter where_prec <= 2, group by 0.1 degree cell (events, deaths); the map table
    lag_join          attach previous-year events and deaths with a left self-join

Every engine/scale pair runs in its own process so peak memory is not shared.
Peak memory is the highest resident set size seen by a 50 ms sampler over the
process and its children, so the Spark figure includes the JVM.

Usage:
    python benchmark_spark.py --data ged_slim.csv --scales 1 5 10 --repeats 3 --out data

ged_slim.csv holds the columns year, country, region, latitude, longitude,
where_prec and best from GEDEvent_v26_1.csv. Scales above 1 repeat the rows,
so the input grows while the number of groups stays the same.
"""
import argparse
import csv
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

OPERATIONS = ["load", "agg_country_year", "agg_grid", "lag_join"]
COLUMN_TYPES = {"year": "int", "country": "str", "region": "str", "latitude": "float",
                "longitude": "float", "where_prec": "int", "best": "int"}
MARKER = "RESULT_JSON:"


class PeakMemory:
    """Track the peak resident memory of this process and all of its children."""

    def __init__(self, interval: float = 0.05):
        self.interval, self.peak, self._stop = interval, 0, threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self) -> int:
        me = psutil.Process(os.getpid())
        total = 0
        for p in [me] + me.children(recursive=True):
            try:
                total += p.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return total

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self._sample())
            time.sleep(self.interval)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self.peak = max(self.peak, self._sample())
        self._stop.set()
        self._thread.join()


class PandasEngine:
    name = "pandas"

    def start(self, args):
        pass

    def load(self, path):
        self.df = pd.read_csv(path)

    def agg_country_year(self):
        self.agg = self.df.groupby(["country", "region", "year"], as_index=False).agg(
            events=("best", "size"), deaths=("best", "sum"))
        self.results["agg_country_year"] = self.agg

    def prepare_lag(self):
        pass

    def agg_grid(self):
        f = self.df[self.df["where_prec"] <= 2]
        cells = pd.DataFrame({"ilat": np.floor(f["latitude"] * 10).astype("int64"),
                              "ilon": np.floor(f["longitude"] * 10).astype("int64"),
                              "best": f["best"]})
        self.results["agg_grid"] = cells.groupby(["ilat", "ilon"], as_index=False).agg(
            events=("best", "size"), deaths=("best", "sum"))

    def lag_join(self):
        prev = self.agg.rename(columns={"events": "prev_events", "deaths": "prev_deaths"})
        prev = prev.assign(year=prev["year"] + 1)
        joined = self.agg.merge(prev, on=["country", "region", "year"], how="left")
        self.results["lag_join"] = joined.fillna({"prev_events": 0, "prev_deaths": 0}).astype(
            {"prev_events": "int64", "prev_deaths": "int64"})

    def checksum(self, op):
        if op == "load":
            return {"rows": len(self.df), "best_sum": int(self.df["best"].sum())}
        r = self.results[op]
        out = {"rows": len(r), "events": int(r["events"].sum())}
        if op == "agg_country_year":
            out["deaths"] = int(r["deaths"].sum())
        elif op == "agg_grid":
            out["deaths"] = int(r["deaths"].sum())
            out["ilat_weighted"] = int((r["ilat"] * r["events"]).sum())
            out["ilon_weighted"] = int((r["ilon"] * r["events"]).sum())
        else:
            out["prev_events"] = int(r["prev_events"].sum())
            out["prev_deaths"] = int(r["prev_deaths"].sum())
        return out

    def stop(self):
        pass

    results = {}


class SparkEngine:
    name = "spark"
    results = {}

    def start(self, args):
        from pyspark.sql import SparkSession, functions as F
        self.F = F
        self.spark = (SparkSession.builder.master(f"local[{args.cores}]").appName("ged-benchmark")
                      .config("spark.driver.memory", args.spark_memory)
                      .config("spark.sql.shuffle.partitions", str(args.shuffle_partitions))
                      .config("spark.ui.enabled", "false").getOrCreate())
        self.spark.sparkContext.setLogLevel("ERROR")
        self.df = None

    def load(self, path):
        from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType
        kinds = {"int": IntegerType(), "float": DoubleType(), "str": StringType()}
        # Spark maps schema fields by position, so build the schema in file-header order.
        header = pd.read_csv(path, nrows=0).columns.tolist()
        schema = StructType([StructField(c, kinds[COLUMN_TYPES[c]]) for c in header])
        if self.df is not None:
            self.df.unpersist()
        self.df = self.spark.read.csv(path, header=True, schema=schema).cache()
        self.df.count()

    def _run(self, plan):
        # noop sink executes the whole plan without writing any file
        plan.write.format("noop").mode("overwrite").save()

    def agg_country_year(self):
        F = self.F
        plan = self.df.groupBy("country", "region", "year").agg(
            F.count(F.lit(1)).alias("events"), F.sum("best").alias("deaths"))
        self.results["agg_country_year"] = plan
        self._run(plan)

    def prepare_lag(self):
        # untimed: keep the first aggregation in memory, as the Pandas frame is
        self.agg = self.results["agg_country_year"].cache()
        self.agg.count()

    def agg_grid(self):
        F = self.F
        plan = (self.df.filter(F.col("where_prec") <= 2)
                .withColumn("ilat", F.floor(F.col("latitude") * 10))
                .withColumn("ilon", F.floor(F.col("longitude") * 10))
                .groupBy("ilat", "ilon")
                .agg(F.count(F.lit(1)).alias("events"), F.sum("best").alias("deaths")))
        self.results["agg_grid"] = plan
        self._run(plan)

    def lag_join(self):
        F = self.F
        prev = self.agg.select("country", "region", (F.col("year") + 1).alias("year"),
                               F.col("events").alias("prev_events"), F.col("deaths").alias("prev_deaths"))
        plan = (self.agg.join(prev, ["country", "region", "year"], "left")
                .fillna(0, subset=["prev_events", "prev_deaths"]))
        self.results["lag_join"] = plan
        self._run(plan)

    def checksum(self, op):
        F = self.F
        if op == "load":
            row = self.df.agg(F.count(F.lit(1)), F.sum("best")).first()
            return {"rows": int(row[0]), "best_sum": int(row[1])}
        plan = self.results[op]
        if op == "agg_country_year":
            row = plan.agg(F.count(F.lit(1)), F.sum("events"), F.sum("deaths")).first()
            return {"rows": int(row[0]), "events": int(row[1]), "deaths": int(row[2])}
        if op == "agg_grid":
            row = plan.agg(F.count(F.lit(1)), F.sum("events"), F.sum("deaths"),
                           F.sum(F.col("ilat") * F.col("events")), F.sum(F.col("ilon") * F.col("events"))).first()
            return {"rows": int(row[0]), "events": int(row[1]), "deaths": int(row[2]),
                    "ilat_weighted": int(row[3]), "ilon_weighted": int(row[4])}
        row = plan.agg(F.count(F.lit(1)), F.sum("events"), F.sum("prev_events"), F.sum("prev_deaths")).first()
        return {"rows": int(row[0]), "events": int(row[1]), "prev_events": int(row[2]), "prev_deaths": int(row[3])}

    def stop(self):
        self.spark.stop()


def timed_runs(fn, repeats):
    fn()  # warm-up, not recorded
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return times


def worker(args):
    engine = {"pandas": PandasEngine, "spark": SparkEngine}[args.worker]()
    engine.results = {}
    with PeakMemory() as mem:
        t0 = time.perf_counter()
        engine.start(args)
        startup = time.perf_counter() - t0
        ops = {}
        ops["load"] = {"times": timed_runs(lambda: engine.load(args.data), args.repeats)}
        ops["agg_country_year"] = {"times": timed_runs(engine.agg_country_year, args.repeats)}
        engine.prepare_lag()
        ops["agg_grid"] = {"times": timed_runs(engine.agg_grid, args.repeats)}
        ops["lag_join"] = {"times": timed_runs(engine.lag_join, args.repeats)}
        for op in OPERATIONS:
            ops[op]["check"] = engine.checksum(op)
        engine.stop()
    print(MARKER + json.dumps({"engine": engine.name, "startup_s": startup,
                               "peak_rss_mb": mem.peak / 1e6, "ops": ops}))


def run_worker(engine, path, args):
    cmd = [sys.executable, os.path.abspath(__file__), "--worker", engine, "--data", str(path),
           "--repeats", str(args.repeats), "--cores", str(args.cores),
           "--spark-memory", args.spark_memory, "--shuffle-partitions", str(args.shuffle_partitions)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    lines = [l for l in proc.stdout.splitlines() if l.startswith(MARKER)]
    if proc.returncode != 0 or not lines:
        sys.exit(f"{engine} worker failed (exit {proc.returncode}):\n{proc.stderr[-3000:]}\n{proc.stdout[-1000:]}")
    return json.loads(lines[-1][len(MARKER):])


def make_scaled_copy(src, factor, dst):
    with open(src, "rb") as f:
        header, body = f.readline(), f.read()
    if not body.endswith(b"\n"):
        body += b"\n"
    with open(dst, "wb") as g:
        g.write(header)
        for _ in range(factor):
            g.write(body)


def environment(args):
    def first_line(cmd):
        try:
            p = subprocess.run(cmd, capture_output=True, text=True)
            lines = (p.stderr + p.stdout).splitlines()
            return next((l for l in lines if "version" in l), lines[0])
        except (OSError, IndexError):
            return "not found"
    cpu = platform.processor()
    if os.path.exists("/proc/cpuinfo"):
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    try:
        import pyspark
        spark_version = pyspark.__version__
    except ImportError:
        spark_version = "not installed"
    return {
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "platform": platform.platform(), "cpu": cpu, "logical_cpus": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
        "python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
        "pyspark": spark_version, "java": first_line(["java", "-version"]),
        "scales": args.scales, "repeats": args.repeats, "warmup_runs": 1,
        "spark": {"master": f"local[{args.cores}]", "driver_memory": args.spark_memory,
                  "shuffle_partitions": args.shuffle_partitions, "ui_enabled": False},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="slim GED CSV")
    ap.add_argument("--scales", type=int, nargs="+", default=[1, 5, 10])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--engines", nargs="+", default=["pandas", "spark"], choices=["pandas", "spark"])
    ap.add_argument("--out", default="data", help="output directory")
    ap.add_argument("--cores", default="*", help="Spark local cores, e.g. 2 or *")
    ap.add_argument("--spark-memory", default="2g")
    ap.add_argument("--shuffle-partitions", type=int, default=8)
    ap.add_argument("--worker", choices=["pandas", "spark"], help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        return worker(args)

    rows, per_scale = [], {}
    with tempfile.TemporaryDirectory() as tmp:
        for scale in args.scales:
            path = args.data if scale == 1 else Path(tmp) / f"ged_x{scale}.csv"
            if scale != 1:
                make_scaled_copy(args.data, scale, path)
            per_scale[scale] = {}
            for engine in args.engines:
                print(f"scale {scale}x, {engine} ...", flush=True)
                per_scale[scale][engine] = run_worker(engine, path, args)
            if scale != 1:
                os.remove(path)

    for scale, results in per_scale.items():
        for engine, res in results.items():
            input_rows = res["ops"]["load"]["check"]["rows"]
            if engine == "spark":
                rows.append({"engine": engine, "scale": scale, "input_rows": input_rows, "operation": "startup",
                             "median_s": res["startup_s"], "min_s": res["startup_s"], "max_s": res["startup_s"],
                             "peak_rss_mb": res["peak_rss_mb"], "output_match": ""})
            for op in OPERATIONS:
                t = res["ops"][op]["times"]
                other = [r for e, r in results.items() if e != engine]
                match = "" if not other else other[0]["ops"][op]["check"] == res["ops"][op]["check"]
                rows.append({"engine": engine, "scale": scale, "input_rows": input_rows, "operation": op,
                             "median_s": statistics.median(t), "min_s": min(t), "max_s": max(t),
                             "peak_rss_mb": res["peak_rss_mb"], "output_match": match})

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fields = ["engine", "scale", "input_rows", "operation", "median_s", "min_s", "max_s", "peak_rss_mb", "output_match"]
    with open(out / "benchmark_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    (out / "benchmark_env.json").write_text(json.dumps(environment(args), indent=2))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(f"\nWrote {out / 'benchmark_results.csv'} and {out / 'benchmark_env.json'}")


if __name__ == "__main__":
    main()

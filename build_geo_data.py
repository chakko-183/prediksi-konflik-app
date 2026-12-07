"""Build the compact geographic tables used by the dashboard map.

Run from the repository root, keeping the raw GED file outside the repository:
    python build_geo_data.py --ged "C:\\path\\to\\GEDEvent_v26_1.csv"

Writes two small files to data/:
    geo_cells.csv     0.1 degree grid cells with event counts, deaths, violence type
                      breakdown and a DBSCAN cluster label, for two time windows
    geo_clusters.csv  one row per cluster: size, centre, spread and main countries

Settings follow the comparison in geo_clustering_eval.py: only events with
where_prec <= 2 (coordinates accurate to about 25 km) are used, and DBSCAN runs
on cells weighted by event count with haversine distance.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from geo_clustering_eval import EARTH_KM, GRID_DEG, run_dbscan, to_xyz

MAX_PREC = 2
EPS_KM = 100
MIN_EVENTS = 500
PERIODS = {"all": 1989, "recent": 2015}  # window name -> first year included
TYPE_NAMES = {1: "state_based", 2: "non_state", 3: "one_sided"}


def build_cells(ev: pd.DataFrame) -> pd.DataFrame:
    ev = ev.assign(
        ilat=np.round(ev["latitude"] / GRID_DEG).astype(int),
        ilon=np.round(ev["longitude"] / GRID_DEG).astype(int),
    )
    key = ["ilat", "ilon"]
    cells = ev.groupby(key, as_index=False).agg(events=("best", "size"), deaths=("best", "sum"))
    by_type = (
        ev.groupby(key + ["type_of_violence"]).size().unstack(fill_value=0)
        .reindex(columns=list(TYPE_NAMES), fill_value=0).rename(columns=TYPE_NAMES).reset_index()
    )
    dominant = (
        ev.groupby(key + ["country"]).size().rename("n").reset_index()
        .sort_values("n", ascending=False).drop_duplicates(key)[key + ["country"]]
    )
    cells = cells.merge(by_type, on=key).merge(dominant, on=key)
    cells["lat"] = (cells["ilat"] * GRID_DEG).round(1)
    cells["lon"] = (cells["ilon"] * GRID_DEG).round(1)
    assert cells["events"].sum() == len(ev), "cell aggregation lost events"
    return cells.drop(columns=key)


def cluster_cells(cells: pd.DataFrame) -> pd.DataFrame:
    """Add a `cluster` column: 1 is the largest cluster by events, -1 is noise."""
    rad = np.radians(cells[["lat", "lon"]].to_numpy())
    w = cells["events"].to_numpy(dtype=float)
    raw = run_dbscan(rad, w, EPS_KM, MIN_EVENTS)
    sizes = pd.Series(w[raw >= 0]).groupby(raw[raw >= 0]).sum().sort_values(ascending=False)
    rank = {old: new for new, old in enumerate(sizes.index, start=1)}
    return cells.assign(cluster=[rank.get(label, -1) for label in raw])


def summarize_clusters(cells: pd.DataFrame) -> pd.DataFrame:
    clustered = cells[cells["cluster"] > 0]
    xyz = to_xyz(np.radians(clustered[["lat", "lon"]].to_numpy()))
    w = clustered["events"].to_numpy(dtype=float)
    rows = []
    for k in sorted(clustered["cluster"].unique()):
        idx = (clustered["cluster"] == k).to_numpy()
        c = (xyz[idx] * w[idx, None]).sum(axis=0)
        c /= np.linalg.norm(c)
        radius = np.arccos(np.clip(xyz[idx] @ c, -1.0, 1.0)) * EARTH_KM
        members = clustered[idx]
        top = members.groupby("country")["events"].sum().sort_values(ascending=False)
        rows.append({
            "cluster": int(k),
            "cells": int(idx.sum()),
            "events": int(members["events"].sum()),
            "deaths": int(members["deaths"].sum()),
            "center_lat": round(float(np.degrees(np.arcsin(c[2]))), 2),
            "center_lon": round(float(np.degrees(np.arctan2(c[1], c[0]))), 2),
            "max_radius_km": int(radius.max()),
            "top_countries": "; ".join(top.index[:3]),
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ged", required=True, help="path to GEDEvent_v26_1.csv")
    ap.add_argument("--out", default="data", help="output directory")
    args = ap.parse_args()

    cols = ["year", "country", "type_of_violence", "latitude", "longitude", "where_prec", "best"]
    raw = pd.read_csv(args.ged, usecols=cols)
    raw = raw[raw["where_prec"] <= MAX_PREC]
    print(f"events with where_prec <= {MAX_PREC}: {len(raw):,}")

    all_cells, all_clusters = [], []
    for name, first_year in PERIODS.items():
        cells = cluster_cells(build_cells(raw[raw["year"] >= first_year]))
        summary = summarize_clusters(cells)
        noise = cells.loc[cells["cluster"] < 0, "events"].sum() / cells["events"].sum()
        print(f"[{name}] year >= {first_year}: {len(cells):,} cells, {len(summary)} clusters, "
              f"{noise:.1%} of events are noise")
        all_cells.append(cells.assign(period=name))
        all_clusters.append(summary.assign(period=name))

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    order = ["period", "lat", "lon", "events", "deaths", "state_based", "non_state", "one_sided", "country", "cluster"]
    pd.concat(all_cells)[order].to_csv(out / "geo_cells.csv", index=False)
    pd.concat(all_clusters)[["period"] + list(all_clusters[0].columns[:-1])].to_csv(out / "geo_clusters.csv", index=False)
    for f in ("geo_cells.csv", "geo_clusters.csv"):
        print(f"{f}: {(out / f).stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()

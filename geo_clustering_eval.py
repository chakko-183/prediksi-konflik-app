"""Compare K-Means and DBSCAN on aggregated UCDP GED event locations.

Run from the repository root, keeping the raw GED file outside the repository:
    python geo_clustering_eval.py --ged "C:\\path\\to\\GEDEvent_v26_1.csv"
    python geo_clustering_eval.py --ged ... --min-year 2015
    python geo_clustering_eval.py --ged ... --no-sweep --inspect dbscan:100:500
    python geo_clustering_eval.py --ged ... --no-sweep --inspect kmeans:40

The script only prints tables and writes nothing to disk.

Events are snapped to a 0.1 degree grid (about 11 km) and weighted by event
count, so clustering runs on a few tens of thousands of cells instead of the
full event table. Both methods are scored in the same space (great-circle
distance) so the numbers are comparable.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score

EARTH_KM = 6371.0088
GRID_DEG = 0.1
SEED = 42


def load_cells(path: str, max_prec: int, min_year: int) -> pd.DataFrame:
    ev = pd.read_csv(path, usecols=["year", "country", "latitude", "longitude", "where_prec", "best"])
    total = len(ev)
    ev = ev[(ev["where_prec"] <= max_prec) & (ev["year"] >= min_year)]
    print(f"events kept (where_prec <= {max_prec}, year >= {min_year}): "
          f"{len(ev):,} of {total:,} ({len(ev) / total:.1%})")
    ev = ev.assign(
        ilat=np.round(ev["latitude"] / GRID_DEG).astype(int),
        ilon=np.round(ev["longitude"] / GRID_DEG).astype(int),
    )
    cells = ev.groupby(["ilat", "ilon"], as_index=False).agg(events=("best", "size"), deaths=("best", "sum"))
    dominant = (
        ev.groupby(["ilat", "ilon", "country"]).size().rename("n").reset_index()
        .sort_values("n", ascending=False).drop_duplicates(["ilat", "ilon"])[["ilat", "ilon", "country"]]
    )
    cells = cells.merge(dominant, on=["ilat", "ilon"], how="left")
    cells["lat"] = (cells["ilat"] * GRID_DEG).round(4)
    cells["lon"] = (cells["ilon"] * GRID_DEG).round(4)
    print(f"grid cells ({GRID_DEG} degree): {len(cells):,}")
    return cells[["lat", "lon", "events", "deaths", "country"]]


def to_xyz(rad: np.ndarray) -> np.ndarray:
    lat, lon = rad[:, 0], rad[:, 1]
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def compactness_km(xyz, w, labels) -> float:
    """Event-weighted mean great-circle distance from each cell to its cluster centroid."""
    mask = labels >= 0
    if not mask.any():
        return float("nan")
    x, wt, lab = xyz[mask], w[mask], labels[mask]
    dist = np.empty(len(x))
    for k in np.unique(lab):
        idx = lab == k
        c = (x[idx] * wt[idx, None]).sum(axis=0)
        c /= np.linalg.norm(c)
        dist[idx] = np.arccos(np.clip(x[idx] @ c, -1.0, 1.0)) * EARTH_KM
    return float(np.average(dist, weights=wt))


def silhouette(rad, labels) -> float:
    """Silhouette on great-circle distance, noise excluded, 5,000-cell sample."""
    mask = labels >= 0
    if len(np.unique(labels[mask])) < 2:
        return float("nan")
    try:
        return float(silhouette_score(rad[mask], labels[mask], metric="haversine",
                                      sample_size=min(5000, int(mask.sum())), random_state=SEED))
    except ValueError:
        return float("nan")


def run_dbscan(rad, w, eps_km, min_events):
    return DBSCAN(eps=eps_km / EARTH_KM, min_samples=min_events, metric="haversine",
                  algorithm="ball_tree").fit(rad, sample_weight=w).labels_


def run_kmeans(xyz, w, k):
    return KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(xyz, sample_weight=w).labels_


def cluster_report(cells, xyz, w, labels, top=8) -> pd.DataFrame:
    """Largest clusters with centre, spread and dominant countries."""
    mask = labels >= 0
    total = w[mask].sum()
    rows = []
    for k in np.unique(labels[mask]):
        idx = labels == k
        c = (xyz[idx] * w[idx, None]).sum(axis=0)
        c /= np.linalg.norm(c)
        radius = np.arccos(np.clip(xyz[idx] @ c, -1.0, 1.0)) * EARTH_KM
        by_country = cells[idx].groupby("country")["events"].sum().sort_values(ascending=False)
        rows.append({
            "cluster": int(k),
            "events": int(w[idx].sum()),
            "share_%": round(100 * w[idx].sum() / total, 1),
            "deaths": int(cells.loc[idx, "deaths"].sum()),
            "center_lat_lon": f"{np.degrees(np.arcsin(c[2])):.1f}, {np.degrees(np.arctan2(c[1], c[0])):.1f}",
            "max_radius_km": int(radius.max()),
            "top_countries": ", ".join(by_country.index[:3]),
        })
    return pd.DataFrame(rows).sort_values("events", ascending=False).head(top)


def summarize(labels, events) -> dict:
    mask = labels >= 0
    clustered = events[mask].sum()
    sizes = pd.Series(events[mask]).groupby(labels[mask]).sum()
    return {
        "clusters": int(sizes.size),
        "events_in_clusters_%": round(100 * clustered / events.sum(), 1),
        "largest_cluster_%": round(100 * sizes.max() / clustered, 1) if clustered else float("nan"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ged", required=True, help="path to GEDEvent_v26_1.csv")
    ap.add_argument("--max-prec", type=int, default=2, help="keep events with where_prec <= this value")
    ap.add_argument("--min-year", type=int, default=1989, help="keep events from this year onward")
    ap.add_argument("--no-sweep", action="store_true", help="skip the parameter sweep")
    ap.add_argument("--inspect", help="list the largest clusters, e.g. dbscan:100:500 or kmeans:40")
    args = ap.parse_args()

    cells = load_cells(args.ged, args.max_prec, args.min_year)
    rad = np.radians(cells[["lat", "lon"]].to_numpy())
    xyz = to_xyz(rad)
    w = cells["events"].to_numpy(dtype=float)

    if not args.no_sweep:
        rows = []
        for eps_km in (25, 50, 100):
            for min_events in (100, 500, 1000):
                lab = run_dbscan(rad, w, eps_km, min_events)
                rows.append({"method": "DBSCAN", "params": f"eps={eps_km}km min_events={min_events}",
                             **summarize(lab, w), "compactness_km": round(compactness_km(xyz, w, lab), 1),
                             "silhouette": round(silhouette(rad, lab), 3)})
        for k in (10, 20, 40, 80):
            lab = run_kmeans(xyz, w, k)
            rows.append({"method": "KMeans", "params": f"k={k}",
                         **summarize(lab, w), "compactness_km": round(compactness_km(xyz, w, lab), 1),
                         "silhouette": round(silhouette(rad, lab), 3)})
        print("\ncompactness_km: mean distance from a cell to its cluster centroid (event-weighted, lower is tighter)")
        print("silhouette: great-circle distance, noise excluded, unweighted (higher is better)\n")
        print(pd.DataFrame(rows).to_string(index=False))

    if args.inspect:
        kind, *vals = args.inspect.lower().split(":")
        if kind == "dbscan":
            lab = run_dbscan(rad, w, float(vals[0]), int(vals[1]))
        elif kind == "kmeans":
            lab = run_kmeans(xyz, w, int(vals[0]))
        else:
            raise SystemExit("--inspect expects dbscan:EPS_KM:MIN_EVENTS or kmeans:K")
        print(f"\nLargest clusters for {args.inspect} "
              f"({summarize(lab, w)['events_in_clusters_%']}% of events clustered):\n")
        print(cluster_report(cells, xyz, w, lab).to_string(index=False))


if __name__ == "__main__":
    main()

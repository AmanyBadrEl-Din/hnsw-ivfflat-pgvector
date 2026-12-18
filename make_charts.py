"""
make_charts.py - turns the newest run in the 'runs' folder into the paper's
figures and tables. It only READS the CSV files; it never touches the database.

Run from the vecproject folder (venv active):
    python make_charts.py
Optional: python make_charts.py --stamp 20261209_170156   (use a specific run)

Output folder: figures/   (files are overwritten each time; the runs/ files are not touched)
"""
import argparse, csv, glob, os
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TARGETS = [0.95, 0.99]          # recall levels for the matched-recall comparison
MIB = 1024 * 1024


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def pick_stamp(stamp):
    if stamp:
        return stamp
    files = sorted(glob.glob(os.path.join("runs", "run_*_results.csv")))
    if not files:
        raise SystemExit("No runs/run_*_results.csv found. Run final_run.py first.")
    return os.path.basename(files[-1])[len("run_"):-len("_results.csv")]


def summarise(rows):
    """Group the 3 measured runs of each setting: mean, min and max."""
    groups = {}
    for r in rows:
        key = (r["method"], r["setting_name"], r["setting_value"])
        groups.setdefault(key, []).append(r)
    out = []
    for (method, sname, sval), g in groups.items():
        lat = [float(x["mean_ms"]) for x in g]
        p95 = [float(x["p95_ms"]) for x in g]
        rec = [float(x["recall_at_10"]) for x in g]
        out.append({
            "method": method, "setting_name": sname, "setting_value": sval,
            "runs": len(g),
            "recall_at_10": round(mean(rec), 4),
            "mean_ms": round(mean(lat), 2), "mean_ms_min": round(min(lat), 2), "mean_ms_max": round(max(lat), 2),
            "p95_ms": round(mean(p95), 2), "p95_ms_min": round(min(p95), 2), "p95_ms_max": round(max(p95), 2),
            "qps": round(mean(float(x["qps"]) for x in g), 1),
            "index_used_all_runs": all(x["uses_expected_index"] == "True" for x in g),
        })
    return out


def curve(summary, method):
    pts = [s for s in summary if s["method"] == method]
    return sorted(pts, key=lambda s: s["recall_at_10"])


def latency_at(pts, target, field):
    """Linear interpolation of latency between the two measured settings
    whose recall lies just below and just above the target recall.
    Returns (value, low_setting, high_setting) or (None, ...) if out of range."""
    for a, b in zip(pts, pts[1:]):
        if a["recall_at_10"] <= target <= b["recall_at_10"]:
            if b["recall_at_10"] == a["recall_at_10"]:
                return a[field], a["setting_value"], b["setting_value"]
            t = (target - a["recall_at_10"]) / (b["recall_at_10"] - a["recall_at_10"])
            return a[field] + t * (b[field] - a[field]), a["setting_value"], b["setting_value"]
    return None, None, None


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stamp", help="run stamp, e.g. 20261209_170156 (default: newest)")
    args = ap.parse_args()
    stamp = pick_stamp(args.stamp)
    res = read_csv(os.path.join("runs", f"run_{stamp}_results.csv"))
    bld = read_csv(os.path.join("runs", f"run_{stamp}_builds.csv"))
    os.makedirs("figures", exist_ok=True)
    print(f"Using run {stamp}")

    # ---- Table 1: per-setting summary --------------------------------------
    summary = summarise(res)
    write_csv(os.path.join("figures", "table1_settings_summary.csv"), summary)

    # ---- Table 2: build time and index size --------------------------------
    builds = []
    for m in ["IVFFlat", "HNSW"]:
        g = [b for b in bld if b["method"] == m]
        t = [float(b["build_time_s"]) for b in g]
        s = [int(b["index_size_bytes"]) / MIB for b in g]
        builds.append({"method": m, "builds": len(g),
                       "build_time_s": round(mean(t), 2), "build_time_s_min": round(min(t), 2),
                       "build_time_s_max": round(max(t), 2),
                       "index_size_MiB": round(mean(s), 1)})
    write_csv(os.path.join("figures", "table2_build_time_and_size.csv"), builds)

    # ---- Table 3: matched recall -------------------------------------------
    ivf, hnsw = curve(summary, "IVFFlat"), curve(summary, "HNSW")
    matched = []
    for target in TARGETS:
        row = {"target_recall": target}
        for name, pts in [("IVFFlat", ivf), ("HNSW", hnsw)]:
            for field in ["mean_ms", "p95_ms"]:
                v, lo, hi = latency_at(pts, target, field)
                row[f"{name}_{field}"] = round(v, 2) if v is not None else "not reached"
            row[f"{name}_between_settings"] = f"{lo} and {hi}" if lo else "-"
        a, b = row["IVFFlat_mean_ms"], row["HNSW_mean_ms"]
        row["IVFFlat_over_HNSW_mean"] = round(a / b, 2) if isinstance(a, float) and isinstance(b, float) else "-"
        matched.append(row)
    write_csv(os.path.join("figures", "table3_matched_recall_interpolated.csv"), matched)

    # ---- Figure 1: recall vs mean latency (full range, then zoom on high recall)
    exact = [s for s in summary if s["method"] == "exact"][0]
    plt.rcParams.update({"font.size": 9, "font.family": "serif"})
    for fname, xmin, title in [("fig1_recall_vs_latency.png", None, None),
                               ("fig1b_recall_vs_latency_zoom.png", 0.95, "Zoom: Recall@10 >= 0.95")]:
        fig, ax = plt.subplots(figsize=(3.5, 2.6), dpi=300)    # one IEEE column wide
        for name, pts, marker, style in [("IVFFlat (probes)", ivf, "s", "--"), ("HNSW (ef_search)", hnsw, "o", "-")]:
            x = [p["recall_at_10"] for p in pts]
            y = [p["mean_ms"] for p in pts]
            ax.plot(x, y, style, marker=marker, color="black", markersize=4, linewidth=1,
                    markerfacecolor="white" if marker == "s" else "black", label=name)
            for p in pts:
                if xmin and p["recall_at_10"] < xmin:
                    continue
                if not xmin and marker == "o" and p["recall_at_10"] > 0.985:
                    continue   # too crowded in the full view; labelled in the zoom figure
                # IVFFlat labels above-right, HNSW labels below-right (left for the two top settings)
                if marker == "s":
                    off, ha = (4, 4), "left"
                else:
                    off, ha = ((-5, 3), "right") if p["recall_at_10"] > 0.985 else ((4, -9), "left")
                ax.annotate(p["setting_value"], (p["recall_at_10"], p["mean_ms"]),
                            textcoords="offset points", xytext=off, ha=ha, fontsize=6)
        ax.axhline(exact["mean_ms"], color="gray", linestyle=":", linewidth=1,
                   label=f"Exact scan ({exact['mean_ms']:.1f} ms)")
        if xmin:
            ax.set_xlim(xmin, 1.002)
            ax.set_title(title, fontsize=8)
        ax.set_xlabel("Recall@10")
        ax.set_ylabel("Mean latency per query (ms)")
        ax.grid(True, linewidth=0.3, alpha=0.6)
        ax.legend(fontsize=7, loc="center left", frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join("figures", fname))
        plt.close(fig)

    # ---- Figure 2: build time and index size --------------------------------
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.5, 2.0), dpi=300)
    names = [b["method"] for b in builds]
    for ax, key, label in [(a1, "build_time_s", "Build time (s)"), (a2, "index_size_MiB", "Index size (MiB)")]:
        vals = [b[key] for b in builds]
        bars = ax.bar(names, vals, color=["white", "black"], edgecolor="black", linewidth=0.8, width=0.6)
        for bar, v in zip(bars, vals):
            ax.annotate(f"{v:g}", (bar.get_x() + bar.get_width() / 2, v),
                        textcoords="offset points", xytext=(0, 2), ha="center", fontsize=7)
        ax.set_ylabel(label)
        ax.set_ylim(0, max(vals) * 1.2)
    fig.tight_layout()
    fig.savefig(os.path.join("figures", "fig2_build_time_and_size.png"))
    plt.close(fig)

    # ---- Print what was made -------------------------------------------------
    print("\nMatched recall (linear interpolation between measured settings):")
    for r in matched:
        print(f"  recall {r['target_recall']}: IVFFlat {r['IVFFlat_mean_ms']} ms "
              f"(probes {r['IVFFlat_between_settings']}), HNSW {r['HNSW_mean_ms']} ms "
              f"(ef_search {r['HNSW_between_settings']}), ratio {r['IVFFlat_over_HNSW_mean']}x")
    print("\nBuilds:")
    for b in builds:
        print(f"  {b['method']}: {b['build_time_s']} s (range {b['build_time_s_min']}-{b['build_time_s_max']}), "
              f"{b['index_size_MiB']} MiB")
    print("\nSaved in figures/: fig1_recall_vs_latency.png, fig1b_recall_vs_latency_zoom.png, fig2_build_time_and_size.png,")
    print("  table1_settings_summary.csv, table2_build_time_and_size.csv, table3_matched_recall_interpolated.csv")


if __name__ == "__main__":
    main()

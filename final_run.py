"""
final_run.py  -  HNSW vs IVFFlat in PostgreSQL (pgvector)
Run from the project folder:   python final_run.py

What it does
  1. Loads the 1,000 test queries and the saved exact answers (data/truth_100k.npy).
  2. Exact scan (no index): 1 warm-up pass + RUNS measured passes.
  3. IVFFlat (lists=100): builds the index BUILDS times, then tests probes 1,5,10,20,50.
  4. HNSW (m=16, ef_construction=64): builds BUILDS times, then tests ef_search 10,40,100,200.
  5. Saves everything in the 'runs' folder (new files each time, nothing is overwritten):
       run_<date>_<time>_results.csv   one row per setting per measured run
       run_<date>_<time>_builds.csv    one row per index build (time and size)
       run_<date>_<time>_meta.json     versions, settings, machine details
Before running: start the PostgreSQL container, close other large applications,
and do not use the machine while it runs (it takes roughly 5-10 minutes).
"""
import argparse, csv, json, os, platform, sys, time
from datetime import datetime

import h5py
import numpy as np
import psycopg
from pgvector.psycopg import register_vector

N, NQ, K = 100_000, 1000, 10
SQL = "SELECT id FROM vecs ORDER BY v <-> %s LIMIT 10"
CONN = "host=localhost port=5432 dbname=postgres user=postgres password=postgres"
TRUTH_FILE = "data/truth_100k.npy"
IVF_LISTS, IVF_PROBES = 100, [1, 5, 10, 20, 50]
HNSW_M, HNSW_EFC, HNSW_EF = 16, 64, [10, 40, 100, 200]

ap = argparse.ArgumentParser()
ap.add_argument("--runs", type=int, default=3, help="measured runs per setting (default 3)")
ap.add_argument("--builds", type=int, default=3, help="index builds per index type (default 3)")
args = ap.parse_args()

os.makedirs("runs", exist_ok=True)
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
res_path = f"runs/run_{stamp}_results.csv"
bld_path = f"runs/run_{stamp}_builds.csv"
meta_path = f"runs/run_{stamp}_meta.json"

# ---------- data and exact answers ----------
f = h5py.File("data/sift-128-euclidean.hdf5", "r")
Q = f["test"][:NQ].astype(np.float32)

if os.path.exists(TRUTH_FILE):
    truth = np.load(TRUTH_FILE)
    print("Loaded exact answers from", TRUTH_FILE)
else:
    print("Computing exact answers (ground truth)...")
    X = f["train"][:N].astype(np.float32)
    x2 = (X ** 2).sum(axis=1)
    parts = []
    for s in range(0, NQ, 100):
        q = Q[s:s + 100]
        d = (q ** 2).sum(axis=1)[:, None] + x2[None, :] - 2 * (q @ X.T)
        parts.append(np.argpartition(d, K, axis=1)[:, :K])
    truth = np.vstack(parts)
    np.save(TRUTH_FILE, truth)
if truth.shape != (NQ, K):
    sys.exit(f"STOP: exact answers have shape {truth.shape}, expected {(NQ, K)}. Delete {TRUTH_FILE} and run again.")
truth_sets = [set(row.tolist()) for row in truth]

# ---------- database ----------
conn = psycopg.connect(CONN, autocommit=True)
register_vector(conn)
conn.execute("SET maintenance_work_mem = '512MB'")
conn.execute("SET max_parallel_maintenance_workers = 0")   # Docker shared-memory limit
rows_in_table = conn.execute("SELECT count(*) FROM vecs").fetchone()[0]
if rows_in_table != N:
    sys.exit(f"STOP: table 'vecs' has {rows_in_table} rows, expected {N}. Run load_data.py first.")
conn.execute("DROP INDEX IF EXISTS ivf_idx")
conn.execute("DROP INDEX IF EXISTS hnsw_idx")

def plan_uses(index_name):
    plan = " ".join(r[0] for r in conn.execute("EXPLAIN " + SQL, (Q[0],)).fetchall())
    return (index_name in plan) if index_name else ("Index Scan" not in plan and "Index Only" not in plan)

def one_pass():
    lat, hits = [], 0
    for i, q in enumerate(Q):
        t = time.perf_counter()
        ids = [r[0] for r in conn.execute(SQL, (q,)).fetchall()]
        lat.append((time.perf_counter() - t) * 1000)
        hits += len(set(ids) & truth_sets[i])
    lat = np.array(lat)
    return hits / (NQ * K), float(lat.mean()), float(np.percentile(lat, 95))

res_rows, bld_rows = [], []

def test_setting(method, setting_name, setting_value, index_name):
    for q in Q[:100]:                                    # warm-up, not recorded
        conn.execute(SQL, (q,)).fetchall()
    ok = plan_uses(index_name)
    if not ok:
        print(f"   WARNING: PostgreSQL is NOT using the expected index for {method} {setting_name}={setting_value}")
    for r in range(1, args.runs + 1):
        recall, mean_ms, p95_ms = one_pass()
        res_rows.append(dict(method=method, setting_name=setting_name, setting_value=setting_value,
                             run_number=r, recall_at_10=round(recall, 4), mean_ms=round(mean_ms, 3),
                             p95_ms=round(p95_ms, 3), qps=round(1000 / mean_ms, 1), uses_expected_index=ok))
    last = res_rows[-1]
    print(f"{method:8s} {setting_name}={str(setting_value):>4s}  recall={last['recall_at_10']:.3f}  "
          f"mean={last['mean_ms']:.2f} ms  p95={last['p95_ms']:.2f} ms")

def build_index(method, index_name, create_sql):
    for b in range(1, args.builds + 1):
        conn.execute(f"DROP INDEX IF EXISTS {index_name}")
        t = time.perf_counter()
        conn.execute(create_sql)
        secs = time.perf_counter() - t
        size = conn.execute("SELECT pg_relation_size(%s)", (index_name,)).fetchone()[0]
        bld_rows.append(dict(method=method, build_number=b, build_time_s=round(secs, 2), index_size_bytes=size))
        print(f"{method:8s} build {b}: {secs:.1f} s, size {size / 1024 / 1024:.1f} MB")

t_start = time.time()

print("\n--- Exact scan (no index) ---")
test_setting("exact", "none", "-", None)
exact_recall = [r["recall_at_10"] for r in res_rows]
if min(exact_recall) < 0.999:
    print(f"   NOTE: exact-scan recall is {min(exact_recall)}, expected 1.000. Ties in distances can cause tiny gaps; "
          "if it is much lower, the exact answers file does not match the table - check it before continuing.")

print("\n--- IVFFlat ---")
build_index("IVFFlat", "ivf_idx", f"CREATE INDEX ivf_idx ON vecs USING ivfflat (v vector_l2_ops) WITH (lists = {IVF_LISTS})")
for p in IVF_PROBES:
    conn.execute(f"SET ivfflat.probes = {p}")
    test_setting("IVFFlat", "probes", p, "ivf_idx")
conn.execute("DROP INDEX ivf_idx")

print("\n--- HNSW ---")
build_index("HNSW", "hnsw_idx", f"CREATE INDEX hnsw_idx ON vecs USING hnsw (v vector_l2_ops) WITH (m = {HNSW_M}, ef_construction = {HNSW_EFC})")
for ef in HNSW_EF:
    conn.execute(f"SET hnsw.ef_search = {ef}")
    test_setting("HNSW", "ef_search", ef, "hnsw_idx")
conn.execute("DROP INDEX hnsw_idx")

# ---------- save ----------
with open(res_path, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(res_rows[0].keys())); w.writeheader(); w.writerows(res_rows)
with open(bld_path, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(bld_rows[0].keys())); w.writeheader(); w.writerows(bld_rows)
meta = dict(
    timestamp=stamp, n_vectors=N, n_queries=NQ, top_k=K, runs_per_setting=args.runs, builds_per_index=args.builds,
    distance="L2", dataset="SIFT-128 (ANN-Benchmarks), first 100,000 train vectors, first 1,000 test vectors",
    ivfflat=dict(lists=IVF_LISTS, probes=IVF_PROBES), hnsw=dict(m=HNSW_M, ef_construction=HNSW_EFC, ef_search=HNSW_EF),
    session=dict(maintenance_work_mem="512MB", max_parallel_maintenance_workers=0),
    postgres=conn.execute("SELECT version()").fetchone()[0],
    pgvector=conn.execute("SELECT extversion FROM pg_extension WHERE extname='vector'").fetchone()[0],
    python=sys.version.split()[0], numpy=np.__version__, psycopg=psycopg.__version__, os=platform.platform(),
    total_minutes=round((time.time() - t_start) / 60, 1))
with open(meta_path, "w") as fh:
    json.dump(meta, fh, indent=2)

# ---------- summary (average over measured runs) ----------
print("\n===== SUMMARY (average of", args.runs, "runs) =====")
keys = []
for r in res_rows:
    k = (r["method"], r["setting_name"], r["setting_value"])
    if k not in keys: keys.append(k)
for k in keys:
    rr = [r for r in res_rows if (r["method"], r["setting_name"], r["setting_value"]) == k]
    m = np.array([r["mean_ms"] for r in rr]); p = np.array([r["p95_ms"] for r in rr])
    print(f"{k[0]:8s} {k[1]}={str(k[2]):>4s}  recall={rr[0]['recall_at_10']:.3f}  "
          f"mean={m.mean():.2f} ms (+/-{m.std():.2f})  p95={p.mean():.2f} ms")
print("\nSaved:", res_path, "|", bld_path, "|", meta_path)
print("Total time:", meta["total_minutes"], "minutes")

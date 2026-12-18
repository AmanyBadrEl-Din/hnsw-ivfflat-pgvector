# HNSW vs IVFFlat in PostgreSQL (pgvector)

Scripts and raw results for the paper "A Practical Comparison of HNSW and IVFFlat Indexes in PostgreSQL Using pgvector" (CS717/IS702 Advanced Database Management, AASTMT).

## Contents
| File | Purpose |
|---|---|
| `load_data.py` | Loads the first 100,000 SIFT-128 base vectors into table `vecs` (id, vector(128)). |
| `final_run.py` | Computes the exact top-10 answers, then measures the exact scan, IVFFlat (lists = 100; probes 1, 5, 10, 20, 50) and HNSW (m = 16, ef_construction = 64; ef_search 10, 40, 100, 200). 3 builds per index, 3 measured runs per setting. |
| `make_charts.py` | Reads the CSV files in `runs/` and produces the figures and summary tables in `figures/` (including the linear interpolation at recall 0.95 and 0.99). |
| `runs/run_20261209_170156_*` | Raw results of the run reported in the paper: per-run results, per-build time and size, and metadata (versions and settings). |
| `figures/` | Figures and summary tables produced from that run. |

## Environment used in the paper
PostgreSQL 17.12 with pgvector 0.8.7 in Docker (WSL 2), Python 3.11.9, Windows 11 (build 22631), Dell XPS laptop (Intel Core i7-1165G7, 4 cores, 8 threads, 16 GB RAM). Session settings: maintenance_work_mem = 512 MB, max_parallel_maintenance_workers = 0.

## How to repeat
1. Start a PostgreSQL container with pgvector, listening on localhost:5432 (user `postgres`, password `postgres`, database `postgres`; local test container only). The paper used the image `pgvector/pgvector:pg17` (container name `pgvec`), for example:
   `docker run --name pgvec -e POSTGRES_PASSWORD=postgres -p 5432:5432 -d pgvector/pgvector:pg17`
   The `pg17` tag is updated over time, so a new pull may give newer PostgreSQL or pgvector versions than those recorded in `runs/run_20261209_170156_meta.json` (PostgreSQL 17.12, pgvector 0.8.7).
2. Download `sift-128-euclidean.hdf5` from ANN-Benchmarks (https://github.com/erikbern/ann-benchmarks) into a `data/` folder.
3. `pip install -r requirements.txt`
4. `python load_data.py`
5. `python final_run.py` (writes new time-stamped files to `runs/`; nothing is overwritten)
6. `python make_charts.py` (or `python make_charts.py --stamp 20261209_170156` for the reported run)

Absolute timings depend on the machine; see the paper's Limitations section.

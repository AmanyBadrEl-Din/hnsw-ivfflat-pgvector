import time
import h5py
import psycopg
from pgvector.psycopg import register_vector

N = 100_000
f = h5py.File("data/sift-128-euclidean.hdf5", "r")
train = f["train"][:N]

conn = psycopg.connect("host=localhost port=5432 dbname=postgres user=postgres password=postgres", autocommit=True)
conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
register_vector(conn)

conn.execute("DROP TABLE IF EXISTS vecs")
conn.execute("CREATE TABLE vecs (id integer PRIMARY KEY, v vector(128))")

t = time.time()
with conn.cursor() as cur:
    with cur.copy("COPY vecs (id, v) FROM STDIN WITH (FORMAT BINARY)") as copy:
        copy.set_types(["integer", "vector"])
        for i in range(N):
            copy.write_row((i, train[i]))
print("loaded", N, "rows in", round(time.time() - t, 1), "seconds")

print("row count:", conn.execute("SELECT count(*) FROM vecs").fetchone()[0])
print("table size:", conn.execute("SELECT pg_size_pretty(pg_total_relation_size('vecs'))").fetchone()[0])

# one exact search (no index yet): the 10 closest vectors to the first test query
q = f["test"][0]
t = time.time()
rows = conn.execute("SELECT id FROM vecs ORDER BY v <-> %s LIMIT 10", (q,)).fetchall()
print("exact scan time:", round(time.time() - t, 3), "seconds")
print("top-10 ids:", [r[0] for r in rows])
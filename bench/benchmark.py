import time
import numpy as np
import vecstore


def make_data(n, dim, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, dim)).astype("float32")
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x


def exact_topk(x, q, k):
    # distance = 1 - dot; smaller is closer
    d = 1.0 - (x @ q)
    return np.argsort(d)[:k].tolist()


def recall_at_k(got, truth, k):
    return len(set(got[:k]) & set(truth[:k])) / k


def run(name, index, x, queries, k):
    lat = []
    recalls = []
    for q in queries:
        t0 = time.perf_counter()
        r = index.search(q.tolist(), k)
        lat.append(time.perf_counter() - t0)
        got = [i for i, _ in r]
        recalls.append(recall_at_k(got, exact_topk(x, q, k), k))

    lat = np.array(lat)
    qps = len(queries) / lat.sum()
    p99 = np.percentile(lat, 99) * 1e3
    print(f"{name:10s} recall@{k}={np.mean(recalls):.4f}  "
          f"qps={qps:8.0f}  p99={p99:7.2f} ms")


def main():
    n, dim, k, n_queries = 5000, 64, 10, 200
    x = make_data(n, dim)
    queries = make_data(n_queries, dim, seed=1)

    flat = vecstore.FlatIndex(dim)
    for v in x:
        flat.add(v.tolist())
    run("flat", flat, x, queries, k)

    hnsw = vecstore.HNSWIndex(dim, 16, 200, 50)
    for v in x:
        hnsw.add(v.tolist())
    run("hnsw", hnsw, x, queries, k)

    # Optional FAISS comparison
    try:
        import faiss
    except ImportError:
        print("faiss not installed — skipping FAISS comparison")
        return

    idx = faiss.IndexFlatIP(dim)   # inner product == cosine for unit vectors
    idx.add(x)

    lat = []
    recalls = []
    for q in queries:
        t0 = time.perf_counter()
        _, ids = idx.search(q.reshape(1, -1), k)
        lat.append(time.perf_counter() - t0)
        recalls.append(recall_at_k(ids[0].tolist(), exact_topk(x, q, k), k))

    lat = np.array(lat)
    print(f"{'faiss-ip':10s} recall@{k}={np.mean(recalls):.4f}  "
          f"qps={len(queries)/lat.sum():8.0f}  p99={np.percentile(lat,99)*1e3:7.2f} ms")


if __name__ == "__main__":
    main()
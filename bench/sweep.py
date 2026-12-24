import time
import numpy as np
import vecstore


def make_data(n, dim, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, dim)).astype("float32")
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x


def exact_topk(x, q, k):
    return np.argsort(1.0 - (x @ q))[:k].tolist()


def main():
    n, dim, k, n_queries = 5000, 64, 10, 200
    x = make_data(n, dim)
    queries = make_data(n_queries, dim, seed=1)
    truth = [exact_topk(x, q, k) for q in queries]

    for ef in (10, 20, 50, 100, 200):
        idx = vecstore.HNSWIndex(dim, 16, 200, ef)
        for v in x:
            idx.add(v.tolist())

        lat, recalls = [], []
        for q, t in zip(queries, truth):
            t0 = time.perf_counter()
            r = idx.search(q.tolist(), k)
            lat.append(time.perf_counter() - t0)
            got = [i for i, _ in r]
            recalls.append(len(set(got) & set(t)) / k)

        lat = np.array(lat)
        print(f"ef={ef:4d}  recall@{k}={np.mean(recalls):.4f}  "
              f"qps={len(queries)/lat.sum():8.0f}  "
              f"p99={np.percentile(lat, 99) * 1e3:7.2f} ms")


if __name__ == "__main__":
    main()
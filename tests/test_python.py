import numpy as np
import vecstore


def main():
    rng = np.random.default_rng(0)
    n, dim, k = 1000, 32, 5
    x = rng.standard_normal((n, dim)).astype("float32")
    x /= np.linalg.norm(x, axis=1, keepdims=True)

    # --- FlatIndex must match NumPy exactly ---
    flat = vecstore.FlatIndex(dim)
    for v in x:
        flat.add(v.tolist())

    for qi in (0, 7, 123):
        got = [i for i, _ in flat.search(x[qi].tolist(), k)]
        truth = np.argsort(-(x @ x[qi]))[:k].tolist()
        assert got == truth, f"flat mismatch at query {qi}: {got} != {truth}"
    print("FlatIndex matches NumPy exactly")

    # --- HNSWIndex should find the exact query itself and high recall ---
    hnsw = vecstore.HNSWIndex(dim, 16, 200, 50)
    for v in x:
        hnsw.add(v.tolist())
    assert hnsw.size() == n

    recalls = []
    for qi in range(50):
        got = [i for i, _ in hnsw.search(x[qi].tolist(), 10)]
        truth = np.argsort(-(x @ x[qi]))[:10].tolist()
        recalls.append(len(set(got) & set(truth)) / 10.0)
    mean_recall = float(np.mean(recalls))
    print(f"HNSW recall@10 = {mean_recall:.4f}")
    assert mean_recall > 0.9, f"recall too low: {mean_recall}"

    print("All Python tests passed")


if __name__ == "__main__":
    main()
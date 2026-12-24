# vecstore

A small vector store in C++ with Python bindings.

- **FlatIndex** — exact brute-force nearest-neighbour search (cosine distance).
- **HNSWIndex** — approximate search using a Hierarchical Navigable Small World graph.
- Vectors are normalised to unit length, so cosine similarity = dot product and
  `distance = 1 - dot` (smaller is closer).

## Build

```bash
pip install pybind11 numpy
cmake -S . -B build -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build build --config Release
```

The Python module appears in `build/` (or `build/Release/` with MSVC).
Add that folder to `PYTHONPATH`.

On Windows, run the build from **Developer PowerShell for VS** (or the
"x64 Native Tools Command Prompt for VS") so the MSVC compiler is on PATH.

## Run

```bash
# C++ unit tests
./build/test_cpp

# Python tests
export PYTHONPATH="$PWD/build:$PYTHONPATH"
python tests/test_python.py

# Benchmark (flat vs HNSW, optionally vs FAISS)
python bench/benchmark.py

# efSearch tradeoff sweep
python bench/sweep.py
```

On Windows (MSVC) the artifacts are in `build/Release/`, so use:

```powershell
.\build\Release\test_cpp.exe
$env:PYTHONPATH = "$PWD\build\Release;$env:PYTHONPATH"
python tests\test_python.py
```

## Layout

```
include/vecstore/   headers (what exists)
src/                implementations (how it works)
tests/               C++ and Python tests
bench/              speed / recall benchmark
```

## Results

Benchmark: 5000 vectors, dim=64, k=10, 200 queries
(Windows, MSVC Release, Python 3.12, HNSW M=16, efConstruction=200).

| index    | recall@10 | qps   | p99 (ms) |
|----------|-----------|-------|----------|
| flat     | 1.0000    | 2622  | 1.09     |
| hnsw     | 0.9130    | 3248  | 0.58     |
| faiss-ip | 1.0000    | 11714 | 0.34     |

Notes:
- FAISS uses AVX2 SIMD, which is why its exact flat search beats our scalar loop.
- At n=5000 the C++ work is tiny; Python call + `list()` conversion overhead
  dominates, so HNSW's speed advantage over flat is modest here and grows with n.

### efSearch tradeoff (HNSW, 5000 vectors, dim=64)

| efSearch | recall@10 | qps   | p99 (ms) |
|----------|-----------|-------|----------|
| 10       | 0.4890    | 12196 | 0.14     |
| 20       | 0.6955    | 5442  | 0.28     |
| 50       | 0.9130    | 3050  | 0.59     |
| 100      | 0.9830    | 2140  | 0.80     |
| 200      | 0.9980    | 855   | 5.43     |

Higher `efSearch` explores more candidates: recall rises towards 1.0 while
throughput falls. The ef=200 p99 is a small-sample artifact (200 queries, so
p99 is roughly the 2nd slowest query).
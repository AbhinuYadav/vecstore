#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "vecstore/distance.hpp"
#include "vecstore/flat_index.hpp"
#include "vecstore/hnsw_index.hpp"
using namespace std;

static int failures = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            cerr << "CHECK failed: " #cond " (line " << __LINE__ << ")\n";       \
            ++failures;                                                          \
        }                                                                        \
    } while (0)

int main() {
    // --- distance ---
    vector<float> a = {1.0f, 0.0f};
    vector<float> b = {0.6f, 0.8f};
    normalize(a);
    CHECK(fabs(distance(a.data(), b.data(), 2) - 0.4f) < 1e-5f);

    // --- flat: empty index returns nothing ---
    FlatIndex fi(4);
    CHECK(fi.search({1, 0, 0, 0}, 5).empty());

    // --- flat: wrong dimension throws ---
    bool threw = false;
    try { fi.add({1, 2, 3}); }
    catch (const invalid_argument&) { threw = true; }
    CHECK(threw);

    // --- flat: k larger than n is clamped ---
    fi.add({1, 0, 0, 0});
    fi.add({0, 1, 0, 0});
    auto r = fi.search({1, 0, 0, 0}, 10);
    CHECK(r.size() == 2);
    CHECK(r[0].first == 0);   // exact match is first

    // --- hnsw: basic sanity on 200 vectors ---
    const int N = 200, D = 8;
    HNSWIndex hi(D, 8, 50, 20);
    vector<vector<float>> vecs;
    vecs.reserve(N);
    for (int i = 0; i < N; ++i) {
        vector<float> v(D);
        for (int j = 0; j < D; ++j)
            v[j] = sin((float)(i * 7 + j * 3)) + cos((float)(i * 2 + j));
        vecs.push_back(v);
        hi.add(v);
    }
    CHECK(hi.size() == N);

    // Searching for a stored vector should return that id.
    auto res = hi.search(vecs[13], 5);
    CHECK(!res.empty());
    bool found = false;
    for (auto& [id, d] : res) if (id == 13) found = true;
    CHECK(found);

    if (failures == 0) cout << "All C++ tests passed\n";
    return failures == 0 ? 0 : 1;
}
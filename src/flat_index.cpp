#include "vecstore/flat_index.hpp"
#include "vecstore/distance.hpp"
#include <algorithm>
#include <stdexcept>
using namespace std;

int FlatIndex::add(vector<float> v) {
    if ((int)v.size() != dim_) throw invalid_argument("wrong dimension");
    normalize(v);
    data_.insert(data_.end(), v.begin(), v.end());
    return (int)(data_.size() / dim_) - 1;
}

vector<pair<int, float>> FlatIndex::search(vector<float> q, int k) const {
    if ((int)q.size() != dim_ || k < 0) throw invalid_argument("bad input");
    normalize(q);

    vector<pair<int, float>> all;
    int n = (int)(data_.size() / dim_);
    all.reserve(n);
    for (int i = 0; i < n; ++i) {
        all.push_back({i, distance(q.data(), &data_[(size_t)i * dim_], dim_)});
    }

    k = min(k, n);
    partial_sort(
        all.begin(), all.begin() + k, all.end(),
        [](const auto& a, const auto& b) { return a.second < b.second; });
    all.resize(k);
    return all;
}
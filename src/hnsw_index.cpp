#include "vecstore/hnsw_index.hpp"
#include "vecstore/distance.hpp"
#include <algorithm>
#include <cmath>
#include <queue>
#include <stdexcept>
#include <unordered_set>
using namespace std;

using Node = pair<float, int>;   // (distance, id)

// Min-heap comparator: smallest distance on top.
struct MinCmp {
    bool operator()(const Node& a, const Node& b) const { return a.first > b.first; }
};

HNSWIndex::HNSWIndex(int dim, int M, int ef_construction, int ef_search)
    : dim_(dim),
      M_(M),
      ef_construction_(ef_construction),
      ef_search_(ef_search),
      Mmax0_(2 * M),
      ml_(1.0 / log((double)M)),
      rng_(42) {
    if (dim <= 0) throw invalid_argument("dim must be > 0");
    if (M < 2) throw invalid_argument("M must be >= 2");
}

int HNSWIndex::random_level() {
    uniform_real_distribution<double> uni(0.0, 1.0);
    double r = uni(rng_);
    if (r < 1e-12) r = 1e-12;
    return (int)(-log(r) * ml_);
}

vector<pair<int, float>> HNSWIndex::search_layer(
    const vector<float>& q, int entry, int ef, int layer) const {

    unordered_set<int> visited;
    priority_queue<Node, vector<Node>, MinCmp> cand; // closest first
    priority_queue<Node> res;                        // farthest on top

    float d0 = distance(q.data(), vec(entry), dim_);
    cand.push({d0, entry});
    res.push({d0, entry});
    visited.insert(entry);

    while (!cand.empty()) {
        Node cur = cand.top();
        cand.pop();
        float cd = cur.first;
        int cid = cur.second;

        if ((int)res.size() >= ef && cd > res.top().first) break;

        for (int nb : links_[cid][layer]) {
            if (visited.count(nb)) continue;
            visited.insert(nb);
            float d = distance(q.data(), vec(nb), dim_);
            if ((int)res.size() < ef || d < res.top().first) {
                cand.push({d, nb});
                res.push({d, nb});
                if ((int)res.size() > ef) res.pop();
            }
        }
    }

    vector<pair<int, float>> out;
    out.reserve(res.size());
    while (!res.empty()) {
        out.push_back({res.top().second, res.top().first});
        res.pop();
    }
    sort(out.begin(), out.end(),
         [](const auto& a, const auto& b) { return a.second < b.second; });
    return out;
}

void HNSWIndex::prune(int node, int layer, int max_links) {
    auto& list = links_[node][layer];
    vector<pair<float, int>> scored;
    scored.reserve(list.size());
    for (int nb : list) scored.push_back({dist_ids(node, nb), nb});
    sort(scored.begin(), scored.end());
    list.clear();
    int keep = min((int)scored.size(), max_links);
    for (int i = 0; i < keep; ++i) list.push_back(scored[i].second);
}

int HNSWIndex::add(vector<float> v) {
    if ((int)v.size() != dim_) throw invalid_argument("wrong dimension");
    normalize(v);

    int id = (int)(data_.size() / dim_);
    data_.insert(data_.end(), v.begin(), v.end());

    int level = random_level();
    node_level_.push_back(level);
    links_.push_back(vector<vector<int>>(level + 1));

    // First node: nothing to link to.
    if (entry_point_ < 0) {
        entry_point_ = id;
        max_level_ = level;
        return id;
    }

    // Greedy descent from the top down to level+1.
    int cur = entry_point_;
    float cur_d = distance(v.data(), vec(cur), dim_);
    for (int layer = max_level_; layer > level; --layer) {
        bool changed = true;
        while (changed) {
            changed = false;
            for (int nb : links_[cur][layer]) {
                float d = distance(v.data(), vec(nb), dim_);
                if (d < cur_d) { cur_d = d; cur = nb; changed = true; }
            }
        }
    }

    // Connect on each layer from min(level, max_level) down to 0.
    for (int layer = min(level, max_level_); layer >= 0; --layer) {
        auto cands = search_layer(v, cur, ef_construction_, layer);
        int max_links = (layer == 0) ? Mmax0_ : M_;
        int n_connect = min((int)cands.size(), max_links);

        for (int i = 0; i < n_connect; ++i) {
            int nb = cands[i].first;
            links_[id][layer].push_back(nb);
            links_[nb][layer].push_back(id);
            if ((int)links_[nb][layer].size() > max_links) {
                prune(nb, layer, max_links);
            }
        }

        if (!cands.empty()) cur = cands[0].first;
    }

    if (level > max_level_) {
        entry_point_ = id;
        max_level_ = level;
    }
    return id;
}

vector<pair<int, float>> HNSWIndex::search(
    vector<float> q, int k) const {
    if ((int)q.size() != dim_ || k < 0) throw invalid_argument("bad input");
    if (entry_point_ < 0 || k == 0) return {};
    normalize(q);

    // Greedy descent through the upper layers.
    int cur = entry_point_;
    float cur_d = distance(q.data(), vec(cur), dim_);
    for (int layer = max_level_; layer > 0; --layer) {
        bool changed = true;
        while (changed) {
            changed = false;
            for (int nb : links_[cur][layer]) {
                float d = distance(q.data(), vec(nb), dim_);
                if (d < cur_d) { cur_d = d; cur = nb; changed = true; }
            }
        }
    }

    // Layer 0: beam search with efSearch.
    auto res = search_layer(q, cur, max(ef_search_, k), 0);

    vector<pair<int, float>> out;
    for (auto& [id, d] : res) {
        out.push_back({id, d});
        if ((int)out.size() >= k) break;
    }
    return out;
}
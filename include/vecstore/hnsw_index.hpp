#pragma once
#include <random>
#include <utility>
#include <vector>
#include "vecstore/distance.hpp"
using namespace std;

// Approximate nearest-neighbour index using HNSW
// (Hierarchical Navigable Small World graphs).
class HNSWIndex {
public:
    HNSWIndex(int dim, int M = 16, int ef_construction = 200, int ef_search = 50);

    int add(vector<float> v);                                    // returns new id
    vector<pair<int, float>> search(vector<float> q, int k) const;
    int size() const { return (int)(data_.size() / dim_); }

private:
    int dim_;
    int M_;
    int ef_construction_;
    int ef_search_;
    int Mmax0_;           // max links on layer 0 (2*M)
    double ml_;           // level multiplier = 1 / ln(M)

    vector<float> data_;                        // contiguous vectors
    vector<vector<vector<int>>> links_;         // links_[node][layer] = neighbour ids
    vector<int> node_level_;                    // top layer of each node

    int entry_point_ = -1;
    int max_level_ = -1;
    mt19937 rng_;

    const float* vec(int id) const { return &data_[(size_t)id * dim_]; }
    float dist_ids(int a, int b) const { return distance(vec(a), vec(b), dim_); }

    int random_level();
    // Returns candidates sorted ascending by distance to q.
    vector<pair<int, float>> search_layer(
        const vector<float>& q, int entry, int ef, int layer) const;
    void prune(int node, int layer, int max_links);
};
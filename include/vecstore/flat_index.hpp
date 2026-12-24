#pragma once
#include <utility>
#include <vector>
using namespace std;

// Exact brute-force index. Compares the query to every stored vector.
class FlatIndex {
public:
    explicit FlatIndex(int dim) : dim_(dim) {}

    int add(vector<float> v);                                    // returns new id
    vector<pair<int, float>> search(vector<float> q, int k) const;

private:
    int dim_;
    vector<float> data_;   // all vectors, laid out contiguously
};
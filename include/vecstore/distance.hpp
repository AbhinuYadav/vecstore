#pragma once
#include <vector>
using namespace std;

// Scale v to unit length (no-op if v is the zero vector).
void normalize(vector<float>& v);

// Cosine distance for already-normalised vectors: 1 - dot(a, b).
// Smaller means closer.
float distance(const float* a, const float* b, int dim);
#include "vecstore/distance.hpp"
#include <cmath>
using namespace std;

void normalize(vector<float>& v) {
    float s = 0.0f;
    for (float x : v) s += x * x;
    if (s == 0.0f) return;
    float inv = 1.0f / sqrt(s);
    for (float& x : v) x *= inv;
}

float distance(const float* a, const float* b, int dim) {
    float dot = 0.0f;
    for (int i = 0; i < dim; ++i) dot += a[i] * b[i];
    return 1.0f - dot;
}
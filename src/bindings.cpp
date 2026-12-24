#include <pybind11/pybind11.h>
#include <pybind11/stl.h>          // converts vector / pair
#include "vecstore/flat_index.hpp"
#include "vecstore/hnsw_index.hpp"
using namespace std;

namespace py = pybind11;

PYBIND11_MODULE(vecstore, m) {
    py::class_<FlatIndex>(m, "FlatIndex")
        .def(py::init<int>())
        .def("add", &FlatIndex::add)
        .def("search", &FlatIndex::search);

    py::class_<HNSWIndex>(m, "HNSWIndex")
        .def(py::init<int, int, int, int>(),
             py::arg("dim"),
             py::arg("M") = 16,
             py::arg("ef_construction") = 200,
             py::arg("ef_search") = 50)
        .def("add", &HNSWIndex::add)
        .def("search", &HNSWIndex::search)
        .def("size", &HNSWIndex::size);
}
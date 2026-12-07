#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include "hyper_kernel.hpp"

namespace py = pybind11;

py::array_t<uint32_t> fast_batch_hamming_search(
    py::array_t<uint8_t, py::array::c_style | py::array::forcecast> numpy_matrix,
    py::array_t<uint8_t, py::array::c_style | py::array::forcecast> numpy_query
) {
    py::buffer_info matrix_info = numpy_matrix.request();
    py::buffer_info query_info = numpy_query.request();

    if (matrix_info.ndim != 2) {
        throw std::runtime_error("Matrix must be 2-dimensional [N, packed_bytes]");
    }
    if (query_info.ndim != 1 || query_info.shape[0] != matrix_info.shape[1]) {
        throw std::runtime_error("Query must be 1-dimensional with length matching packed_bytes");
    }

    size_t num_rows = static_cast<size_t>(matrix_info.shape[0]);
    size_t packed_bytes = static_cast<size_t>(matrix_info.shape[1]);

    const uint8_t* matrix_ptr = static_cast<const uint8_t*>(matrix_info.ptr);
    const uint8_t* query_ptr = static_cast<const uint8_t*>(query_info.ptr);

    auto result_distances = py::array_t<uint32_t>(num_rows);
    py::buffer_info result_info = result_distances.request();
    uint32_t* out_ptr = static_cast<uint32_t*>(result_info.ptr);

    // Release GIL to enable full multi-threaded parallel execution across CPU cores
    {
        py::gil_scoped_release release;
        HyperKernel::batch_hamming_search(
            matrix_ptr,
            query_ptr,
            out_ptr,
            num_rows,
            packed_bytes
        );
    }

    return result_distances;
}

PYBIND11_MODULE(hyper_cpp, m) {
    m.doc() = "HyperRAG OpenMP Multi-Core Hardware Acceleration Kernel";
    m.def(
        "fast_batch_hamming_search",
        &fast_batch_hamming_search,
        "Executes zero-copy OpenMP parallel POPCOUNT Hamming search"
    );
}

#ifndef HYPER_KERNEL_HPP
#define HYPER_KERNEL_HPP

#include <cstddef>
#include <cstdint>

#if defined(__has_include) && __has_include(<bit>) && (__cplusplus >= 202002L || (defined(_MSVC_LANG) && _MSVC_LANG >= 202002L))
#include <bit>
#define HYPER_POPCOUNT64(x) static_cast<size_t>(std::popcount(static_cast<uint64_t>(x)))
#define HYPER_POPCOUNT8(x)  static_cast<size_t>(std::popcount(static_cast<uint8_t>(x)))
#elif defined(_MSC_VER)
#include <intrin.h>
#define HYPER_POPCOUNT64(x) static_cast<size_t>(__popcnt64(static_cast<uint64_t>(x)))
#define HYPER_POPCOUNT8(x)  static_cast<size_t>(__popcnt(static_cast<unsigned int>(x)))
#else
#define HYPER_POPCOUNT64(x) static_cast<size_t>(__builtin_popcountll(static_cast<uint64_t>(x)))
#define HYPER_POPCOUNT8(x)  static_cast<size_t>(__builtin_popcount(static_cast<unsigned int>(x)))
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

class HyperKernel {
public:
    static size_t hamming_distance(const uint8_t* vec_a, const uint8_t* vec_b, size_t num_bytes) {
        size_t dist = 0;
        size_t num_u64 = num_bytes / 8;
        size_t remainder = num_bytes % 8;

        const uint64_t* ptr_a64 = reinterpret_cast<const uint64_t*>(vec_a);
        const uint64_t* ptr_b64 = reinterpret_cast<const uint64_t*>(vec_b);

        for (size_t i = 0; i < num_u64; ++i) {
            dist += HYPER_POPCOUNT64(ptr_a64[i] ^ ptr_b64[i]);
        }

        size_t offset = num_u64 * 8;
        for (size_t i = 0; i < remainder; ++i) {
            dist += HYPER_POPCOUNT8(vec_a[offset + i] ^ vec_b[offset + i]);
        }

        return dist;
    }

    // Parallel multi-core matrix scan using OpenMP
    static void batch_hamming_search(
        const uint8_t* matrix_ptr,
        const uint8_t* query_ptr,
        uint32_t* out_distances,
        size_t num_rows,
        size_t packed_bytes
    ) {
        ptrdiff_t n = static_cast<ptrdiff_t>(num_rows);
        #pragma omp parallel for schedule(static)
        for (ptrdiff_t r = 0; r < n; ++r) {
            const uint8_t* row_ptr = matrix_ptr + (static_cast<size_t>(r) * packed_bytes);
            out_distances[r] = static_cast<uint32_t>(
                hamming_distance(row_ptr, query_ptr, packed_bytes)
            );
        }
    }
};

#endif // HYPER_KERNEL_HPP

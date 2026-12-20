/* csf32_scales.h -- CSF32 Compressed Scale Format for NVFP4 block scales:
 *   Compresses 8-bit E4M3 block scales into 4-bit delta nibbles relative to a per-row base
 *   plus a sparse 16-bit exception arena (value + column index) for out-of-range outliers,
 *   saving ~40% of NVFP4 scale overhead while supporting zero-decompression TP row slicing
 * (ported from Neroued/ninfer src/artifact/csf_selection.cpp & tools/convert/methods_csf.py,
 *  Apache-2.0).
 */
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace rad::csf32 {

static constexpr uint8_t kExcSentinel = 0x0Fu;  /* nibble 15 -> look up exact byte in exceptions */

struct Csf32Exception {
    uint16_t col = 0;
    uint8_t  val = 0;
};

struct Csf32ScalePlane {
    int rows = 0;
    int cols = 0;                        /* number of NVFP4 scale groups per row */
    std::vector<uint8_t> base;           /* [rows] per-row base E4M3 code */
    std::vector<uint8_t> nibbles;        /* [rows * ((cols + 1) / 2)] 4-bit deltas (0..14) or 15=exc */
    std::vector<uint32_t> exc_row_off;   /* [rows + 1] CSR offsets into `exceptions` */
    std::vector<Csf32Exception> exceptions;

    size_t row_nibble_bytes() const { return (size_t)((cols + 1) / 2); }
    size_t compressed_bytes() const {
        return base.size() + nibbles.size() + exc_row_off.size() * 4 + exceptions.size() * 3;
    }

    /* Compress row-major `[n_rows, n_cols]` uint8 E4M3 block scales into CSF32.
     * Picks per-row base maximizing coverage of [base, base + 14] (median - 7 clamped). */
    bool compress(const uint8_t* src, int n_rows, int n_cols) {
        if (!src || n_rows <= 0 || n_cols <= 0) return false;
        rows = n_rows;
        cols = n_cols;
        const size_t rnb = row_nibble_bytes();
        base.assign((size_t)rows, 0);
        nibbles.assign((size_t)rows * rnb, 0);
        exc_row_off.assign((size_t)rows + 1, 0);
        exceptions.clear();

        std::vector<uint8_t> sorted((size_t)cols);
        for (int r = 0; r < rows; ++r) {
            const uint8_t* row = src + (size_t)r * (size_t)cols;
            std::copy(row, row + cols, sorted.begin());
            std::sort(sorted.begin(), sorted.end());
            const int med = (int)sorted[(size_t)(cols / 2)];
            const uint8_t b = (uint8_t)std::clamp(med - 7, 0, 240);
            base[(size_t)r] = b;
            exc_row_off[(size_t)r] = (uint32_t)exceptions.size();

            uint8_t* dst = nibbles.data() + (size_t)r * rnb;
            for (int c = 0; c < cols; ++c) {
                const int diff = (int)row[c] - (int)b;
                uint8_t nib;
                if (diff >= 0 && diff <= 14) {
                    nib = (uint8_t)diff;
                } else {
                    nib = kExcSentinel;
                    exceptions.push_back({ (uint16_t)c, row[c] });
                }
                if ((c & 1) == 0) dst[c >> 1] = nib;
                else              dst[c >> 1] |= (uint8_t)(nib << 4);
            }
        }
        exc_row_off[(size_t)rows] = (uint32_t)exceptions.size();
        return true;
    }

    /* Decode a single row `r` back into exact `uint8_t[cols]`. */
    void decompress_row(int r, uint8_t* out) const {
        const uint8_t b = base[(size_t)r];
        const uint8_t* src = nibbles.data() + (size_t)r * row_nibble_bytes();
        uint32_t ei = exc_row_off[(size_t)r];
        const uint32_t eend = exc_row_off[(size_t)r + 1];
        for (int c = 0; c < cols; ++c) {
            const uint8_t nib = (c & 1) == 0 ? (src[c >> 1] & 0x0Fu) : (src[c >> 1] >> 4);
            if (nib != kExcSentinel) {
                out[c] = (uint8_t)(b + nib);
            } else {
                while (ei < eend && exceptions[ei].col < (uint16_t)c) ++ei;
                out[c] = (ei < eend && exceptions[ei].col == (uint16_t)c) ? exceptions[ei++].val : b;
            }
        }
    }

    /* Zero-decompression TP row slice `[row_begin, row_end)` directly on compressed CSF32 planes! */
    Csf32ScalePlane slice_rows(int row_begin, int row_end) const {
        Csf32ScalePlane sub{};
        const int r0 = std::clamp(row_begin, 0, rows);
        const int r1 = std::clamp(row_end, r0, rows);
        sub.rows = r1 - r0;
        sub.cols = cols;
        if (sub.rows <= 0) return sub;
        const size_t rnb = row_nibble_bytes();
        sub.base.assign(base.begin() + r0, base.begin() + r1);
        sub.nibbles.assign(nibbles.begin() + (ptrdiff_t)((size_t)r0 * rnb),
                           nibbles.begin() + (ptrdiff_t)((size_t)r1 * rnb));
        const uint32_t e0 = exc_row_off[(size_t)r0];
        const uint32_t e1 = exc_row_off[(size_t)r1];
        sub.exceptions.assign(exceptions.begin() + (ptrdiff_t)e0, exceptions.begin() + (ptrdiff_t)e1);
        sub.exc_row_off.resize((size_t)sub.rows + 1);
        for (int i = 0; i <= sub.rows; ++i)
            sub.exc_row_off[(size_t)i] = exc_row_off[(size_t)(r0 + i)] - e0;
        return sub;
    }
};

}  // namespace rad::csf32

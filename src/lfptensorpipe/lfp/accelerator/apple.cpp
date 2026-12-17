// FP64 continuous wavelet convolution and finite-support window statistics.
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <memory>
#include <algorithm>
#include <stdexcept>

namespace {
// Apply each SOS section to independent rows. The initial state uses
// the boundary of the complete cascade, including the odd extension.
using Lane = float64x2_t;
template <int width>
void filter_sos(Lane *values, ptrdiff_t n, const double *sos, int sections, const double *zi,
                int stride) {
    Lane first[width];
    for (int lane = 0; lane < width; ++lane)
        first[lane] = values[lane];
    for (int j = 0; j < sections; j++) {
        const double *s = sos + 6 * j;
        Lane a[width], b[width];
        for (int l = 0; l < width; ++l) {
            a[l] = first[l] * zi[2 * j];
            b[l] = first[l] * zi[2 * j + 1];
        }
        for (ptrdiff_t i = 0; i < n; i++) {
            auto row = values + i * stride;
            for (int l = 0; l < width; l++) {
                Lane x = row[l];
                Lane y = vfmaq_n_f64(a[l], x, s[0]);
                a[l] = vfmaq_n_f64(y * (-s[4]), x, s[1]) + b[l];
                b[l] = vfmaq_n_f64(y * (-s[5]), x, s[2]);
                row[l] = y;
            }
        }
    }
}

template <int width>
void filter_group(const double *x, ptrdiff_t n, const double *kernel, int sections,
                  const double *zi, ptrdiff_t pad, double *out, Lane *store, bool single = false) {
    ptrdiff_t len = n + 2 * pad;
    for (int lane = 0; lane < width; lane++) {
        auto a = x + lane * 2 * n, b = single ? a : a + n;
        auto z = store + lane + pad * width;
        for (ptrdiff_t i = 0; i < n; i++)
            z[i * width] = Lane{a[i], b[i]};
        for (int i = 1; i <= pad; i++) {
            z[-i * width] = 2. * z[0] - z[i * width];
            z[(n - 1 + i) * width] = 2. * z[(n - 1) * width] - z[(n - i - 1) * width];
        }
    }
    filter_sos<width>(store, len, kernel, sections, zi, width);
    filter_sos<width>(store + (len - 1) * width, len, kernel, sections, zi, -width);
    for (int lane = 0; lane < width; lane++) {
        auto z = store + pad * width + lane;
        auto a = out + lane * 2 * n;
        for (ptrdiff_t i = 0; i < n; i++) {
            a[i] = z[i * width][0];
            if (!single)
                a[i + n] = z[i * width][1];
        }
    }
}

using Four = double __attribute__((ext_vector_type(4)));
struct Transform {
    FFTSetupD setup;
    vDSP_Length logn;
    int size;

    explicit Transform(int n) : logn(__builtin_ctz(n)), size(n) {
        setup = vDSP_create_fftsetupD(logn, kFFTRadix2);
        if (!setup)
            throw std::runtime_error("vDSP FFT plan creation failed");
    }
    ~Transform() { vDSP_destroy_fftsetupD(setup); }
    DSPDoubleSplitComplex row(double *p, int i) const {
        p += size_t(i) * size * 2;
        return {p, p + size};
    }
    void forward(DSPDoubleSplitComplex z) const { vDSP_fft_zipD(setup, &z, 1, logn, FFT_FORWARD); }
    void multiply(DSPDoubleSplitComplex x, DSPDoubleSplitComplex y,
                  DSPDoubleSplitComplex out) const {
        vDSP_zvmulD(&x, 1, &y, 1, &out, 1, size, 1);
        vDSP_fft_zipD(setup, &out, 1, logn, FFT_INVERSE);
    }
};

} // namespace

#include "cpu_connectivity.h"

extern "C" __attribute__((visibility("default"))) int apple_model(const double *spectra, int bins,
                                                                  int models, int order,
                                                                  int threads, double *out,
                                                                  int *flags, char *error) {
    try {
        directed(spectra, bins, models, order, threads, out, flags);
        return 0;
    } catch (const std::exception &exc) {
        std::snprintf(error, 512, "%s", exc.what());
        return 1;
    }
}

extern "C" __attribute__((visibility("default"))) int apple_sos(const double *input, int rows,
                                                                int n, const double *kernel,
                                                                int sections, const double *zi,
                                                                int pad, double *out) {
    auto size = size_t(n) + 2 * size_t(pad);
    std::unique_ptr<Lane[]> scratch(new (std::nothrow) Lane[(rows >= 12 ? 6 : 3) * size]);
    if (!scratch)
        return 1;
    while (rows > 0) {
        int batch = rows >= 12 ? 12 : rows >= 6 ? 6 : 2;
        if (batch == 12)
            filter_group<6>(input, n, kernel, sections, zi, pad, out, scratch.get());
        else if (batch == 6)
            filter_group<3>(input, n, kernel, sections, zi, pad, out, scratch.get());
        else
            filter_group<1>(input, n, kernel, sections, zi, pad, out, scratch.get(), rows == 1);
        if (rows <= batch)
            break;
        rows -= batch;
        input += size_t(n) * batch;
        out += size_t(n) * batch;
    }
    return 0;
}

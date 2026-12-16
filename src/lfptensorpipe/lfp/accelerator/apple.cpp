// FP64 continuous wavelet convolution and finite-support window statistics.
#include <Accelerate/Accelerate.h>
#include <omp.h>
#include <arm_neon.h>
#include <memory>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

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

struct Complex {
    double x, y;
};
double square(Complex z) {
    return z.x * z.x + z.y * z.y;
}
#include "state_space.h"

enum Mode { Coherency = 1, Phase, Granger, Csd };
using Four = double __attribute__((ext_vector_type(4)));
struct Pair {
    int a, b;
};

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

struct Moment {
    Four cs, phase;
    bool uncertain;
    Moment operator+(Moment y) const {
        return {cs + y.cs, phase + y.phase, uncertain || y.uncertain};
    }
};

// Each window consists of a suffix of the previous block and a prefix
// of the current block. No large prefix sums are ever subtracted.
template <bool phase>
void reduce(const Transform &fft, double *coeff, int taps, const Pair *pairs, int count,
            const int *centers, int times, int radius, int shift, int bins, int freq, int mode,
            double *out, int *replay, Moment *ring) {
    int length = 2 * radius + 1;
    double scale = 1. / (double(fft.size) * fft.size * length);
    bool reverse = times > 1 && centers[0] > centers[times - 1];
    int first = reverse ? times - 1 : 0, step = reverse ? -1 : 1;
    int start = centers[first] - radius + shift;
    int end = centers[times - 1 - first] + radius + shift;
    for (int pair = 0; pair < count; ++pair) {
        int a = pairs[pair].a * taps, b = pairs[pair].b * taps;
        int time = first, pos = 0;
        Moment prefix{};
        for (int i = start; i <= end; ++i) {
            Four cs = 0.;
            for (int k = 0; k < taps; ++k) {
                auto x = fft.row(coeff, a + k), y = fft.row(coeff, b + k);
                double r = x.realp[i], s = x.imagp[i], u = y.realp[i], v = y.imagp[i];
                cs += Four{r * r + s * s, u * u + v * v, r * u + s * v, s * u - r * v};
            }
            Moment sample{cs, {}, false};
            if (phase) {
                double den = std::sqrt(cs.z * cs.z + cs.w * cs.w);
                sample.uncertain =
                    std::abs(cs.w) <= DBL_EPSILON * fft.size * std::sqrt(cs.x * cs.y);
                sample.phase = {cs.z / den, cs.w / den, double((cs.w > 0) - (cs.w < 0)),
                                std::abs(cs.w)};
            }
            ring[pos] = sample;
            prefix = prefix + sample;
            if (i == centers[time] + radius + shift) {
                Moment value = pos + 1 == length ? prefix : prefix + ring[pos + 1];
                auto z = value.cs;
                size_t index = (size_t(time) * count + pair) * bins + freq;
                if (mode == Granger || mode == Csd) {
                    z *= scale;
                    __builtin_memcpy(out + index * 4, &z, sizeof(z));
                } else {
                    double norm = std::sqrt(z.x * z.y);
                    double *target = out + index * (phase ? 6 : 2);
                    target[0] = z.z / norm;
                    target[1] = z.w / norm;
                    bool uncertain = !(norm > 0.);
                    if (phase) {
                        auto h = value.phase;
                        double r = h.x / length, s = h.y / length;
                        target[2] = std::sqrt(r * r + s * s);
                        target[3] = std::abs(s) / std::sqrt(1. - r * r);
                        target[4] = std::abs(h.z / length);
                        target[5] = std::abs(z.w) / h.w;
                        uncertain |= value.uncertain ||
                                     !(1. - r * r > 2. * length * DBL_EPSILON / 1e-8) ||
                                     !std::isfinite(target[5]);
                    } else {
                        uncertain |= std::abs(z.w) <= DBL_EPSILON * fft.size * norm;
                    }
                    if (uncertain) {
#pragma omp atomic write
                        replay[time] = 1;
                    }
                }
                if (i == end)
                    break;
                time += step;
            }
            if (++pos == length) {
                for (int j = length - 2; j > 0; --j)
                    ring[j] = ring[j] + ring[j + 1];
                prefix = {};
                pos = 0;
            }
        }
    }
}

void directed(const double *spectra, int bins, int models, int order, int jobs, double *result,
              int *replay) {
    std::vector<Complex> z((order + 1) * bins);
    for (int k = 0; k <= order; ++k)
        for (int i = 0; i < bins; ++i) {
            double arg = double(k) * i / (bins - 1);
            __sincospi(arg, &z[k * bins + i].y, &z[k * bins + i].x);
        }
    std::vector<Mat> work(size_t(jobs) * (3 * order + 1));
#pragma omp parallel for num_threads(jobs) schedule(static)
    for (int model = 0; model < models; ++model) {
        Mat *r = work.data() + omp_get_thread_num() * (3 * order + 1);
        Mat *f = r + order + 1, *b = f + order;
        const double *block = spectra + size_t(model) * bins * 4;
        for (int k = 0; k <= order; ++k) {
            Four sum = 0.;
            for (int i = 0; i < bins; ++i) {
                Complex w = z[k * bins + i];
                double h = (i == 0 || i + 1 == bins) ? .5 * w.x : w.x;
                Four v;
                __builtin_memcpy(&v, block + 4 * i, sizeof(v));
                sum += v * Four{h, h, h, w.y};
            }
            sum /= double(bins - 1);
            r[k] = {sum.x, sum.z - sum.w, sum.z + sum.w, sum.y};
        }
        Mat noise;
        bool resolved = solve_model(r, f, b, noise, order, 1);
        for (int i = 0; i < bins; ++i) {
            Complex score;
            resolved &= score_model(f, noise, z.data(), score, i, bins, 1, order);
            // A log-determinant difference can round to exact zero in
            // the reference. Replay both directions of this model.
            resolved &= std::min(score.x, score.y) > DBL_EPSILON * (bins + order);
            __builtin_memcpy(result + (size_t(model) * bins + i) * 2, &score, sizeof(score));
        }
        replay[model] = !resolved;
    }
}
} // namespace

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

extern "C" __attribute__((visibility("default"))) int
apple_connectivity(const double *data, const Complex *waves, const int *centers, const Pair *pairs,
                   int channels, int samples, int bins, int width, int fft_size, int times,
                   int count, int radius, int mode, int order, int taps, int threads, double *out,
                   int *replay, char *error) {
    try {
        Transform fft(fft_size);
        int shift = (width - 1) / 2;
        int jobs = std::min(threads, bins);
        size_t row = size_t(fft_size) * 2;
        std::vector<double> spectrum(channels * row);
        for (int i = 0; i < channels; ++i) {
            auto z = fft.row(spectrum.data(), i);
            std::copy_n(data + i * samples, samples, z.realp);
            fft.forward(z);
        }
        int length = 2 * radius + 1;
        std::vector<Moment> rings(size_t(jobs) * length);
        std::vector<double> csd(mode == Granger ? size_t(times) * count * bins * 4 : 0);
        std::fill_n(replay, times, 0);
        double *target = mode == Granger ? csd.data() : out;
        size_t stride = row * (channels * taps + 1);
        std::vector<double> scratch(jobs * stride);
#pragma omp parallel for schedule(static) num_threads(jobs)
        for (int j = 0; j < bins; ++j) {
            int id = omp_get_thread_num();
            double *coeff = scratch.data() + stride * id;
            auto filter = fft.row(coeff, channels * taps);
            for (int k = 0; k < taps; ++k) {
                const Complex *weights = waves + (j * taps + k) * width;
                for (int i = 0; i < width; ++i) {
                    filter.realp[i] = weights[i].x;
                    filter.imagp[i] = weights[i].y;
                }
                std::fill(filter.realp + width, filter.realp + fft_size, 0.);
                std::fill(filter.imagp + width, filter.imagp + fft_size, 0.);
                fft.forward(filter);
                for (int c = 0; c < channels; ++c)
                    fft.multiply(fft.row(spectrum.data(), c), filter, fft.row(coeff, c * taps + k));
            }
            auto apply = mode == Phase ? reduce<true> : reduce<false>;
            apply(fft, coeff, taps, pairs, count, centers, times, radius, shift, bins, j, mode,
                  target, replay, rings.data() + id * length);
        }
        if (mode == Granger)
            directed(target, bins, times * count, order, threads, out, replay);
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

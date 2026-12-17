// FP64 window statistics and directed state-space models for both CPU backends.
// The platform provides Four, Transform and its split-complex row accessors.
#pragma once
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <omp.h>
#include <vector>

namespace {
struct Complex {
    double x, y;
};
double square(Complex z) {
    return z.x * z.x + z.y * z.y;
}
#include "state_space.h"

enum Mode { Coherency = 1, Phase, Granger, Csd };
struct Pair {
    int a, b;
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
            Four cs{};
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
                    std::memcpy(out + index * 4, &z, sizeof(z));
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
#pragma omp atomic
                        replay[time] |= 1;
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
#ifdef __APPLE__
            __sincospi(arg, &z[k * bins + i].y, &z[k * bins + i].x);
#else
            double angle = 3.14159265358979323846 * arg;
            z[k * bins + i] = {std::cos(angle), std::sin(angle)};
#endif
        }
    std::vector<Mat> work(size_t(jobs) * (3 * order + 1));
#pragma omp parallel for num_threads(jobs) schedule(static)
    for (int model = 0; model < models; ++model) {
        Mat *r = work.data() + omp_get_thread_num() * (3 * order + 1);
        Mat *f = r + order + 1, *b = f + order;
        const double *block = spectra + size_t(model) * bins * 4;
        for (int k = 0; k <= order; ++k) {
            Four sum{};
            for (int i = 0; i < bins; ++i) {
                Complex w = z[k * bins + i];
                double h = (i == 0 || i + 1 == bins) ? .5 * w.x : w.x;
                Four v;
                std::memcpy(&v, block + 4 * i, sizeof(v));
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
            std::memcpy(result + (size_t(model) * bins + i) * 2, &score, sizeof(score));
        }
        replay[model] = !resolved;
    }
}
} // namespace

extern "C"
#ifdef _WIN32
__declspec(dllexport) int cpu_connectivity(
#elif defined(__linux__)
__attribute__((visibility("default"))) int cpu_connectivity(
#else
__attribute__((visibility("default"))) int apple_connectivity(
#endif
    const double *data, const Complex *waves, const int *centers, const Pair *pairs,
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

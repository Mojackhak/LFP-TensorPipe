// FP64 Morlet and periodic DPSS convolution, centered estimates and temporal medians.
#include <cuda_runtime.h>
#include <cufft.h>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include "peak_fit.cuh"

namespace {
using Complex = cufftDoubleComplex;

void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

void check(cufftResult status) {
    if (status != CUFFT_SUCCESS) {
        throw std::runtime_error("cuFFT error " + std::to_string(int(status)));
    }
}

template <class T> struct Buffer {
    T *data;
    explicit Buffer(size_t count) { check(cudaMalloc(&data, count * sizeof(T))); }
    ~Buffer() { cudaFree(data); }
    Buffer(const Buffer &) = delete;
    void upload(const T *src, size_t count) {
        check(cudaMemcpy(data, src, count * sizeof(T), cudaMemcpyHostToDevice));
    }
    void download(T *dst, size_t count) {
        check(cudaMemcpy(dst, data, count * sizeof(T), cudaMemcpyDeviceToHost));
    }
};

struct Plan {
    cufftHandle id;
    Plan(int length, int batch) { check(cufftPlan1d(&id, length, CUFFT_Z2Z, batch)); }
    ~Plan() { cufftDestroy(id); }
    void exec(Complex *data, int direction) { check(cufftExecZ2Z(id, data, data, direction)); }
};

struct Event {
    cudaEvent_t id;
    Event() { check(cudaEventCreate(&id)); }
    ~Event() { cudaEventDestroy(id); }
    void mark() { check(cudaEventRecord(id)); }
    float elapsed(const Event &start) const {
        float ms = 0;
        check(cudaEventElapsedTime(&ms, start.id, id));
        return ms;
    }
};

__global__ void pad_signal(const double *x, Complex *out, int n, int fft, int count) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < count) {
        int j = i % fft;
        out[i] = {j < n ? x[(i / fft) * n + j] : 0., 0.};
    }
}

__global__ void multiply(const Complex *spec, Complex *product, int fft, int channels,
                         int frequencies, int count) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= count)
        return;
    int row = i / fft;
    Complex x = spec[(row / frequencies) * fft + i % fft];
    Complex w = spec[(channels + row % frequencies) * fft + i % fft];
    product[i] = {x.x * w.x - x.y * w.y, x.x * w.y + x.y * w.x};
}

__device__ double square(Complex z) {
    return z.x * z.x + z.y * z.y;
}

__global__ void sampled_power(const Complex *coeff, const int *centers, double *out, int fft,
                              int offset, int times, int count, int tapers) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < count) {
        int first = (i / times) * tapers * fft + offset + centers[i % times];
        double power = 0.;
        for (int k = 0; k < tapers; ++k)
            power += square(coeff[first + k * fft]);
        out[i] = power / (double(fft) * fft);
    }
}

__device__ double sum_warp(double value) {
    for (int s = 16; s; s >>= 1)
        value += __shfl_down_sync(0xffffffff, value, s);
    return value;
}

// One warp per output. The caller supplies finite dB samples and an odd width.
// Extreme padding keys keep the selected observation at lane 15 for every radius.
__global__ void median_time(const double *input, double *output, unsigned times, int radius,
                            size_t count) {
    const size_t i = size_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    if (i >= count)
        return;
    const int lane = threadIdx.x % 32;
    const int t = int(i % times);
    const int sample = max(0, min(t + lane - 15, int(times) - 1));
    constexpr unsigned long long sign = 1ull << 63;
    const unsigned long long raw = __double_as_longlong(input[i - t + sample]);
    unsigned long long key = raw ^ ((raw & sign) ? ~0ull : sign);
    key = lane < 15 - radius ? 0ull : (lane > 15 + radius ? ~0ull : key);
#pragma unroll
    for (int width = 2; width <= 32; width *= 2) {
#pragma unroll
        for (int gap = width / 2; gap; gap /= 2) {
            const auto other = __shfl_xor_sync(0xffffffff, key, gap);
            const bool upper = bool(lane & width) != bool(lane & gap);
            key = upper ? max(key, other) : min(key, other);
        }
    }
    if (lane == 15)
        output[i] = __longlong_as_double(key ^ ((key & sign) ? sign : ~0ull));
}

// One warp keeps the moments of a short run of retained centers. Reset
// periodically and on a gap where both edges would cost a full window.
template <bool phase, bool gc>
__global__ void statistics(const Complex *coeff, const int *centers, const int2 *pairs, double *out,
                           int *recheck, int fft, int offset, int radius, int frequencies,
                           int pair_count, int times, int tapers, int batch) {
    int job = (blockDim.x * blockIdx.x + threadIdx.x) / 32;
    int groups = (times + batch - 1) / batch;
    int first = (job % groups) * batch;
    int pair = (job / groups) % pair_count, bin = job / (groups * pair_count);
    if (bin >= frequencies)
        return;
    int lane = threadIdx.x % 32;
    int2 ij = pairs[pair];
    const Complex *x = coeff + (ij.x * frequencies + bin) * tapers * fft;
    const Complex *y = coeff + (ij.y * frequencies + bin) * tapers * fft;
    int length = 2 * radius + 1;
    int previous = offset + centers[first] - radius;
    double xx = 0., yy = 0., re = 0., im = 0., pr = 0., pi = 0., sign = 0., ab = 0.;
    // Bound the lane additions and five shuffle stages at the previous
    // energy scale. An abrupt level drop can expose subtraction roundoff.
    double risk = 2. * DBL_EPSILON * (batch * ((length + 31) / 32) + 5) / 1e-10;
    double peak_x = 0., peak_y = 0., peak_weight = 0.;
    int ambiguous = 0;
    bool rebuild = true;
    for (int t = first; t < min(first + batch, times);) {
        int start = offset + centers[t] - radius;
        int step = abs(start - previous);
        bool reset = rebuild || 2 * step >= length;
        if (reset) {
            xx = yy = re = im = pr = pi = sign = ab = 0.;
            ambiguous = 0;
        }
        int left = min(start, previous);
        int work = reset ? length : 2 * step;
        for (int j = lane; j < work; j += 32) {
            // A reversed pass adds the left edge and removes the right.
            bool right = j >= step;
            int sample = reset ? start + j : left + j + (right ? length - step : 0);
            int delta = reset || (right == (start >= previous)) ? 1 : -1;
            double u = 0., v = 0., ax = 0., ay = 0.;
            for (int k = 0; k < tapers; ++k) {
                Complex a = x[k * fft + sample], b = y[k * fft + sample];
                u += a.x * b.x + a.y * b.y;
                v += a.y * b.x - a.x * b.y;
                ax += square(a);
                ay += square(b);
            }
            xx += delta * ax;
            yy += delta * ay;
            re += delta * u;
            im += delta * v;
            if (phase) {
                double mag = sqrt(u * u + v * v);
                if (mag > 0.) {
                    pr += delta * (u / mag);
                    pi += delta * (v / mag);
                }
                sign += delta * ((v > 0) - (v < 0));
                ab += delta * fabs(v);
                if (!(mag > 0.) || fabs(v) <= DBL_EPSILON * fft * sqrt(ax * ay))
                    ambiguous += delta;
            }
        }
        previous = start;
        // Do not feed shuffle results back into the rolling lane sums.
        double a = sum_warp(xx), b = sum_warp(yy), u = sum_warp(re), v = sum_warp(im);
        double r, s, votes, weight = 0.;
        bool uncertain = false;
        if (phase) {
            r = sum_warp(pr) / length;
            s = sum_warp(pi) / length;
            votes = sum_warp(sign);
            weight = sum_warp(ab);
            uncertain = sum_warp(ambiguous) != 0.;
        }
        int lost = a < risk * peak_x || b < risk * peak_y ||
                   (phase && weight < risk * peak_weight);
        rebuild = !reset && __shfl_sync(0xffffffff, lost, 0);
        if (rebuild)
            continue;
        int time = t++;
        if (lane != 0)
            continue;
        peak_x = reset ? a : fmax(peak_x, a);
        peak_y = reset ? b : fmax(peak_y, b);
        if (phase)
            peak_weight = reset ? weight : fmax(peak_weight, weight);
        int index = (time * pair_count + pair) * frequencies + bin;
        if (gc) {
            double scale = 1. / (double(fft) * fft * length);
            reinterpret_cast<double4 *>(out)[index] = {a * scale, b * scale, u * scale, v * scale};
        } else {
            double denom = sqrt(a * b);
            double *values = out + index * (phase ? 6 : 2);
            values[0] = u / denom;
            values[1] = v / denom;
            if (phase) {
                values[2] = sqrt(r * r + s * s);
                values[3] = fabs(s) / sqrt(1. - r * r);
                values[4] = fabs(votes / length);
                values[5] = fabs(v) / weight;
                // Relative ciPLV error grows as 1 / (1 - r^2) near locking.
                double precision = 2. * length * DBL_EPSILON / 1e-8;
                uncertain |= !(1. - r * r > precision) || !(weight > 0.) || !isfinite(values[5]);
            } else {
                uncertain = fabs(v) <= DBL_EPSILON * fft * denom;
            }
            if (uncertain || !(denom > 0.))
                atomicExch(recheck + time, 1);
        }
    }
}

// Time-domain matrices are 2x2, ordered by (source, target). Entries
// at each lag are contiguous across models for the recursion below.
#include "state_space.h"

__global__ void roots(Complex *z, int bins, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        double x = double(i / bins) * (i % bins) / (bins - 1);
        sincospi(x, &z[i].y, &z[i].x);
    }
}

// Real inverse transform of the conjugate-extended spectrum. Only the
// first order+1 lags are used. DC and Nyquist carry half the weight.
__global__ void autocov(const double4 *spectra, const Complex *z, Mat *cov, int bins, int models,
                        int order) {
    int job = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (job >= models * (order + 1))
        return;
    int lane = threadIdx.x % 32, k = job / models, model = job % models;
    double xx = 0, yy = 0, re = 0, im = 0;
    for (int i = lane; i < bins; i += 32) {
        Complex root = z[k * bins + i];
        double weight = (i == 0 || i == bins - 1) ? root.x * .5 : root.x;
        double4 s = spectra[model * bins + i];
        xx += weight * s.x;
        yy += weight * s.y;
        re += weight * s.z;
        im += root.y * s.w;
    }
    xx = sum_warp(xx);
    yy = sum_warp(yy);
    re = sum_warp(re);
    im = sum_warp(im);
    if (lane == 0) {
        double scale = 1. / (bins - 1);
        cov[job] = {xx * scale, (re - im) * scale, (re + im) * scale, yy * scale};
    }
}

__global__ void whittle(const Mat *cov, Mat *forward, Mat *backward, Mat *residual, int order,
                        int models, int *recheck) {
    int group = blockIdx.x * blockDim.x + threadIdx.x;
    if (group >= models)
        return;
    if (!solve_model(cov + group, forward + group, backward + group, residual[group], order, models))
        atomicExch(recheck + group, 1);
}

__global__ void granger(const Mat *forward, const Mat *residual, const Complex *z, Complex *scores,
                        int bins, int models, int order, int *recheck) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= bins * models)
        return;
    int model = i / bins, bin = i % bins;
    if (!score_model(forward + model, residual[model], z, scores[i], bin, bins, models, order) ||
        !(fmin(scores[i].x, scores[i].y) > DBL_EPSILON * (bins + order)))
        atomicExch(recheck + model, 1);
}

int blocks(int count) {
    return (count + 255) / 256;
}

} // namespace

#ifdef _WIN32
#define TENSOR_EXPORT __declspec(dllexport)
#else
#define TENSOR_EXPORT __attribute__((visibility("default")))
#endif

extern "C" TENSOR_EXPORT int peak_qr(
    const double *hz, const peak_fit::Seed *seeds, int bins, int windows, int maxeval,
    double tol, peak_fit::Result *results, double *timing, char *error) {
    try {
        Buffer<double> f(bins);
        Buffer<peak_fit::Seed> input(windows);
        Buffer<peak_fit::Result> output(windows);
        Event start, uploaded, solved, done;
        start.mark();
        f.upload(hz, bins);
        input.upload(seeds, windows);
        uploaded.mark();
        peak_fit::solve<<<windows, peak_fit::threads>>>(f.data, input.data, bins, maxeval,
                                                        tol, output.data);
        check(cudaGetLastError());
        solved.mark();
        output.download(results, windows);
        done.mark();
        check(cudaEventSynchronize(done.id));
        timing[0] = uploaded.elapsed(start);
        timing[1] = solved.elapsed(uploaded);
        timing[2] = done.elapsed(solved);
        return 0;
    } catch (const std::exception &exc) {
        std::snprintf(error, 512, "%s", exc.what());
        return 1;
    }
}

extern "C" TENSOR_EXPORT int prepare_median(char *error) {
    try {
        check(cudaFree(nullptr));
        // Force lazy loading of this kernel during the selected worker's CPU grid.
        cudaFuncAttributes attributes;
        check(cudaFuncGetAttributes(&attributes, median_time));
        return 0;
    } catch (const std::exception &exc) {
        std::snprintf(error, 512, "%s", exc.what());
        return 1;
    }
}

extern "C" TENSOR_EXPORT int temporal_median(const double *input, unsigned rows, unsigned times,
                                            unsigned kernel, double *result, double *stats,
                                            char *error) {
    try {
        const size_t count = size_t(rows) * times;
        Buffer<double> x(count), output(count);
        Event start, uploaded, filtered, done;
        start.mark();
        x.upload(input, count);
        uploaded.mark();
        // Eight complete warps per block.
        median_time<<<(count + 7) / 8, 256>>>(x.data, output.data, times, kernel / 2, count);
        check(cudaGetLastError());
        filtered.mark();
        output.download(result, count);
        done.mark();
        check(cudaEventSynchronize(done.id));
        stats[0] = uploaded.elapsed(start);
        stats[1] = filtered.elapsed(uploaded);
        stats[2] = done.elapsed(filtered);
        return 0;
    } catch (const std::exception &exc) {
        std::snprintf(error, 512, "%s", exc.what());
        return 1;
    }
}

// No CUDA pointers escape this call. Host arrays have already been
// converted to contiguous dtype-specific buffers at the Python boundary.
extern "C" TENSOR_EXPORT int spectral_blocks(
    const double *input, const Complex *waves, const int *positions, const int2 *pairs,
    int channels, int samples, int bins, int width, int fft, int times, int pair_count, int radius,
    int mode, int order, int tapers, double *result, int *ambiguous, float *timing, char *error) {
    try {
        int models = pair_count * times;
        int rows = models * bins;
        // Sparse centers need more concurrent warps than overlapping windows.
        bool overlap = times > 1 && abs(positions[times - 1] - positions[0]) <=
                                       static_cast<long long>(times - 1) * radius;
        int batch = overlap ? 32 : 8;
        int groups = (times + batch - 1) / batch;
        int grid = blocks(groups * pair_count * bins * 32);
        int filters = bins * tapers;
        int elements = channels * filters * fft;
        int size = mode == 0 ? channels * bins * times : rows * (mode == 2 ? 6 : mode == 4 ? 4 : 2);
        Buffer<Complex> packed((channels + filters) * fft), transformed(elements);
        int flags = mode == 3 ? models : times;
        Buffer<int> centers(times), recheck(flags);
        Buffer<int2> links(pair_count);
        Buffer<double> output(size);
        Plan spec(fft, channels + filters), inverse(fft, channels * filters);
        Event start, uploaded, convolved, reduced, done;
        start.mark();
        centers.upload(positions, times);
        if (mode != 0)
            links.upload(pairs, pair_count);
        check(cudaMemset(recheck.data, 0, flags * sizeof(int)));
        check(cudaMemcpy(transformed.data, input, channels * samples * sizeof(double),
                         cudaMemcpyHostToDevice));
        check(cudaMemset(packed.data + channels * fft, 0, size_t(filters) * fft * sizeof(Complex)));
        check(cudaMemcpy2D(packed.data + channels * fft, fft * sizeof(Complex), waves,
                           width * sizeof(Complex), width * sizeof(Complex), filters,
                           cudaMemcpyHostToDevice));
        uploaded.mark();
        pad_signal<<<blocks(channels * fft), 256>>>(reinterpret_cast<double *>(transformed.data),
                                                    packed.data, samples, fft, channels * fft);
        spec.exec(packed.data, CUFFT_FORWARD);
        multiply<<<blocks(elements), 256>>>(packed.data, transformed.data, fft, channels, filters,
                                            elements);
        inverse.exec(transformed.data, CUFFT_INVERSE);
        convolved.mark();
        int middle = (width - 1) / 2;
        if (mode == 0) {
            sampled_power<<<blocks(size), 256>>>(transformed.data, centers.data, output.data, fft,
                                                 middle, times, size, tapers);
        } else if (mode == 3) {
            Buffer<double4> spectra(rows);
            Buffer<Complex> z((order + 1) * bins);
            Buffer<Mat> cov((order + 1) * models), f(order * models), b(order * models),
                noise(models);
            statistics<false, true><<<grid, 256>>>(
                transformed.data, centers.data, links.data, reinterpret_cast<double *>(spectra.data),
                recheck.data, fft, middle, radius, bins, pair_count, times, tapers, batch);
            roots<<<blocks((order + 1) * bins), 256>>>(z.data, bins, (order + 1) * bins);
            autocov<<<blocks(models * (order + 1) * 32), 256>>>(spectra.data, z.data, cov.data,
                                                                bins, models, order);
            whittle<<<blocks(models), 256>>>(cov.data, f.data, b.data, noise.data, order, models,
                                             recheck.data);
            granger<<<blocks(rows), 256>>>(f.data, noise.data, z.data,
                                           reinterpret_cast<Complex *>(output.data), bins, models,
                                           order, recheck.data);
        } else if (mode == 4) {
            // The host reconstructs missing HPD matrices on the complete grid.
            statistics<false, true><<<grid, 256>>>(
                transformed.data, centers.data, links.data, output.data, recheck.data, fft, middle,
                radius, bins, pair_count, times, tapers, batch);
        } else if (mode == 2) {
            statistics<true, false><<<grid, 256>>>(
                transformed.data, centers.data, links.data, output.data, recheck.data, fft, middle,
                radius, bins, pair_count, times, tapers, batch);
        } else {
            statistics<false, false><<<grid, 256>>>(
                transformed.data, centers.data, links.data, output.data, recheck.data, fft, middle,
                radius, bins, pair_count, times, tapers, batch);
        }
        check(cudaGetLastError());
        reduced.mark();
        output.download(result, size);
        recheck.download(ambiguous, flags);
        done.mark();
        check(cudaEventSynchronize(done.id));
        timing[0] = uploaded.elapsed(start);
        timing[1] = convolved.elapsed(uploaded);
        timing[2] = reduced.elapsed(convolved);
        timing[3] = done.elapsed(reduced);
        return 0;
    } catch (const std::exception &exc) {
        std::snprintf(error, 512, "%s", exc.what());
        return 1;
    }
}

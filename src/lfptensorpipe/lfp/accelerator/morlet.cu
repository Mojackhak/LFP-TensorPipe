// FP64 Morlet and periodic DPSS convolution and fully supported centered estimates.
#include <cuda_runtime.h>
#include <cufft.h>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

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

// One warp owns one (time, pair, frequency). The input centers are
// the CPU planner's retained samples, including gaps and boundary crops.
template <bool phase, bool gc>
__global__ void statistics(const Complex *coeff, const int *centers, const int2 *pairs, double *out,
                           int *recheck, int fft, int offset, int radius, int frequencies,
                           int pair_count, int rows, int tapers) {
    int job = (blockDim.x * blockIdx.x + threadIdx.x) / 32;
    if (job >= rows)
        return;
    int lane = threadIdx.x % 32;
    int series = job / frequencies, time = series / pair_count, bin = job % frequencies;
    int2 ij = pairs[series % pair_count];
    int start = offset + centers[time] - radius;
    const Complex *x = coeff + (ij.x * frequencies + bin) * tapers * fft + start;
    const Complex *y = coeff + (ij.y * frequencies + bin) * tapers * fft + start;
    double xx = 0, yy = 0, re = 0, im = 0, pr = 0, pi = 0, sign = 0, ab = 0;
    int length = 2 * radius + 1;
    bool uncertain = false;
    for (int i = lane; i < length; i += 32) {
        // Each kernel carries the concentration weight. Combine the
        // cross-products at each sample before taking its phase.
        double u = 0., v = 0., ax = 0., ay = 0.;
        for (int k = 0; k < tapers; ++k) {
            Complex a = x[k * fft + i], b = y[k * fft + i];
            u += a.x * b.x + a.y * b.y;
            v += a.y * b.x - a.x * b.y;
            ax += square(a);
            ay += square(b);
        }
        xx += ax;
        yy += ay;
        re += u;
        im += v;
        if (phase) {
            double mag = sqrt(u * u + v * v);
            pr += u / mag;
            pi += v / mag;
            sign += (v > 0) - (v < 0);
            ab += fabs(v);
            // Recompute on the original epochs if the imaginary sign
            // is within the accumulated roundoff of a transform.
            uncertain |= fabs(v) <= DBL_EPSILON * fft * sqrt(ax * ay);
        }
    }
    xx = sum_warp(xx);
    yy = sum_warp(yy);
    re = sum_warp(re);
    im = sum_warp(im);
    if (phase) {
        pr = sum_warp(pr);
        pi = sum_warp(pi);
        sign = sum_warp(sign);
        ab = sum_warp(ab);
        uncertain = __any_sync(0xffffffff, uncertain);
    }
    if (lane != 0)
        return;
    if (gc) {
        double scale = 1. / (double(fft) * fft * length);
        reinterpret_cast<double4 *>(out)[job] = {xx * scale, yy * scale, re * scale, im * scale};
    } else {
        double denom = sqrt(xx * yy);
        double *values = out + job * (phase ? 6 : 2);
        values[0] = re / denom;
        values[1] = im / denom;
        if (!phase)
            uncertain = fabs(im) <= DBL_EPSILON * fft * denom;
        if (phase) {
            double r = pr / length, s = pi / length;
            values[2] = sqrt(r * r + s * s);
            values[3] = fabs(s) / sqrt(1. - r * r);
            values[4] = fabs(sign / length);
            values[5] = fabs(im) / ab;
            // Relative ciPLV error amplifies rounding of the two sums
            // of unit phasors by up to 1 / (1 - r^2) near phase locking.
            double precision = 2. * length * DBL_EPSILON / 1e-8;
            uncertain |= !(1. - r * r > precision) || !isfinite(values[5]);
        }
        if (uncertain || !(denom > 0))
            atomicExch(recheck + time, 1);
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
    if (!score_model(forward + model, residual[model], z, scores[i], bin, bins, models, order))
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

// No CUDA pointers escape this call. Host arrays have already been
// converted to contiguous dtype-specific buffers at the Python boundary.
extern "C" TENSOR_EXPORT int spectral_blocks(
    const double *input, const Complex *waves, const int *positions, const int2 *pairs,
    int channels, int samples, int bins, int width, int fft, int times, int pair_count, int radius,
    int mode, int order, int tapers, double *result, int *ambiguous, float *timing, char *error) {
    try {
        int models = pair_count * times;
        int rows = models * bins;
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
            statistics<false, true>
                <<<blocks(rows * 32), 256>>>(transformed.data, centers.data, links.data,
                                             reinterpret_cast<double *>(spectra.data), recheck.data,
                                             fft, middle, radius, bins, pair_count, rows, tapers);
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
            statistics<false, true><<<blocks(rows * 32), 256>>>(
                transformed.data, centers.data, links.data, output.data, recheck.data, fft, middle,
                radius, bins, pair_count, rows, tapers);
        } else if (mode == 2) {
            statistics<true, false><<<blocks(rows * 32), 256>>>(
                transformed.data, centers.data, links.data, output.data, recheck.data, fft, middle,
                radius, bins, pair_count, rows, tapers);
        } else {
            statistics<false, false><<<blocks(rows * 32), 256>>>(
                transformed.data, centers.data, links.data, output.data, recheck.data, fft, middle,
                radius, bins, pair_count, rows, tapers);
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

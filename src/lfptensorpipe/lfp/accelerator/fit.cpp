// Batched spectral fitting. The trust-region algorithm follows the
// dense Coleman-Li implementation in SciPy optimize._lsq (BSD-3-Clause).
/*
Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above
   copyright notice, this list of conditions and the following
   disclaimer in the documentation and/or other materials provided
   with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived
   from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/
#ifdef _MSC_VER
// Keep each product rounded before its sum, including the short SVD.
#pragma fp_contract(off)
#endif
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <new>
#include <cfloat>
#include <numeric>
#include <vector>
#include "small_svd.h"
#if defined(_WIN32)
#define TENSOR_EXPORT __declspec(dllexport)
#else
#define TENSOR_EXPORT __attribute__((visibility("default")))
#endif

// NumPy's Linux wheel uses ILP64 for vector operations. SciPy's
// DGESDD uses LP64, including when both wheels distribute OpenBLAS.
#ifdef __linux__
using BlasInt = long long;
extern "C" void dgemv_(const char *, const BlasInt *, const BlasInt *, const double *,
                       const double *, const BlasInt *, const double *, const BlasInt *,
                       const double *, double *, const BlasInt *);
#elif defined(__APPLE__)
using BlasInt = int;
#endif

extern "C" {
#if defined(__APPLE__) || defined(__linux__)
double ddot_(const BlasInt *, const double *, const BlasInt *, const double *, const BlasInt *);
#endif
void dgesdd_(char *, int *, int *, double *, int *, double *, double *, int *, double *, int *,
             double *, int *, int *, int *);
}

namespace {
using Vec = std::vector<double>;
using std::max;
using std::min;

double serial_dot(const Vec &a, const Vec &b) {
#ifdef __APPLE__
#pragma clang fp contract(on)
#endif
    double result = 0;
    for (size_t i = 0; i < a.size(); ++i)
        result += a[i] * b[i];
    return result;
}

#if defined(__APPLE__) || defined(__linux__)
void matvec(char op, BlasInt rows, BlasInt cols, const double *a, const double *x, double *y) {
    const BlasInt unit = 1;
    const double alpha = 1., beta = 0.;
    dgemv_(&op, &rows, &cols, &alpha, a, &rows, x, &unit, &beta, y, &unit);
}
#endif

double dot(const Vec &a, const Vec &b) {
#if defined(__APPLE__) || defined(__linux__)
    const BlasInt size = int(a.size()), unit = 1;
    return ddot_(&size, a.data(), &unit, b.data(), &unit);
#else
    return serial_dot(a, b);
#endif
}

double norm(const Vec &x) {
    return std::sqrt(dot(x, x));
}

double power_law(double f, double offset, double exponent) {
    // Preserve the evaluation order in the model used for finite differences.
    return offset - std::log10(std::pow(f, exponent));
}

// Full-rank, undamped MINPACK step for the two unbounded parameters.
// Use the reference for rejected trust steps or rank deficient data.
bool fit_fixed_background(const double *hz, const double *y, int n, double *p, double tol,
                          bool use_guess) {
#ifdef __APPLE__
#pragma clang fp contract(on)
#endif
    if (!use_guess) {
        p[0] = y[0];
        p[1] = std::abs((y[n - 1] - y[0]) / (std::log10(hz[n - 1]) - std::log10(hz[0])));
    }
    Vec f(n), x(n), ycol(n);
    double scale[2] = {}, radius = 0;
    for (int pass = 0; pass < 4; ++pass) {
        double h0 = std::sqrt(DBL_EPSILON) * (p[0] == 0 ? 1 : std::abs(p[0]));
        double h1 = std::sqrt(DBL_EPSILON) * (p[1] == 0 ? 1 : std::abs(p[1]));
        for (int i = 0; i < n; ++i) {
            double logf = std::log10(std::pow(hz[i], p[1]));
            f[i] = (p[0] - logf) - y[i];
            x[i] = (((p[0] + h0) - logf) - y[i] - f[i]) / h0;
            ycol[i] = (power_law(hz[i], p[0], p[1] + h1) - y[i] - f[i]) / h1;
        }
        double fn = std::sqrt(serial_dot(f, f)), nx = std::sqrt(serial_dot(x, x)),
               ny = std::sqrt(serial_dot(ycol, ycol));
        if (!(nx > 0 && ny > 0 && std::isfinite(fn)))
            return false;
        if (fn == 0)
            return true;
        scale[0] = max(scale[0], nx);
        scale[1] = max(scale[1], ny);
        if (pass == 0) {
            double a = p[0] * nx, b = p[1] * ny;
            radius = 100 * std::sqrt(a * a + b * b);
            if (radius == 0)
                radius = 100;
        }
        int pivot = ny > nx;
        if (pivot) {
            x.swap(ycol);
            std::swap(nx, ny);
        }
        // QR with column pivoting, followed by the two triangular solves.
        double r00 = x[0] < 0 ? nx : -nx;
        for (double &xi : x)
            xi /= -r00;
        x[0] += 1;
        double proj = serial_dot(x, ycol) / x[0], qtf = serial_dot(x, f) / x[0];
        for (int i = 0; i < n; ++i) {
            ycol[i] -= x[i] * proj;
            f[i] -= x[i] * qtf;
        }
        double r01 = ycol[0], sum = 0;
        for (int i = 1; i < n; ++i)
            sum += ycol[i] * ycol[i];
        double r11 = ycol[1] < 0 ? std::sqrt(sum) : -std::sqrt(sum);
        if (r11 == 0)
            return false;
        for (int i = 1; i < n; ++i)
            ycol[i] /= -r11;
        ycol[1] += 1;
        sum = 0;
        for (int i = 1; i < n; ++i)
            sum += ycol[i] * f[i];
        f[1] -= ycol[1] * (sum / ycol[1]);
        double g0 = std::abs(r00 * (f[0] / fn) / nx);
        double g1 = std::abs((r01 * (f[0] / fn) + r11 * (f[1] / fn)) / ny);
        if (max(g0, g1) <= tol)
            return true;
        double step[2];
        step[1 - pivot] = -(f[1] / r11);
        step[pivot] = -((f[0] + r01 * step[1 - pivot]) / r00);
        double a = step[0] * scale[0], b = step[1] * scale[1];
        double pn = std::sqrt(a * a + b * b);
        if (pn > 1.1 * radius)
            return false;
        double next0 = p[0] + step[0], next1 = p[1] + step[1];
        sum = 0;
        for (int i = 0; i < n; ++i) {
            double residual = power_law(hz[i], next0, next1) - y[i];
            sum += residual * residual;
        }
        double ratio = std::sqrt(sum) / fn;
        double reduction = 0.1 * ratio < 1 ? 1 - ratio * ratio : -1;
        double linear = std::sqrt(f[0] * f[0] + f[1] * f[1]) / fn;
        double predicted = linear * linear;
        if (reduction >= 0.0001 * predicted) {
            p[0] = next0;
            p[1] = next1;
        }
        if (std::abs(reduction) <= tol && predicted <= tol && reduction <= 2 * predicted)
            return true;
        if (reduction < 0.0001 * predicted)
            return false;
        radius = 2 * pn;
        a = scale[0] * p[0];
        b = scale[1] * p[1];
        if (radius <= tol * std::sqrt(a * a + b * b))
            return true;
    }
    return false;
}

struct Candidate {
    double center, height, width;
};
enum class Background { Fixed, Knee, FixedFloor };
struct Settings {
    int max_peaks, evaluations;
    double min_width, max_width, min_height, threshold;
    double percentile, edge, overlap, bound, tolerance, freq_res;
    Background mode;
};

int parameter_count(const Settings &cfg) {
    return cfg.mode == Background::Fixed ? 2 : 3;
}

double background_value(Background mode, double hz, const double *p) {
    if (mode == Background::Knee)
        return p[0] - std::log10(p[1] + std::pow(hz, p[2]));
    if (mode == Background::FixedFloor)
        return std::log10(std::pow(10., p[0]) * std::pow(hz, -p[1]) + p[2]);
    return power_law(hz, p[0], p[1]);
}

bool fit_background(const double *hz, const double *y, int n, double *p, const Settings &cfg,
                    bool use_guess);

// Use the same percentile mask including ties at the minimum sample count.
bool flatten(const double *hz, const double *y, int n, const Settings &settings, Vec &flat) {
    double p[3];
    if (!fit_background(hz, y, n, p, settings, false))
        return false;
    Vec x(n), values(n);
    for (int i = 0; i < n; ++i)
        flat[i] = max(0., y[i] - background_value(settings.mode, hz[i], p));
    x = flat;
    double position = (n - 1) * (settings.percentile / 100.);
    int k = int(position);
    std::nth_element(x.begin(), x.begin() + k, x.end());
    double cutoff = x[k];
    if (position != k) {
        double next = *std::min_element(x.begin() + k + 1, x.end());
        cutoff += (next - cutoff) * (position - k);
    }
    int count = 0;
    for (int i = 0; i < n; ++i)
        if (flat[i] <= cutoff) {
            x[count] = hz[i];
            values[count++] = y[i];
        }
    if (count < parameter_count(settings) ||
        !fit_background(x.data(), values.data(), count, p, settings, true))
        return false;
    for (int i = 0; i < n; ++i)
        flat[i] = y[i] - background_value(settings.mode, hz[i], p);
    return true;
}

// Scalar width powers in the original NumPy model use pow, including for 2.
double exact_power(double x, double exp) {
    volatile double n = exp;
    return std::pow(x, n);
}

// NumPy's eight-accumulator order on small secular derivative arrays.
double small_sum(const Vec &v) {
    size_t n = v.size(), k = 0;
    double sum = 0.;
    if (n >= 8) {
        double block[8];
        std::copy_n(v.begin(), 8, block);
        for (k = 8; k + 8 <= n; k += 8)
            for (int i = 0; i < 8; ++i)
                block[i] += v[k + i];
        sum = ((block[0] + block[1]) + (block[2] + block[3])) +
              ((block[4] + block[5]) + (block[6] + block[7]));
    }
    for (; k < n; ++k)
        sum += v[k];
    return sum;
}

double gaussian(double x, double center, double height, double twice_variance) {
    double dx = x - center;
    return height * std::exp(-(dx * dx) / twice_variance);
}

std::vector<Candidate> detect(const double *hz, const Vec &flat, const Settings &cfg,
                              bool &ambiguous) {
    Vec work = flat;
    int n = int(flat.size());
    std::vector<Candidate> peaks;
    for (int t = 0; t < cfg.max_peaks; ++t) {
        int i = int(std::max_element(work.begin(), work.end()) - work.begin());
        double height = work[i];
        // Re-evaluate a threshold tie with the reference reduction.
        double rounding = n * DBL_EPSILON * max(std::abs(height), cfg.min_height);
        if (std::abs(height - cfg.min_height) <= rounding) {
            ambiguous = true;
            return {};
        }
        if (!(height > cfg.min_height))
            break;
        double mean = std::accumulate(work.begin(), work.end(), 0.) / n, sum = 0;
        for (double value : work)
            sum += (value - mean) * (value - mean);
        double cutoff = cfg.threshold * std::sqrt(sum / n);
        if (std::abs(height - cutoff) <= rounding) {
            ambiguous = true;
            return {};
        }
        if (!(height > cutoff))
            break;
        int distance = 1;
        while (distance < n) {
            if ((i >= distance && work[i - distance] <= height / 2) ||
                (i + distance < n && work[i + distance] <= height / 2))
                break;
            ++distance;
        }
        double sigma =
            distance == n
                ? (cfg.min_width + cfg.max_width) * .5
                : std::clamp(2 * (distance * cfg.freq_res) / (2 * std::sqrt(2 * std::log(2.))),
                             cfg.min_width, cfg.max_width);
        if (hz[i] - hz[0] > sigma * cfg.edge && hz[n - 1] - hz[i] > sigma * cfg.edge)
            peaks.push_back({hz[i], height, sigma});
        const double twice_variance = 2 * exact_power(sigma, 2.);
        for (int j = 0; j < n; ++j)
            work[j] -= gaussian(hz[j], hz[i], height, twice_variance);
    }
    std::stable_sort(peaks.begin(), peaks.end(),
                     [](Candidate a, Candidate b) { return a.center < b.center; });
    std::vector<bool> keep(peaks.size(), true);
    for (size_t i = 1; i < peaks.size(); ++i) {
        Candidate a = peaks[i - 1], b = peaks[i];
        if (a.center + a.width * cfg.overlap > b.center - b.width * cfg.overlap)
            keep[a.height <= b.height ? i - 1 : i] = false;
    }
    std::vector<Candidate> selected;
    for (size_t i = 0; i < peaks.size(); ++i)
        if (keep[i])
            selected.push_back(peaks[i]);
    return selected;
}

// Shared bounded least squares for Gaussian peaks and nonlinear backgrounds.
// Workspaces belong to one spectrum and are reused across iterations.
struct BoundedFit {
    const double *freq;
    const double *observed;
    const Settings &cfg;
    bool background;
    int m, n, rows;
    Vec x, lb, ub, f, trial, J, d, gh, diag;
    Vec augmented, left, sv, vt, uf, work;
    std::vector<int> indices;
    BoundedFit(const double *hz, const double *signal, const Settings &settings, int samples,
               int parameters, bool is_background)
        : freq(hz), observed(signal), cfg(settings), background(is_background), m(samples),
          n(parameters), rows(m + n), x(n), lb(n), ub(n), f(m), trial(m), J(m * n), d(n), gh(n),
          diag(n) {}

    BoundedFit(const double *hz, const Vec &signal, const Settings &settings,
               const std::vector<Candidate> &peaks)
        : BoundedFit(hz, signal.data(), settings, int(signal.size()), 3 * int(peaks.size()),
                     false) {
        int j = 0;
        for (auto peak : peaks) {
            double side = 2 * cfg.bound * peak.width;
            lb[j] = max(freq[0], peak.center - side);
            ub[j] = min(freq[m - 1], peak.center + side);
            x[j++] = peak.center;
            lb[j] = 0.;
            ub[j] = INFINITY;
            x[j++] = peak.height;
            lb[j] = cfg.min_width;
            ub[j] = cfg.max_width;
            x[j++] = peak.width;
        }
        for (int i = 0; i < n; ++i)
            x[i] = interior(i, x[i], true);
    }

    BoundedFit(const double *hz, const double *signal, const Settings &settings, int samples,
               const double *initial)
        : BoundedFit(hz, signal, settings, samples, 3, true) {
        lb[0] = -INFINITY;
        lb[1] = cfg.mode == Background::FixedFloor ? DBL_EPSILON : 0.;
        lb[2] = cfg.mode == Background::FixedFloor ? 0. : -INFINITY;
        for (int i = 0; i < n; ++i) {
            ub[i] = INFINITY;
            x[i] = interior(i, max(lb[i], initial[i]), true);
        }
    }

    double interior(int i, double value, bool initial = false) const {
        double l = lb[i], u = ub[i];
        if (!initial) {
            if (value <= l)
                value = std::nextafter(l, u);
            if (value >= u)
                value = std::nextafter(u, l);
        } else {
            double lo = 1e-10 * max(1., std::abs(l)), hi = 1e-10 * max(1., std::abs(u));
            if (std::isfinite(u) && u - value <= min(value - l, hi))
                value = u - hi;
            else if (std::isfinite(l) && value - l <= min(u - value, lo))
                value = l + lo;
        }
        return (value < l || value > u) ? (l + u) * .5 : value;
    }

    void model(const Vec &p, Vec &residual, bool derivatives, bool accepted = false) {
        if (background) {
            // Match curve_fit's two-point Jacobian, including its representable
            // displacement and subtraction of each trial residual. Only the
            // exponent perturbation changes the frequency power.
            const bool floor = cfg.mode == Background::FixedFloor;
            const int slope = floor ? 1 : 2, additive = floor ? 2 : 1;
            double shifted[3], dx[3];
            if (derivatives) {
                for (int j = 0; j < 3; ++j) {
                    double h = std::sqrt(DBL_EPSILON) * max(1., std::abs(p[j]));
                    shifted[j] = p[j] + (p[j] < 0. ? -h : h);
                    dx[j] = shifted[j] - p[j];
                }
            }
            auto amplitude = [floor](double offset) {
                return floor ? std::pow(10., offset) : offset;
            };
            const double a = amplitude(p[0]);
            const double next_a = derivatives ? amplitude(shifted[0]) : 0.;
            for (int i = 0; i < m; ++i) {
                auto law = [&](double exponent) {
                    return std::pow(freq[i], floor ? -exponent : exponent);
                };
                auto value = [&](double offset, double z, double k) {
                    return (floor ? std::log10(offset * z + k) : offset - std::log10(k + z)) -
                           observed[i];
                };
                const double z = law(p[slope]);
                const double f0 = value(a, z, p[additive]);
                residual[i] = f0;
                if (derivatives) {
                    J[i] = (value(next_a, z, p[additive]) - f0) / dx[0];
                    J[slope * m + i] =
                        (value(a, law(shifted[slope]), p[additive]) - f0) / dx[slope];
                    J[additive * m + i] = (value(a, z, shifted[additive]) - f0) / dx[additive];
                }
            }
            return;
        }
        std::fill(residual.begin(), residual.end(), 0.);
        for (int j = 0; j < n; j += 3) {
            double a = p[j], b = p[j + 1], c = p[j + 2], c2 = exact_power(c, 2.),
                   c3 = exact_power(c, 3.);
            for (int i = 0; i < m; ++i) {
                double dx = freq[i] - a, dx2 = dx * dx;
#ifndef __APPLE__
                // After factorization the Jacobian scratch is free until the
                // next factorization. Only an accepted trial has the same x.
                size_t index = size_t(j / 3) * m + i;
                double curve = accepted ? augmented[index] : std::exp(-dx2 / (2 * c2));
                if (!derivatives)
                    augmented[index] = curve;
#else
                double curve = std::exp(-dx2 / (2 * c2));
#endif
                double weighted = curve * b;
                residual[i] += weighted;
                if (derivatives) {
                    J[j * m + i] = weighted * dx / c2;
                    J[(j + 1) * m + i] = curve;
                    J[(j + 2) * m + i] = weighted * dx2 / c3;
                }
            }
        }
        for (int i = 0; i < m; ++i)
            residual[i] -= observed[i];
    }

#if defined(__APPLE__) || defined(__linux__)
    Vec row_major, padded_f;

    void transpose_jacobian() {
        row_major.resize(m * n);
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < m; ++i)
                row_major[i * n + j] = J[j * m + i];
    }
#endif

    double scale() {
        double optimality = 0.;
#if defined(__APPLE__) || defined(__linux__)
        // Match the storage order of SciPy's numerical and analytic Jacobians.
        if (background) {
            matvec('T', m, n, J.data(), f.data(), gh.data());
        } else {
            transpose_jacobian();
            matvec('N', n, m, row_major.data(), f.data(), gh.data());
        }
#endif
        for (int j = 0; j < n; ++j) {
#if defined(__APPLE__) || defined(__linux__)
            double grad = gh[j];
#else
            double grad = 0;
            for (int i = 0; i < m; ++i)
                grad += J[j * m + i] * f[i];
#endif
            double v = 1., slope = 0.;
            if (grad < 0 && std::isfinite(ub[j])) {
                v = ub[j] - x[j];
                slope = -1.;
            } else if (grad > 0 && std::isfinite(lb[j])) {
                v = x[j] - lb[j];
                slope = 1.;
            }
            optimality = max(optimality, std::abs(grad * v));
            d[j] = std::sqrt(v);
            diag[j] = grad * slope;
            gh[j] = grad * d[j];
            int i = 0;
#ifndef __APPLE__
            auto scale = _mm256_set1_pd(d[j]);
            for (; i + 4 <= m; i += 4) {
                double *row = J.data() + j * m + i;
                _mm256_storeu_pd(row, _mm256_mul_pd(_mm256_loadu_pd(row), scale));
            }
#endif
            for (; i < m; ++i)
                J[j * m + i] *= d[j];
        }
#if defined(__APPLE__) || defined(__linux__)
        transpose_jacobian();
#endif
        return optimality;
    }

    bool factor() {
        sv.resize(n);
        vt.resize(n * n);
        uf.resize(n);
#ifndef __linux__
        // LAPACK uses a thin QR for tall systems. Keep its direct SVD
        // for the other aspect ratios and larger parameter counts.
        if (n <= small_svd::columns && rows >= (11 * n) / 6)
            return small_svd::factor(m, n, J.data(), diag.data(), f.data(), sv.data(), vt.data(),
                                     uf.data(), augmented);
#endif
        augmented.resize(rows * n);
        left.resize(rows * n);
        indices.resize(8 * n);
#ifndef __linux__
        std::fill(augmented.begin(), augmented.end(), 0.);
#endif
        for (int j = 0; j < n; ++j) {
            std::copy_n(J.data() + j * m, m, augmented.data() + j * rows);
#ifdef __linux__
            std::fill_n(augmented.data() + j * rows + m, n, 0.);
#endif
            augmented[j * rows + m + j] = std::sqrt(diag[j]);
        }
        char job = 'S';
        int status = 0;
        auto svd = [&](double *space, int size) {
            dgesdd_(&job, &rows, &n, augmented.data(), &rows, sv.data(), left.data(), &rows,
                    vt.data(), &n, space, &size, indices.data(), &status);
        };
        if (work.empty()) {
            double size = 0;
            svd(&size, -1);
            if (status != 0)
                return false;
            work.resize(int(size));
        }
#ifdef __linux__
        if (small_svd::eligible(rows, n, augmented.data())) {
            status = small_svd::factor(rows, n, augmented.data(), sv.data(), left.data(),
                                       vt.data(), work.data(), int(work.size()));
        } else
#endif
            svd(work.data(), int(work.size()));
        if (status != 0)
            return false;
#if defined(__APPLE__) || defined(__linux__)
        padded_f.resize(rows);
        std::copy(f.begin(), f.end(), padded_f.begin());
        matvec('T', rows, n, left.data(), padded_f.data(), uf.data());
#else
        for (int j = 0; j < n; ++j) {
            double proj = 0.;
            for (int i = 0; i < m; ++i)
                proj += left[j * rows + i] * f[i];
            uf[j] = proj;
        }
#endif
        return true;
    }

    Vec step(double radius, double &alpha) const {
        Vec p(n), coeff(n), sfu(n);
        auto project = [&]() {
#if defined(__APPLE__) || defined(__linux__)
            matvec('T', n, n, vt.data(), coeff.data(), p.data());
            for (double &v : p)
                v = -v;
#else
            for (int i = 0; i < n; ++i) {
                double acc = 0.;
                for (int j = 0; j < n; ++j)
                    acc += vt[i * n + j] * coeff[j];
                p[i] = -acc;
            }
#endif
        };
        bool rank = sv.back() > DBL_EPSILON * m * sv[0];
        if (rank) {
            for (int i = 0; i < n; ++i)
                coeff[i] = uf[i] / sv[i];
            project();
            if (norm(p) <= radius) {
                alpha = 0.;
                return p;
            }
        }
        for (int i = 0; i < n; ++i)
            sfu[i] = sv[i] * uf[i];
        Vec terms(n);
        auto secular = [&](double shift, double &derivative) {
            for (int i = 0; i < n; ++i) {
                double den = sv[i] * sv[i] + shift;
                coeff[i] = sfu[i] / den;
                terms[i] = sfu[i] * sfu[i] / exact_power(den, 3.);
            }
            double r = norm(coeff);
            derivative = -small_sum(terms) / r;
            return r - radius;
        };
        double hi = norm(sfu) / radius, lo = 0., deriv = 0.;
        if (rank) {
            double phi = secular(0., deriv);
            lo = -phi / deriv;
        }
        for (int it = 0; it < 10; ++it) {
            if (alpha < lo || alpha > hi || (!rank && alpha == 0.))
                alpha = max(.001 * hi, exact_power(lo * hi, .5));
            double phi = secular(alpha, deriv);
            if (phi < 0)
                hi = alpha;
            double q = phi / deriv;
            lo = max(lo, alpha - q);
            alpha -= (phi + radius) * q / radius;
            if (std::abs(phi) < .01 * radius)
                break;
        }
        for (int i = 0; i < n; ++i)
            coeff[i] = sfu[i] / (sv[i] * sv[i] + alpha);
        project();
        double factor = radius / norm(p);
        for (auto &v : p)
            v *= factor;
        return p;
    }

    double to_bound(const Vec &point, const Vec &delta, Vec *hits = nullptr) const {
        double stride = INFINITY;
        for (int i = 0; i < n; ++i) {
            double v = delta[i] > 0   ? (ub[i] - point[i]) / delta[i]
                       : delta[i] < 0 ? (lb[i] - point[i]) / delta[i]
                                      : INFINITY;
            stride = min(stride, v);
            if (hits)
                (*hits)[i] = v;
        }
        return stride;
    }

    Vec image(const Vec &s) const {
        Vec v(m);
#if defined(__APPLE__) || defined(__linux__)
        matvec('T', n, m, row_major.data(), s.data(), v.data());
#else
        // Keep the accumulation order of every spectral bin independent.
        int i = 0;
        for (; i + 4 <= m; i += 4) {
            auto sum = _mm256_setzero_pd();
            for (int j = 0; j < n; ++j) {
                auto row = _mm256_loadu_pd(J.data() + j * m + i);
                sum = _mm256_add_pd(sum, _mm256_mul_pd(row, _mm256_set1_pd(s[j])));
            }
            _mm256_storeu_pd(v.data() + i, sum);
        }
        for (; i < m; ++i)
            for (int j = 0; j < n; ++j)
                v[i] += J[j * m + i] * s[j];
#endif
        return v;
    }

    double curvature(const Vec &s, const Vec &v) const {
#if defined(__APPLE__) || defined(__linux__)
        Vec product(n);
        for (int j = 0; j < n; ++j)
            product[j] = s[j] * diag[j];
        double q = dot(product, s);
#else
        double q = 0;
        for (int j = 0; j < n; ++j)
            q += s[j] * diag[j] * s[j];
#endif
        return .5 * (dot(v, v) + q);
    }

    double minimize(Vec &ray, double lo, double hi, const Vec *base = nullptr,
                    double *fraction = nullptr) const {
        Vec v = image(ray);
        double a = curvature(ray, v), b = dot(gh, ray), c = 0;
        if (base) {
            Vec u = image(*base);
            b += dot(u, v);
#if defined(__APPLE__) || defined(__linux__)
            Vec weighted(n);
            for (int j = 0; j < n; ++j)
                weighted[j] = (*base)[j] * diag[j];
            b += dot(weighted, ray);
            c = .5 * dot(u, u) + dot(gh, *base);
            c += .5 * dot(weighted, *base);
#else
            double slope = 0.;
            for (int j = 0; j < n; ++j)
                slope += (*base)[j] * diag[j] * ray[j];
            b += slope;
            c = curvature(*base, u) + dot(gh, *base);
#endif
        }
        auto score = [&](double t) { return t * (a * t + b) + c; };
        double t = score(lo) <= score(hi) ? lo : hi;
        if (a > 0) {
            double s = -.5 * b / a;
            if (s > lo && s < hi && score(s) < score(t))
                t = s;
        }
        for (int j = 0; j < n; ++j)
            ray[j] = ray[j] * t + (base ? (*base)[j] : 0.);
        if (fraction)
            *fraction = t;
        return score(t);
    }

    double select(Vec &p, double radius, double theta, Vec &physical) const {
        Vec delta(n);
        bool inside = true;
        for (int i = 0; i < n; ++i) {
            physical[i] = delta[i] = p[i] * d[i];
            double y = x[i] + delta[i];
            if (y < lb[i] || y > ub[i])
                inside = false;
        }
        if (inside)
            return -(curvature(p, image(p)) + dot(gh, p));
        Vec hits(n), point(n), reflected(n), descent(n);
        double stride = to_bound(x, delta, &hits);
        for (int i = 0; i < n; ++i) {
            reflected[i] = hits[i] == stride ? -p[i] : p[i];
            point[i] = x[i] + stride * delta[i];
            delta[i] = d[i] * reflected[i];
            p[i] *= stride;
        }
        double a = dot(reflected, reflected), b = dot(p, reflected),
               c = dot(p, p) - exact_power(radius, 2.);
        double q = -(b + std::copysign(std::sqrt(b * b - a * c), b));
        double to_sphere = max(q / a, c / q);
        double bound = to_bound(point, delta);
        double limit = min(bound, to_sphere), reflected_value = INFINITY;
        if (limit > 0) {
            double lo = (1 - theta) * stride / limit,
                   hi = limit == bound ? theta * bound : to_sphere;
            if (lo <= hi)
                reflected_value = minimize(reflected, lo, hi, &p);
        }
        for (int i = 0; i < n; ++i) {
            p[i] *= theta;
            descent[i] = -gh[i];
            delta[i] = d[i] * descent[i];
        }
        double value = curvature(p, image(p)) + dot(gh, p);
        double far = radius / norm(gh);
        bound = to_bound(x, delta);
        double a_stride;
        double descent_value =
            minimize(descent, 0., bound < far ? theta * bound : far, nullptr, &a_stride);
        for (int i = 0; i < n; ++i)
            physical[i] = (physical[i] * stride) * theta;
        if (value < reflected_value && value < descent_value)
            return -value;
        if (reflected_value < value && reflected_value < descent_value) {
            p.swap(reflected);
            for (int i = 0; i < n; ++i)
                physical[i] = p[i] * d[i];
            return -reflected_value;
        }
        p.swap(descent);
        for (int i = 0; i < n; ++i)
            physical[i] = delta[i] * a_stride;
        return -descent_value;
    }

    bool fit() {
        double radius = 0., alpha = 0., tol = cfg.tolerance;
        int evaluations = 1;
        Vec proposed(n), delta(n);
        bool accepted = false;
        while (evaluations <= cfg.evaluations) {
            model(x, f, true, accepted);
            double cost = .5 * dot(f, f);
            double optimality = scale();
            if (optimality < tol)
                return true;
            if (evaluations == cfg.evaluations || !factor())
                return false;
            if (evaluations == 1) {
                for (int i = 0; i < n; ++i)
                    delta[i] = x[i] / d[i];
                radius = norm(delta);
                if (radius == 0)
                    radius = 1.;
            }
            double theta = max(.995, 1 - optimality);
            while (evaluations < cfg.evaluations) {
                Vec p = step(radius, alpha);
                double expected = select(p, radius, theta, delta);
                for (int i = 0; i < n; ++i) {
                    proposed[i] = interior(i, x[i] + delta[i]);
                }
                model(proposed, trial, false);
                ++evaluations;
                double reduction = cost - .5 * dot(trial, trial);
                if (!std::isfinite(reduction))
                    return false;
                double rho = expected > 0 ? reduction / expected
                                          : (reduction == 0 && expected == 0 ? 1. : 0.);
                double length = norm(p);
                double next_radius =
                    rho < .25 ? .25 * length
                              : (rho > .75 && length > .95 * radius ? 2 * radius : radius);
                bool done =
                    (reduction < tol * cost && rho > .25) || norm(delta) < tol * (tol + norm(x));
                accepted = reduction > 0;
                if (accepted)
                    x.swap(proposed);
                if (done)
                    return true;
                alpha *= radius / next_radius;
                radius = next_radius;
                if (accepted)
                    break;
            }
        }
        return false;
    }
};

bool fit_background(const double *hz, const double *y, int n, double *p, const Settings &cfg,
                    bool use_guess) {
    if (cfg.mode == Background::Fixed)
        return fit_fixed_background(hz, y, n, p, cfg.tolerance, use_guess);
    if (!use_guess) {
        p[0] = y[0];
        p[1] = p[2] = 0.;
        p[cfg.mode == Background::Knee ? 2 : 1] =
            std::abs((y[n - 1] - y[0]) / (std::log10(hz[n - 1]) - std::log10(hz[0])));
    }
    BoundedFit fit(hz, y, cfg, n, p);
    if (!fit.fit())
        return false;
    std::copy(fit.x.begin(), fit.x.end(), p);
    if (cfg.mode == Background::FixedFloor) {
        // A dominant floor suppresses both power-law Jacobian columns.
        // Replay rc6 if even their largest scale is unresolved after
        // squaring the condition number at the FP64 comparison budget.
        double signal = std::pow(10., p[0]) * std::pow(hz[0], -p[1]);
        if (!(signal > std::sqrt(DBL_EPSILON / 1e-8) * (signal + p[2])))
            return false;
    }
    return true;
}

// A negative count returns the complete original spectrum to rc6.
int fit_window(const double *hz, const double *y, int m, const Settings &cfg, double *background,
               double *peaks, double *ap_curve, double *peak_curve) {
    Vec flat(m);
    if (!flatten(hz, y, m, cfg, flat))
        return -1;
    bool ambiguous = false;
    auto guesses = detect(hz, flat, cfg, ambiguous);
    if (ambiguous || 3 * int(guesses.size()) > m)
        return -1;
    Vec corrected(y, y + m);
    if (!guesses.empty()) {
        BoundedFit fit(hz, flat, cfg, guesses);
        if (!fit.fit())
            return -1;
        for (size_t j = 0; j < guesses.size(); ++j) {
            const double *p = fit.x.data() + 3 * j;
            guesses[j] = {p[0], p[1], p[2]};
        }
        std::stable_sort(guesses.begin(), guesses.end(),
                         [](Candidate a, Candidate b) { return a.center < b.center; });
        for (size_t j = 0; j < guesses.size(); ++j) {
            const auto &p = guesses[j];
            peaks[3 * j] = p.center;
            peaks[3 * j + 1] = p.height;
            peaks[3 * j + 2] = p.width;
            const double twice_variance = 2 * exact_power(p.width, 2.);
            for (int i = 0; i < m; ++i)
                peak_curve[i] += gaussian(hz[i], p.center, p.height, twice_variance);
        }
        for (int i = 0; i < m; ++i)
            corrected[i] -= peak_curve[i];
    }
    if (!fit_background(hz, corrected.data(), m, background, cfg, false))
        return -1;
    if (cfg.mode != Background::Fixed) {
        for (int i = 0; i < m; ++i)
            ap_curve[i] = background_value(cfg.mode, hz[i], background);
        return int(guesses.size());
    }
    // Small endpoint contrast shrinks MINPACK's finite-difference step.
    // Propagate the Jacobian rounding scale through the slope column of
    // the inverse normal matrix. Use rc6 if the fit is ill-conditioned.
    double initial = std::abs((corrected.back() - corrected.front()) /
                              (std::log10(hz[m - 1]) - std::log10(hz[0])));
    double sx = 0., sx2 = 0., energy = 0., scale = 0.;
    for (int i = 0; i < m; ++i) {
        double z = std::log10(hz[i]);
        ap_curve[i] = power_law(hz[i], background[0], background[1]);
        double residual = corrected[i] - (background[0] - background[1] * z);
        sx += z;
        sx2 += z * z;
        energy += residual * residual;
        scale = max(scale, std::abs(corrected[i]));
    }
    double variance = sx2 - sx * sx / m;
    double risk = std::sqrt(DBL_EPSILON * energy) * scale * max(1., std::abs(sx / m));
    if (initial == 0. || risk > 1e-7 * initial * variance)
        return -1;
    return int(guesses.size());
}
} // namespace

extern "C" TENSOR_EXPORT int fit_spectra(const double *hz, const double *spectra, int bins,
                                                 int windows, int jobs, int peak_capacity,
                                                 int evaluations, int mode, const double *params,
                                                 double *background, double *peaks, int *counts,
                                                 double *ap_curve, double *peak_curve,
                                                 char *error) {
    Settings cfg{int(params[10]),
                 evaluations,
                 params[0],
                 params[1],
                 params[2],
                 params[3],
                 params[4],
                 params[5],
                 params[6],
                 params[7],
                 params[8],
                 params[9],
                 static_cast<Background>(mode)};
    int failed = 0;
    // Independent trust-region solves have very different iteration counts.
#pragma omp parallel for schedule(dynamic, 1) num_threads(jobs) reduction(+ : failed)
    for (int t = 0; t < windows; ++t) {
        try {
            size_t offset = size_t(t) * bins;
            counts[t] = fit_window(
                hz, spectra + offset, bins, cfg, background + parameter_count(cfg) * t,
                peaks + size_t(t) * 3 * peak_capacity, ap_curve + offset, peak_curve + offset);
        } catch (const std::exception &exc) {
// Native exceptions cannot cross an OpenMP boundary.
#pragma omp critical
            { std::snprintf(error, 512, "%s", exc.what()); }
            ++failed;
        }
    }
    return failed;
}

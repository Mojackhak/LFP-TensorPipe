// Reduced SVD for tall, small-column trust-region systems.
// This preserves the Householder and bidiagonal QR evaluation order
// of the LAPACK routines used by SciPy. Lanes represent independent
// columns, not alternate reduction trees.
//
// Reference: LAPACK DGESDD, DGEBD2 and DBDSQR (BSD-3-Clause).
/*
Copyright (c) 1992-2022 The University of Tennessee and The University
                        of Tennessee Research Foundation.  All rights
                        reserved.
Copyright (c) 2000-2022 The University of California Berkeley. All
                        rights reserved.
Copyright (c) 2006-2022 The University of Colorado Denver.  All rights
                        reserved.

$COPYRIGHT$

Additional copyrights may follow

$HEADER$

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

- Redistributions of source code must retain the above copyright
  notice, this list of conditions and the following disclaimer.

- Redistributions in binary form must reproduce the above copyright
  notice, this list of conditions and the following disclaimer listed
  in this license in the documentation and/or other materials
  provided with the distribution.

- Neither the name of the copyright holders nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

The copyright holders provide no reassurances that the source code
provided does not infringe any patent, copyright, or any other
intellectual property rights of third parties.  The copyright holders
disclaim any liability to any recipient for claims brought against
recipient by any third party for infringement of that parties
intellectual property rights.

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
#pragma once

#include <algorithm>
#include <cfloat>
#include <cmath>
#ifdef __APPLE__
#include "arm_qr.h"
#else
#include <immintrin.h>
#endif
#include <vector>

extern "C" {
#ifdef __linux__
double scipy_dlange_(const char *, const int *, const int *, const double *, const int *, double *);
void scipy_drot_(int *, double *, int *, double *, int *, double *, double *);
void scipy_dgeqrf_(int *, int *, double *, int *, double *, double *, int *, int *);
void scipy_dorgqr_(int *, int *, int *, double *, int *, double *, double *, int *, int *);
void scipy_dgebd2_(int *, int *, double *, int *, double *, double *, double *, double *,
                   double *, int *);
void scipy_dormbr_(const char *, const char *, const char *, int *, int *, int *, double *,
                   int *, double *, double *, int *, double *, int *, int *);
void scipy_dgemm_(const char *, const char *, int *, int *, int *, double *, double *, int *,
                  double *, int *, double *, double *, int *);
#else
void dlarfg_(int *, double *, double *, int *, double *);
#endif
void dlartg_(double *, double *, double *, double *, double *);
void dlas2_(double *, double *, double *, double *, double *);
void dlasv2_(double *, double *, double *, double *, double *, double *, double *, double *,
             double *);
}

namespace small_svd {
#ifdef __APPLE__
constexpr int columns = arm_factor::capacity;
#else
using Lane = __m256d;
constexpr int columns = 24;
#ifndef __linux__
constexpr int stride = columns + 4;

template <int blocks, bool right = false> void reflect(double *row, int height, double tau) {
    Lane sum[blocks];
    for (int j = 0; j < blocks; ++j)
        sum[j] = _mm256_setzero_pd();
    for (int i = 0; i < height; ++i) {
        double *r = row + i * stride;
        Lane x = _mm256_set1_pd(*r);
        for (int j = 0; j < blocks; ++j) {
            Lane target = _mm256_loadu_pd(r + 1 + 4 * j);
            sum[j] = _mm256_add_pd(sum[j], _mm256_mul_pd(x, target));
        }
    }
    if (!right)
        for (int j = 0; j < blocks; ++j)
            sum[j] = _mm256_mul_pd(sum[j], _mm256_set1_pd(-tau));
    for (int i = 0; i < height; ++i) {
        double *r = row + i * stride;
        Lane x = _mm256_set1_pd(right ? -tau * (*r) : *r);
        for (int j = 0; j < blocks; ++j) {
            Lane t = _mm256_loadu_pd(r + 1 + 4 * j);
            _mm256_storeu_pd(r + 1 + 4 * j, _mm256_add_pd(t, _mm256_mul_pd(x, sum[j])));
        }
    }
}

template <bool right = false> void apply(double *row, int height, int width, double tau) {
    if (tau == 0.)
        return;
    switch ((width + 3) / 4) {
    case 1:
        reflect<1, right>(row, height, tau);
        break;
    case 2:
        reflect<2, right>(row, height, tau);
        break;
    case 3:
        reflect<3, right>(row, height, tau);
        break;
    case 4:
        reflect<4, right>(row, height, tau);
        break;
    case 5:
        reflect<5, right>(row, height, tau);
        break;
    case 6:
        reflect<6, right>(row, height, tau);
        break;
    }
}

// Preserve the ordered norm and DLAPY2 rounding used by the x64 LAPACK.
// The library handles zero tails and magnitudes requiring rescaling.
double reflector(double *v, int count, int step) {
    if (count < 2)
        return 0.;
    double sum = 0.;
    for (int i = 1; i < count; ++i)
        sum += v[i * step] * v[i * step];
    if (!(sum > 0x1p-500 && sum < 0x1p500 && std::abs(*v) < 0x1p500)) {
        double tau;
        dlarfg_(&count, v, v + step, &step, &tau);
        return tau;
    }
    double norm = std::sqrt(sum);
    double large = std::max(std::abs(*v), norm);
    double ratio = std::min(std::abs(*v), norm) / large;
    double beta = -std::copysign(large * std::sqrt(1. + ratio * ratio), *v);
    double tau = (beta - *v) / beta;
    double scale = 1. / (*v - beta);
    for (int i = 1; i < count; ++i)
        v[i * step] *= scale;
    *v = beta;
    return tau;
}

bool orthogonal(double *a, int rows, int n, double *r, bool check_pivot) {
    double tau[columns];
    for (int j = 0; j < n; ++j) {
        double *at = a + j * (stride + 1);
        // The penalty block is diagonal. Below its jth row the
        // current column is still zero after the preceding reflections.
        int count = rows - n + 1;
        // A flushed pivot can change the sign of a Householder reflector.
        if (check_pivot && std::abs(*at) < DBL_MIN)
            return false;
        tau[j] = reflector(at, count, stride);
        r[j * n + j] = *at;
        *at = 1.;
        apply(at, count, n - j - 1, tau[j]);
        for (int k = j + 1; k < n; ++k)
            r[k * n + j] = at[k - j];
    }
    for (int j = n - 1; j >= 0; --j) {
        double *at = a + j * (stride + 1);
        std::fill_n(at + 1, n - j - 1, 0.);
        apply(at, rows - n + 1, n - j - 1, tau[j]);
        for (int k = j + 1; k <= rows - n + j; ++k)
            a[k * stride + j] *= -tau[j];
        *at = 1. - tau[j];
    }
    return true;
}

template <int blocks>
void project(const double *q, const double *u, const double *f, double *uf, int m, int n) {
    double buffer[columns * columns] = {};
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            buffer[i * columns + j] = u[j * n + i];
    Lane total[blocks];
    for (int j = 0; j < blocks; ++j)
        total[j] = _mm256_setzero_pd();
    for (int i = 0; i < m; ++i) {
        Lane temp[blocks];
        for (int j = 0; j < blocks; ++j)
            temp[j] = _mm256_setzero_pd();
        for (int k = 0; k < n; ++k) {
            Lane s = _mm256_set1_pd(q[i * stride + k]);
            for (int j = 0; j < blocks; ++j) {
                Lane v = _mm256_loadu_pd(buffer + k * columns + 4 * j);
                temp[j] = _mm256_add_pd(temp[j], _mm256_mul_pd(v, s));
            }
        }
        Lane scale = _mm256_set1_pd(f[i]);
        for (int j = 0; j < blocks; ++j)
            total[j] = _mm256_add_pd(total[j], _mm256_mul_pd(temp[j], scale));
    }
    for (int j = 0; j < blocks; ++j)
        _mm256_storeu_pd(buffer + j * 4, total[j]);
    std::copy_n(buffer, n, uf);
}

void combine(const double *q, const double *u, const double *f, double *uf, int m, int n) {
    switch ((n + 3) / 4) {
    case 1:
        project<1>(q, u, f, uf, m, n);
        break;
    case 2:
        project<2>(q, u, f, uf, m, n);
        break;
    case 3:
        project<3>(q, u, f, uf, m, n);
        break;
    case 4:
        project<4>(q, u, f, uf, m, n);
        break;
    case 5:
        project<5>(q, u, f, uf, m, n);
        break;
    case 6:
        project<6>(q, u, f, uf, m, n);
        break;
    }
}
void row_reflector(double *v, int n, double tau) {
    if (tau == 0.)
        return;
    double weights[columns];
    for (int j = 0; j < n; ++j)
        weights[j] = -tau * v[j];
    for (int i = 1; i <= n; ++i) {
        double *row = v + i * stride;
        double sum = 0.;
        for (int j = 0; j < n; ++j)
            sum += v[j] * row[j];
        for (int j = 0; j < n; ++j)
            row[j] += sum * weights[j];
    }
}

void bidiagonalize(int n, double *a, double *d, double *e, double *tauq, double *taup) {
    for (int j = 0; j < n; ++j) {
        int height = n - j;
        double *at = a + j * (stride + 1);
        tauq[j] = reflector(at, height, stride);
        d[j] = *at;
        *at = 1.;
        if (height > 1) {
            apply(at, height, height - 1, tauq[j]);
            --height;
            taup[j] = reflector(at + 1, height, 1);
            e[j] = at[1];
            at[1] = 1.;
            row_reflector(at + 1, height, taup[j]);
        }
    }
}

void back_transform(int n, const double *a, const double *tauq, const double *taup, double *u,
                    double *vt) {
    double q[columns * stride] = {}, p[columns * stride] = {};
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            q[i * stride + 1 + j] = u[j * n + i];
            p[i * stride + 1 + j] = vt[i * n + j];
        }
    for (int j = n - 1; j >= 0; --j) {
        for (int i = j; i < n; ++i)
            q[i * stride] = a[i * stride + j];
        apply(q + j * stride, n - j, n, tauq[j]);
        if (j + 1 < n) {
            for (int i = j + 1; i < n; ++i)
                p[i * stride] = a[j * stride + i];
            apply<true>(p + (j + 1) * stride, n - j - 1, n, taup[j]);
        }
    }
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            u[j * n + i] = q[i * stride + 1 + j];
            vt[i * n + j] = p[i * stride + 1 + j];
        }
}
#endif
#endif

struct Rotation {
    double c, s;

    double make(double x, double y) {
        // Use each LAPACK's own contraction order. Leave zeros,
        // special values and cases requiring rescaling to the library.
        if (std::abs(x) > 0x1p-500 && std::abs(x) < 0x1p500 &&
            std::abs(y) > 0x1p-500 && std::abs(y) < 0x1p500) {
#ifdef __APPLE__
            double length = std::sqrt(std::fma(x, x, y * y));
#else
            double length = std::sqrt(x * x + y * y);
#endif
            c = std::abs(x) / length;
            length = std::copysign(length, x);
            s = y / length;
            return length;
        }
        double norm;
        dlartg_(&x, &y, &c, &s, &norm);
        return norm;
    }
};

struct Basis {
    double a[columns][columns] = {};

    void rotate(int i, int j, Rotation r, int n, bool final_pair = false) {
#ifdef __APPLE__
        // Preserve which product is fused in each LAPACK sweep direction.
        const auto c = vdupq_n_f64(r.c), s = vdupq_n_f64(r.s);
        for (int k = 0; k < n; k += 2) {
            auto x = vld1q_f64(a[i] + k), y = vld1q_f64(a[j] + k);
            auto nx = (final_pair || i < j) ? vfmaq_f64(c * x, s, y) : vfmaq_f64(s * y, c, x);
            auto ny = (!final_pair && i < j) ? vfmaq_f64((-s) * x, c, y) : vfmsq_f64(c * y, s, x);
            vst1q_f64(a[i] + k, nx);
            vst1q_f64(a[j] + k, ny);
        }
#else
#ifdef __linux__
        // OpenBLAS uses DROT for a final pair and unfused updates for the sweep.
        if (final_pair) {
            int unit = 1;
            scipy_drot_(&n, a[i], &unit, a[j], &unit, &r.c, &r.s);
            return;
        }
#endif
        Lane c = _mm256_set1_pd(r.c), s = _mm256_set1_pd(r.s);
        for (int k = 0; k < n; k += 4) {
            Lane x = _mm256_loadu_pd(a[i] + k);
            Lane y = _mm256_loadu_pd(a[j] + k);
            _mm256_storeu_pd(a[i] + k, _mm256_add_pd(_mm256_mul_pd(c, x), _mm256_mul_pd(s, y)));
            _mm256_storeu_pd(a[j] + k, _mm256_sub_pd(_mm256_mul_pd(c, y), _mm256_mul_pd(s, x)));
        }
#endif
    }
};

// Reversing the chase and exchanging the bases diagonalizes the reflected
// transpose. This keeps both sweep directions in one coordinate system.
bool diagonal_svd(int n, double *d, double *e, double *u, double *vt) {
    Basis left, right;
    for (int i = 0; i < n; ++i)
        left.a[i][i] = right.a[i][i] = 1.;
    constexpr double eps = DBL_EPSILON / 2.;
    const double rel = eps * std::min(100., std::max(10., std::pow(eps, -.125)));
    double estimate = std::abs(d[0]), smallest = estimate;
    for (int i = 1; i < n && estimate > 0.; ++i) {
        estimate = std::abs(d[i]) * (estimate / (estimate + std::abs(e[i - 1])));
        smallest = std::min(smallest, estimate);
    }
    const double floor = std::max(6. * n * n * DBL_MIN, rel * (smallest / std::sqrt(double(n))));
    int hi = n - 1, end = -1, begin = -1, direction = 1, budget = 6 * n * n;
    while (hi > 0) {
        int lo = hi;
        double scale = std::abs(d[hi]);
        while (lo > 0 && std::abs(e[lo - 1]) > floor) {
            --lo;
            scale = std::max(scale, std::max(std::abs(d[lo]), std::abs(e[lo])));
        }
        if (lo > 0)
            e[lo - 1] = 0.;
        if (lo == hi) {
            --hi;
            continue;
        }
        if (hi - lo == 1) {
            Rotation l, r;
            double low, high;
            dlasv2_(&d[lo], &e[lo], &d[hi], &low, &high, &r.s, &r.c, &l.s, &l.c);
            d[lo] = high;
            d[hi] = low;
            left.rotate(lo, hi, l, n, true);
            right.rotate(lo, hi, r, n, true);
            hi -= 2;
            continue;
        }
        if (lo > end || hi < begin)
            direction = std::abs(d[lo]) >= std::abs(d[hi]) ? 1 : -1;
        const bool forward = direction > 0;
        const int first = forward ? lo : hi, last = forward ? hi : lo;
        const int off = forward ? 0 : -1;
        const int near_end = last - direction + off;
        if (std::abs(e[near_end]) <= rel * std::abs(d[last])) {
            e[near_end] = 0.;
            continue;
        }
        // Propagated lower estimate for relative deflation along the chain.
        double start = std::abs(d[first]);
        estimate = smallest = start;
        bool split = false;
        for (int i = first; i != last; i += direction) {
            double link = std::abs(e[i + off]);
            if (link <= rel * estimate) {
                e[i + off] = 0.;
                split = true;
                break;
            }
            estimate = std::abs(d[i + direction]) * (estimate / (estimate + link));
            smallest = std::min(smallest, estimate);
        }
        if (split)
            continue;
        begin = lo;
        end = hi;
        if (budget < 0)
            return false;
        budget -= hi - lo;
        double shift = 0.;
        if (n * rel * (smallest / scale) > std::max(eps, .01 * rel)) {
            double other;
            dlas2_(d + near_end, e + near_end, d + near_end + 1, &shift, &other);
            if (start > 0. && (shift / start) * (shift / start) < eps)
                shift = 0.;
        }
        Basis &row = forward ? right : left;
        Basis &col = forward ? left : right;
        Rotation p{1., 0.}, q{1., 0.};
        double x =
            shift == 0. ? 0. : (start - shift) * (std::copysign(1., d[first]) + shift / d[first]);
        double y = e[first + off];
        for (int i = first; i != last; i += direction) {
            int j = i + direction;
            double *edge = e + i + off;
            double length = shift == 0. ? p.make(d[i] * p.c, *edge) : p.make(x, y);
            if (i != first)
                edge[-direction] = shift == 0. ? q.s * length : length;
            row.rotate(i, j, p, n);
            if (shift == 0.) {
                d[i] = q.make(q.c * length, p.s * d[j]);
            } else {
#ifdef __APPLE__
                x = std::fma(p.c, d[i], p.s * (*edge));
                double link = std::fma(p.c, *edge, -p.s * d[i]);
#else
                x = p.c * d[i] + p.s * (*edge);
                double link = p.c * (*edge) - p.s * d[i];
#endif
                y = p.s * d[j];
                d[j] *= p.c;
                d[i] = q.make(x, y);
#ifdef __APPLE__
                x = std::fma(q.c, link, q.s * d[j]);
                d[j] = std::fma(q.c, d[j], -q.s * link);
#else
                x = q.c * link + q.s * d[j];
                d[j] = q.c * d[j] - q.s * link;
#endif
                if (j != last) {
                    y = q.s * edge[direction];
                    edge[direction] *= q.c;
                }
            }
            col.rotate(i, j, q, n);
        }
        if (shift == 0.) {
            double bottom = d[last] * p.c;
            d[last] = bottom * q.c;
            x = bottom * q.s;
        }
        e[near_end] = std::abs(x) <= floor ? 0. : x;
    }
    int order[columns];
    for (int i = 0; i < n; ++i)
        order[i] = i;
    std::stable_sort(order, order + n,
                     [&](int i, int j) { return std::abs(d[i]) > std::abs(d[j]); });
#ifdef __linux__
    // Reproduce LAPACK's basis order only for exactly repeated singular values.
    auto tied = [&](int i, int j) { return std::abs(d[i]) == std::abs(d[j]); };
    if (std::adjacent_find(order, order + n, tied) != order + n) {
        for (int i = 0; i < n; ++i)
            order[i] = i;
        auto less = [&](int i, int j) { return std::abs(d[i]) < std::abs(d[j]); };
        // DBDSQR selects the last minimum. DLASDQ and DBDSDC select the
        // first minimum and first maximum, respectively, of each suffix.
        for (int end = n - 1; end > 0; --end) {
            int k = end;
            for (int i = end - 1; i >= 0; --i)
                if (less(order[i], order[k]))
                    k = i;
            std::swap(order[k], order[end]);
        }
        for (int i = 0; i < n - 1; ++i)
            std::iter_swap(order + i, std::min_element(order + i, order + n, less));
        for (int i = 0; i < n - 1; ++i)
            std::iter_swap(order + i, std::max_element(order + i, order + n, less));
    }
#endif
    double values[columns];
    for (int i = 0; i < n; ++i) {
        const int from = order[i];
        values[i] = std::abs(d[from]);
        for (int j = 0; j < n; ++j) {
            u[n * i + j] = left.a[from][j];
            vt[n * j + i] = d[from] < 0. ? -right.a[from][j] : right.a[from][j];
        }
    }
    std::copy_n(values, n, d);
    return true;
}

#ifdef __linux__
bool eligible(int m, int n, const double *x) {
    if (n > columns || m < (11 * n) / 6)
        return false;
    // Leave DGESDD's input scaling and nonfinite handling to the driver.
    double scratch;
    double norm = scipy_dlange_("M", &m, &n, x, &m, &scratch);
    const double small = std::sqrt(DBL_MIN) / DBL_EPSILON;
    return norm >= small && norm <= 1. / small;
}

// Follow SciPy's tall DGESDD sequence, replacing only the small diagonal
// iteration. The caller projects the complete left basis using NumPy BLAS.
int factor(int m, int n, double *x, double *s, double *left, double *vt, double *work, int size) {
    int info = 0;
    double r[columns * columns], u[columns * columns], tau[columns], e[columns],
        tq[columns], tp[columns];
    scipy_dgeqrf_(&m, &n, x, &m, tau, work, &size, &info);
    if (info)
        return info;
    for (int i = 0; i < n; ++i) {
        std::copy_n(x + i * m, i + 1, r + i * n);
        std::fill(r + i * n + i + 1, r + (i + 1) * n, 0.);
    }
    scipy_dorgqr_(&m, &n, &n, x, &m, tau, work, &size, &info);
    if (info)
        return info;
    scipy_dgebd2_(&n, &n, r, &n, s, e, tq, tp, work, &info);
    if (info || !diagonal_svd(n, s, e, u, vt))
        return 1;
    scipy_dormbr_("Q", "L", "N", &n, &n, &n, r, &n, tq, u, &n, work, &size, &info);
    if (info)
        return info;
    scipy_dormbr_("P", "R", "T", &n, &n, &n, r, &n, tp, vt, &n, work, &size, &info);
    if (info)
        return info;
    double one = 1., zero = 0.;
    scipy_dgemm_("N", "N", &m, &n, &n, &one, x, &m, u, &n, &zero, left, &m);
    return 0;
}
#elif defined(__APPLE__)
// The left basis and residual have the same padding as SciPy's
// augmented Jacobian. BLAS includes those zero rows in its reduction.
bool factor(int m, int n, const double *jac, const double *penalty, const double *residual,
            double *singular, double *vt, double *uf, std::vector<double> &workspace) {
    int rows = m + n;
    workspace.resize(rows * (2 * n + 1));
    double *x = workspace.data(), *left = x + rows * n, *rhs = left + rows * n;
    for (int j = 0; j < n; j++) {
        std::copy_n(jac + j * m, m, x + j * rows);
        std::fill_n(x + j * rows + m, n, 0.);
        x[j * rows + m + j] = std::sqrt(penalty[j]);
    }
    double r[columns * columns], u[columns * columns], tau[columns], e[columns], tq[columns],
        tp[columns];
    arm_factor::thin(rows, n, x, tau);
    for (int j = 0; j < n; j++) {
        std::copy_n(x + j * rows, j + 1, r + j * n);
        std::fill(r + j * n + j + 1, r + j * n + n, 0.);
    }
    arm_factor::expand(rows, n, x, tau);
    arm_factor::bidiagonalize(n, r, singular, e, tq, tp);
    if (!diagonal_svd(n, singular, e, u, vt))
        return false;
    arm_factor::restore(n, r, tq, tp, u, vt);
    double one = 1., zero = 0.;
    dgemm_("N", "N", &rows, &n, &n, &one, x, &rows, u, &n, &zero, left, &rows);
    std::copy_n(residual, m, rhs);
    std::fill_n(rhs + m, n, 0.);
    int inc = 1;
    dgemv_("T", &rows, &n, &one, left, &rows, rhs, &inc, &zero, uf, &inc);
    return true;
}
#else
// Scope underflow handling to one factorization on the calling thread.
struct LocalUnderflowMode {
    unsigned saved = _mm_getcsr();
    LocalUnderflowMode() { _mm_setcsr(saved | _MM_FLUSH_ZERO_ON | _MM_DENORMALS_ZERO_ON); }
    ~LocalUnderflowMode() { _mm_setcsr(saved); }
};

bool factor(int m, int n, const double *jac, const double *penalty, const double *residual,
            double *singular, double *vt, double *uf, std::vector<double> &workspace) {
    LocalUnderflowMode fp;
    const int rows = m + n;
    workspace.resize(rows * stride);
    double *design = workspace.data();
    double r[columns * columns] = {};
    auto reduce = [&](bool check_pivot) {
        std::fill(workspace.begin(), workspace.end(), 0.);
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < m; ++i)
                design[i * stride + j] = jac[j * m + i];
            design[(m + j) * stride + j] = std::sqrt(penalty[j]);
        }
        return orthogonal(design, rows, n, r, check_pivot);
    };
    if (!reduce(true)) {
        // Rebuild only this QR from the unchanged Jacobian in the
        // original mode before fitting a sensitive nonlinear background.
        _mm_setcsr(fp.saved);
        reduce(false);
    }

    double triangle[columns * stride] = {}, e[columns], tauq[columns], taup[columns];
    double u[columns * columns];
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            triangle[i * stride + j] = r[j * n + i];
    bidiagonalize(n, triangle, singular, e, tauq, taup);
    if (!diagonal_svd(n, singular, e, u, vt))
        return false;
    back_transform(n, triangle, tauq, taup, u, vt);

    // Preserve (Q U)' f in the reference order, without materializing
    // all rows of the full left singular matrix.
    combine(design, u, residual, uf, m, n);
    return true;
}
#endif
} // namespace small_svd

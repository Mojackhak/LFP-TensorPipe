// Small column-major Householder operations for Apple Silicon.
// See small_svd.h for the LAPACK algorithm references and license.
#pragma once
#include <arm_neon.h>
#include <algorithm>
#include <cmath>

extern "C" void dlarfg_(int *, double *, double *, int *, double *);
extern "C" void dgemm_(const char *, const char *, int *, int *, int *, double *, double *, int *,
                       double *, int *, double *, double *, int *);
extern "C" void dgemv_(const char *, const int *, const int *, const double *, const double *,
                       const int *, const double *, const int *, const double *, double *,
                       const int *);

namespace arm_factor {
constexpr int capacity = 24;

inline double column_dot(int height, const double *x, const double *y) {
    float64x2_t a{}, b{}, c{}, d{};
    int i = 0;
    for (; i + 8 <= height; i += 8) {
        a = vfmaq_f64(a, vld1q_f64(x + i), vld1q_f64(y + i));
        b = vfmaq_f64(b, vld1q_f64(x + i + 2), vld1q_f64(y + i + 2));
        c = vfmaq_f64(c, vld1q_f64(x + i + 4), vld1q_f64(y + i + 4));
        d = vfmaq_f64(d, vld1q_f64(x + i + 6), vld1q_f64(y + i + 6));
    }
    double total = (vaddvq_f64(a) + vaddvq_f64(b)) + (vaddvq_f64(c) + vaddvq_f64(d));
    for (; i < height; ++i)
        total = std::fma(x[i], y[i], total);
    return total;
}

template <int N>
inline void panel(int height, const double *__restrict v, double tau, double *__restrict a,
                  int ld) {
    float64x2_t s[N][4] = {};
    int i = 0;
    for (; i + 8 <= height; i += 8) {
        for (int u = 0; u < 4; ++u) {
            auto val = vld1q_f64(v + i + 2 * u);
            for (int j = 0; j < N; ++j)
                s[j][u] = vfmaq_f64(s[j][u], val, vld1q_f64(a + j * ld + i + 2 * u));
        }
    }
    double updates[N];
    for (int j = 0; j < N; j++)
        updates[j] = (vaddvq_f64(s[j][0]) + vaddvq_f64(s[j][1])) +
                     (vaddvq_f64(s[j][2]) + vaddvq_f64(s[j][3]));
    for (; i < height; ++i)
        for (int j = 0; j < N; j++)
            updates[j] = std::fma(v[i], a[j * ld + i], updates[j]);
    for (double &z : updates)
        z *= -tau;
    for (i = 0; i + 2 <= height; i += 2) {
        auto value = vld1q_f64(v + i);
        for (int j = 0; j < N; j++) {
            double *p = a + j * ld + i;
            vst1q_f64(p, vfmaq_n_f64(vld1q_f64(p), value, updates[j]));
        }
    }
    if (i < height)
        for (int j = 0; j < N; ++j)
            a[j * ld + i] = std::fma(updates[j], v[i], a[j * ld + i]);
}

inline void left(int height, int width, const double *__restrict v, double tau,
                 double *__restrict a, int ld) {
    if (tau == 0. || width == 0)
        return;
    while (height && v[height - 1] == 0.)
        --height;
    int j = 0;
    if (height >= 8) {
        for (; j + 4 <= width; j += 4)
            panel<4>(height, v, tau, a + ld * j, ld);
    }
    if (height >= 32 && j + 2 <= width) {
        panel<2>(height, v, tau, a + ld * j, ld);
        j += 2;
    }
    for (; j < width; ++j) {
        double *col = a + ld * j;
        double scale = -tau * column_dot(height, v, col);
        for (int i = 0; i < height; ++i)
            col[i] = std::fma(scale, v[i], col[i]);
    }
}

inline void right(int height, int width, const double *v, int stride, double tau, double *a,
                  int ld) {
    if (tau == 0. || height == 0)
        return;
    double t[capacity] = {};
    for (int j = 0; j < width; ++j)
        for (int i = 0; i < height; ++i)
            t[i] = std::fma(v[j * stride], a[ld * j + i], t[i]);
    for (int j = 0; j < width; ++j) {
        double scale = -tau * v[j * stride];
        for (int i = 0; i < height; ++i)
            a[ld * j + i] = std::fma(scale, t[i], a[ld * j + i]);
    }
}

void thin(int m, int n, double *x, double *tau) {
    int one = 1;
    for (int i = 0; i < n; ++i) {
        int h = m - i;
        double *v = x + i * (m + 1);
        dlarfg_(&h, v, v + 1, &one, tau + i);
        double diagonal = *v;
        *v = 1.;
        if (i + 1 < n)
            left(h, n - i - 1, v, tau[i], v + m, m);
        *v = diagonal;
    }
}

void expand(int m, int n, double *x, const double *tau) {
    for (int i = n - 1; i >= 0; --i) {
        double *v = x + i * (m + 1);
        *v = 1.;
        if (i + 1 < n)
            left(m - i, n - i - 1, v, tau[i], v + m, m);
        for (int k = 1; k < m - i; ++k)
            v[k] *= -tau[i];
        *v = 1. - tau[i];
        std::fill_n(x + i * m, i, 0.);
    }
}

void bidiagonalize(int n, double *r, double *s, double *e, double *q, double *p) {
    int one = 1;
    for (int i = 0; i < n; ++i) {
        int h = n - i;
        double *v = r + i * (n + 1);
        dlarfg_(&h, v, h > 1 ? v + 1 : v, &one, q + i);
        s[i] = *v;
        *v = 1.;
        if (h > 1) {
            left(h, h - 1, v, q[i], v + n, n);
            --h;
            dlarfg_(&h, v + n, h > 1 ? v + 2 * n : v + n, &n, p + i);
            e[i] = v[n];
            v[n] = 1.;
            right(h, h, v + n, n, p[i], v + n + 1, n);
        }
    }
}

void restore(int n, double *r, const double *q, const double *p, double *u, double *vt) {
    for (int i = n - 1; i >= 0; --i) {
        double *v = r + i * (n + 1);
        *v = 1.;
        left(n - i, n, v, q[i], u + i, n);
        if (i + 1 < n) {
            v[n] = 1.;
            right(n, n - i - 1, v + n, n, p[i], vt + (i + 1) * n, n);
        }
    }
}

} // namespace arm_factor

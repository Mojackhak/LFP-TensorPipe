// Pairwise real 2x2 state-space calculation shared by host and device.
// The caller supplies Complex, square, and the stride between consecutive lags.
#pragma once
#ifdef __CUDACC__
#define LFP_INLINE __device__ inline
#else
#define LFP_INLINE inline
#endif

struct Mat {
    double a, b, c, d;

    // Two covariance solves can amplify first-order roundoff quadratically.
    // Use a scale-free determinant to detect nearly dependent observations.
    LFP_INLINE bool resolved() const {
        return a > 0 && d > 0 && a * d - c * c > sqrt(DBL_EPSILON / 1e-10) * a * d;
    }

    LFP_INLINE Mat transpose() const { return {a, c, b, d}; }
    LFP_INLINE Mat operator-(Mat y) const { return {a - y.a, b - y.b, c - y.c, d - y.d}; }
    LFP_INLINE Mat operator*(Mat y) const {
        return {a * y.a + b * y.c, a * y.b + b * y.d, c * y.a + d * y.c, c * y.b + d * y.d};
    }
    LFP_INLINE Mat right_solve_t(Mat v) const {
        double det = v.a * v.d - v.b * v.c;
        return {(a * v.d - b * v.b) / det, (b * v.a - a * v.c) / det, (c * v.d - d * v.b) / det,
                (d * v.a - c * v.c) / det};
    }
};

LFP_INLINE bool solve_model(const Mat *r, Mat *f, Mat *b, Mat &residual, int order, int models) {
    for (int k = 1; k <= order; ++k) {
        Mat u = r[k * models], v = u.transpose(), cf = r[0], cb = r[0];
        for (int j = 1; j < k; ++j) {
            Mat fj = f[(j - 1) * models], bj = b[(j - 1) * models];
            Mat past = r[(k - j) * models];
            u = u - fj * past;
            v = v - bj * past.transpose();
            cf = cf - fj * r[j * models].transpose();
            cb = cb - bj * r[j * models];
        }
        Mat af = u.right_solve_t(cb), ab = v.right_solve_t(cf);
        for (int j = 1; j < k; ++j) {
            int i = (j - 1) * models, l = (k - j - 1) * models;
            Mat fi = f[i], bl = b[l];
            f[i] = fi - af * bl;
            b[l] = bl - ab * fi;
        }
        f[(k - 1) * models] = af;
        b[(k - 1) * models] = ab;
    }
    Mat noise = r[0];
    for (int j = 1; j <= order; ++j)
        noise = noise - f[(j - 1) * models] * r[j * models].transpose();
    residual = noise;
    return r[0].resolved() && noise.resolved() &&
           noise.a >= sqrt(DBL_EPSILON / 1e-10) * r[0].a &&
           noise.d >= sqrt(DBL_EPSILON / 1e-10) * r[0].d;
}

LFP_INLINE double cross(Complex a, Complex b) {
    return a.x * b.x + a.y * b.y;
}

LFP_INLINE bool score_model(const Mat *forward, Mat v, const Complex *z, Complex &score,
                            int bin, int bins, int models, int order) {
    Complex a{1., 0.}, b{0., 0.}, c{0., 0.}, d{1., 0.};
    for (int k = 0; k < order; ++k) {
        Complex w = z[(k + 1) * bins + bin];
        Mat m = forward[k * models];
        a.x -= m.a * w.x;
        a.y -= m.a * w.y;
        b.x -= m.b * w.x;
        b.y -= m.b * w.y;
        c.x -= m.c * w.x;
        c.y -= m.c * w.y;
        d.x -= m.d * w.x;
        d.y -= m.d * w.y;
    }
    // H = adj(A)/det(A). The determinant factor is common to both
    // spectra in each ratio and cancels before the logarithm.
    double s0 = square(d) * v.a + square(b) * v.d - 2 * v.c * cross(d, b);
    double s1 = square(a) * v.d + square(c) * v.a - 2 * v.c * cross(a, c);
    double xy = square(c) * (v.a - v.b * v.c / v.d) / s1;
    double yx = square(b) * (v.d - v.b * v.c / v.a) / s0;
    score = {-log1p(-xy), -log1p(-yx)};
    return xy >= 0 && yx >= 0 && 1. - xy > sqrt(DBL_EPSILON / 1e-10) &&
           1. - yx > sqrt(DBL_EPSILON / 1e-10);
}

#undef LFP_INLINE

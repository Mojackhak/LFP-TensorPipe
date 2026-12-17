// Bounded Gaussian fits in FP64. See fit.cpp for the SciPy BSD-3-Clause notice.
// One independent augmented QR per block. Apply the shift to its triangular
// factor, then test the projected, reflected and descent directions.
#pragma once
#include "peak_fit.h"

namespace peak_fit {
constexpr int threads = 224;
constexpr unsigned warp = 0xffffffffu;
constexpr int active = -1;

struct State {
    // Column-major augmented Jacobian and right-hand side. The reflector
    // tails can be discarded as soon as their trailing columns are updated.
    double a[parameters + 1][bins_limit + parameters];
    // An odd stride avoids bank conflicts during the Givens column updates.
    double pivot[parameters], shifted[parameters + 1][parameters + 1];
    double cross[parameters][parameters + 1];
    double x[parameters], proposed[parameters], d[parameters], g[parameters];
    double opt[parameters], sum_squares[threads / 32];
    double radius, alpha, cost, expected, length, optimality, tau;
    int route, accepted, small_step;
};
static_assert(sizeof(State) <= 48 * 1024);

__device__ double sum8(double value) {
    unsigned mask = 0xffu << (threadIdx.x & 24);
    for (int k = 4; k; k >>= 1)
        value += __shfl_xor_sync(mask, value, k, 8);
    return value;
}

__device__ double sum(double value) {
    for (int k = 16; k; k >>= 1)
        value += __shfl_xor_sync(warp, value, k);
    return value;
}

__device__ double maximum(double value) {
    for (int k = 16; k; k >>= 1)
        value = fmax(value, __shfl_xor_sync(warp, value, k));
    return value;
}

__device__ double norm(double v) { return sqrt(sum(v * v)); }

template <bool derivative>
__device__ double model(State &s, const double *hz, const Seed &seed, int m, int n) {
    int t = threadIdx.x;
    const double *p = derivative ? s.x : s.proposed;
    double r = 0.;
    if (t < m) {
        for (int j = 0; j < n; j += 3) {
            double dx = hz[t] - p[j], dx2 = dx * dx, c = p[j + 2], c2 = c * c;
            double curve = exp(-dx2 / (2 * c2)), weight = p[j + 1] * curve;
            r += weight;
            if (derivative) {
                s.a[j][t] = weight * dx / c2;
                s.a[j + 1][t] = curve;
                s.a[j + 2][t] = weight * dx2 / (c2 * c);
            }
        }
        r -= seed.y[t];
        if (derivative)
            s.a[n][t] = -r;
    }
    double energy = sum(r * r);
    if ((t & 31) == 0)
        s.sum_squares[t / 32] = energy;
    __syncthreads();
    double cost = 0.;
    if (t == 0)
        for (double z : s.sum_squares)
            cost += z;
    return .5 * cost;
}

__device__ void scale(State &s, const Seed &seed, int m, int n, bool initial, double tol) {
    int t = threadIdx.x, j = t / 8, lane = t & 7;
    if (j < n) {
        double value = 0.;
        for (int i = lane; i < m; i += 8)
            value -= s.a[j][i] * s.a[n][i];
        double g = sum8(value), v = 1., slope = 0.;
        if (g < 0. && isfinite(seed.hi[j])) {
            v = seed.hi[j] - s.x[j];
            slope = -1.;
        } else if (g > 0.) {
            v = s.x[j] - seed.lo[j];
            slope = 1.;
        }
        double d = sqrt(v);
        if (!lane) {
            s.d[j] = d;
            s.g[j] = g * d;
            s.opt[j] = fabs(g * v);
        }
        for (int i = lane; i < m; i += 8)
            s.a[j][i] *= d;
        for (int i = lane; i < n; i += 8)
            s.a[j][m + i] = i == j ? sqrt(g * slope) : 0.;
    }
    if (t < n)
        s.a[n][m + t] = 0.;
    __syncthreads();

    // Only the columns at an almost active bound need a corrected row.
    if (j < n) {
        for (int k = 0; k < n; ++k) {
            if (s.d[k] >= sqrt(DBL_EPSILON / 1e-8))
                continue;
            double prod = 0.;
            for (int i = lane; i < m; i += 8)
                prod += s.a[k][i] * s.a[j][i];
            prod = sum8(prod);
            if (!lane)
                s.cross[k][j] = prod;
        }
    }
    if (t < 32) {
        double opt = maximum(t < n ? s.opt[t] : 0.);
        double r = initial ? norm(t < n ? s.x[t] / s.d[t] : 0.) : s.radius;
        if (!t) {
            s.radius = r == 0. ? 1. : r;
            s.optimality = opt;
            if (!isfinite(r) || !isfinite(s.cost) || !isfinite(opt))
                s.route = Nonfinite;
            else if (opt < tol)
                s.route = Solved;
        }
    }
    __syncthreads();
}

__device__ void reduce(State &s, int m, int n) {
    int t = threadIdx.x, j = t / 8, lane = t & 7;
    int rows = m + n;
    for (int k = 0; k < n; ++k) {
        if (j == k) {
            double ss = 0.;
            for (int i = k + lane; i < rows; i += 8)
                ss += s.a[k][i] * s.a[k][i];
            double length = sqrt(sum8(ss));
            if (!lane) {
                double x = s.a[k][k], r = -copysign(length, x);
                s.pivot[k] = r;
                s.a[k][k] = x - r;
                s.tau = 1. / (r * (r - x));
            }
        }
        __syncthreads();
        if (k < j && j <= n) {
            double prod = 0.;
            for (int i = k + lane; i < rows; i += 8)
                prod += s.a[k][i] * s.a[j][i];
            double scale = sum8(prod) * s.tau;
            for (int i = k + lane; i < rows; i += 8)
                s.a[j][i] -= scale * s.a[k][i];
        }
        __syncthreads();
    }
}

// The first warp owns the triangular step. Each lane owns one parameter.
template <bool shifted>
__device__ double triangular(State &s, int n, bool transpose, double rhs) {
    int i = threadIdx.x;
    for (int t = 0; t < n; ++t) {
        int j = transpose ? t : n - t - 1;
        double pivot = shifted ? s.shifted[j][j] : s.pivot[j];
        double y = __shfl_sync(warp, rhs, j) / pivot;
        if (i == j)
            rhs = y;
        else if (i < n && (transpose ? i > j : i < j)) {
            int col = transpose ? i : j, row = transpose ? j : i;
            rhs -= y * (shifted ? s.shifted[col][row] : s.a[col][row]);
        }
    }
    return rhs;
}

__device__ double shifted_solve(State &s, int n, double alpha) {
    // A signed final Newton correction can be valid in the spectral
    // solution. A real QR update cannot append sqrt(alpha) in that case.
    if (!(alpha >= 0.) || !isfinite(alpha))
        return NAN;
    int i = threadIdx.x;
    if (i <= n)
        for (int j = 0; j < n && j <= i; ++j)
            s.shifted[i][j] = i == j ? s.pivot[j] : s.a[i][j];
    // Insert one row of sqrt(alpha) I at a time. All upper-triangular
    // updates and the projected residual undergo the same rotations.
    double root = sqrt(alpha);
    for (int k = 0; k < n; ++k) {
        double z = i == k ? root : 0.;
        for (int j = k; j < n; ++j) {
            double v = j <= i && i <= n ? s.shifted[i][j] : 0.;
            double x = __shfl_sync(warp, v, j), y = __shfl_sync(warp, z, j);
            double h = 1. / sqrt(x * x + y * y);
            double c = x * h, sn = y * h;
            if (j <= i && i <= n)
                s.shifted[i][j] = c * v + sn * z;
            z = c * z - sn * v;
        }
    }
    __syncwarp();
    double rhs = i < n ? s.shifted[n][i] : 0.;
    double p = triangular<true>(s, n, false, rhs);
    __syncwarp();
    return p;
}


__device__ double refine_bounds(const State &s, int n, double p, double alpha) {
    int i = threadIdx.x;
    bool small = i < n && s.d[i] < sqrt(DBL_EPSILON / 1e-8);
    if (!__any_sync(warp, small))
        return p;
    double partial = small ? s.g[i] : 0.;
    for (int k = 0; k < n; ++k) {
        double z = __shfl_sync(warp, p, k);
        if (small && k != i)
            partial += s.cross[i][k] * z;
    }
    if (small)
        p = -partial / (fabs(s.g[i]) / s.d[i] + alpha + s.cross[i][i]);
    return p;
}

__device__ double step(State &s, int n, double &alpha, int &damped) {
    int i = threadIdx.x;
    double rhs = i < n ? s.a[n][i] : 0.;
    double p = refine_bounds(s, n, triangular<false>(s, n, false, rhs), 0.);
    double r = norm(p), radius = s.radius;
    if (r <= radius) {
        alpha = 0.;
        return p;
    }
    if (++damped > 12)
        return p;
    double y = triangular<false>(s, n, true, p);
    double lo = (r - radius) * r / sum(y * y);
    double hi = norm(i < n ? s.g[i] : 0.) / radius;
    for (int it = 0; it < 10; ++it) {
        if (alpha < lo || alpha > hi)
            alpha = fmax(.001 * hi, sqrt(lo * hi));
        p = shifted_solve(s, n, alpha);
        r = norm(p);
        y = triangular<true>(s, n, true, p);
        __syncwarp();
        double phi = r - radius, derivative = -sum(y * y) / r;
        if (phi < 0.)
            hi = alpha;
        double q = phi / derivative;
        lo = fmax(lo, alpha - q);
        alpha -= r * q / radius;
        if (fabs(phi) < .01 * radius)
            break;
    }
    p = shifted_solve(s, n, alpha);
    p = refine_bounds(s, n, p, alpha);
    return p * (radius / norm(p));
}

__device__ double image(const State &s, int n, double ray) {
    int i = threadIdx.x;
    double out = 0.;
    for (int j = 0; j < n; ++j) {
        double v = __shfl_sync(warp, ray, j);
        if (i <= j)
            out += v * (i == j ? s.pivot[j] : s.a[j][i]);
    }
    return out;
}

__device__ double score(double t, double a, double b, double c) {
    return t * (a * t + b) + c;
}

__device__ double minimize(const State &s, int n, double g, double &ray, double lo,
                           double hi, double base, double &fraction, bool reflect) {
    double v = image(s, n, ray);
    double a = .5 * sum(v * v), b = sum(g * ray), c = 0.;
    if (reflect) {
        double u = image(s, n, base);
        b += sum(u * v);
        c = .5 * sum(u * u) + sum(g * base);
    }
    double t = score(lo, a, b, c) <= score(hi, a, b, c) ? lo : hi;
    if (a > 0.) {
        double z = -.5 * b / a;
        if (z > lo && z < hi && score(z, a, b, c) < score(t, a, b, c))
            t = z;
    }
    fraction = t;
    ray = t * ray + base;
    return score(t, a, b, c);
}

__device__ double to_bound(double x, double dx, double lo, double hi) {
    return dx > 0. ? (hi - x) / dx : dx < 0. ? (lo - x) / dx : INFINITY;
}

__device__ double select(State &s, int n, double lo, double hi, double x, double d,
                         double g, double &p, double &physical, double tol) {
    double theta = fmax(.995, 1. - s.optimality);
    physical = d * p;
    double y = x + physical;
    if (__all_sync(warp, y >= lo && y <= hi)) {
        double v = image(s, n, p);
        return -(.5 * sum(v * v) + sum(g * p));
    }
    double hit = to_bound(x, physical, lo, hi), stride = -maximum(-hit);
    // The scalar bound fraction multiplies every coordinate. A poorly
    // resolved limiting component spreads its relative error to all peaks.
    double uncertainty = 4 * n * DBL_EPSILON * norm(p);
    if (__any_sync(warp, hit == stride && d >= sqrt(DBL_EPSILON / 1e-8) &&
                         uncertainty > 1e-8 * fabs(p))) {
        if (!threadIdx.x)
            s.route = Ambiguous;
        return 0.;
    }
    double reflected = hit == stride ? -p : p;
    double point = x + stride * physical;
    p *= stride;
    double a = sum(reflected * reflected), b = sum(p * reflected);
    double c = sum(p * p) - s.radius * s.radius;
    double q = -(b + copysign(sqrt(b * b - a * c), b));
    double sphere = fmax(q / a, c / q);
    double reflected_hit = to_bound(point, d * reflected, lo, hi);
    double bound = -maximum(-reflected_hit);
    // Rounding the intermediate position can erase the remaining distance
    // to an unreflected bound. Use the host if that uncertainty exceeds tol.
    bool unresolved = hit > stride && tol * fabs(d * reflected) <= DBL_EPSILON * fabs(point);
    if (bound <= sphere && __any_sync(warp, reflected_hit == bound &&
                                     (unresolved || uncertainty > 1e-8 * fabs(reflected)))) {
        if (!threadIdx.x)
            s.route = Ambiguous;
        return 0.;
    }
    double limit = fmin(bound, sphere), reflected_value = INFINITY, fraction;
    if (limit > 0.) {
        double left = (1 - theta) * stride / limit;
        double right = limit == bound ? theta * bound : sphere;
        if (left <= right)
            reflected_value = minimize(s, n, g, reflected, left, right, p, fraction, true);
    }
    p *= theta;
    double v = image(s, n, p);
    double value = .5 * sum(v * v) + sum(g * p);
    double descent = -g, delta = d * descent;
    double far = s.radius / norm(g);
    bound = -maximum(-to_bound(x, delta, lo, hi));
    double descent_value = minimize(s, n, g, descent, 0., bound < far ? theta * bound : far,
                                    0., fraction, false);
    if (value < reflected_value && value < descent_value) {
        physical = (physical * stride) * theta;
        return -value;
    }
    if (reflected_value < value && reflected_value < descent_value) {
        p = reflected;
        physical = d * p;
        return -reflected_value;
    }
    p = descent;
    physical = delta * fraction;
    return -descent_value;
}

__device__ void propose(State &s, const Seed &seed, int n, double tol, int &damped) {
    int i = threadIdx.x;
    double pivot = i < n ? fabs(s.pivot[i]) : 0.;
    double high = maximum(pivot), low = -maximum(i < n ? -pivot : -INFINITY);
    if (!(low > high * sqrt(DBL_EPSILON / 1e-10))) {
        if (!i)
            s.route = RankLoss;
        return;
    }
    double alpha = s.alpha;
    double p = step(s, n, alpha, damped), physical;
    if (damped > 12) {
        if (!i)
            s.route = LongSolve;
        return;
    }
    if (!__all_sync(warp, isfinite(p))) {
        if (!i)
            s.route = alpha < 0. ? NegativeShift : Nonfinite;
        return;
    }
    double x = i < n ? s.x[i] : 0., g = i < n ? s.g[i] : 0.;
    double d = i < n ? s.d[i] : 0.;
    double lo = i < n ? seed.lo[i] : -INFINITY, hi = i < n ? seed.hi[i] : INFINITY;
    double expected = select(s, n, lo, hi, x, d, g, p, physical, tol);
    double value = x + physical;
    if (value <= lo)
        value = nextafter(lo, hi);
    if (value >= hi)
        value = nextafter(hi, lo);
    if (i < n)
        s.proposed[i] = value < lo || value > hi ? (lo + hi) * .5 : value;
    double length = norm(p), displacement = norm(physical), at = norm(x);
    if (!i) {
        s.alpha = alpha;
        s.length = length;
        s.small_step = displacement < tol * (tol + at);
        s.expected = expected;
        if (!isfinite(length) || !isfinite(displacement) || !isfinite(expected))
            s.route = Nonfinite;
    }
}

__device__ void decide(State &s, double cost, double tol) {
    double reduction = s.cost - cost;
    double rho = s.expected > 0. ? reduction / s.expected
                                 : (reduction == 0. && s.expected == 0. ? 1. : 0.);
    s.accepted = reduction > 0.;
    if (!isfinite(reduction)) {
        s.route = Nonfinite;
        return;
    }
    if (fabs(reduction - tol * s.cost) <= 64 * DBL_EPSILON * s.cost ||
        fabs(rho - .25) <= 64 * DBL_EPSILON || fabs(rho - .75) <= 64 * DBL_EPSILON) {
        s.route = Ambiguous;
        return;
    }
    if ((reduction < tol * s.cost && rho > .25) || s.small_step) {
        s.route = Solved;
        return;
    }
    double radius = rho < .25 ? .25 * s.length
                              : (rho > .75 && s.length > .95 * s.radius ? 2 * s.radius : s.radius);
    s.alpha *= s.radius / radius;
    s.radius = radius;
}

__global__ void solve(const double *hz, const Seed *seeds, int bins, int maxeval, double tol,
                      Result *results) {
    __shared__ State s;
    const Seed &seed = seeds[blockIdx.x];
    Result &result = results[blockIdx.x];
    int t = threadIdx.x, n = seed.n;
    if (n <= 0) {
        if (!t)
            result.route = HostOnly;
        return;
    }
    if (t < n)
        s.x[t] = seed.x[t];
    if (!t) {
        s.route = active;
        s.alpha = 0.;
        s.accepted = true;
    }
    __syncthreads();
    int calls = 1, damped = 0;
    while (calls < maxeval && calls < 32) {
        if (s.accepted) {
            double cost = model<true>(s, hz, seed, bins, n);
            if (!t)
                s.cost = cost;
            scale(s, seed, bins, n, calls == 1, tol);
            if (s.route != active)
                break;
            reduce(s, bins, n);
        }
        // A rejected trial skips the factorization and its block barriers.
        // All lanes must see the previous decision before the next proposal.
        __syncthreads();
        if (t < 32)
            propose(s, seed, n, tol, damped);
        __syncthreads();
        if (s.route != active)
            break;
        double trial = model<false>(s, hz, seed, bins, n);
        ++calls;
        if (!t)
            decide(s, trial, tol);
        __syncthreads();
        if (s.accepted && t < n)
            s.x[t] = s.proposed[t];
        __syncthreads();
        if (s.route != active)
            break;
    }
    if (t < n)
        result.x[t] = s.x[t];
    if (!t)
        result.route = s.route == active ? Limit : s.route;
}
} // namespace peak_fit

// Native x64 connectivity and zero-phase Hilbert filtering.
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

namespace {
using Lane = __m256d;

struct Four {
    double x, y, z, w;
    Lane load() const { return _mm256_loadu_pd(&x); }
    Four operator+(const Four &b) const {
        Four result;
        _mm256_storeu_pd(&result.x, _mm256_add_pd(load(), b.load()));
        return result;
    }
    void operator+=(const Four &b) { *this = *this + b; }
    Four operator*(const Four &b) const {
        Four result;
        _mm256_storeu_pd(&result.x, _mm256_mul_pd(load(), b.load()));
        return result;
    }
    void operator*=(double a) { _mm256_storeu_pd(&x, _mm256_mul_pd(load(), _mm256_set1_pd(a))); }
    void operator/=(double a) { _mm256_storeu_pd(&x, _mm256_div_pd(load(), _mm256_set1_pd(a))); }
};

struct Split {
    double *realp, *imagp;
};

// Both forward operands keep bit-reversed order. The inverse consumes
// their product directly and returns ordinary time-domain samples.
struct Transform {
    int size;
    std::vector<double> cosine, sine;
    explicit Transform(int n) : size(n), cosine(n), sine(n) {
        for (int h = 4; h < size; h *= 2)
            for (int j = 0; j < h; ++j) {
                double angle = 3.14159265358979323846 * j / h;
                cosine[h + j] = std::cos(angle);
                sine[h + j] = std::sin(angle);
            }
    }
    Split row(double *p, int i) const {
        p += size_t(i) * size * 2;
        return {p, p + size};
    }

    template <bool inverse> void transform(Split z) const {
        for (int h = inverse ? 1 : size / 2; h && h < size; h = inverse ? 2 * h : h / 2) {
            for (int base = 0; base < size; base += 2 * h) {
                auto x = z.realp + base, y = z.imagp + base;
                if (h < 4) {
                    // Radix-two and radix-four butterflies use only 1 and +/-i.
                    for (int j = 0; j < h; ++j) {
                        double r = x[j], s = y[j], u = x[h + j], v = y[h + j];
                        if (inverse && j) {
                            u = -y[h + j];
                            v = x[h + j];
                        }
                        x[j] = r + u;
                        y[j] = s + v;
                        x[h + j] = !inverse && j ? s - v : r - u;
                        y[h + j] = !inverse && j ? u - r : s - v;
                    }
                    continue;
                }
                for (int j = 0; j < h; j += 4) {
                    Lane r = _mm256_loadu_pd(x + j), s = _mm256_loadu_pd(y + j);
                    Lane u = _mm256_loadu_pd(x + h + j), v = _mm256_loadu_pd(y + h + j);
                    Lane c = _mm256_loadu_pd(cosine.data() + h + j);
                    Lane d = _mm256_loadu_pd(sine.data() + h + j);
                    if (inverse) {
                        Lane t = _mm256_sub_pd(_mm256_mul_pd(c, u), _mm256_mul_pd(d, v));
                        v = _mm256_add_pd(_mm256_mul_pd(d, u), _mm256_mul_pd(c, v));
                        u = t;
                    }
                    _mm256_storeu_pd(x + j, _mm256_add_pd(r, u));
                    _mm256_storeu_pd(y + j, _mm256_add_pd(s, v));
                    r = _mm256_sub_pd(r, u);
                    s = _mm256_sub_pd(s, v);
                    if (!inverse) {
                        Lane t = _mm256_add_pd(_mm256_mul_pd(c, r), _mm256_mul_pd(d, s));
                        s = _mm256_sub_pd(_mm256_mul_pd(c, s), _mm256_mul_pd(d, r));
                        r = t;
                    }
                    _mm256_storeu_pd(x + h + j, r);
                    _mm256_storeu_pd(y + h + j, s);
                }
            }
        }
    }

    void forward(Split z) const { transform<false>(z); }
    void multiply(Split x, Split y, Split out) const {
        for (int i = 0; i < size; ++i) {
            out.realp[i] = x.realp[i] * y.realp[i] - x.imagp[i] * y.imagp[i];
            out.imagp[i] = x.realp[i] * y.imagp[i] + x.imagp[i] * y.realp[i];
        }
        transform<true>(out);
    }
};

// Match SciPy's unfused transposed direct form II, including the initial
// state of every section at the first sample of the complete cascade.
template <int groups>
void cascade(Lane *data, ptrdiff_t n, int stride, const double *sos, int sections,
             const double *zi) {
    Lane first[groups];
    for (int k = 0; k < groups; ++k)
        first[k] = data[k];
    for (int j = 0; j < sections; ++j) {
        const double *p = sos + j * 6;
        Lane a[groups], b[groups];
        for (int k = 0; k < groups; ++k) {
            a[k] = _mm256_mul_pd(first[k], _mm256_set1_pd(zi[j * 2]));
            b[k] = _mm256_mul_pd(first[k], _mm256_set1_pd(zi[j * 2 + 1]));
        }
        for (ptrdiff_t i = 0; i < n; ++i) {
            auto at = data + i * stride;
            for (int k = 0; k < groups; ++k) {
                Lane x = at[k];
                Lane y = _mm256_add_pd(_mm256_mul_pd(x, _mm256_set1_pd(p[0])), a[k]);
                Lane s = _mm256_sub_pd(_mm256_mul_pd(x, _mm256_set1_pd(p[1])),
                                       _mm256_mul_pd(y, _mm256_set1_pd(p[4])));
                a[k] = _mm256_add_pd(s, b[k]);
                b[k] = _mm256_sub_pd(_mm256_mul_pd(x, _mm256_set1_pd(p[2])),
                                     _mm256_mul_pd(y, _mm256_set1_pd(p[5])));
                at[k] = y;
            }
        }
    }
}

template <int groups>
void zero_phase(const double *input, int rows, ptrdiff_t n, const double *sos, int sections,
                const double *zi, ptrdiff_t pad, double *out, Lane *buffer) {
    ptrdiff_t len = n + 2 * pad;
    auto start = buffer + groups * pad;
    for (int k = 0; k < groups; ++k) {
        const double *x[4];
        for (int l = 0; l < 4; ++l)
            x[l] = input + std::min(4 * k + l, rows - 1) * n;
        auto z = start + k;
        for (ptrdiff_t i = 0; i < n; ++i)
            z[groups * i] = _mm256_setr_pd(x[0][i], x[1][i], x[2][i], x[3][i]);
        auto end = z + groups * (n - 1);
        for (ptrdiff_t i = groups; i <= groups * pad; i += groups) {
            z[-i] = _mm256_sub_pd(_mm256_add_pd(*z, *z), z[i]);
            end[i] = _mm256_sub_pd(_mm256_add_pd(*end, *end), end[-i]);
        }
    }
    cascade<groups>(buffer, len, groups, sos, sections, zi);
    cascade<groups>(buffer + (len - 1) * groups, len, -groups, sos, sections, zi);
    for (int k = 0; k < groups; ++k)
        for (ptrdiff_t i = 0; i < n; ++i) {
            double v[4];
            _mm256_storeu_pd(v, start[groups * i + k]);
            for (int l = 0; l < 4 && 4 * k + l < rows; ++l)
                out[(4 * k + l) * n + i] = v[l];
        }
}
} // namespace

#include "cpu_connectivity.h"

extern "C"
#ifdef _WIN32
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
int cpu_sos(const double *input, int rows, int n, const double *sos, int sections,
            const double *zi, int pad, double *out) {
    auto len = size_t(n) + 2 * size_t(pad);
    std::unique_ptr<Lane[]> buffer(new (std::nothrow) Lane[len * (rows >= 9 ? 3 : 2)]);
    if (!buffer)
        return 1;
    while (rows > 0) {
        int batch = std::min(rows, 12);
        if (batch >= 9)
            zero_phase<3>(input, batch, n, sos, sections, zi, pad, out, buffer.get());
        else if (batch >= 5)
            zero_phase<2>(input, batch, n, sos, sections, zi, pad, out, buffer.get());
        else
            zero_phase<1>(input, batch, n, sos, sections, zi, pad, out, buffer.get());
        input += size_t(batch) * n;
        out += size_t(batch) * n;
        rows -= batch;
    }
    return 0;
}

// The job owns one device queue and compiles only the selected shader families.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include "metal_kernels.h"

namespace {
struct Pair {
    float hi, lo;
    explicit Pair(double x) : hi(float(x)), lo(float(x - double(hi))) {}
};

struct Wave {
    float re, im, reTail, imTail;
    explicit Wave(double a, double b = 0.)
        : re(float(a)), im(float(b)), reTail(float(a - double(re))), imTail(float(b - double(im))) {
    }
};

struct Support {
    unsigned start, end;
};

template <typename Sample>
void pack_channels(const double *data, unsigned channels, unsigned samples, Sample *target,
                   int *exponents) {
    for (unsigned c = 0; c < channels; ++c) {
        auto first = data + c * samples;
        double largest = 0.;
        for (unsigned i = 0; i < samples; ++i)
            largest = std::max(largest, std::abs(first[i]));
        std::frexp(largest, &exponents[c]);
        for (unsigned i = 0; i < samples; ++i)
            target[c * samples + i] = Sample(std::ldexp(first[i], -exponents[c]));
    }
}

struct Pipeline {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> stages[5];
    NSString *failure;

    Pipeline(const char *source, NSArray<NSString *> *names) {
        static id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
        static id<MTLCommandQueue> commands = [gpu newCommandQueue];
        device = gpu;
        queue = commands;
        MTLCompileOptions *options = [MTLCompileOptions new];
#if __MAC_OS_X_VERSION_MIN_REQUIRED < 150000
        if (@available(macOS 15.0, *)) {
#endif
            options.mathMode = MTLMathModeSafe;
            options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
#if __MAC_OS_X_VERSION_MIN_REQUIRED < 150000
        } else {
            options.fastMathEnabled = NO;
        }
#endif
        NSError *err = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:@(source) options:options error:&err];
        for (NSUInteger stage = 0; stage < names.count; ++stage) {
            id<MTLFunction> fn = [library newFunctionWithName:names[stage]];
            if (fn)
                stages[stage] = [device newComputePipelineStateWithFunction:fn error:&err];
            if (!stages[stage] || !queue) {
                failure =
                    err.localizedDescription ?: @"Could not initialize the Metal compute pipeline";
                return;
            }
        }
    }

    id<MTLBuffer> shared(size_t bytes) const {
        return [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    }

    id<MTLBuffer> scratch(size_t elements) const {
        return [device newBufferWithLength:elements * sizeof(Wave)
                                   options:MTLResourceStorageModePrivate];
    }
};

int fail(char *error, NSString *message) {
    std::snprintf(error, 512, "%s", message.UTF8String);
    return 1;
}

using Clock = std::chrono::steady_clock;
double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

int submit(id<MTLCommandBuffer> job, id<MTLComputeCommandEncoder> enc, double *stats, char *error) {
    [enc endEncoding];
    [job commit];
    [job waitUntilCompleted];
    if (job.status != MTLCommandBufferStatusCompleted)
        return fail(error, job.error.localizedDescription ?: @"Metal command failed");
    stats[2] = job.GPUStartTime;
    stats[3] = job.GPUEndTime;
    return 0;
}

} // namespace

static Pipeline &power_pipeline() {
    static Pipeline program(power_source, @[ @"power" ]);
    return program;
}

extern "C" void prepare_power() {
    @autoreleasepool {
        (void)power_pipeline();
    }
}

extern "C" int sampled_power(const double *input, const double *waves, const int *positions,
                             unsigned channels, unsigned samples, unsigned bins, unsigned taps,
                             unsigned width, unsigned times, double *result, double *stats,
                             char *error) {
    @autoreleasepool {
        auto start = Clock::now();
        auto &p = power_pipeline();
        if (p.failure)
            return fail(error, p.failure);
        stats[0] = ms(start);
        start = Clock::now();
        unsigned jobs = bins * times * channels;

        id<MTLBuffer> data = p.shared(sizeof(Pair) * channels * samples);
        id<MTLBuffer> bank = p.shared(sizeof(Wave) * bins * taps * width);
        id<MTLBuffer> indices = p.shared(sizeof(int) * times);
        id<MTLBuffer> spans = p.shared(sizeof(Support) * bins);
        id<MTLBuffer> out = p.shared(sizeof(Pair) * jobs);
        if (!data || !bank || !indices || !out || !spans)
            return fail(error, @"Could not allocate Metal shared memory");
        stats[6] = p.device.currentAllocatedSize;
        std::vector<int> exps(channels);
        pack_channels(input, channels, samples, static_cast<Pair *>(data.contents), exps.data());
        Wave *bankData = static_cast<Wave *>(bank.contents);
        Support *bounds = static_cast<Support *>(spans.contents);
        for (unsigned b = 0; b < bins; ++b) {
            Support span{width, 0};
            for (unsigned k = 0; k < taps; ++k) {
                for (unsigned j = 0; j < width; ++j) {
                    size_t i = (size_t(b) * taps + k) * width + j;
                    double a = waves[2 * i], v = waves[2 * i + 1];
                    if (a != 0. || v != 0.) {
                        span.start = std::min(span.start, j);
                        span.end = std::max(span.end, j + 1);
                    }
                    bankData[i] = Wave(a, v);
                }
            }
            bounds[b] = span;
        }
        std::copy_n(positions, times, static_cast<int *>(indices.contents));
        stats[1] = ms(start);
        id<MTLCommandBuffer> command = [p.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [command computeCommandEncoder];
        [enc setComputePipelineState:p.stages[0]];
        [enc setBuffer:data offset:0 atIndex:0];
        [enc setBuffer:bank offset:0 atIndex:1];
        [enc setBuffer:indices offset:0 atIndex:2];
        [enc setBuffer:out offset:0 atIndex:3];
        unsigned grid[] = {samples, bins, taps, width, times, jobs};
        [enc setBytes:grid length:sizeof(grid) atIndex:4];
        [enc setBuffer:spans offset:0 atIndex:5];
        NSUInteger lanes = p.stages[0].threadExecutionWidth;
        NSUInteger groups =
            std::min<NSUInteger>(4, p.stages[0].maxTotalThreadsPerThreadgroup / lanes);
        [enc dispatchThreadgroups:MTLSizeMake((jobs + groups - 1) / groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(lanes * groups, 1, 1)];
        if (submit(command, enc, stats, error))
            return 1;
        start = Clock::now();
        const Pair *values = static_cast<const Pair *>(out.contents);
        size_t corrected = 0;
        double recovery = 0.;
        for (unsigned c = 0; c < channels; ++c) {
            const unsigned n = times * bins;
            int exponent = 2 * exps[c];
            bool normal = exponent >= DBL_MIN_EXP - 1 && exponent < DBL_MAX_EXP;
            double scale = normal ? std::ldexp(1., exponent) : 0.;
            double largest = 0.;
            for (unsigned i = c * n; i < (c + 1) * n; ++i) {
                double total = double(values[i].hi) + values[i].lo;
                result[i] = normal ? total * scale : std::ldexp(total, exponent);
                largest = std::max(largest, result[i]);
            }
            // Correct only sampled coefficients close to cancellation. The caller
            // retains the original padded FFT for roundoff-dominated spectral nulls.
            const double allowance = 1e-8 * std::log(10.) / 20.;
            const double ratio = 8. * FLT_EPSILON * FLT_EPSILON / allowance;
            const double bound = ratio * ratio * largest;
            auto recovery_start = Clock::now();
            for (unsigned i = 0; i < n; ++i) {
                if (result[c * n + i] > bound)
                    continue;
                ++corrected;
                unsigned center = positions[i % times] + (width - 1) / 2;
                unsigned begin = center < samples ? 0 : center + 1 - samples;
                double power = 0.;
                for (unsigned k = 0; k < taps; ++k) {
                    const double *filter = waves + 2 * ((i / times) * taps + k) * width;
                    double re = 0., im = 0.;
                    for (unsigned j = begin; j < std::min(width, center + 1); ++j) {
                        double a = input[c * samples + center - j];
                        re += a * filter[2 * j];
                        im += a * filter[2 * j + 1];
                    }
                    power += re * re + im * im;
                }
                result[c * n + i] = power;
            }
            recovery += ms(recovery_start);
        }
        stats[4] = ms(start);
        stats[5] = lanes;
        stats[7] = double(corrected);
        stats[8] = recovery;
        return 0;
    }
}

extern "C" int window_spectra(const double *input, const double *kernels, const int *centers,
                              const int *pairs, unsigned channels, unsigned samples, unsigned bins,
                              unsigned taps, unsigned width, unsigned n, unsigned times,
                              unsigned count, unsigned radius, unsigned mode, double *result,
                              int *weak, double *stats, char *error) {
    @autoreleasepool {
        auto start = Clock::now();
        static Pipeline p(connectivity_source,
                          @[ @"rows", @"cols", @"product", @"result", @"moments" ]);
        if (p.failure)
            return fail(error, p.failure);
        stats[0] = ms(start);
        start = Clock::now();

        unsigned filters = bins * taps, inputs = channels + filters, rows = channels * filters;
        unsigned a = 1u << (__builtin_ctz(n) / 2), b = n / a;
        unsigned shape[] = {n, a, b, channels, samples, filters, width, taps};
        unsigned jobs = times * count * bins;
        constexpr unsigned batch = 16;
        unsigned request[] = {times, count, radius, mode, batch};
        unsigned depth = mode == 2 ? 4 : 2;

        auto x = p.shared(sizeof(Wave) * channels * samples);
        auto w = p.shared(sizeof(Wave) * filters * width);
        auto roots = p.shared(sizeof(Wave) * n);
        auto positions = [p.device newBufferWithBytes:centers
                                               length:sizeof(int) * times
                                              options:MTLResourceStorageModeShared];
        auto links = [p.device newBufferWithBytes:pairs
                                           length:sizeof(int) * count * 2
                                          options:MTLResourceStorageModeShared];
        auto moments = p.shared(sizeof(Wave) * depth * jobs);
        // Keep dense intermediate arrays on device until the reduction finishes.
        auto spectrum = p.scratch(size_t(inputs) * n);
        auto temp = p.scratch(size_t(std::max(inputs, rows)) * n);
        auto coefficients = p.scratch(size_t(rows) * n);
        if (!x || !w || !roots || !positions || !links || !moments || !spectrum || !temp ||
            !coefficients)
            return fail(error, @"Could not allocate the Metal transform workspace");
        stats[6] = p.device.currentAllocatedSize;

        std::vector<int> exponents(channels);
        pack_channels(input, channels, samples, static_cast<Wave *>(x.contents), exponents.data());
        auto table = static_cast<Wave *>(roots.contents);
        for (unsigned i = 0; i < n; ++i) {
            double real, imag;
            __sincospi(2. * i / n, &imag, &real);
            table[i] = Wave(real, imag);
        }
        auto bank = static_cast<Wave *>(w.contents);
        for (unsigned i = 0; i < width * filters; ++i)
            bank[i] = Wave(kernels[2 * i], kernels[2 * i + 1]);
        stats[1] = ms(start);

        auto command = [p.queue commandBuffer];
        auto enc = [command computeCommandEncoder];
        [enc setBuffer:roots offset:0 atIndex:3];
        [enc setBytes:shape length:sizeof(shape) atIndex:4];
        auto transform = [&](unsigned stage, unsigned width, unsigned rows, id<MTLBuffer> src,
                             id<MTLBuffer> dst) {
            [enc setComputePipelineState:p.stages[stage]];
            [enc setBuffer:src offset:0 atIndex:0];
            [enc setBuffer:dst offset:0 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(rows * (n / width), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(width / 2, 1, 1)];
        };
        [enc setBuffer:temp offset:0 atIndex:2];
        transform(0, a, inputs, x, w);
        transform(1, b, inputs, temp, spectrum);
        transform(2, b, rows, spectrum, temp);
        transform(3, a, rows, temp, coefficients);
        auto reduction = p.stages[4];
        [enc setComputePipelineState:reduction];
        [enc setBuffer:coefficients offset:0 atIndex:0];
        [enc setBuffer:positions offset:0 atIndex:1];
        [enc setBuffer:links offset:0 atIndex:2];
        [enc setBuffer:moments offset:0 atIndex:3];
        [enc setBytes:request length:sizeof(request) atIndex:5];
        NSUInteger lanes = reduction.threadExecutionWidth;
        NSUInteger groups =
            std::min<NSUInteger>(4, reduction.maxTotalThreadsPerThreadgroup / lanes);
        NSUInteger runs = bins * count * ((times + batch - 1) / batch);
        [enc dispatchThreadgroups:MTLSizeMake((runs + groups - 1) / groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(groups * lanes, 1, 1)];
        if (submit(command, enc, stats, error))
            return 1;
        stats[5] = lanes;
        start = Clock::now();

        // Do the final normalization in FP64. The two-component error grows
        // with FFT depth. Near spectral nulls, request double-precision
        // reconstruction of just the affected filters on the host.
        auto entries = static_cast<const Wave *>(moments.contents);
        double length = 2 * radius + 1;
        double uncertainty = double(__builtin_ctz(n)) * FLT_EPSILON * FLT_EPSILON / 1e-10;
        double floor_energy = length * uncertainty * uncertainty;
        std::fill_n(weak, bins, 0);
        for (unsigned row = 0; row < times * count; row++) {
            unsigned pair = row % count;
            int left = exponents[pairs[2 * pair]], right = exponents[pairs[2 * pair + 1]];
            double xx = 1., yy = 1., xy = 1.;
            if (mode >= 3) {
                if (2 * std::min(left, right) < DBL_MIN_EXP - 1 ||
                    2 * std::max(left, right) >= DBL_MAX_EXP) {
                    std::fill_n(weak, bins, 1);
                    break;
                }
                xx = std::ldexp(1., 2 * left);
                yy = std::ldexp(1., 2 * right);
                xy = std::ldexp(1., left + right);
            }
            for (unsigned k = 0; k < bins; k++) {
                unsigned i = row * bins + k;
                auto z = entries + depth * i;
                double a = double(z[0].re) + z[0].reTail, b = double(z[0].im) + z[0].imTail;
                double r = double(z[1].re) + z[1].reTail, s = double(z[1].im) + z[1].imTail;
                if (!(std::min(a, b) > floor_energy))
                    weak[k] = 1;
                if (mode >= 3) {
                    result[4 * i] = a / length * xx;
                    result[4 * i + 1] = b / length * yy;
                    result[4 * i + 2] = r / length * xy;
                    result[4 * i + 3] = s / length * xy;
                    continue;
                }
                double norm = std::sqrt(a * b);
                auto values = result + i * (mode == 2 ? 6 : 2);
                values[0] = r / norm;
                values[1] = s / norm;
                if (mode == 2) {
                    double u = (double(z[2].re) + z[2].reTail) / length;
                    double v = (double(z[2].im) + z[2].imTail) / length;
                    values[2] = std::sqrt(u * u + v * v);
                    values[3] = std::abs(v) / std::sqrt(1. - u * u);
                    values[4] = std::abs(z[3].im / length);
                    values[5] = std::abs(s) / (double(z[3].re) + z[3].reTail);
                    if (z[3].imTail != 0 || !(1. - u * u > 2. * length * DBL_EPSILON / 1.e-8) ||
                        !std::isfinite(values[5]))
                        weak[k] = 1;
                } else if (std::abs(s) <= DBL_EPSILON * n * norm) {
                    weak[k] = 1;
                }
            }
        }
        stats[4] = ms(start);
        return 0;
    }
}

static Pipeline &median_pipeline() {
    static Pipeline program(median_source, @[ @"median_time" ]);
    return program;
}

extern "C" int prepare_median(char *error) {
    @autoreleasepool {
        auto &p = median_pipeline();
        return p.failure ? fail(error, p.failure) : 0;
    }
}

extern "C" int temporal_median(const double *input, unsigned rows, unsigned times,
                               unsigned kernel, double *result, double *stats, char *error) {
    @autoreleasepool {
        auto start = Clock::now();
        auto &p = median_pipeline();
        if (p.failure)
            return fail(error, p.failure);
        stats[0] = ms(start);
        start = Clock::now();
        const size_t bytes = size_t(rows) * times * sizeof(double);
        auto data = [p.device newBufferWithBytes:input
                                         length:bytes
                                        options:MTLResourceStorageModeShared];
        auto out = p.shared(bytes);
        if (!data || !out)
            return fail(error, @"Could not allocate Metal median buffers");
        stats[6] = p.device.currentAllocatedSize;
        stats[1] = ms(start);
        auto command = [p.queue commandBuffer];
        auto enc = [command computeCommandEncoder];
        [enc setComputePipelineState:p.stages[0]];
        [enc setBuffer:data offset:0 atIndex:0];
        [enc setBuffer:out offset:0 atIndex:1];
        unsigned shape[] = {times, kernel / 2};
        [enc setBytes:shape length:sizeof(shape) atIndex:2];
        NSUInteger lanes = p.stages[0].threadExecutionWidth;
        stats[5] = lanes;
        [enc dispatchThreads:MTLSizeMake(times, rows, 1)
            threadsPerThreadgroup:MTLSizeMake(4 * lanes, 1, 1)];
        if (submit(command, enc, stats, error))
            return 1;
        start = Clock::now();
        std::memcpy(result, out.contents, bytes);
        stats[4] = ms(start);
        return 0;
    }
}

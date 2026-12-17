// Private FP64 data shared between the CPU fitter and the optional CUDA module.
#pragma once

namespace peak_fit {
constexpr int bins_limit = 160;
constexpr int parameters = 24;

struct Seed {
    int n;
    double x[parameters], lo[parameters], hi[parameters], y[bins_limit];
};

enum Route { Solved, HostOnly, RankLoss, Nonfinite, Ambiguous, Limit, LongSolve, NegativeShift };

struct Result {
    int route;
    double x[parameters];
};

using Solver = int (*)(const double *, const Seed *, int, int, int, double, Result *,
                       double *, char *);
} // namespace peak_fit

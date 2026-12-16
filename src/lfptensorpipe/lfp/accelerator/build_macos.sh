#!/bin/sh
# Build for an arm64 source installation using its existing LAPACK and OpenMP.
set -eu
cd "$(dirname "$0")"
: "${CONDA_PREFIX:?Activate lfptp before building}"
clang++ -dynamiclib -arch arm64 -std=c++17 -O3 -ffp-contract=off -fno-builtin-pow -fvisibility=hidden \
    -Xpreprocessor -fopenmp -I"$CONDA_PREFIX/include" -L"$CONDA_PREFIX/lib" \
    -Wl,-rpath,"$CONDA_PREFIX/lib" fit.cpp apple.cpp -llapack -lomp -framework Accelerate -o tensor_cpu.dylib
clang++ -dynamiclib -arch arm64 -std=c++17 -O3 -fobjc-arc -framework Foundation -framework Metal \
    metal.mm -o tensor_metal.dylib

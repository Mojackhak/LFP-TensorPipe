#!/bin/sh
# Build x86-64 AVX2 and optional CUDA libraries in an active lfptp environment.
set -eu
cd "$(dirname "$0")"
target=${1:-all}
case "$target" in
    all|cpu|cuda) ;;
    *) echo "Usage: sh build_linux.sh [cpu|cuda]" >&2; exit 2 ;;
esac

if [ "$target" != cuda ]; then
    : "${CONDA_PREFIX:?Activate lfptp before building}"
    site=$(python -c 'import os, sysconfig; print(os.path.relpath(sysconfig.get_path("platlib")))')
    set -- "$site"/scipy.libs/libscipy_openblas-*.so "$site"/numpy.libs/libscipy_openblas64*.so
    if [ "$#" -ne 2 ] || [ ! -f "$1" ] || [ ! -f "$2" ]; then
        echo "Linux fitting requires SciPy LP64 and NumPy ILP64 OpenBLAS wheels in lfptp." >&2
        exit 1
    fi
    # Resolve from the source checkout or an installed package in site-packages.
    paths="\$ORIGIN/$site/scipy.libs:\$ORIGIN/$site/numpy.libs"
    "${CXX:-g++}" -shared -std=c++17 -O3 -fPIC -fvisibility=hidden -fopenmp -mavx2 \
        -fno-fast-math -ffp-contract=off -fno-builtin-pow -Ddgesdd_=scipy_dgesdd_ \
        -Ddlartg_=scipy_dlartg_ -Ddlas2_=scipy_dlas2_ -Ddlasv2_=scipy_dlasv2_ \
        -Dddot_=scipy_ddot_64_ -Ddgemv_=scipy_dgemv_64_ fit.cpp windows.cpp \
        -Wl,-z,defs -Wl,-rpath,"$paths" -L"$site/scipy.libs" -L"$site/numpy.libs" \
        -l:"${1##*/}" -l:"${2##*/}" -o tensor_cpu.so
fi

if [ "$target" != cpu ]; then
    cuda=${CUDA_HOME:-/usr/local/cuda}
    libdir=${CUDA_LIB_DIR:-$cuda/lib64}
    "${NVCC:-${CUDA_HOME:+$CUDA_HOME/bin/}nvcc}" -shared -std=c++17 -O3 --fmad=false \
        -gencode arch=compute_75,code=compute_75 -Xcompiler=-fPIC,-fvisibility=hidden,-ffp-contract=off \
        -I"${CUDA_INCLUDE_DIR:-$cuda/include}" -L"$libdir" \
        --cudart=shared morlet.cu -lcufft -o tensor_cuda.so
fi

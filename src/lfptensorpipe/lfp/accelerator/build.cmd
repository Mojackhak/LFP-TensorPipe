@echo off
setlocal
rem Compile from an x64 MSVC shell with lfptp activated.
set "BUILD=%TEMP%\lfptp-native-%RANDOM%-%RANDOM%"
mkdir "%BUILD%" || exit /b 1
pushd "%BUILD%" || exit /b 1
"%CUDA_PATH%\bin\nvcc.exe" -c -O3 -std=c++17 --fmad=false -gencode arch=compute_75,code=compute_75 -Xcompiler "/MD /EHsc" "%~dp0morlet.cu" -o morlet.obj
if errorlevel 1 exit /b 1
cl /nologo /LD /MD /O2 /std:c++17 /EHsc /arch:AVX2 /fp:strict /openmp "%~dp0fit.cpp" morlet.obj /link /LIBPATH:"%CUDA_PATH%\lib\x64" /LIBPATH:"%CONDA_PREFIX%\Library\lib" cufft.lib cudart.lib lapack.lib /OUT:tensor_cuda.dll
if errorlevel 1 exit /b 1
copy /b tensor_cuda.dll "%~dp0tensor_cuda.dll" >nul || exit /b 1
popd

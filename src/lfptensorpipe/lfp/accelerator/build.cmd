@echo off
setlocal
rem Compile from an x64 MSVC shell with lfptp activated.
set "BUILD=%TEMP%\lfptp-native-%RANDOM%-%RANDOM%"
mkdir "%BUILD%" || exit /b 1
pushd "%BUILD%" || exit /b 1
set "CXX=cl /nologo /MD /O2 /std:c++17 /EHsc /arch:AVX2 /openmp"
%CXX% /c /fp:precise "%~dp0fit.cpp"
if errorlevel 1 exit /b 1
%CXX% /LD /fp:strict "%~dp0windows.cpp" fit.obj /link /LIBPATH:"%CONDA_PREFIX%\Library\lib" lapack.lib /OUT:tensor_cpu.dll
if errorlevel 1 exit /b 1
copy /b tensor_cpu.dll "%~dp0tensor_cpu.dll" >nul || exit /b 1
if /i "%~1"=="cpu" goto done
"%CUDA_PATH%\bin\nvcc.exe" -c -O3 -std=c++17 --fmad=false -gencode arch=compute_75,code=compute_75 -Xcompiler "/MD /EHsc" "%~dp0morlet.cu" -o morlet.obj
if errorlevel 1 exit /b 1
link /nologo /DLL morlet.obj /LIBPATH:"%CUDA_PATH%\lib\x64" cufft.lib cudart.lib /OUT:tensor_cuda.dll
if errorlevel 1 exit /b 1
copy /b tensor_cuda.dll "%~dp0tensor_cuda.dll" >nul || exit /b 1
:done
popd

@echo off
rem Build katago.exe (EIGEN + ONNX export) with 50x50 board support.
rem Needed only to run `dumponnx -nn-x-len 50 -nn-y-len 50` for the M2 model.
setlocal EnableExtensions

set "ROOT=D:\DS\katago-npu-android"
set "BUILD_DIR=%ROOT%\build-win-big"
set "VS_VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set "ZLIB_ROOT=C:\Program Files (x86)\zlib"
set "PROTOBUF_ROOT=D:\DS\tools\protobuf\install"
set "EIGEN3_INCLUDE_DIRS=D:\DS\tools\eigen-3.4.0"

call "%VS_VCVARS%" >nul 2>&1
if errorlevel 1 ( echo [FAIL] VCVARS & exit /b 1 )

rem vcvars 没把 Windows SDK 的 rc.exe / mt.exe 加进 PATH，cmake 探测编译器会失败
set "SDK_BIN=C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64"
set "SDK_INC=C:\Program Files (x86)\Windows Kits\10\Include\10.0.26100.0"
set "SDK_LIB=C:\Program Files (x86)\Windows Kits\10\Lib\10.0.26100.0"
if exist "%SDK_BIN%\rc.exe" set "PATH=%SDK_BIN%;%PATH%"
if exist "%SDK_INC%\ucrt" set "INCLUDE=%SDK_INC%\ucrt;%SDK_INC%\um;%SDK_INC%\shared;%SDK_INC%\winrt;%INCLUDE%"
if exist "%SDK_LIB%\ucrt\x64" set "LIB=%SDK_LIB%\ucrt\x64;%SDK_LIB%\um\x64;%LIB%"
if exist "%SDK_BIN%\rc.exe" ( echo SDK bin OK ) else ( echo [WARN] SDK rc.exe not found )

echo === configure ===
cmake -S "%ROOT%\cpp" -B "%BUILD_DIR%" -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DUSE_BACKEND=EIGEN ^
  -DUSE_ONNX_EXPORT=ON ^
  -DUSE_BIGGER_BOARDS_EXPENSIVE=1 ^
  -DONNX_EXPORT_PROTOBUF_ROOT="%PROTOBUF_ROOT%" ^
  -DZLIB_INCLUDE_DIR="%ZLIB_ROOT%\include" ^
  -DZLIB_LIBRARY="%ZLIB_ROOT%\lib\zlib.lib" ^
  -DEIGEN3_INCLUDE_DIR="%EIGEN3_INCLUDE_DIRS%" ^
  -DEIGEN3_INCLUDE_DIRS="%EIGEN3_INCLUDE_DIRS%"
if errorlevel 1 ( echo [FAIL] CONFIGURE & exit /b 1 )

echo === build ===
cmake --build "%BUILD_DIR%" -j 8
if errorlevel 1 ( echo [FAIL] BUILD & exit /b 1 )

echo === done ===
if exist "%BUILD_DIR%\katago.exe" ( echo OK %BUILD_DIR%\katago.exe ) else ( echo [WARN] no exe )
exit /b 0

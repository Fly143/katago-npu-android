@echo off
rem ===========================================================================
rem  build-win.bat -- Windows local build (EIGEN CPU backend + ONNX export)
rem
rem  Purpose: build katago.exe on Windows for local verification, ONNX export
rem           and the quantization toolchain. NOT used for the Android build
rem           (that is scripts/build-android.sh).
rem
rem  Every path can be overridden by an environment variable; defaults are in
rem  the section below. Example:
rem      set EIGEN3_INCLUDE_DIRS=C:\deps\eigen-3.4.0
rem      set ZLIB_ROOT=C:\deps\zlib
rem      set PROTOBUF_ROOT=C:\deps\protobuf\install
rem      set VS_VCVARS=C:\Path\To\vcvars64.bat
rem      build-win.bat
rem ===========================================================================
setlocal EnableExtensions

rem ---------------------------------------------------------------------------
rem 1) locate the script directory (independent of the current working dir)
rem ---------------------------------------------------------------------------
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

rem ---------------------------------------------------------------------------
rem 2) defaults (all overridable from the environment)
rem ---------------------------------------------------------------------------
if not defined VS_VCVARS set "VS_VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not defined ZLIB_ROOT set "ZLIB_ROOT=C:\Program Files (x86)\zlib"
if not defined PROTOBUF_ROOT set "PROTOBUF_ROOT=%ROOT%\..\tools\protobuf\install"
if not defined EIGEN3_INCLUDE_DIRS set "EIGEN3_INCLUDE_DIRS=%ROOT%\..\tools\eigen-3.4.0"
if not defined BUILD_DIR set "BUILD_DIR=%ROOT%\build-win"
if not defined CMAKE_BUILD_TYPE set "CMAKE_BUILD_TYPE=Release"
if not defined CMAKE_JOBS set "CMAKE_JOBS=8"

rem ---------------------------------------------------------------------------
rem 3) dependency checks
rem ---------------------------------------------------------------------------
if not exist "%VS_VCVARS%" (
  echo [FAIL] vcvars64.bat not found: "%VS_VCVARS%"
  echo        set VS_VCVARS to your Visual Studio installation
  exit /b 1
)
if not exist "%EIGEN3_INCLUDE_DIRS%\Eigen" (
  echo [FAIL] Eigen not found: "%EIGEN3_INCLUDE_DIRS%\Eigen"
  echo        set EIGEN3_INCLUDE_DIRS to the Eigen 3.4.0 root directory
  exit /b 1
)
if not exist "%PROTOBUF_ROOT%" (
  echo [FAIL] protobuf not found: "%PROTOBUF_ROOT%"
  echo        set PROTOBUF_ROOT, or install protobuf into tools first
  exit /b 1
)
if not exist "%ZLIB_ROOT%" (
  echo [FAIL] zlib not found: "%ZLIB_ROOT%"
  echo        set ZLIB_ROOT
  exit /b 1
)

rem ---------------------------------------------------------------------------
rem 4) load the MSVC environment
rem ---------------------------------------------------------------------------
call "%VS_VCVARS%" >nul 2>&1
if errorlevel 1 ( echo [FAIL] VCVARS_FAILED & exit /b 1 )

rem ---------------------------------------------------------------------------
rem 5) configure
rem ---------------------------------------------------------------------------
echo === configure ===
echo   ROOT       = %ROOT%
echo   BUILD_DIR  = %BUILD_DIR%
echo   EIGEN3     = %EIGEN3_INCLUDE_DIRS%
echo   PROTOBUF   = %PROTOBUF_ROOT%
echo   ZLIB       = %ZLIB_ROOT%
cmake -S "%ROOT%\cpp" -B "%BUILD_DIR%" -G Ninja -DCMAKE_BUILD_TYPE=%CMAKE_BUILD_TYPE% ^
  -DUSE_BACKEND=EIGEN ^
  -DUSE_ONNX_EXPORT=ON ^
  -DONNX_EXPORT_PROTOBUF_ROOT="%PROTOBUF_ROOT%" ^
  -DZLIB_INCLUDE_DIR="%ZLIB_ROOT%\include" ^
  -DZLIB_LIBRARY="%ZLIB_ROOT%\lib\zlib.lib" ^
  -DEIGEN3_INCLUDE_DIR="%EIGEN3_INCLUDE_DIRS%" ^
  -DEIGEN3_INCLUDE_DIRS="%EIGEN3_INCLUDE_DIRS%"
if errorlevel 1 ( echo [FAIL] CONFIGURE_FAILED & exit /b 1 )

rem ---------------------------------------------------------------------------
rem 6) build
rem ---------------------------------------------------------------------------
echo === build ===
cmake --build "%BUILD_DIR%" -j %CMAKE_JOBS%
if errorlevel 1 ( echo [FAIL] BUILD_FAILED & exit /b 1 )

echo === done ===
if exist "%BUILD_DIR%\katago.exe" ( echo   %BUILD_DIR%\katago.exe ) else ( echo [WARN] katago.exe not produced )
exit /b 0
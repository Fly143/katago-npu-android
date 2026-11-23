@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if errorlevel 1 ( echo VCVARS_FAILED & exit /b 1 )

set ROOT=D:\DS\katago-npu-android
set ZP=C:\Program Files (x86)\zlib

echo === configure ===
cmake -S %ROOT%\cpp -B %ROOT%\build-win -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DUSE_BACKEND=EIGEN ^
  -DUSE_ONNX_EXPORT=ON ^
  -DONNX_EXPORT_PROTOBUF_ROOT=D:/DS/tools/protobuf/install ^
  -DZLIB_INCLUDE_DIR="%ZP%\include" ^
  -DZLIB_LIBRARY="%ZP%\lib\zlib.lib" ^
  -DEIGEN3_INCLUDE_DIR=D:/DS/tools/eigen-3.4.0 ^
  -DEIGEN3_INCLUDE_DIRS=D:/DS/tools/eigen-3.4.0
if errorlevel 1 ( echo CONFIGURE_FAILED & exit /b 1 )

echo === build ===
cmake --build %ROOT%\build-win -j 8
if errorlevel 1 ( echo BUILD_FAILED & exit /b 1 )

echo === done ===
dir /b %ROOT%\build-win\katago.exe 2>nul
exit /b 0
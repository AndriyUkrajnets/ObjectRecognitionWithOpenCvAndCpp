# Object Recognition with OpenCV

A small C++17 and CMake project that detects coins in an image with OpenCV's
Hough circle transform, prints the number detected, and displays the image with
circles drawn around them.

## Prerequisites on Windows

- CMake 3.16 or newer.
- A C++17 compiler, such as Visual Studio with the **Desktop development with
  C++** workload.
- The OpenCV Windows package, extracted somewhere on your machine.
- For VS Code, the recommended **C/C++** and **CMake Tools** extensions.

Locate the directory containing `OpenCVConfig.cmake` inside the extracted
OpenCV package. Pass that directory to CMake as `OpenCV_DIR`.

## First-time setup

Run this once from the project directory in PowerShell, replacing the example
path with the directory that contains `OpenCVConfig.cmake`:

```powershell
cmake -S . -B build -DOpenCV_DIR="C:\opencv\build"
```

## Build and run

Build and run from the project directory. The default input is
`images/coins.jpg`; pass a different image path as the first argument:

```powershell
cmake --build build --config Release
$env:Path = "C:\opencv\build\x64\vc16\bin;$env:Path"
.\build\Release\object_recognition.exe
# Or: .\build\Release\object_recognition.exe "C:\images\my-coins.jpg"
#.\build\Release\object_recognition.exe "C:\projects\OpenCv\ObjectRecognitionWithOpenCvAndCpp\images\960px-France_-_coins_5_centimes.jpg"
#.\build\Release\object_recognition.exe "C:\projects\OpenCv\ObjectRecognitionWithOpenCvAndCpp\images\960px-Kiloware.jpg"
```

Replace the example `bin` path with the OpenCV DLL directory matching your
compiler and architecture. You only need to configure again if you change the
build setup or OpenCV location. With a single-configuration generator, the
executable may instead be at `./build/object_recognition.exe`.

The program prints the coin count and opens a window with detected coin
boundaries. Press any key while the window is focused to close it. Detection
uses Hough circle parameters that may need adjustment for images with different
coin sizes, lighting, or backgrounds.

The `.vscode` workspace settings recommend the C++ and CMake Tools extensions,
configure CMake when the folder opens, and provide CMake's compile settings to
the C++ extension for IntelliSense.

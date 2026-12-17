cmake_minimum_required(VERSION 3.16)

project(ObjectRecognitionOpenCV LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs highgui)

add_executable(object_recognition
    src/main.cpp
    src/CoinDetector.cpp
)

target_include_directories(object_recognition PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(object_recognition PRIVATE ${OpenCV_LIBS})

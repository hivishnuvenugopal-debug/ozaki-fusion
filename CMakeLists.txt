# Build for the Ozaki-II DGEMM study on NVIDIA A100.
# Usual entry point: scripts/build.sh (see README.md).
cmake_minimum_required(VERSION 3.25)

# Benchmarks are meaningless without optimisation, so default to Release.
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# "80-real" emits only native SM80 machine code. Without "-real", PTX is also
# embedded and could be recompiled by the driver at run time, so the kernels
# measured might not be the ones this compiler produced.
if(NOT CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 80-real CACHE STRING "CUDA architectures")
endif()

project(ozgemm LANGUAGES CXX CUDA)

# ---- Pinned toolchain --------------------------------------------------------
# Kernel speed depends on the compiler version. Results are only comparable if
# every build uses the same one, so a different version must be chosen openly.
set(OZGEMM_CUDA_VERSION "13.3")
option(OZGEMM_ALLOW_OTHER_CUDA "Build with a CUDA version other than the pinned one" OFF)
if(NOT CMAKE_CUDA_COMPILER_VERSION MATCHES "^13\\.3\\.")
  if(OZGEMM_ALLOW_OTHER_CUDA)
    message(WARNING "CUDA ${CMAKE_CUDA_COMPILER_VERSION} is not the pinned "
                    "${OZGEMM_CUDA_VERSION}; timings are not comparable")
  else()
    message(FATAL_ERROR "CUDA ${OZGEMM_CUDA_VERSION} is required, found "
                        "${CMAKE_CUDA_COMPILER_VERSION}. Override with "
                        "-DOZGEMM_ALLOW_OTHER_CUDA=ON")
  endif()
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

find_package(CUDAToolkit REQUIRED)

# Store the CUDA library directory in each executable. CMake leaves it out by
# default because nvcc treats it as a system directory, but the loader does not
# know it. With this, programs find the pinned cuBLAS without LD_LIBRARY_PATH.
# This must come before any target is created.
set(CMAKE_BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}")
include(cmake/Cutlass.cmake)

# ---- Common compile options --------------------------------------------------
add_library(ozgemm_options INTERFACE)
target_compile_options(ozgemm_options INTERFACE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
  # -lineinfo maps profiler samples back to source lines and does not change
  # the generated instructions.
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

# ---- Tests -------------------------------------------------------------------
enable_testing()

# Exact Python reference. It needs NumPy but no GPU: "ctest -L cpu".
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME reference
  COMMAND ${Python3_EXECUTABLE} -m unittest discover -s tests
  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(reference PROPERTIES LABELS cpu)

# Proves that compiler, driver, cuBLAS and CUTLASS work together on this GPU.
add_executable(toolchain_check tools/toolchain_check.cu)
target_link_libraries(toolchain_check PRIVATE
  ozgemm_options ozgemm_cutlass CUDA::cublas)
add_test(NAME toolchain_check COMMAND toolchain_check)
# Label for tests that need a GPU, so they can be excluded on login nodes with
# "ctest -LE gpu".
set_tests_properties(toolchain_check PROPERTIES LABELS gpu)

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

# ---- Generated CRT constants ---------------------------------------------------
# Rebuilt whenever the generator or the reference changes, so the C++ code always
# uses the moduli of the Python reference.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(OZGEMM_GENERATED_DIR ${CMAKE_BINARY_DIR}/generated)
set(OZGEMM_CRT_TABLES ${OZGEMM_GENERATED_DIR}/ozgemm/generated/crt_tables.inc)
add_custom_command(
  OUTPUT ${OZGEMM_CRT_TABLES}
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/gen_crt_tables.py
          ${OZGEMM_CRT_TABLES}
  DEPENDS tools/gen_crt_tables.py reference/ozaki2.py
  COMMENT "Generating CRT tables")
add_custom_target(ozgemm_tables DEPENDS ${OZGEMM_CRT_TABLES})

# ---- Generated kernel variants -------------------------------------------------
# One source file per variant. Their number must be known here, so the generator is
# also asked at configure time; a change to it runs CMake again.
set(OZGEMM_VARIANT_GENERATOR ${CMAKE_SOURCE_DIR}/tools/gen_kernel_variants.py)
set_property(DIRECTORY APPEND PROPERTY
  CMAKE_CONFIGURE_DEPENDS ${OZGEMM_VARIANT_GENERATOR})
execute_process(
  COMMAND ${Python3_EXECUTABLE} ${OZGEMM_VARIANT_GENERATOR} --list
  OUTPUT_VARIABLE OZGEMM_VARIANT_SOURCES OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)
list(TRANSFORM OZGEMM_VARIANT_SOURCES PREPEND ${OZGEMM_GENERATED_DIR}/)
set(OZGEMM_VARIANT_TABLE ${OZGEMM_GENERATED_DIR}/ozgemm/generated/kernel_variants.inc)
# The generator leaves unchanged files alone, so the kernels are not compiled again when
# only the tuning result changes. The stamp file records that it ran.
set(OZGEMM_VARIANT_STAMP ${OZGEMM_GENERATED_DIR}/kernel_variants.stamp)
add_custom_command(
  OUTPUT ${OZGEMM_VARIANT_STAMP}
  BYPRODUCTS ${OZGEMM_VARIANT_TABLE} ${OZGEMM_VARIANT_SOURCES}
  COMMAND ${Python3_EXECUTABLE} ${OZGEMM_VARIANT_GENERATOR} ${OZGEMM_GENERATED_DIR}
  COMMAND ${CMAKE_COMMAND} -E touch ${OZGEMM_VARIANT_STAMP}
  DEPENDS tools/gen_kernel_variants.py tools/tuned_kernels.csv
  COMMENT "Generating kernel variants")
add_custom_target(ozgemm_variants DEPENDS ${OZGEMM_VARIANT_STAMP})
set_source_files_properties(${OZGEMM_VARIANT_SOURCES} PROPERTIES GENERATED TRUE)

# Headers of this project. Linking to this target also creates the tables first.
add_library(ozgemm_headers INTERFACE)
target_include_directories(ozgemm_headers INTERFACE
  ${CMAKE_SOURCE_DIR}/include ${OZGEMM_GENERATED_DIR})
add_dependencies(ozgemm_headers ozgemm_tables ozgemm_variants)

# ---- Library -------------------------------------------------------------------
# DGEMM on INT8 products. Position-independent code lets the shared test library
# below include it.
add_library(ozgemm STATIC src/dgemm.cu src/kernels.cu src/cutlass_kernels.cu
                          ${OZGEMM_VARIANT_SOURCES})
target_include_directories(ozgemm PRIVATE src)  # for the generated files
set_target_properties(ozgemm PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(ozgemm PUBLIC ozgemm_headers CUDA::cublas
                             PRIVATE ozgemm_options ozgemm_cutlass)

# ---- Benchmark harness ---------------------------------------------------------
# NVML reads the clock speed and throttle state during a measurement.
add_library(ozgemm_bench INTERFACE)
target_include_directories(ozgemm_bench INTERFACE ${CMAKE_SOURCE_DIR}/bench)
target_link_libraries(ozgemm_bench INTERFACE
  ozgemm_options ozgemm_headers CUDA::nvml)

# Native DGEMM, cuBLAS INT8 GEMM and memory bandwidth.
add_executable(bench_baselines bench/bench_baselines.cu)
target_link_libraries(bench_baselines PRIVATE ozgemm_bench CUDA::cublas)

# Emulated against native DGEMM, and the time of each phase.
add_executable(bench_dgemm bench/bench_dgemm.cu)
target_link_libraries(bench_dgemm PRIVATE ozgemm ozgemm_bench)

# Does the FP64 emulation built into cuBLAS run on this GPU?
add_executable(bench_cublas_emulation bench/bench_cublas_emulation.cu)
target_link_libraries(bench_cublas_emulation PRIVATE ozgemm_bench CUDA::cublas)

# Ceiling of the INT8 Tensor Core instruction, without memory access.
add_executable(bench_mma_peak bench/bench_mma_peak.cu)
target_link_libraries(bench_mma_peak PRIVATE ozgemm_bench)

# CUTLASS INT8 GEMM kernels against cuBLAS, both with INT32 output.
add_executable(bench_int8_gemm bench/bench_int8_gemm.cu)
target_link_libraries(bench_int8_gemm PRIVATE
  ozgemm_bench ozgemm_cutlass CUDA::cublas)
target_include_directories(bench_int8_gemm PRIVATE src)

# Backends for one modulus: from INT8 residues to UINT8 residues of the product.
add_executable(bench_fusion bench/bench_fusion.cu)
target_link_libraries(bench_fusion PRIVATE ozgemm ozgemm_bench)
target_include_directories(bench_fusion PRIVATE src)

# Unfused products in panels that fit the cache, as a stronger opponent for fusion.
add_executable(bench_panels bench/bench_panels.cu)
target_link_libraries(bench_panels PRIVATE ozgemm ozgemm_bench)
target_include_directories(bench_panels PRIVATE src)

# Every kernel variant on many shapes, as input for tools/tune_kernels.py.
add_executable(bench_variants bench/bench_variants.cu)
target_link_libraries(bench_variants PRIVATE ozgemm ozgemm_bench)
target_include_directories(bench_variants PRIVATE src)

# Errors for inputs with more and more widely spread exponents.
add_executable(bench_accuracy bench/bench_accuracy.cu)
target_link_libraries(bench_accuracy PRIVATE ozgemm ozgemm_bench)

# This library against GEMMul8 and fp64-emu. Off by default, because it needs
# their sources and PyTorch.
option(OZGEMM_COMPARE "Build bench_compare; needs scripts/build_competitors.sh" OFF)
if(OZGEMM_COMPARE)
  include(cmake/Competitors.cmake)
endif()

# ---- Tests -------------------------------------------------------------------
enable_testing()

# Exact Python reference. It needs NumPy but no GPU: "ctest -L cpu".
add_test(NAME reference
  COMMAND ${Python3_EXECUTABLE} -m unittest discover -s tests
  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(reference PROPERTIES LABELS cpu)

# Recomputes the generated constants in C++ and compares.
add_executable(test_crt_tables tests/test_crt_tables.cpp)
target_link_libraries(test_crt_tables PRIVATE ozgemm_options ozgemm_headers)
add_test(NAME crt_tables COMMAND test_crt_tables)
set_tests_properties(crt_tables PROPERTIES LABELS cpu)

# Statistics, CSV and option parsing of the harness.
add_executable(test_bench_util tests/test_bench_util.cpp)
target_link_libraries(test_bench_util PRIVATE ozgemm_options)
target_include_directories(test_bench_util PRIVATE bench)
add_test(NAME bench_util COMMAND test_bench_util)
set_tests_properties(bench_util PROPERTIES LABELS cpu)

# Compares every stage of the library with the Python reference.
add_library(ozgemm_test_api SHARED tests/gpu/dgemm_test_api.cu)
target_link_libraries(ozgemm_test_api PRIVATE ozgemm ozgemm_options)
target_include_directories(ozgemm_test_api PRIVATE bench)  # for the error measure
add_test(NAME dgemm
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/gpu/test_dgemm.py
          $<TARGET_FILE:ozgemm_test_api>)
set_tests_properties(dgemm PROPERTIES LABELS gpu)

# The CUTLASS kernels alone, against cuBLAS and plain integer division.
add_executable(test_cutlass_gemm tests/gpu/test_cutlass_gemm.cu)
target_link_libraries(test_cutlass_gemm PRIVATE
  ozgemm ozgemm_options CUDA::cublas)
target_include_directories(test_cutlass_gemm PRIVATE src bench)
add_test(NAME cutlass_gemm COMMAND test_cutlass_gemm)
set_tests_properties(cutlass_gemm PROPERTIES LABELS gpu)

# Times kernels of known duration with the harness.
add_executable(test_bench_timing tests/test_bench_timing.cu)
target_link_libraries(test_bench_timing PRIVATE ozgemm_bench)
add_test(NAME bench_timing COMMAND test_bench_timing)
set_tests_properties(bench_timing PROPERTIES LABELS gpu)

# Proves that compiler, driver, cuBLAS and CUTLASS work together on this GPU.
add_executable(toolchain_check tools/toolchain_check.cu)
target_link_libraries(toolchain_check PRIVATE
  ozgemm_options ozgemm_headers ozgemm_cutlass CUDA::cublas)
add_test(NAME toolchain_check COMMAND toolchain_check)
# Label for tests that need a GPU, so they can be excluded on login nodes with
# "ctest -LE gpu".
set_tests_properties(toolchain_check PROPERTIES LABELS gpu)

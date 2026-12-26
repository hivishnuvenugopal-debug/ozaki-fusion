# Other Ozaki-II libraries, for bench_compare. Only used with
#   scripts/build.sh -DOZGEMM_COMPARE=ON
# after scripts/build_competitors.sh has fetched and built them.
set(OZGEMM_THIRD_PARTY ${CMAKE_SOURCE_DIR}/third_party)
set(_gemmul8  ${OZGEMM_THIRD_PARTY}/GEMMul8)
set(_fp64_emu ${OZGEMM_THIRD_PARTY}/fp64-emu)
file(GLOB _torch ${OZGEMM_THIRD_PARTY}/torch-env/lib/python3*/site-packages/torch)
foreach(_needed ${_gemmul8}/lib/libgemmul8.a ${_fp64_emu}/fp64_emu_cuda/fp64_emu.cu
                ${_torch}/lib/libtorch_cuda.so)
  if(NOT EXISTS ${_needed})
    message(FATAL_ERROR "${_needed} is missing; run scripts/build_competitors.sh")
  endif()
endforeach()

# Versions that are really on disk, printed by the benchmark.
foreach(_lib gemmul8 fp64_emu)
  execute_process(COMMAND ${GIT_EXECUTABLE} -C ${_${_lib}} rev-parse HEAD
    OUTPUT_VARIABLE _${_lib}_commit OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
endforeach()

# fp64-emu is a PyTorch extension. Its kernels are compiled here with the same
# compiler and GPU architecture as our own. The PyTorch targets are listed by
# hand, because the CMake package of PyTorch replaces the CUDA settings of the
# whole project.
add_library(fp64_emu STATIC
  ${_fp64_emu}/fp64_emu_cuda/fp64_emu.cu bench/fp64_emu_adapter.cu)
set_target_properties(fp64_emu PROPERTIES CUDA_STANDARD 20 CXX_STANDARD 20
  # PyTorch passes streams and memory between its own code and the kernels, so
  # both must use the same shared CUDA runtime.
  CUDA_RUNTIME_LIBRARY Shared)
target_compile_definitions(fp64_emu PRIVATE CUDA_KERNEL)
target_include_directories(fp64_emu PRIVATE ${_fp64_emu}/torch-ext)
target_include_directories(fp64_emu SYSTEM PRIVATE
  ${_torch}/include ${_torch}/include/torch/csrc/api/include)
target_link_libraries(fp64_emu PUBLIC CUDA::cublas
  ${_torch}/lib/libtorch.so ${_torch}/lib/libtorch_cpu.so
  ${_torch}/lib/libtorch_cuda.so ${_torch}/lib/libc10.so
  ${_torch}/lib/libc10_cuda.so)

add_executable(bench_compare bench/bench_compare.cu)
set_target_properties(bench_compare PROPERTIES CUDA_STANDARD 20 CXX_STANDARD 20
  CUDA_RUNTIME_LIBRARY Shared)
target_compile_definitions(bench_compare PRIVATE
  OZGEMM_GEMMUL8_COMMIT="${_gemmul8_commit}"
  OZGEMM_FP64_EMU_COMMIT="${_fp64_emu_commit}")
target_include_directories(bench_compare SYSTEM PRIVATE ${_gemmul8}/include)
# CUDA::cublas comes first: the loader then takes the cuBLAS of the pinned CUDA
# version, and PyTorch uses it as well instead of the copy in its own package.
# --no-as-needed keeps libtorch_cuda, which registers the GPU support of PyTorch
# when it is loaded, although no function of it is called by name.
target_link_libraries(bench_compare PRIVATE CUDA::cublas CUDA::cublasLt
  ozgemm ozgemm_bench -Wl,--no-as-needed fp64_emu -Wl,--as-needed
  ${_gemmul8}/lib/libgemmul8.a CUDA::cuda_driver CUDA::nvml)

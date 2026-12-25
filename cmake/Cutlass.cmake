# Fetch the pinned CUTLASS release (header-only use).
#
# Two values are pinned on purpose. The tag allows a shallow clone, which is
# much smaller than the full history. The commit hash is then checked, because
# a tag can be moved but a hash cannot.
#
# Compute nodes may have no internet access, so configure on a login node.
# To use an existing copy: -DFETCHCONTENT_SOURCE_DIR_CUTLASS=/path/to/cutlass
include(FetchContent)

set(OZGEMM_CUTLASS_TAG    "v4.9.0")
set(OZGEMM_CUTLASS_COMMIT "0383f97e16189dd5872503395e2f9be7dcf26c3f")

# SOURCE_SUBDIR names a directory without a CMakeLists.txt. This makes
# FetchContent download the sources but skip CUTLASS's own build, which would
# add hundreds of tests and tools we do not need.
FetchContent_Declare(cutlass
  GIT_REPOSITORY https://github.com/NVIDIA/cutlass.git
  GIT_TAG        ${OZGEMM_CUTLASS_TAG}
  GIT_SHALLOW    TRUE
  SOURCE_SUBDIR  include)
FetchContent_MakeAvailable(cutlass)

find_package(Git REQUIRED)
execute_process(
  COMMAND ${GIT_EXECUTABLE} -C ${cutlass_SOURCE_DIR} rev-parse HEAD
  OUTPUT_VARIABLE _cutlass_head
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE _cutlass_git_result)
if(NOT _cutlass_git_result EQUAL 0 OR
   NOT _cutlass_head STREQUAL OZGEMM_CUTLASS_COMMIT)
  message(FATAL_ERROR
    "CUTLASS commit mismatch: expected ${OZGEMM_CUTLASS_COMMIT}, "
    "found '${_cutlass_head}' in ${cutlass_SOURCE_DIR}")
endif()
message(STATUS "CUTLASS ${OZGEMM_CUTLASS_TAG} (${_cutlass_head})")

# SYSTEM hides warnings raised inside CUTLASS headers, so that warnings from
# our own code stay visible.
add_library(ozgemm_cutlass INTERFACE)
target_include_directories(ozgemm_cutlass SYSTEM INTERFACE
  ${cutlass_SOURCE_DIR}/include)

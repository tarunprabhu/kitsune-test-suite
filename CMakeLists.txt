cmake_minimum_required(VERSION 3.31)

# Fortran support will likely always be optional, so that will also only be
# enabled after querying the kitsune installation using the kit-config utility.
project(kitsune-test-suite
  LANGUAGES C CXX)

# Settings that are not intended to be overridden by the user.
set(CMAKE_COLOR_DIAGNOSTICS ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# The list of languages here must be kept in sync with that known to Kitsune
set(KITSUNE_TEST_LANGS "" CACHE STRING
  "A semicolon-separated list of languages to test. If this is not set, all \
the languages for which frontends have been built will be tested. The \
currently known languages are: c cxx fortran")

set(KITSUNE_SKIP_LANGS "" CACHE STRING
  "A semicolon-separated list of languages to skip")

set(KITSUNE_TEST_TAPIR_TARGETS "" CACHE STRING
  "A semicolon-separated list of tapir targets to test. If this is not set, \
all tapir targets enabled in Kitsune will be tested. Each element of this list \
must be a value that can be passed to the --tapir= option of the frontend")

set(KITSUNE_SKIP_TAPIR_TARGETS "" CACHE STRING
  "A semicolon-separated list of tapir targets to skip. Each element of this \
list must be a value that can be passed to the --tapir= option of the frontend")

set(KITSUNE_FLAGS_EXTRA "" CACHE STRING
  "Additional options to pass to all Kitsune frontends")

set(KITSUNE_C_FLAGS_EXTRA "" CACHE STRING
  "Additional options to pass to Kitsune's C frontend")

set(KITSUNE_CXX_FLAGS_EXTRA "" CACHE STRING
  "Additional options to pass to Kitsune's C++ frontend")

set(KITSUNE_Fortran_FLAGS_EXTRA "" CACHE STRING
  "Additional options to pass to Kitsune's Fortran frontend")

set(KITSUNE_LINKER_FLAGS_EXTRA "" CACHE STRING
  "Additional options to pass to the linker when building executables")

set(LIT_FLAGS "-s" CACHE STRING
  "Options to pass to lit during testing")

option(KITSUNE_TEST_KOKKOS_MODE
  "Check Kitsune's -fkokkos-mode if it has been enabled"
  ON)

# We require FileCheck for some tests. We cannot rely on it being in the same
# directory as the lit executable because a vanilla lit might have been found.
# While this is sufficient to run the tests, there is no guarantee that
# FileCheck will be found next to it as a result.
if (NOT FILECHECK)
  find_program(FILECHECK REQUIRED NAMES FileCheck)
endif ()

if (NOT LIT)
  find_program(LIT REQUIRED NAMES llvm-lit lit)
endif ()

# This will be built when the entire test suite is built
set(FPCMP "${CMAKE_BINARY_DIR}/tools/fpcmp")

# The frontends to test
set(TEST_C OFF)
set(TEST_CXX OFF)
set(TEST_Fortran OFF)

# The special modes to test
set(TEST_KOKKOS_MODE OFF)

# We always use -ffp-contract=off because we want to minimize the number of
# (inevitable) floating point differences between the serial reference output
# and the output of parallel execution. If an -ffp-contract option is set in
# KITSUNE_<LANG>_FLAGS_EXTRA, that will override this.
set(KITSUNE_C_FLAGS_DEFAULT "-ffp-contract=off")
set(KITSUNE_CXX_FLAGS_DEFAULT "-ffp-contract=off")
set(KITSUNE_Fortran_FLAGS_DEFAULT "-ffp-contract=off")

# The compiler options to use with the various frontends. These will be a
# combination of any default options required by Kitsune, those required to
# build the tests for the given configuration (Debug, Release etc.) and any
# extra options specified by the user.
set(KITSUNE_C_FLAGS "")
set(KITSUNE_CXX_FLAGS "")
set(KITSUNE_Fortran_FLAGS "")

# There are several known issues with Kitsune:
#
#   - Some tapir targets require optimizations to be enabled in order to work
#     correctly.
#
#   - Some tapir targets do not support debug symbols.
#
# These will eventually get fixed, but for now, we need to work around them.
# We do this by requiring that this test suite be built in Release mode. In
# principle, we should also check that the CMAKE_${LANG}_FLAGS do not contain
# -g and do contain -On (n > 0), but we take the quick route for now.
if (NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Release")
endif ()
if (NOT CMAKE_BUILD_TYPE STREQUAL "Release")
  message(FATAL_ERROR "Kitsune test suite must be built with CMAKE_BUILD_TYPE=Release")
endif ()
string(TOUPPER "${CMAKE_BUILD_TYPE}" BUILD_CONFIG)

# Grep is needed to check if a test passed or failed. The other utilities are
# needed to determine the unique GPU on the machine. These should be present on
# platforms that we care about, but just in case, make sure that we find them.
find_program(GREP grep REQUIRED)
find_program(SORT sort REQUIRED)
find_program(UNIQ uniq REQUIRED)

# If the compilers are proper Kitsune frontends (which are the only ones that
# should be used with this test suite), the kit-config utility should be present
# in the same directory.
get_filename_component(COMPILER_BINDIR ${CMAKE_CXX_COMPILER} DIRECTORY)
find_program(KIT_CONFIG kit-config REQUIRED
  PATHS ${COMPILER_BINDIR}
  NO_DEFAULT_PATH)

message(STATUS "Kitsune configuration tool: ${KIT_CONFIG}")

# Check that ${CMAKE_C_COMPILER} is the same as the C frontend returned by
# kit-config
execute_process(COMMAND "${KIT_CONFIG}" --c-frontend
  OUTPUT_VARIABLE KITCC
  OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)
if (KITCC STREQUAL "")
  set(TEST_C OFF)
elseif (NOT KITCC STREQUAL CMAKE_C_COMPILER)
  message(FATAL_ERROR "C compiler is not Kitsune [${CMAKE_C_COMPILER}]")
elseif (NOT KITSUNE_TEST_LANGS STREQUAL "")
  if (NOT "c" IN_LIST KITSUNE_TEST_LANGS)
    set(TEST_C OFF)
  endif ()
elseif ("c" IN_LIST KITSUNE_SKIP_LANGS)
  set(TEST_C OFF)
else ()
  set(TEST_C ON)
  set(KITSUNE_C_FLAGS
    ${CMAKE_C_FLAGS}
    ${CMAKE_C_FLAGS_${BUILD_CONFIG}}
    ${KITSUNE_C_FLAGS_DEFAULT}
    ${KITSUNE_FLAGS_EXTRA}
    ${KITSUNE_C_FLAGS_EXTRA})
  string(STRIP "${KITSUNE_C_FLAGS}" KITSUNE_C_FLAGS)
  string(REPLACE " " ";" KITSUNE_C_FLAGS "${KITSUNE_C_FLAGS}")
  message(STATUS "C compiler options: ${KITSUNE_C_FLAGS}")
endif ()

# Check that ${CMAKE_CXX_COMPILER} is the same as the C++ frontend returned by
# kit-config
execute_process(COMMAND "${KIT_CONFIG}" --cxx-frontend
  OUTPUT_VARIABLE KITXX
  OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)
if (KITXX STREQUAL "")
  set(TEST_CXX OFF)
elseif (NOT KITXX STREQUAL CMAKE_CXX_COMPILER)
  message(FATAL_ERROR "C++ compiler is not Kitsune [${CMAKE_CXX_COMPILER}]")
elseif (NOT KITSUNE_TEST_LANGS STREQUAL "")
  if (NOT "cxx" IN_LIST KITSUNE_TEST_LANGS)
    set(TEST_CXX OFF)
  endif ()
elseif ("cxx" IN_LIST KITSUNE_SKIP_LANGS)
  set(TEST_CXX OFF)
else ()
  set(TEST_CXX ON)
  set(KITSUNE_CXX_FLAGS
    ${CMAKE_CXX_FLAGS}
    ${CMAKE_CXX_FLAGS_${BUILD_CONFIG}}
    ${KITSUNE_CXX_FLAGS_DEFAULT}
    ${KITSUNE_FLAGS_EXTRA}
    ${KITSUNE_CXX_FLAGS_EXTRA})
  string(STRIP "${KITSUNE_CXX_FLAGS}" KITSUNE_CXX_FLAGS)
  string(REPLACE " " ";" KITSUNE_CXX_FLAGS "${KITSUNE_CXX_FLAGS}")
  message(STATUS "C++ compiler options: ${KITSUNE_CXX_FLAGS}")
endif ()

set(KITSUNE_LINKER_FLAGS
  ${CMAKE_EXE_LINKER_FLAGS}
  ${KITSUNE_LINKER_FLAGS_DEFAULT}
  ${KITSUNE_LINKER_FLAGS_EXTRA})
string(STRIP "${KITSUNE_LINKER_FLAGS}" KITSUNE_LINKER_FLAGS)
string(REPLACE " " ";" KITSUNE_LINKER_FLAGS "${KITSUNE_LINKER_FLAGS}")
message(STATUS "Linker options: ${KITSUNE_LINKER_FLAGS}")

# Check that ${CMAKE_Fortran_COMPILER} is the same as the Fortran frontend
# returned by kit-config
execute_process(COMMAND "${KIT_CONFIG}" --fortran-frontend
  OUTPUT_VARIABLE KITFC
  OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)
if (KITFC STREQUAL "")
  set(TEST_Fortran OFF)
elseif (NOT KITFC STREQUAL CMAKE_Fortran_COMPILER)
  message(FATAL_ERROR "Fortran compiler is not Kitsune [${CMAKE_Fortran_COMPILER}]")
elseif (NOT KITSUNE_TEST_LANGS STREQUAL "")
  if (NOT "fortran" IN_LIST KITSUNE_TEST_LANGS)
    set(TEST_Fortran OFF)
  endif ()
elseif ("fortran" IN_LIST KITSUNE_SKIP_LANGS)
  set(TEST_Fortran OFF)
else ()
  set(TEST_Fortran ON)
  # The Fortran language may not have been enabled if TEST_SUITE_FORTRAN was not
  # set.
  enable_language(Fortran)
  set(KITSUNE_Fortran_FLAGS
    ${CMAKE_Fortran_FLAGS}
    ${CMAKE_Fortran_FLAGS_${BUILD_CONFIG}}
    ${KITSUNE_Fortran_FLAGS_DEFAULT}
    ${KITSUNE_FLAGS_EXTRA}
    ${KITSUNE_Fortran_FLAGS_EXTRA})
  string(STRIP "${KITSUNE_Fortran_FLAGS}" KITSUNE_Fortran_FLAGS)
  string(REPLACE " " ";" KITSUNE_Fortran_FLAGS "${KITSUNE_Fortran_FLAGS}")
  message(STATUS "Fortran compiler options: ${KITSUNE_Fortran_FLAGS}")
endif ()

# Sanity check the inputs to KITSUNE_TEST_LANGS and KITSUNE_SKIP_LANGS
execute_process(COMMAND "${KIT_CONFIG}" --known-langs
  OUTPUT_VARIABLE KNOWN_LANGS_STR
  OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)
string(REPLACE " " ";" KNOWN_LANGS "${KNOWN_LANGS_STR}")

foreach (LANG ${KITSUNE_TEST_LANGS})
  if (NOT LANG IN_LIST KNOWN_LANGS)
    message(FATAL_ERROR "Unsupported language: ${LANG}")
  endif ()
endforeach ()

foreach (LANG ${KITSUNE_SKIP_LANGS})
  if (NOT LANG IN_LIST KNOWN_LANGS)
    message(FATAL_ERROR "Unknown language: ${LANG}")
  endif ()
endforeach ()

# Sanity check the inputs to KITSUNE_TEST_TAPIR_TARGETS and
# KITSUNE_SKIP_TAPIR_TARGETS
execute_process(COMMAND "${KIT_CONFIG}" --known-tapir-targets
  OUTPUT_VARIABLE KNOWN_TAPIR_TARGETS_STR
  OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)
string(REPLACE " " ";" KNOWN_TAPIR_TARGETS "${KNOWN_TAPIR_TARGETS_STR}")

# For every known tapir target TT create a variable named TEST_<TT>_TARGET.
# Set this to OFF. If the target has been enabled, it will be set to ON.
foreach (TT ${KNOWN_TAPIR_TARGETS})
  set("TEST_${TT}_TARGET" OFF)
endforeach()

foreach (TT ${KITSUNE_TEST_TAPIR_TARGETS})
  if (NOT ${TT} IN_LIST KNOWN_TAPIR_TARGETS)
    message(FATAL_ERROR "Unknown tapir target: ${TT}")
  endif ()
endforeach ()

foreach (TT ${KITSUNE_SKIP_TAPIR_TARGETS})
  if (NOT ${TT} IN_LIST KNOWN_TAPIR_TARGETS)
    message(FATAL_ERROR "Unknown tapir target: ${TT}")
  endif ()
endforeach ()

execute_process(COMMAND "${KIT_CONFIG}" --tapir-targets
  OUTPUT_VARIABLE TAPIR_TARGETS_STR
  OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)

string(REPLACE " " ";" ENABLED_TAPIR_TARGETS "${TAPIR_TARGETS_STR}")
string(REPLACE " " ";" SKIP_TAPIR_TARGETS "${KITSUNE_SKIP_TAPIR_TARGETS}")

# If an explicit list of tapir targets to test has not been provided, test all
# the enabled tapir targets. Otherwise, test the explicit list. All tapir
# targets that were explicitly specified must have been enabled.
if (KITSUNE_TEST_TAPIR_TARGETS STREQUAL "")
  set(TEST_TAPIR_TARGETS "${ENABLED_TAPIR_TARGETS}")
else ()
  string(REPLACE " " ";" TEST_TAPIR_TARGETS "${KITSUNE_TEST_TAPIR_TARGETS}")
  foreach (TT ${TEST_TAPIR_TARGETS})
    if (NOT TT IN_LIST ENABLED_TAPIR_TARGETS)
      message(FATAL_ERROR "'${TT}' has not been enabled")
    endif ()
  endforeach ()
endif ()

# Filter out any tapir targets to skip.
foreach (TT ${SKIP_TAPIR_TARGETS})
  message(STATUS "Skipping tapir target: ${TT}")
  list(REMOVE_ITEM TEST_TAPIR_TARGETS ${TT})
endforeach ()

# If any tapir targets need special handling, do it here, otherwise, just set
# the corresponding TEST_${TT}_TARGET variable to ON.
foreach (TT ${TEST_TAPIR_TARGETS})
  if (TT STREQUAL "cuda")
    # If the cuda target has been built, but the device on which this is run
    # does not have an NVIDIA GPU, skip the cuda target.
    #
    # nvptx-arch is guaranteed to be built when Kitsune is built, so use that
    # to determine if an NVIDIA GPU is present.
    find_program(NVPTX_ARCH nvptx-arch REQUIRED
      PATHS ${COMPILER_BINDIR}
      NO_DEFAULT_PATH)

    execute_process(COMMAND "${NVPTX_ARCH}"
      COMMAND ${SORT}
      COMMAND ${UNIQ}
      OUTPUT_VARIABLE NVPTX_ARCHS
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET)
    string(REPLACE "\n" ";" NVPTX_ARCHS "${NVPTX_ARCHS}")
    list(LENGTH NVPTX_ARCHS NUM_NVIDIA_GPUS)

    if (NUM_NVIDIA_GPUS EQUAL 1)
      list(GET NVPTX_ARCHS 0 NVIDIA_ARCH)
      message(STATUS "NVIDIA GPU found: ${NVIDIA_ARCH}")
      message(STATUS "Testing tapir target: cuda")
      set(TEST_cuda_TARGET ON)
    elseif (NUM_NVIDIA_GPUS EQUAL 0)
      message(WARNING "No NVIDIA GPU's found! Skipping tapir target: cuda")
      set(TEST_cuda_TARGET OFF)
    else ()
      message(WARNING "NVIDIA GPU's with different architectures found: \
'${NVPTX_ARCHS}'! Skipping tapir target: cuda")
      set(TEST_cuda_TARGET OFF)
    endif ()
  elseif (TT STREQUAL "hip")
    # If the cuda target has been built, but the device on which this is run
    # does not have an AMD GPU, skip the hip target.
    #
    # amdgpu-arch is guaranteed to be built when Kitsune is built, so use that
    # to determine if an AMD GPU is present.
    find_program(AMDGPU_ARCH amdgpu-arch REQUIRED
      PATHS ${COMPILER_BINDIR}
      NO_DEFAULT_PATH)

    execute_process(COMMAND "${AMDGPU_ARCH}"
      COMMAND ${SORT}
      COMMAND ${UNIQ}
      OUTPUT_VARIABLE AMDGPU_ARCHS
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET)
    string(REPLACE "\n" ";" AMDGPU_ARCHS "${AMDGPU_ARCHS}")
    list(LENGTH AMDGPU_ARCHS NUM_AMD_GPUS)

    if (NUM_AMD_GPUS EQUAL 1)
      list(GET AMDGPU_ARCHS 0 AMD_ARCH)
      message(STATUS "AMD GPU found: ${AMD_ARCH}")
      message(STATUS "Testing tapir target: hip")
      set(TEST_hip_TARGET ON)
    elseif (NUM_AMD_GPUS EQUAL 0)
      message(WARNING "No AMD GPU's found! Skipping tapir target: hip")
      set(TEST_hip_TARGET OFF)
    else ()
      message(WARNING "AMD GPU's with different architectures found: \
'${AMDGPU_ARCHS}'! Skipping tapir target: hip")
      set(TEST_hip_TARGET OFF)
    endif ()
  elseif (TT IN_LIST KNOWN_TAPIR_TARGETS)
    set("TEST_${TT}_TARGET" ON)
    message(STATUS "Testing tapir target: ${TT}")
  else ()
    message(FATAL_ERROR "Unknown tapir target: ${tapir_target}")
  endif ()
endforeach ()

# Testing Kitsune's -fkokkos mode
execute_process(COMMAND "${KIT_CONFIG}" --kokkos
  OUTPUT_VARIABLE KOKKOS_MODE_STR
  OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)

# If Kokkos mode has not been enabled in Kitsune, don't test Kokkos at all.
if (KOKKOS_MODE_STR STREQUAL "ON" AND KITSUNE_TEST_KOKKOS_MODE)
  set(TEST_KOKKOS_MODE ON)
else ()
  set(TEST_KOKKOS_MODE OFF)
endif ()

# At this point, the compiler has been validated, so we know that we can find
# AddLLVM.cmake in a path relative to the compiler.
list(APPEND CMAKE_MODULE_PATH "${COMPILER_BINDIR}/../lib/cmake/llvm")
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake/modules")

add_subdirectory(tools)
add_subdirectory(apps)
add_subdirectory(core)
add_subdirectory(suites)

configure_file(lit.site.cfg.py.in lit.site.cfg.py @ONLY)

get_property(TARGETS GLOBAL PROPERTY TARGETS)
add_custom_target(check
  COMMAND ${LIT} ${LIT_FLAGS} ${CMAKE_BINARY_DIR}
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${TARGETS} fpcmp
  USES_TERMINAL
)

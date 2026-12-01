##===- KitsuneTestSuite.cmake ---------------------------------------------===##
#
# Defines utility functions and constants that are used to register tests.
#
##===----------------------------------------------------------------------===##

# The default epsilon to use when comparing floating-point values. This should
# be smaller when comparing double-precision floating-point values, but there is
# no way to know which one to use in cmake.
set(DEFAULT_EPSILON 0.000001)

# Add all subdirectories of ${CMAKE_CURRENT_SOURCE_DIR}. In addition, if
# a subdirectory <dir> is added, and it contains a lit.local.cfg file, that file
# will be copied to ${CMAKE_CURRENT_BINARY_DIR}/<dir>.
#
# ARGUMENTS
#
#   <none>
#
# MULTI-VALUE KEYWORD ARGUMENTS
#
#   EXCLUDE    A list of directory names to exclude
#
function (add_subdirectories)
  cmake_parse_arguments(KIT "" "" "EXCLUDE" ${ARGN})

  # If a new directory is added, cmake may need to be re-run before it is
  # picked up. This is not ideal, but it does make the test suite easier to use.
  file(GLOB DIRS LIST_DIRECTORIES ON CONFIGURE_DEPENDS *)

  foreach (DIR IN LISTS DIRS)
    if (IS_DIRECTORY "${DIR}")
      get_filename_component(DIRNAME "${DIR}" NAME)
      if (NOT "${DIRNAME}" IN_LIST KIT_EXCLUDE)
        add_subdirectory("${DIR}")

        set(LIT_LOCAL_CFG "${DIR}/lit.local.cfg")
        if (EXISTS "${LIT_LOCAL_CFG}")
          file(COPY "${LIT_LOCAL_CFG}"
            DESTINATION "${CMAKE_CURRENT_BINARY_DIR}/${DIRNAME}")
        endif ()
      endif ()
    endif ()
  endforeach ()
endfunction ()

# Get the language of the source file SOURCE. LANG is an out parameter into
# which the language will be written. The returned language will be one of the
# following:
#
#     c          C source with Kitsune-specific extensions
#     cxx        C++ source with Kitsune-specific extensions
#     fortran    Fortran source
#     kokkos     C++ source that uses Kokkos
#
function (source_language SOURCE LANG)
  if ("${SOURCE}" MATCHES ".+[.]c$")
    set(LANG "c" PARENT_SCOPE)
  elseif ("${SOURCE}" MATCHES ".+[.]kokkos[.]cpp$" OR
      "${SOURCE}" MATCHES ".+[.]kokkos[.]cc$" OR
      "${SOURCE}" MATCHES ".+[.]kokkos[.]cxx$")
    set(LANG "kokkos" PARENT_SCOPE)
  elseif ("${SOURCE}" MATCHES ".+[.]cpp$" OR
      "${SOURCE}" MATCHES ".+[.]cc$" OR
      "${SOURCE}" MATCHES ".+[.]cxx$")
    set(LANG "cxx" PARENT_SCOPE)
  elseif ("${SOURCE}" MATCHES ".+[.][Ff]$" OR
      "${SOURCE}" MATCHES ".+[.][Ff][Pp][Pp]$" OR
      "${SOURCE}" MATCHES ".+[.][Ff]90$" OR
      "${SOURCE}" MATCHES ".+[.][Ff]95$" OR
      "${SOURCE}" MATCHES ".+[.][Ff]03$" OR
      "${SOURCE}" MATCHES ".+[.][Ff]08$" OR
      "${SOURCE}" MATCHES ".+[.][Ff]18$")
    set(LANG "fortran" PARENT_SCOPE)
  else ()
    message(FATAL_ERROR "Cannot determine source language for '${SOURCE}'")
  endif ()

endfunction ()

# This creates a symlink to the files which are all assumed to be in the current
# source directory. Generally, we should be copying these into the build
# directory so the build directory does not depend on the source directory. This
# is more efficient though, and is sufficient for our current use cases, so we
# leave it as is.
function (setup_data DATA)
  # These should really be a POST_BUILD command for some target. Depending on
  # the tapir targets being tested, there could be multiple tapir targets that
  # correspond to a test. Although Kitsune guarantees that certain tapir targets
  # are always built, there is no guarantee that those tapir targets will
  # actually be tested. Until we ever change that, it is just easier to just
  # create the symlink at configure-time.
  foreach (FILE ${DATA})
    file(CREATE_LINK
      ${CMAKE_CURRENT_SOURCE_DIR}/${FILE}
      ${CMAKE_CURRENT_BINARY_DIR}/${FILE}
      SYMBOLIC)
  endforeach ()
endfunction()

# Register the target as a test.
#
#     TARGET     The cmake target
#
#     TT         The tapir target. A value of "none" is a special case. It will
#                be treated as "not to be built with any tapir target"
#
# GLOBAL VARIABLES
#
#     CMDARGS    A list of command line arguments to be passed when running the
#                test
#
#     EPSILON    The epsilon to use when comparing floating-point values
#
#     REFOUT     The name of a file containing the reference output. This may be
#                an empty string
#
#     REFKIND    The kind of the reference output. This must be one one of
#                the following:
#
#                    FILECHECK: The file contains FileCheck directives. The test
#                    output is compared with the reference output using LLVM's
#                    FileCheck utility
#
#                    FP: The file contains floating point data. The test output
#                    is compared with the reference output using the fpcmp tool
#
#     TEST_INCS  A list of include directories required by the target
#
#     TEST_LIBS  A list of libraries that must be linked into the target
#
#     VARS       A list of environment variables where each element of the list
#                is of the form <name>=<value>s
#
function (register_test TARGET TT)
  add_executable(${TARGET})
  add_dependencies(${TARGET} fpcmp)

  # Appending to the global targets allows us to set dependencies on the main
  # check target
  set_property(GLOBAL APPEND PROPERTY TARGETS "${TARGET}")

  # This allows creating dependencies for per-target check targets
  set_property(DIRECTORY APPEND PROPERTY TARGETS "${TARGET}")

  # Adding the target to the parent is particularly useful when creating a
  # check target for a suite.
  cmake_path(GET CMAKE_CURRENT_BINARY_DIR PARENT_PATH PARENT_BINARY_DIR)
  set_property(DIRECTORY "${PARENT_BINARY_DIR}" APPEND PROPERTY TARGETS "${TARGET}")

  if (TT STREQUAL "pthreads")
    # This is a temporary workaround because the overheads of the pthreads tapir
    # target are large.
    list(APPEND VARS "KIT_NUM_THREADS=4")
  endif ()

  # If an epsilon value is not provided, use a suitable default.
  if (NOT EPSILON)
    set(EPSILON ${DEFAULT_EPSILON})
  endif()

  set(TESTSCRIPT)
  set(EXEFILE "%S/${TARGET}")
  set(WORKDIR "%S/Output")
  set(OUTFILE "${WORKDIR}/${TARGET}.out")
  string(APPEND TESTSCRIPT "RUN: cd ${WORKDIR}\n")

  list(JOIN CMDARGS " " CMDARGS)
  list(JOIN VARS " " VARS)

  if (VARS)
    string(APPEND TESTSCRIPT "RUN: env ${VARS} ${EXEFILE} ${CMDARGS}")
  else ()
    string(APPEND TESTSCRIPT "RUN: ${EXEFILE} ${CMDARGS}")
  endif ()
  if (REFOUT)
    if (REFKIND STREQUAL "FILECHECK")
      string(TOUPPER "${TT}" TTUPPER)
      string(APPEND TESTSCRIPT
        "2>&1 | ${FILECHECK} --check-prefixes=${TTUPPER} %S/${REFOUT}")
    elseif (REFKIND STREQUAL "FP")
      string(APPEND TESTSCRIPT " > ${OUTFILE} 2>&1\n")
      string(APPEND TESTSCRIPT
        "RUN: %b/fpcmp -r ${EPSILON} ${OUTFILE} %S/${REFOUT}\n")
    else ()
      message(FATAL_ERROR "Unknown REFKIND: ${REFKIND}")
    endif ()
  else ()
    string(APPEND TESTSCRIPT "\n")
  endif ()

  set(TESTFILE "${CMAKE_CURRENT_BINARY_DIR}/${TARGET}.test")
  file(GENERATE OUTPUT "${TESTFILE}" CONTENT "${TESTSCRIPT}")

  # The include directory in Kitsune/ contains headers for timings and, perhaps,
  # other things. The timing is only really needed for the benchmarks, but we
  # might as well tell the compiler to always look in that directory. It is
  # unlikely that anything there will collide with something that is used by the
  # tests.
  target_include_directories(${TARGET} PUBLIC
    ${CMAKE_SOURCE_DIR}/include)

  if (TEST_INCS)
    target_include_directories(${TARGET} BEFORE PUBLIC ${TEST_INCS})
  endif ()

  if (TEST_LIBS)
    target_link_libraries(${TARGET} PUBLIC ${TEST_LIBS})
  endif ()

  if (NOT "${TT}" STREQUAL "none")
    set(TTOPTS "--tapir=${TT}")

    # CMake invokes the compiler when linking. We need to set the tapir flags on
    # the link options, to ensure that the runtime libraries required by the
    # tapir targets are linked correctly.
    target_compile_options(${TARGET} BEFORE PUBLIC "${TTOPTS}")
    target_link_options(${TARGET} BEFORE PUBLIC
      "${TTOPTS}" "${KITSUNE_LINKER_FLAGS}")
  endif ()
endfunction ()

# Setup a single-source test for the given tapir target.
#
#     SOURCE     The absolute path to the source file
#
#     LANG       The source language
#
#     TT         The tapir target. A value of "none" is a special case. It will
#                be treated as "not to be built with any tapir target"
#
function (kit_singlesource_test SOURCE LANG TT)
  get_filename_component(BASE "${SOURCE}" NAME_WE)
  set(TARGET "${BASE}-${LANG}-${TT}")

  register_test("${TARGET}" "${TT}")

  # The target will have been created in register_test, but without any sources.
  target_sources(${TARGET} PUBLIC ${SOURCE})

  # If this is a target that is compiled with --tapir=, set the additional
  # flags that were provided at configure time.
  if (LANG STREQUAL "c")
    target_compile_options(${TARGET} PUBLIC "${KITSUNE_C_FLAGS}")
  elseif (LANG STREQUAL "cxx")
    target_compile_options(${TARGET} PUBLIC ${KITSUNE_CXX_FLAGS})
  elseif (LANG STREQUAL "fortran")
    target_compile_options(${TARGET} PUBLIC "${KITSUNE_Fortran_FLAGS}")
  elseif (LANG STREQUAL "kokkos")
    target_compile_options(${TARGET} PUBLIC ${KITSUNE_CXX_FLAGS})
    target_compile_options(${TARGET} BEFORE PUBLIC -fkokkos -fkokkos-no-init)

    # cmake uses the compiler when linking. We need to provide -fkokkos as a
    # linker option to ensure that Kitsune correctly links the Kokkos libraries.
    target_link_options(${TARGET} BEFORE PUBLIC -fkokkos)
  endif ()
endfunction()

# Add tests for all tapir targets being tested. This should not be used by
# consumers. They should call kitsune_singlesource() instead.
#
# ARGUMENTS
#
#     SOURCE     The absolute path to the source file
#
#     LANG       The source language
#
# MULTI-VALUE KEYWORD ARGUMENTS
#
#     EXCLUDE    The list of tapir targets to exclude i.e. the test(s) will not
#                be compiled with the tapir targets in the list
#
#     ONLY       The list of tapir targets used to compile the test(s). If a
#                tapir target is in the list but has not been enabled, it will
#                be ignored
#
function(kit_singlesource_all_targets SOURCE LANG)
  cmake_parse_arguments(KIT "" "" "EXCLUDE;ONLY" ${ARGN})

  if (KIT_ONLY)
    foreach (TT ${KIT_ONLY})
      if (TEST_${TT}_TARGET)
        kit_singlesource_test(${SOURCE} ${LANG} ${TT})
      endif ()
    endforeach ()
  else ()
    # We skip the custom tapir target because we do not have a "default" custom
    # tapir target to test with. At some point, it may be good to have one so
    # we can be sure that it works end-to-end. For now, we have to rely on the
    # core tests to test enough that we can be reasonably certain that it works.
    foreach (TT ${TEST_TAPIR_TARGETS})
      if (TEST_${TT}_TARGET AND
          NOT "${TT}" STREQUAL "custom" AND
          NOT "${TT}" IN_LIST KIT_EXCLUDE)
        kit_singlesource_test(${SOURCE} ${LANG} ${TT})
      endif ()
    endforeach ()
  endif ()
endfunction()

# Configure the current directory as a single-source directory - i.e. every
# C/C++/Fortran file is treated as its own test. Depending on the source
# language of the file, it may be compiled with all tapir targets that have been
# enabled. The EXCLUDE and ONLY keyword arguments can be used to control which
# tapir targets are used to compile the tests.
#
# ARGUMENTS
#
#     <none>
#
# MULTI-VALUE KEYWORD ARGUMENTS
#
#     EXCLUDE    The list of tapir targets to exclude i.e. the test(s) will not
#                be compiled with the tapir targets in the list
#
#     ONLY       The list of tapir targets used to compile the test(s). If a
#                tapir target is in the list but has not been enabled, it will
#                be ignored
#
# GLOBAL VARIABLES
#
#     DATA       A list of files containing data that will be used by the
#                test(s). These will be copied to the build directory
#
function(kitsune_singlesource)
  cmake_parse_arguments(KIT "" "" "EXCLUDE;ONLY" ${ARGN})

  if (KIT_EXCLUDE AND KIT_ONLY)
    message(FATAL_ERROR "Only one of EXCLUDE and ONLY may be provided to kitsune_singlesource()")
  endif ()

  file(GLOB SOURCES
    *.c
    *.cpp *.cc *.cxx
    *.f *.F *.f90 *.F90 *.f03 *.F03 *.f08 *.F08 *.fpp *.FPP, *.f18, *.F18)
  foreach(SOURCE ${SOURCES})
    set(LANG)
    source_language("${SOURCE}" LANG)
    if (LANG STREQUAL "c")
      if (TEST_C)
        kit_singlesource_all_targets(${SOURCE} ${LANG}
          EXCLUDE "${KIT_EXCLUDE}"
          ONLY "${KIT_ONLY}")
      endif ()
    elseif (LANG STREQUAL "kokkos")
      if (TEST_KOKKOS_MODE)
        kit_singlesource_all_targets(${SOURCE} ${LANG}
          EXCLUDE "${KIT_EXCLUDE}"
          ONLY "${KIT_ONLY}")
      endif ()
    elseif (LANG STREQUAL "cxx")
      if (TEST_CXX)
        kit_singlesource_all_targets(${SOURCE} ${LANG}
          EXCLUDE "${KIT_EXCLUDE}"
          ONLY "${KIT_ONLY}")
      endif ()
    elseif (LANG STREQUAL "fortran")
      # Fortran is not yet supported. Complain loudly so we know to change this
      # and take a closer look at everything when Fortran is supported.
      message(FATAL_ERROR "Kitsune does not yet support Fortran: ${SOURCE}")
      if (TEST_Fortran)
        kit_singlesource_all_targets(${SOURCE} ${LANG}
          EXCLUDE "${KIT_EXCLUDE}"
          ONLY "${KIT_ONLY}")
      endif ()
    else ()
      message(FATAL_ERROR "Undetermined source language for '${SOURCE}'")
    endif ()
  endforeach()

  # If any input files are required, set them up.
  setup_data("${DATA}")
  setup_data("${REFOUT}")
endfunction()

# Create a target with the given name. This should never be called directly. It
# is only intended to be used by kitsune_multisource(). This will add the
# tapir target flag to the compile and link options of the created target. If
# the KOKKOS option argument is provided, it will also add the correct kokkos
# flags to the target.
#
# ARGUMENTS
#
#     BASE       The base name of the target
#
#     TYPE       Must be one of "EXECUTABLE", "SHARED", or "STATIC"
#
#     TT         The tapir target. This must be a valid value for the --tapir
#                option
#
#     KOKKOS     If ON, kokkos mode should be enabled on the target
#
# RETURN
#
#     OUT        The list to which to append the target that was created
#
function(make_target BASE TYPE TT KOKKOS OUT)
  cmake_parse_arguments(KIT "" "" "" ${ARGN})

  set(TARGET)
  if (${KOKKOS})
    set(TARGET "${BASE}-kitkokkos-${TT}")
  else ()
    set(TARGET "${BASE}-kitlang-${TT}")
  endif ()

  if ("${TYPE}" STREQUAL "EXECUTABLE")
    # The executable target will be created by register_test().
    register_test(${TARGET} ${TT})
  elseif ("${TYPE}" STREQUAL "SHARED")
    add_library(${TARGET} SHARED)
  elseif ("${TYPE}" STREQUAL "STATIC")
    add_library(${TARGET} STATIC)
  endif ()

  target_include_directories(${TARGET} PUBLIC
    ${CMAKE_SOURCE_DIR}/include)

  set(TTOPTS "--tapir=${TT}")
  target_compile_options(${TARGET} BEFORE PUBLIC
    -flto ${TTOPTS})
  target_link_options(${TARGET} PUBLIC
    -flto ${TTOPTS} ${KITSUNE_LINKER_FLAGS})

  if (${KOKKOS})
    target_compile_options(${TARGET} BEFORE PUBLIC -fkokkos -fkokkos-no-init)
    target_link_options(${TARGET} BEFORE PUBLIC -fkokkkos)
  endif ()

  set(${OUT} ${TARGET} PARENT_SCOPE)
endfunction ()

# Setup executables for a multi-source test. Unlike the single-source tests, we
# will never try to be clever and determine exactly how to build such tests.
# They could be arbitrarily complex (since we could potentially dump a sizable
# application there). Instead, we expect the CMakeLists.txt file for the test to
# do most of the work.
#
# This function will take a base name and using that, create a cmake target for
# each tapir target being tested. The type of the cmake target must be provided
# and should be one of EXECUTABLE, STATIC or SHARED. The first of these creates
# and executable target while the remaining create a static and shared library
# respectively. This function will add some standard compiler and linker options
# to the target. The calling CMakeLists.txt is free to add additional options,
# as long as they don't conflict with those added here. This is unlikely to ever
# happen in practice.
#
# A list of these targets will be returned.
#
# It is expected that the CMakeLists.txt file for the multi-source test will
# loop over the returned targets. This is not ideal since the loop will be
# repeated in each multi-source test, but it'll have to do for now.
#
# ARGUMENTS
#
#     BASE       The base name of the target to be created
#
# OPTION ARGUMENTS
#
#     <type>     Exactly one of EXECUTABLE, SHARED, or STATIC is required
#
#     KOKKOS     If provided, indicates that the multi-source test contains
#                Kokkos constructs that should be processed with Kitsune's
#                Kokkos-mode (if enabled)
#
# MULTI-VALUE KEYWORD ARGUMENTS
#
#     EXCLUDE    The list of tapir targets to exclude i.e. the test(s) will not
#                be compiled with the tapir targets in the list
#
#     ONLY       The list of tapir targets used to compile the test(s). If a
#                tapir target is in the list but has not been enabled, it will
#                be ignored
#
# GLOBAL VARIABLES
#
#     DATA       A list of file names containing data that will be used by the
#                test. These are assumed to be present in the source directory.
#                Paths relative to the source directory are allowed, but not
#                recommended. A symlink to these files will be created in the
#                current binary directory
#
# RETURN
#
#     OUT        The list of targets that were created
#
function (kitsune_multisource BASE OUT)
  cmake_parse_arguments(KIT
    "EXECUTABLE;SHARED;STATIC;KOKKOS"
    ""
    "EXCLUDE;ONLY"
    ${ARGN})

  if (KIT_EXCLUDE AND KIT_ONLY)
    message(FATAL_ERROR "Only one of EXCLUDE and ONLY may be provided to kitsune_multisource()")
  endif ()

  if ((KIT_EXECUTABLE AND (KIT_SHARED OR KIT_STATIC))
      OR (KIT_SHARED AND (KIT_EXECUTABLE OR KIT_STATIC))
      OR (KIT_STATIC AND (KIT_EXECUTABLE OR KIT_SHARED)))
    message(FATAL_ERROR "Exactly one of EXECUTABLE, STATIC, or SHARED must be provided to kitsune_multisource()")
  endif ()

  set(TYPE)
  if (KIT_EXECUTABLE)
    set(TYPE "EXECUTABLE")
  elseif (KIT_SHARED)
    set(TYPE "SHARED")
  elseif (KIT_STATIC)
    set(TYPE "STATIC")
  else ()
    message(FATAL_ERROR "Unknown multisource target type")
  endif ()

  set(TARGET)
  if (KIT_ONLY)
    foreach (TT ${KIT_ONLY})
      make_target("${BASE}" ${TYPE} ${TT} "${KIT_KOKKOS}" TARGET)
      list(APPEND TARGETS "${TARGET}")
    endforeach ()
  else ()
    foreach (TT IN LISTS TEST_TAPIR_TARGETS)
      if (TEST_${TT}_TARGET AND
          NOT "${TT}" STREQUAL "custom" AND
          NOT "${TT}" IN_LIST KIT_EXCLUDE)
        make_target("${BASE}" ${TYPE} ${TT} "${KIT_KOKKOS}" TARGET)
        list(APPEND TARGETS "${TARGET}")
      endif ()
    endforeach ()
  endif ()

  # If any input files are required, set them up.
  setup_data("${DATA}")
  setup_data("${REFOUT}")

  set(${OUT} ${TARGETS} PARENT_SCOPE)
endfunction ()

# Create a custom target TARGET to run the tests in a the current binary
# directory
function (kitsune_lit_target TARGET)
  get_property(TARGETS DIRECTORY PROPERTY TARGETS)
  add_custom_target(${TARGET}
    COMMAND ${LIT} ${LIT_FLAGS} ${CMAKE_CURRENT_BINARY_DIR}
    WORKING_DIRECTORY ${CMAKE_CURRENT_CURRENT_BINARY_DIR}
    DEPENDS ${TARGETS}
    USES_TERMINAL
  )
endfunction ()

include(KitsuneTestSuite)

add_subdirectory(meschach)

set(CMDARGS 3 "%S/testfile.avi")
set(DATA testfile.avi)
set(REFOUT leukocyte.ref.dat)
set(REFKIND FP)

# This calls malloc/free from within forall loops. Dynamic memory (de)allocation
# calls from within GPU kernels are not yet supported. When they are, this
# should be tested with those tapir targets as well.
kitsune_multisource(leukocyte targets EXECUTABLE
  EXCLUDE cuda hip)

foreach (target IN LISTS targets)
  target_sources(${target} PUBLIC
    avilib.c
    detect_main.c
    find_ellipse.c
    misc_math.c
    track_ellipse.c)
  target_compile_definitions(${target} PUBLIC OUTPUT=y)
  target_compile_options(${target} PUBLIC ${KITSUNE_C_FLAGS})
  target_include_directories(${target} PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/meschach)
  target_link_options(${target} PUBLIC ${KITSUNE_LINKER_FLAGS})
  target_link_libraries(${target} PUBLIC m meschach)
endforeach ()

kitsune_lit_target(check-leukocyte)

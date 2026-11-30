include(KitsuneTestSuite)

set(CMDARGS 1000 100)
set(REFOUT pathfinder.ref.dat)
set(REFKIND FP)
kitsune_multisource(pathfinder targets EXECUTABLE)

foreach (target IN LISTS targets)
  target_sources(${target} PUBLIC
    pathfinder.cpp)
  target_compile_options(${target} PUBLIC ${KITSUNE_CXX_FLAGS})
  target_link_options(${target} PUBLIC ${KITSUNE_LINKER_FLAGS})
  target_link_libraries(${target} PUBLIC m)
endforeach ()

kitsune_lit_target(check-pathfinder)

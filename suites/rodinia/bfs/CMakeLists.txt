include(KitsuneTestSuite)

set(CMDARGS "%S/bfs.in")
set(DATA bfs.in)
set(REFOUT bfs.ref.dat)
set(REFKIND FP)
kitsune_multisource(bfs targets EXECUTABLE)

foreach (target IN LISTS targets)
  target_sources(${target} PUBLIC bfs.cpp)
  target_compile_options(${target} PUBLIC ${KITSUNE_CXX_FLAGS})
  target_link_options(${target} PUBLIC ${KITSUNE_LINKER_FLAGS})
  target_link_libraries(${target} PUBLIC m)
endforeach ()

kitsune_lit_target(check-bfs)

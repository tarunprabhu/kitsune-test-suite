include(KitsuneTestSuite)

set(CMDARGS 10 20 256 64 64 100)
set(REFOUT streamcluster.ref.dat)
set(REFKIND FP)
kitsune_multisource(streamcluster targets EXECUTABLE)

foreach (target IN LISTS targets)
  target_sources(${target} PUBLIC
    streamcluster.cpp)
  target_compile_options(${target} PUBLIC ${KITSUNE_CXX_FLAGS}
    -Wno-format)
  target_link_options(${target} PUBLIC ${KITSUNE_LINKER_FLAGS})
  target_link_libraries(${target} PUBLIC m)
endforeach ()

kitsune_lit_target(check-streamcluster)

include(KitsuneTestSuite)

set(CMDARGS 256 10 2)
set(DATA nw.ref.dat)
set(REFKIND FP)
kitsune_multisource(nw targets EXECUTABLE)

foreach (target IN LISTS targets)
  target_sources(${target} PUBLIC
    needle.cpp)
  target_compile_options(${target} PUBLIC ${KITSUNE_CXX_FLAGS}
    -Wno-unused-comparison)
  target_link_options(${target} PUBLIC ${KITSUNE_LINKER_FLAGS})
  target_link_libraries(${target} PUBLIC m)
endforeach ()

kitsune_lit_target(check-nw)

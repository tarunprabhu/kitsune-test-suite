include(KitsuneTestSuite)

set(CMDARGS 64 64 0 31 0 31 0.5 5)
set(REFOUT srad.ref.dat)
set(REFKIND FP)
kitsune_multisource(srad targets EXECUTABLE)

foreach (target IN LISTS targets)
  target_sources(${target} PUBLIC
    srad.cpp)
  target_compile_options(${target} PUBLIC ${KITSUNE_CXX_FLAGS})
  target_link_options(${target} PUBLIC ${KITSUNE_LINKER_FLAGS})
  target_link_libraries(${target} PUBLIC m)
endforeach ()

kitsune_lit_target(check-srad)

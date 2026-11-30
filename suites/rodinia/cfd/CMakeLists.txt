include(KitsuneTestSuite)

set(CMDARGS "%S/fvcorr.domn.097K")
set(DATA fvcorr.domn.097K)
set(REFOUT cfd.ref.dat)
set(REFKIND FP)
kitsune_multisource(cfd targets EXECUTABLE)

foreach (target IN LISTS targets)
  target_sources(${target} PUBLIC euler3d_cpu_double.cpp)
  target_compile_options(${target} PUBLIC ${KITSUNE_CXX_FLAGS})
  target_link_options(${target} PUBLIC ${KITSUNE_LINKER_FLAGS})
  target_link_libraries(${target} PUBLIC m)
endforeach ()

kitsune_lit_target(check-cfd)

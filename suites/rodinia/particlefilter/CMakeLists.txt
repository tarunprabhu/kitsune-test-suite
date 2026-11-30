include(KitsuneTestSuite)

set(CMDARGS -x 32 -y 32 -z 5 -np 100)
set(REFOUT particlefilter.ref.dat)
set(REFKIND FP)
kitsune_multisource(particlefilter targets EXECUTABLE)

foreach (target IN LISTS targets)
  target_sources(${target} PUBLIC
    particlefilter.c)
  target_compile_options(${target} PUBLIC ${KITSUNE_C_FLAGS}
    -Wno-absolute-value)
  target_link_options(${target} PUBLIC ${KITSUNE_LINKER_FLAGS})
  target_link_libraries(${target} PUBLIC m)
endforeach ()

kitsune_lit_target(check-particlefilter)

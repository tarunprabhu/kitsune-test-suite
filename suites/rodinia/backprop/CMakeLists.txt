include(KitsuneTestSuite)

set(CMDARGS 64)
set(REFOUT backprop.ref.dat)
set(REFKIND FP)
kitsune_multisource(backprop targets EXECUTABLE)

foreach (target IN LISTS targets)
  target_sources(${target} PUBLIC
    backprop.c
    backprop_kernel.c
    facetrain.c
    imagenet.c)
  target_compile_options(${target} PUBLIC -std=gnu89 ${KITSUNE_C_FLAGS}
    -Wno-deprecated-non-prototype
    -Wno-gcc-compat
    -Wno-implicit-const-int-float-conversion
    -Wno-return-type)
  target_link_options(${target} PUBLIC ${KITSUNE_LINKER_FLAGS})
  target_link_libraries(${target} PUBLIC m)
endforeach ()

kitsune_lit_target(check-backprop)

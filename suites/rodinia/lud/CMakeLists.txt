include(KitsuneTestSuite)

set(CMDARGS -i "%S/lud.in.dat")
set(DATA lud.in.dat)
set(REFOUT lud.ref.dat)
set(REFKIND FP)
kitsune_multisource(lud targets EXECUTABLE)

foreach (target IN LISTS targets)
  target_sources(${target} PUBLIC
    lud.c
    lud_kit.c
    common.c)
  target_compile_options(${target} PUBLIC ${KITSUNE_C_FLAGS}
    -Wno-return-type)
  target_link_options(${target} PUBLIC ${KITSUNE_LINKER_FLAGS})
  target_link_libraries(${target} PUBLIC m)
endforeach ()

kitsune_lit_target(check-lud)

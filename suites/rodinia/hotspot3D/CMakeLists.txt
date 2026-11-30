include(KitsuneTestSuite)

set(CMDARGS 64 8 5 "%S/power_64x8" "%S/temp_64x8")
set(DATA power_64x8 temp_64x8)
set(REFOUT hotspot3D.ref.dat)
set(REFKIND FP)
kitsune_multisource(hotspot3D targets EXECUTABLE)

foreach (target IN LISTS targets)
  target_sources(${target} PUBLIC 3D.c)
  target_compile_options(${target} PUBLIC ${KITSUNE_C_FLAGS})
  target_link_options(${target} PUBLIC ${KITSUNE_LINKER_FLAGS})
  target_link_libraries(${target} PUBLIC m)
endforeach ()

kitsune_lit_target(check-hotspot3d)

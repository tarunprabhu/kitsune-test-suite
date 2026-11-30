include(KitsuneTestSuite)

set(CMDARGS 64 64 5 "%S/temp_64" "%S/power_64")
set(DATA temp_64 power_64)
set(REFOUT hotspot.ref.dat)
set(REFKIND FP)
kitsune_multisource(hotspot targets EXECUTABLE)

foreach (target IN LISTS targets)
  target_sources(${target} PUBLIC hotspot.cpp)
  target_compile_options(${target} PUBLIC ${KITSUNE_CXX_FLAGS}
    -Wno-writable-strings)
  target_link_options(${target} PUBLIC ${KITSUNE_LINKER_FLAGS})
  target_link_libraries(${target} PUBLIC m)
endforeach ()

kitsune_lit_target(check-hotspot)

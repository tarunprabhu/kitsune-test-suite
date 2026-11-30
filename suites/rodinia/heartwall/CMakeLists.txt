include(KitsuneTestSuite)

set(CMDARGS "%S/heartwall.avi" 3)
set(DATA heartwall.avi)
set(REFOUT heartwall.ref.dat)
set(REFKIND FP)
kitsune_multisource(heartwall targets EXECUTABLE)

foreach (target IN LISTS targets)
  target_sources(${target} PUBLIC
    AVI/avilib.c
    AVI/avimod.c
    main.c)
  target_compile_options(${target} PUBLIC ${KITSUNE_C_FLAGS}
    -Wno-format-extra-args)
  target_compile_definitions(${target} PUBLIC OUTPUT)
  target_include_directories(${target} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/AVI)
  target_link_options(${target} PUBLIC ${KITSUNE_LINKER_FLAGS})
  target_link_libraries(${target} PUBLIC m)
endforeach ()

kitsune_lit_target(check-heartwall)

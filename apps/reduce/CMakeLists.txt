include(KitsuneTestSuite)

kitsune_multisource(reduce1d-multifile targets EXECUTABLE)

foreach (target IN LISTS targets)
  target_sources(${target} PUBLIC
    main.c
    add.c
    r2.c)
  target_compile_options(${target} PUBLIC ${KITSUNE_C_FLAGS})
endforeach ()

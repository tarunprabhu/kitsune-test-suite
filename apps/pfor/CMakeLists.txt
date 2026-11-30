include(KitsuneTestSuite)

set(CMDARGS 1025)
kitsune_multisource(vecadd-multifile targets EXECUTABLE)

foreach (target IN LISTS targets)
  target_sources(${target} PUBLIC
    add.c
    main.c)
  target_compile_options(${target} PUBLIC ${KITSUNE_CXX_FLAGS} -std=c23)
endforeach ()

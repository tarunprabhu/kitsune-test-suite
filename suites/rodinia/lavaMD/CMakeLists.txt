include(KitsuneTestSuite)

set(CMDARGS -cores 1 -boxes1d 4)
set(REFOUT lavaMD.ref.dat)
set(REFKIND FP)
kitsune_multisource(lavaMD targets EXECUTABLE)

foreach (target IN LISTS targets)
  target_sources(${target} PUBLIC
    main.c
    kernel/kernel_cpu.c
    util/num/num.c
    util/timer/timer.c)
  target_compile_definitions(${target} PUBLIC OUTPUT)
  target_compile_options(${target} PUBLIC ${KITSUNE_C_FLAGS})
  target_link_options(${target} PUBLIC ${KITSUNE_LINKER_FLAGS})
  target_link_libraries(${target} PUBLIC m)
endforeach ()

kitsune_lit_target(check-lavamd)

include(KitsuneTestSuite)

set(CMDARGS file "%S/mil.txt" command "%S/command.txt")
set(DATA mil.txt command.txt)
set(REFOUT b+tree.ref.dat)
set(REFKIND FP)
kitsune_multisource(b+tree targets EXECUTABLE)

foreach (target IN LISTS targets)
  target_sources(${target} PUBLIC
    main.c
    kernel/kernel_cpu.c
    kernel/kernel_cpu_2.c
    util/num/num.c
    util/timer/timer.c)
  target_compile_options(${target} PUBLIC ${KITSUNE_C_FLAGS}
    -Wno-pointer-integer-compare -Wno-format)
  target_link_options(${target} PUBLIC ${KITSUNE_LINKER_FLAGS})
  target_link_libraries(${target} PUBLIC m)
endforeach ()

kitsune_lit_target(check-b+tree)

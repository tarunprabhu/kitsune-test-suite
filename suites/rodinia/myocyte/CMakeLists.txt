include(KitsuneTestSuite)

set(CMDARGS 2 1 1 "%S/y.txt" "%S/params.txt")
set(DATA params.txt y.txt)
set(REFOUT myocyte.ref.dat)
set(REFKIND FP)

# This calls malloc/free from within forall loops. Dynamic memory (de)allocation
# calls from within GPU kernels are not yet supported. When they are, this
# should be tested with those tapir targets as well.
kitsune_multisource(myocyte targets EXECUTABLE
  EXCLUDE cuda hip)

foreach (target IN LISTS targets)
  target_sources(${target} PUBLIC
    main.c)
  target_compile_options(${target} PUBLIC ${KITSUNE_C_FLAGS}
    -Wno-format
    -Wno-return-type)
  target_link_options(${target} PUBLIC ${KITSUNE_LINKER_FLAGS})
  target_link_libraries(${target} PUBLIC m)
endforeach ()

kitsune_lit_target(check-myocyte)

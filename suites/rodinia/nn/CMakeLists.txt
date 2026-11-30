include(KitsuneTestSuite)

set(CMDARGS "%S/filelist.txt" 5 30 90)
set(DATA cane4_0.db cane4_1.db cane4_2.db cane4_3.db filelist.txt)
set(REFOUT nn.ref.dat)
set(REFKIND FP)

# This calls atof inside forall loops. An implementation of this for the GPU is
# currently unavailable, so we don't test it with the GPU-centric tapir targets.
# if one ever becomes available, we should test this on those targets as well.
kitsune_multisource(nn targets EXECUTABLE
  EXCLUDE cuda hip)

foreach (target IN LISTS targets)
  target_sources(${target} PUBLIC
    nn.c)
  target_compile_options(${target} PUBLIC ${KITSUNE_C_FLAGS})
  target_link_options(${target} PUBLIC ${KITSUNE_LINKER_FLAGS})
  target_link_libraries(${target} PUBLIC m)
endforeach ()

kitsune_lit_target(check-nn)

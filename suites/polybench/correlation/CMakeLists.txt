include(KitsuneTestSuite)

set(TEST_LIBS m)
set(REFOUT correlation.ref.dat)
set(REFKIND FP)
kitsune_singlesource()
kitsune_lit_target(check-correlation)

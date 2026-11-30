include(KitsuneTestSuite)

set(TEST_LIBS m)
set(REFOUT covariance.ref.dat)
set(REFKIND FP)
kitsune_singlesource()
kitsune_lit_target(check-covariance)

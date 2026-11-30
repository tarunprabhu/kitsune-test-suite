include(KitsuneTestSuite)

set(REFOUT nussinov.ref.dat)
set(REFKIND FP)
kitsune_singlesource()
kitsune_lit_target(check-nussinov)

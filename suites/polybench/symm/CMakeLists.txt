include(KitsuneTestSuite)

set(REFOUT symm.ref.dat)
set(REFKIND FP)
kitsune_singlesource()
kitsune_lit_target(check-symm)

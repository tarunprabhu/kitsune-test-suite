include(KitsuneTestSuite)

set(REFOUT trmm.ref.dat)
set(REFKIND FP)
kitsune_singlesource()
kitsune_lit_target(check-trmm)

include(KitsuneTestSuite)

set(REFOUT syrk.ref.dat)
set(REFKIND FP)
kitsune_singlesource()
kitsune_lit_target(check-syrk)

include(KitsuneTestSuite)

set(REFOUT bicg.ref.dat)
set(REFKIND FP)
kitsune_singlesource()
kitsune_lit_target(check-bicg)

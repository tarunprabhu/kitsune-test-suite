include(KitsuneTestSuite)

set(REFOUT durbin.ref.dat)
set(REFKIND FP)
kitsune_singlesource()
kitsune_lit_target(check-durbin)

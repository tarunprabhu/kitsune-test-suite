include(KitsuneTestSuite)

set(REFOUT gesummv.ref.dat)
set(REFKIND FP)
kitsune_singlesource()
kitsune_lit_target(check-gesummv)

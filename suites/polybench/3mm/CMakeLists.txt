include(KitsuneTestSuite)

set(REFOUT 3mm.ref.dat)
set(REFKIND FP)
kitsune_singlesource()
kitsune_lit_target(check-3mm)

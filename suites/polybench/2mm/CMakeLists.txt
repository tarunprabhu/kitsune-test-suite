include(KitsuneTestSuite)

set(REFOUT 2mm.ref.dat)
set(REFKIND FP)
kitsune_singlesource()
kitsune_lit_target(check-2mm)

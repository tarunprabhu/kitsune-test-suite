include(KitsuneTestSuite)

set(REFOUT fdtd-2d.ref.dat)
set(REFKIND FP)
kitsune_singlesource()
kitsune_lit_target(check-fdtd-2d)

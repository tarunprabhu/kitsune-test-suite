include(KitsuneTestSuite)

set(REFOUT jacobi-2d.ref.dat)
set(REFKIND FP)
kitsune_singlesource()
kitsune_lit_target(check-jacobi2d)

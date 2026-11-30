include(KitsuneTestSuite)

set(REFOUT jacobi-1d.ref.dat)
set(REFKIND FP)
kitsune_singlesource()
kitsune_lit_target(check-jacobi1d)

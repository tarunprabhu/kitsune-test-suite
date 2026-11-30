include(KitsuneTestSuite)

set(REFOUT seidel-2d.ref.dat)
set(REFKIND FP)
kitsune_singlesource()
kitsune_lit_target(check-seidel2d)

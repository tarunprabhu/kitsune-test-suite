include(KitsuneTestSuite)

set(REFOUT atax.ref.dat)
set(REFKIND FP)
kitsune_singlesource()
kitsune_lit_target(check-atax)

include(KitsuneTestSuite)

set(REFOUT gemm.ref.dat)
set(REFKIND FP)
kitsune_singlesource()
kitsune_lit_target(check-gemm)

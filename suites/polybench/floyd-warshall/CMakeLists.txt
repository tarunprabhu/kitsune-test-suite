include(KitsuneTestSuite)

set(REFOUT floyd-warshall.ref.dat)
set(REFKIND FP)
kitsune_singlesource()
kitsune_lit_target(check-floyd-warshall)

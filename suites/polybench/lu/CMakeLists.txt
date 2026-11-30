include(KitsuneTestSuite)

set(REFOUT lu.ref.dat)
set(REFKIND FP)
kitsune_singlesource()
kitsune_lit_target(check-lu)

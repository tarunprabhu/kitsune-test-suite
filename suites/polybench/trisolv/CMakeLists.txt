include(KitsuneTestSuite)

set(REFOUT trisolv.ref.dat)
set(REFKIND FP)
kitsune_singlesource()
kitsune_lit_target(check-trisolv)

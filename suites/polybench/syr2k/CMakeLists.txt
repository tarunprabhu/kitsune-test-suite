include(KitsuneTestSuite)

set(REFOUT syr2k.ref.dat)
set(REFKIND FP)
kitsune_singlesource()
kitsune_lit_target(check-syr2k)

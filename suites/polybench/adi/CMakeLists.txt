include(KitsuneTestSuite)

set(REFOUT adi.ref.dat)
set(REFKIND FP)
kitsune_singlesource()
kitsune_lit_target(check-adi)

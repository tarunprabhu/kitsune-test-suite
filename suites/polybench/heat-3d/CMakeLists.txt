include(KitsuneTestSuite)

set(REFOUT heat-3d.ref.dat)
set(REFKIND FP)
kitsune_singlesource()
kitsune_lit_target(check-heat3d)

include(KitsuneTestSuite)

set(REFOUT doitgen.ref.dat)
set(REFKIND FP)
kitsune_singlesource()
kitsune_lit_target(check-doitgen)

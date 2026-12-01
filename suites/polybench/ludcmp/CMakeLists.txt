include(KitsuneTestSuite)

# We use parallel reductions everywhere that we can. This seems to increase the
# error. If we use fewer parallel reductions, this epsilon can be reduced.
set(EPSILON 1e-4)
set(REFOUT ludcmp.ref.dat)
set(REFKIND FP)
kitsune_singlesource()
kitsune_lit_target(check-ludcmp)

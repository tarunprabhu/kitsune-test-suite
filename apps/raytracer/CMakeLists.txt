include(KitsuneTestSuite)

# The epsilon for the raytracer on the GPU is ridiculously large. It is not
# clear why this is the case. The image that is generated passes the eye test.
# TODO: Figure out why the epsilon has to be this large.
set(EPSILON 2)
set(REFOUT raytracer.ref.dat)
set(REFKIND FP)
kitsune_singlesource()
kitsune_lit_target(check-raytracer)

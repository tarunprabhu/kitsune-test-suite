#===------------------------------------------------------------------------===#
#
# The files in this directory test behavior that is only relevant when compiling
# for a GPU. We could build them for the other tapir targets as well, but there
# is no real benefit in doing so.
#
#===------------------------------------------------------------------------===#

include(KitsuneTestSuite)

kitsune_singlesource(ONLY cuda hip)

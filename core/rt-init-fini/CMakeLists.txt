#===------------------------------------------------------------------------===#
#
# Test that checks that Kitsune's runtime is initialized and finalized correctly
# by the various tapir targets.
#
#===------------------------------------------------------------------------===#

include(KitsuneTestSuite)

set(VARS "KIT_VERBOSE=1")
set(REFOUT rt-init-fini.ref.txt)
set(REFKIND FILECHECK)
kitsune_singlesource()

#===------------------------------------------------------------------------===#
#
# This directory contains basic end-to-end tests of Kitsune's functionality.
#
#===------------------------------------------------------------------------===#

include(KitsuneTestSuite)

# This directory is not expected to contain any tests. All tests will be in
# subdirectories.
add_subdirectories()

kitsune_lit_target(check-core)

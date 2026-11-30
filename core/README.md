# Core Tests

This directory, and its subdirectories, contain tests of basic functionality, such as simple parallel loops, straightforward reductions etc, basic features of the runtime, etc. These are essentially end-to-end tests for functionality that has been tested piecemeal in Kitsune's own tests.

The tests here should be kept as simple, and as straightforward, as possible. As a rule of thumb, anything that has more than one loop nest should probably go into the `apps/` directory that is a sibling of this one. But, that is not a binding rule.

The `basic/` subdirectory here contains tests that check their own output. All
other subdirectories are tests that require a reference output and/or
command-line arguments.

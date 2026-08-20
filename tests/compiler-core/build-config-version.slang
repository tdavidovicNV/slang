// Regression test for issue #12645.
//
// CHECK-NEXT pins the `build-config:` line directly after the (unchanged) build-tag line. Matching
// {{on|off}} rather than a fixed value keeps the test config-agnostic, and rejecting `unknown`
// asserts the CMake compile-definition wiring is present.

//TEST:SIMPLE(filecheck=CHECK): -v

//CHECK: {{.+}}
//CHECK-NEXT: build-config: release-lto={{on|off}} standard-module-develop-build={{on|off}}

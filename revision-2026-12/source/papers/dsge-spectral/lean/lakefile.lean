import Lake
open Lake DSL

package DescriptorBasis where
  srcDir := "."

require mathlib from git
  "https://github.com/leanprover-community/mathlib4" @ "v4.26.0"

lean_lib DescriptorBasis where
  roots := #[`DescriptorBasis]

#!/bin/sh
set -eu

mask_build=$(mktemp -d)
trap 'rm -rf "$mask_build"' EXIT
rustc --edition 2024 -D warnings experiments/phase2b/mask_plan.rs -o "$mask_build/mask-plan"
"$mask_build/mask-plan" random 1 4 25 1 17
printf '0\t0\t4\t0\n0\t1\t8\t8\n0\t2\t5\t8\n0\t3\t5\t1\n' |
    "$mask_build/mask-plan" differential 1 4 50 1

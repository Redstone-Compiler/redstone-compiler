#!/usr/bin/env bash
# Build both interfaces. Only execute tests in the solver-free build.
set -euo pipefail
cd "$(dirname "$0")/../.."

tree="$(cargo tree --locked --no-default-features -p redstone-compiler --edges normal,build,dev --prefix none)"
if grep -E '^(cadical|rsdsl) ' <<<"$tree"; then
    echo "SAT dependency in the Spec build" >&2
    exit 1
fi
for core in exact-core stage-relax; do
    grep -q "^$core " <<<"$tree" || { echo "Missing verified Rust core $core" >&2; exit 1; }
done

cargo check --release --locked --no-default-features --all-targets
cargo test --locked --no-default-features --release --example spec_search
cargo test --locked --no-default-features --release --lib -- \
    spec_search::joint:: spec_search::experiment:: spec_search::geo_floor:: \
    spec_search::anytime:: spec_search::survivor_embed:: exact_candidates_require_sat
cargo test --locked --release -p exact-core -p stage-relax
cargo check --release --locked --all-targets --features sat

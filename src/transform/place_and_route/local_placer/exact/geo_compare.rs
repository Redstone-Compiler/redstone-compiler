//! Explicit SAT comparisons for the independent geometric enumerator.

use super::super::spec_search::geo_bound::tests::{instances, measure, plain_bound, problem};
use super::class_bound;

/// The support-free enumeration equals the SAT class bound on the small instances.
#[test]
fn enumeration_matches_sat_class_bound_small() {
    for (name, a) in instances().into_iter().take(5) {
        for merged in [false, true] {
            let cp = problem(&a, merged);
            let sat = class_bound::class_bound(&cp, 40).map(|x| x.0);
            let en = plain_bound(&cp);
            assert_eq!(en, sat, "{name} merged={merged}");
        }
    }
}

#[test]
#[ignore = "SAT comparison benchmark"]
fn geo_bound_values_with_sat() {
    measure(|cp| {
        let start = std::time::Instant::now();
        let cost = class_bound::class_bound(cp, 40).map(|x| x.0);
        format!("{cost:?} ({:.3}s)", start.elapsed().as_secs_f64())
    });
}

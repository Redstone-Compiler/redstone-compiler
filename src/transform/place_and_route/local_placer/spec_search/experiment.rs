//! Immutable per-process settings for the research drivers only.
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

macro_rules! group {
    ($name:ident { $($field:ident: $ty:ty = $value:expr),* $(,)? }) => {
        #[derive(Deserialize, Serialize, Debug)]
        #[serde(default, deny_unknown_fields)]
        pub(super) struct $name { $(pub(super) $field: $ty,)* }
        impl Default for $name {
            fn default() -> Self { Self { $($field: $value,)* } }
        }
    };
}

group!(Experiment {
    anytime: Anytime = Anytime::default(),
    tree: Tree = Tree::default(),
    status: Status = Status::default(),
    geo: Geometry = Geometry::default(),
    cert: Cert = Cert::default(),
    cert2: Cert2 = Cert2::default(),
    survivor: Survivor = Survivor::default(),
    lns: Lns = Lns::default(),
});

group!(Anytime {
    instances: Vec<String> = vec!["nand2".into()],
    tag: String = "run".into(),
    secs: f64 = 10.0,
    threads: usize = 8,
    seed: u64 = 1,
    batch: usize = 64,
    log_ms: u64 = 100,
    max_cached: usize = 2_000_000,
    static_bound: bool = true,
    quota: bool = true,
    sem: bool = true,
    reach: bool = false,
    comp: bool = false,
    support_split: bool = false,
    lookahead: bool = true,
    tree: bool = true,
    embed: bool = true,
    embed_support: bool = true,
    embed_slack: usize = 2,
    embed_up: usize = 0,
    lns: bool = true,
    lns_threads: usize = 1,
    lns_r2: f64 = 0.3,
    lns_cap: usize = 20_000,
    library: bool = false,
    seed_file: Option<String> = None,
    emit: bool = false,
    check: bool = false,
    emit_depth: usize = usize::MAX,
    three_input_fuel: Option<u32> = None,
});

group!(Tree {
    s1_big: bool = false,
    s1_cap: usize = 20_000_000,
    big: bool = false,
    cap: Option<usize> = None,
    threads: Option<usize> = None,
    xor_budgets: Option<Vec<usize>> = None,
    progress: bool = false,
    check: bool = true,
    task_depth: usize = 6,
    case: String = String::new(),
    lemma_min: usize = 64,
    mirror: bool = true,
    reach: bool = true,
    order: Option<String> = None,
    quota: bool = false,
    nand_budget: usize = 8,
    look_sem: bool = false,
    keep: bool = false,
    check_threads: usize = 12,
});

group!(Status {
    only: Option<Vec<String>> = None,
    modes: Vec<String> = vec!["default".into(), "merged".into()],
    max_visits: u64 = 30_000_000,
    uncapped: Vec<String> = vec!["half_adder:default".into(), "mux:merged".into()],
    threads: usize = 4,
    s_cap: usize = 2_000_000,
    s_threads: usize = 4,
    geo: bool = true,
    tree: bool = true,
});

group!(Geometry {
    trace: bool = false,
    only: Option<String> = None,
    merged: Option<bool> = None,
    budget: usize = 15,
    max_visits: u64 = 0,
    configs: Option<String> = None,
    contrib: bool = false,
    torch: bool = false,
    merged_rep: bool = false,
    xor_tight: bool = false,
    xor_tight4: bool = false,
    xor_tight5r: bool = false,
    xor_slack_b: bool = false,
    xor_slack_a: bool = false,
    xor_slack_gen: bool = false,
});

group!(Cert {
    only: Option<String> = None,
    merged: Option<bool> = None,
    bound: Option<usize> = None,
    out: Option<String> = None,
    cap: u64 = 0,
});

group!(Cert2 {
    bound: usize = 16,
    merged: bool = false,
    rules: bool = true,
    fails: bool = false,
    full: bool = false,
    func: String = "a^b".into(),
    fit: bool = false,
    contrib: Option<bool> = None,
    iv: bool = false,
    name: String = "f2".into(),
    out: Option<String> = None,
});

group!(Survivor {
    support: bool = true,
    only: String = "xor2".into(),
    merged: bool = false,
    budget: usize = 14,
    dim: [i32; 3] = [2,6,4],
    max_visits: u64 = 20_000_000,
    extra: usize = 0,
    phi: bool = false,
    first: usize = 0,
    sets: Option<Vec<usize>> = None,
    surv: Option<String> = None,
    add: String = String::new(),
});

group!(Lns {
    circuits: Option<Vec<String>> = None,
    secs: f64 = 0.0,
    threads: usize = 4,
    seed: u64 = 1,
    tag: String = "run".into(),
    resume: bool = false,
    pins: String = "free".into(),
    exhaustive: bool = false,
    walk_steps: Option<usize> = None,
    plateau: usize = 0,
    filter_cases: usize = 64,
    moves: Vec<String> = Vec::new(),
    lookahead: bool = true,
    spec: Vec<String> = Vec::new(),
    contract: Vec<String> = Vec::new(),
    dump: Vec<String> = Vec::new(),
    dump_dir: String = ".".into(),
    verify: Vec<String> = Vec::new(),
});

fn parse(text: &str) -> eyre::Result<Experiment> {
    use eyre::ensure;
    let c: Experiment = serde_json::from_str(text)?;
    let a = &c.anytime;
    for (label, v) in [
        ("anytime", a.threads),
        ("batch", a.batch),
        ("tree", c.tree.threads.unwrap_or(1)),
        ("check", c.tree.check_threads),
        ("status", c.status.threads),
        ("s_threads", c.status.s_threads),
        ("lns", c.lns.threads),
    ] {
        ensure!(v > 0, "{label} must be positive");
    }
    for secs in [a.secs, c.lns.secs] {
        std::time::Duration::try_from_secs_f64(secs)?;
    }
    ensure!(
        (0.0..=1.0).contains(&a.lns_r2),
        "invalid radius probability"
    );
    ensure!(
        a.seed_file.is_none() || a.library,
        "seed_file requires library=true"
    );
    ensure!(
        matches!(c.tree.order.as_deref(), None | Some("look" | "grow")),
        "unknown branching order"
    );
    ensure!(
        matches!(
            c.geo.configs.as_deref(),
            None | Some("i" | "t" | "t4" | "t5r" | "parts")
        ),
        "unknown geometry configuration"
    );
    ensure!(
        matches!(c.lns.pins.as_str(), "free" | "fixed" | "strict"),
        "unknown pin contract"
    );
    ensure!(
        c.status
            .modes
            .iter()
            .all(|s| matches!(s.as_str(), "merged" | "default")),
        "unknown status mode"
    );
    ensure!(
        c.survivor.dim.iter().all(|&d| d > 0),
        "invalid survivor dimensions"
    );
    ensure!(
        !c.cert2.iv || c.cert2.fit,
        "interference leaves need fit clauses"
    );
    for tag in [&a.tag, &c.lns.tag, &c.cert2.name] {
        ensure!(
            !tag.is_empty() && tag != "." && tag != ".." && !tag.contains(['/', '\\']),
            "invalid tag"
        );
    }
    Ok(c)
}

pub(super) fn settings() -> &'static Experiment {
    static CONFIG: OnceLock<Experiment> = OnceLock::new();
    CONFIG.get_or_init(|| {
        // Never run an expensive old measurement silently with new defaults.
        // Reject the exact historical names without consuming their values.
        let retired = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/tools/spec_search/legacy.tsv"));
        for (name, _) in std::env::vars_os() {
            if let Some(name) = name.to_str() {
                assert!(!retired.lines().any(|line| line.split_once('\t').is_some_and(|(k, _)| k == name)),
                    "retired setting {name}: convert assignments with tools/spec_search/migrate.py, then set SPEC_EXPERIMENT");
            }
        }
        let Some(path) = std::env::var_os("SPEC_EXPERIMENT") else { return Experiment::default(); };
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
        let result = parse(&text).unwrap_or_else(|e| panic!("{path:?}: {e}"));
        eprintln!("SPEC_EXPERIMENT {}", serde_json::to_string(&result).unwrap());
        result
    })
}

#[test]
fn explicit_configuration() {
    let defaults = parse("{}").unwrap();
    assert!(defaults.tree.check);
    assert!(parse(r#"{"tree":{"check":false}}"#).is_ok_and(|c| !c.tree.check));
    for bad in [
        r#"{"tree":{"check":0}}"#,
        r#"{"tree":{"nocheck":true}}"#,
        r#"{"anytime":{"threads":0}}"#,
        r#"{"lns":{"pins":"fixd"}}"#,
        r#"{"geo":{"unknown":true}}"#,
        r#"{"bad":true}"#,
    ] {
        assert!(parse(bad).is_err(), "{bad}");
    }
    let serialized = serde_json::to_string(&defaults).unwrap();
    assert_eq!(
        serialized,
        serde_json::to_string(&parse(&serialized).unwrap()).unwrap()
    );
}

//! Drift check between `exact_placer.rsdsl` and the Lean development in `formal/`.
//!
//! `formal/RedstoneFormal/Phi.lean` records, in `transcribedRsdsl`, a hash of
//! every rsdsl rule and definition that `Phi.lean`, `Modes.lean` and
//! `Encoding.lean` transcribe by hand (rule "건전성", the torch rule, and the
//! definitions they read). This test re-extracts each item from the model and
//! fails when its text changed, so a model change cannot silently leave the
//! Lean statements (and the mode table in
//! `docs/lean_exact_placer_verification.md` §4.1) stale.
//!
//! The hash is FNV-1a 64 over the item's text with `//` comments removed and
//! whitespace runs collapsed to one space, so only token changes count.
//! After re-checking the Lean transcription, paste the line this test prints.

const MODEL: &str =
    include_str!("../src/transform/place_and_route/local_placer/exact/exact_placer.rsdsl");
const PHI: &str = include_str!("../formal/RedstoneFormal/Phi.lean");

const BEGIN: &str = "-- BEGIN rsdsl-hashes";
const END: &str = "-- END rsdsl-hashes";

fn fnv1a(text: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in text.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Drops `//` comments (outside string literals) and collapses whitespace.
fn normalize(text: &str) -> String {
    let mut out = String::new();
    for line in text.lines() {
        let mut in_string = false;
        let mut previous = '\0';
        let mut code = String::new();
        for ch in line.chars() {
            if ch == '"' {
                in_string = !in_string;
            }
            if !in_string && ch == '/' && previous == '/' {
                code.pop();
                break;
            }
            code.push(ch);
            previous = ch;
        }
        out.push_str(&code);
        out.push(' ');
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The text of a `rule "<label>" { … }` block, a `choice <Var>[…] { … }` block, or a
/// `def`/`fact`/`fn` item up to its `;`.
fn extract(model: &str, item: &str) -> Option<String> {
    let (kind, name) = item.split_once(' ')?;
    let header = match kind {
        "rule" => format!("rule \"{name}\" {{"),
        "def" => format!("def {name}["),
        "fact" => format!("fact {name}("),
        "fn" => format!("fn {name}("),
        "choice" => format!("choice {name}["),
        _ => return None,
    };
    let start = model
        .lines()
        .scan(0usize, |offset, line| {
            let at = *offset;
            *offset += line.len() + 1;
            Some((at, line))
        })
        .find(|(_, line)| line.trim_start().starts_with(&header))
        .map(|(at, line)| at + (line.len() - line.trim_start().len()))?;
    let rest = &model[start..];
    let mut depth = 0i32;
    let mut in_string = false;
    let mut in_comment = false;
    let mut previous = '\0';
    for (i, ch) in rest.char_indices() {
        if in_comment {
            if ch == '\n' {
                in_comment = false;
            }
            previous = ch;
            continue;
        }
        if ch == '"' {
            in_string = !in_string;
        } else if !in_string {
            match ch {
                '/' if previous == '/' => in_comment = true,
                '(' | '[' | '{' => depth += 1,
                ')' | ']' | '}' => {
                    depth -= 1;
                    if matches!(kind, "rule" | "choice") && ch == '}' && depth == 0 {
                        return Some(rest[..=i].to_owned());
                    }
                }
                ';' if !matches!(kind, "rule" | "choice") && depth == 0 => {
                    return Some(rest[..=i].to_owned())
                }
                _ => {}
            }
        }
        previous = ch;
    }
    None
}

/// `(item, hash)` pairs between the markers in `Phi.lean`.
fn recorded() -> Vec<(String, u64)> {
    let begin = PHI.find(BEGIN).expect("Phi.lean has the rsdsl hash block");
    let end = PHI.find(END).expect("Phi.lean closes the rsdsl hash block");
    PHI[begin..end]
        .lines()
        .filter_map(|line| {
            let (_, rest) = line.split_once("(\"")?;
            let (item, rest) = rest.split_once("\", 0x")?;
            let hex = rest.split(')').next()?;
            Some((item.to_owned(), u64::from_str_radix(hex, 16).ok()?))
        })
        .collect()
}

#[test]
fn transcribed_rsdsl_items_are_unchanged() {
    let items = recorded();
    for required in [
        "rule 건전성: 원천이 켜지면 받는 쪽도 켜짐 (가루·리피터는 원천과 똑같은 신호)",
        "rule 토치는 받침 블록의 반대, 받침보다 높은 단계",
    ] {
        assert!(
            items.iter().any(|(item, _)| item == required),
            "Phi.lean no longer records `{required}`"
        );
    }
    let mut stale = Vec::new();
    for (item, hash) in &items {
        let text = extract(MODEL, item)
            .unwrap_or_else(|| panic!("`{item}` is no longer in exact_placer.rsdsl"));
        let actual = fnv1a(&normalize(&text));
        if actual != *hash {
            stale.push(format!("    (\"{item}\", 0x{actual:016x}),"));
        }
    }
    assert!(
        stale.is_empty(),
        "exact_placer.rsdsl changed items that the Lean development transcribes.\n\
         Re-check Phi.lean / Modes.lean / Encoding.lean and the §4.1 mode table, then update \
         the hash lines in Phi.lean:\n{}",
        stale.join("\n")
    );
}

#[test]
fn extraction_finds_whole_items() {
    let rule = extract(MODEL, "rule 토치는 받침 블록의 반대, 받침보다 높은 단계").unwrap();
    assert!(rule.ends_with('}') && rule.contains("Stage[support] < Stage[c]"));
    let def = extract(MODEL, "def Powered").unwrap();
    assert!(def.ends_with(';') && def.contains("RawValue") && def.contains("Sig[c] is Carry(j)"));
    let fact = extract(MODEL, "fact merged_dust").unwrap();
    assert_eq!(
        normalize(&fact),
        "fact merged_dust() := case_rank_levels > 0 or lazy_dust_merge;"
    );
    let choice = extract(MODEL, "choice Kind").unwrap();
    assert!(choice.ends_with('}') && choice.contains("Repeater(d: Dir4)") && choice.contains("switch_site(c, a, k)"));
    let func = extract(MODEL, "fn dir").unwrap();
    assert!(func.ends_with(';') && func.contains("South => South"));
    assert_eq!(normalize("a  // b { c\n  d"), "a d");
    // Comments and layout do not count; tokens do.
    assert_eq!(fnv1a(&normalize("x  -> y; // why")), fnv1a(&normalize("x -> y;")));
    assert_ne!(fnv1a(&normalize("x -> y;")), fnv1a(&normalize("x <-> y;")));
}

//! Only a positive Spec theorem verdict from geo-cert2-check may raise
//! the root bound. A VERIFIED line alone may refer to a narrower Φ model.
use std::path::Path;
use std::process::Command;

use eyre::{ensure, eyre, Result, WrapErr};

use super::anytime::Prob;

fn verdict(text: &str) -> Result<u32> {
    let mut lines = text.lines();
    let summary = lines.next().unwrap_or_default();
    let theorem = lines.next().unwrap_or_default();
    let bound = theorem
        .strip_prefix("SPEC xor2 2x6x4 ≥ ")
        .and_then(|s| s.strip_suffix(" (xor2_spec_certIvFast_bound)"))
        .ok_or_else(|| eyre!("no matching Spec theorem in geo-cert2-check verdict"))?
        .parse::<u32>()?;
    ensure!(
        bound <= 30
            && lines.next().is_none()
            && summary.contains(&format!(
                ": VERIFIED bound={bound} rules=none contrib=true "
            )),
        "ambiguous or mismatched geo-cert2-check verdict"
    );
    Ok(bound)
}

pub(super) fn replay(p: &Prob, path: &Path) -> Result<(u32, String)> {
    ensure!(
        p.n == 2 && p.size == (2, 6, 4) && p.outs == [6] && p.sw.inputs == [10, 12],
        "the geometric Spec theorem requires exactly XOR2 in a 2x6x4 box"
    );
    ensure!(
        path.is_file(),
        "expected a single geometric certificate file"
    );
    let bin = Path::new(env!("CARGO_MANIFEST_DIR")).join("formal/.lake/build/bin/geo-cert2-check");
    let result = Command::new(bin)
        .arg(path)
        .output()
        .wrap_err("build formal/geo-cert2-check first")?;
    ensure!(
        result.status.success(),
        "geometric certificate rejected: {} {}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    let text = String::from_utf8(result.stdout)?;
    Ok((verdict(&text)?, text))
}

#[test]
fn require_bound_spec_verdict() {
    let line = "xor: VERIFIED bound=12 rules=none contrib=true fit=true iv=true";
    let text = format!("{line}\nSPEC xor2 2x6x4 ≥ 12 (xor2_spec_certIvFast_bound)\n");
    assert_eq!(verdict(&text).unwrap(), 12);
    assert!(verdict(line).is_err());
    assert!(verdict(&text.replace("bound=12", "bound=11")).is_err());
    assert!(verdict(&text.replace("2x6x4", "3x6x4")).is_err());
    assert!(verdict(&text.repeat(2)).is_err());
}

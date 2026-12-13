//! Compact binary form of S2/S3 search proof trees (`s3-search-tree-bin/1`), read by
//! `lake exe search-check-fast` (`formal/SearchFastCheck.lean`, `docs/search_driver.md` §8).
//!
//! The JSON writer of `fast_opt_s2.rs` stays as it is; this module converts its
//! output. Every number is an unsigned LEB128 varint; coordinates are zigzag-encoded.
//!
//! ```text
//! file   := "S3TB" 1 sx sy sz n #outs out* budget #nodes node* #lemmas lemma* root
//! lemma  := root #dom mask*
//! node   := 0 fuel            bound           | 1 fuel  quota
//!         | 2 budget | 3 levers | 4 noOut | 5 dead
//!         | 6 out x y         noTorch         | 7 X Y Z empty (zigzag)
//!         | 8 child fix       | 9 i ref        | 10 i mref
//!         | 11 X Y Z mask yes no               split (zigzag cell)
//!         | 12 #hints (litMask #levels level*)*  sem
//! ```
//! Node children refer to earlier nodes, as in the JSON.

use std::path::Path;

use serde_json::Value;

fn put(out: &mut Vec<u8>, mut v: u128) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

fn put_int(out: &mut Vec<u8>, v: i64) {
    put(out, ((v << 1) ^ (v >> 63)) as u64 as u128);
}

fn nat(v: &Value) -> Result<u128, String> {
    v.as_u64().map(u128::from).ok_or_else(|| format!("not a u64: {v}"))
}

fn field<'a>(v: &'a Value, k: &str) -> Result<&'a Value, String> {
    v.get(k).ok_or_else(|| format!("missing {k}"))
}

fn arr<'a>(v: &'a Value) -> Result<&'a Vec<Value>, String> {
    v.as_array().ok_or_else(|| "not an array".to_string())
}

fn cell(out: &mut Vec<u8>, v: &Value) -> Result<(), String> {
    for c in arr(v)? {
        put_int(out, c.as_i64().ok_or("cell coordinate")?);
    }
    Ok(())
}

fn node(out: &mut Vec<u8>, n: &Value) -> Result<(), String> {
    if let Some(l) = n.get("leaf").and_then(Value::as_str) {
        match l {
            "bound" => {
                put(out, 0);
                put(out, nat(field(n, "fuel")?)?);
            }
            "quota" => {
                put(out, 1);
                put(out, nat(field(n, "fuel")?)?);
            }
            "budget" => put(out, 2),
            "levers" => put(out, 3),
            "noOut" => put(out, 4),
            "dead" => put(out, 5),
            "noTorch" => {
                put(out, 6);
                for k in ["out", "x", "y"] {
                    put(out, nat(field(n, k)?)?);
                }
            }
            "empty" => {
                put(out, 7);
                cell(out, field(n, "cell")?)?;
            }
            "sem" => {
                put(out, 12);
                let hs = match n.get("states") {
                    Some(h) => arr(h)?.clone(),
                    None => vec![],
                };
                put(out, hs.len() as u128);
                for h in &hs {
                    let h = arr(h)?;
                    put(out, nat(&h[0])?);
                    let ls = arr(&h[1])?;
                    put(out, ls.len() as u128);
                    for l in ls {
                        put(out, nat(l)?);
                    }
                }
            }
            l => return Err(format!("unknown leaf {l}")),
        }
    } else if let Some(c) = n.get("fix") {
        put(out, 8);
        put(out, nat(c)?);
    } else if let Some(i) = n.get("ref") {
        put(out, 9);
        put(out, nat(i)?);
    } else if let Some(i) = n.get("mref") {
        put(out, 10);
        put(out, nat(i)?);
    } else if let Some(c) = n.get("split") {
        put(out, 11);
        cell(out, c)?;
        for k in ["mask", "yes", "no"] {
            put(out, nat(field(n, k)?)?);
        }
    } else {
        return Err(format!("unknown node {n}"));
    }
    Ok(())
}

/// The binary form of an `s3-search-tree/1` JSON certificate. An `s2-search-tree/1`
/// certificate uses a subset of the S3 nodes and converts the same way (`checkFast`
/// is sound for any tree of these nodes).
pub(super) fn from_json(j: &Value) -> Result<Vec<u8>, String> {
    let fmt = j.get("format").and_then(Value::as_str);
    if fmt != Some("s3-search-tree/1") && fmt != Some("s2-search-tree/1") {
        return Err(format!("not an S2/S3 tree ({fmt:?})"));
    }
    let mut out = b"S3TB".to_vec();
    put(&mut out, 1);
    for s in arr(field(j, "box")?)? {
        put(&mut out, nat(s)?);
    }
    put(&mut out, nat(field(j, "inputs")?)?);
    let outs = arr(field(j, "outputs")?)?;
    put(&mut out, outs.len() as u128);
    for o in outs {
        put(&mut out, nat(o)?);
    }
    put(&mut out, nat(field(j, "budget")?)?);
    let nodes = arr(field(j, "nodes")?)?;
    put(&mut out, nodes.len() as u128);
    for n in nodes {
        node(&mut out, n)?;
    }
    let lemmas = arr(field(j, "lemmas")?)?;
    put(&mut out, lemmas.len() as u128);
    for l in lemmas {
        put(&mut out, nat(field(l, "root")?)?);
        let dom = arr(field(l, "dom")?)?;
        put(&mut out, dom.len() as u128);
        for m in dom {
            put(&mut out, nat(m)?);
        }
    }
    put(&mut out, nat(field(j, "root")?)?);
    Ok(out)
}

/// Convert `src` (JSON) to `dst` (binary).
pub(super) fn convert(src: &Path, dst: &Path) -> Result<usize, String> {
    let text = std::fs::read_to_string(src).map_err(|e| e.to_string())?;
    let j: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    let bin = from_json(&j)?;
    std::fs::write(dst, &bin).map_err(|e| e.to_string())?;
    Ok(bin.len())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::time::Instant;

    /// Convert every `target/search-trees/*.json` S3 certificate to `.s3b` and, when
    /// the binary exists, check both forms with `search-check-fast`.
    /// `cargo test --release --no-default-features --lib s3_bin -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn s3_bin_convert_and_check() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let dir = root.join("target/search-trees");
        let bin = root.join("formal/.lake/build/bin/search-check-fast");
        let mut files: Vec<_> = std::fs::read_dir(&dir)
            .map(|d| d.filter_map(|e| e.ok().map(|e| e.path())).collect())
            .unwrap_or_default();
        files.sort();
        for f in files.iter().filter(|f| f.extension().is_some_and(|e| e == "json")) {
            let dst = f.with_extension("s3b");
            let t0 = Instant::now();
            match super::convert(f, &dst) {
                Ok(n) => println!("{}: {} bytes, {:.2} s", dst.display(), n, t0.elapsed().as_secs_f64()),
                Err(e) => {
                    println!("{}: skipped ({e})", f.display());
                    continue;
                }
            }
            if bin.exists() {
                let out = std::process::Command::new(&bin).arg(&dst).output().unwrap();
                let line = String::from_utf8_lossy(&out.stdout).trim().to_string();
                println!("  {line}");
                assert!(line.starts_with("VERIFIED"), "{line}");
            }
        }
    }
}

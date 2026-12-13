//! Track S6 (`docs/search_driver.md` §10): S5 search proof trees written straight to
//! the pre-order binary form `s5-search-tree-bin/1`, read by
//! `lake exe search-check-fast` (Lean `Search.FastS5.checkFastS5`, `checkFastS5_sound`).
//!
//! Every number is an unsigned LEB128 varint. Cells are box indices
//! (`(x * sy + y) * sz + z`).
//!
//! ```text
//! file   := "S5TB" 1 sx sy sz n #outs out* budget #lemmas lemOff* rootOff body
//! body   := (mask^size tree)* tree        lemma i at body + lemOff[i], root at body + rootOff
//! tree   := 0 fuel bound | 1 fuel quota | 2 budget | 3 levers | 4 noOut | 5 dead
//!         | 6 out x y noTorch
//!         | 8 tree                         fix, then its child
//!         | 9 i                            ref
//!         | 11 cell mask skip tree tree    split: yes follows, no starts skip bytes later
//!         | 12 hints                       sem
//!         | 13 cells hints                 comp (cells: bit mask over box indices)
//!         | 14                             reach
//!         | 15 j hint                      xsem
//!         | 16 cells j hint                xcomp
//!         | 17 lever #walks (#c c*)* end at   xdrv (end: 0 lever, 1 top, 2 lev)
//! hints  := #h hint*
//! hint   := litMask #levels level*
//! ```
//!
//! The Lean checker reads the bytes in place and is sound for any bytes and offsets,
//! so nothing here is trusted except the header (box, inputs, outputs, budget).

use std::io::Write as _;
use std::path::Path;

use super::fast_opt_s2::{Cert, Hint, Instance, Node};
use super::s3_sem::HintBin;
use super::s5_exact::XEnd;

const FUEL: u64 = 6;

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

fn vlen(mut v: u128) -> u64 {
    let mut n = 1;
    while v >= 0x80 {
        v >>= 7;
        n += 1;
    }
    n
}

fn put_hint(out: &mut Vec<u8>, h: &HintBin) {
    put(out, h.0);
    put(out, h.1.len() as u128);
    for &l in &h.1 {
        put(out, l as u128);
    }
}

fn put_states(out: &mut Vec<u8>, cert: &Cert, h: u32) {
    if h == u32::MAX {
        put(out, 0);
        return;
    }
    match &cert.hints[h as usize] {
        Hint::States(hs) => {
            put(out, hs.len() as u128);
            for x in hs {
                put_hint(out, x);
            }
        }
        Hint::Exact(..) => panic!("a sem/comp leaf with an exact hint"),
    }
}

fn put_exact(out: &mut Vec<u8>, cert: &Cert, h: u32) {
    match &cert.hints[h as usize] {
        Hint::Exact(j, x) => {
            put(out, *j as u128);
            put_hint(out, x);
        }
        Hint::States(_) => panic!("an exact leaf with sem hints"),
    }
}

/// The fields of node `n` (its children excluded); `skip` is the byte size of a
/// split's `yes` subtree.
fn header(out: &mut Vec<u8>, cert: &Cert, n: Node, skip: u64) {
    match n {
        Node::Bound => {
            put(out, 0);
            put(out, FUEL as u128);
        }
        Node::Quota => {
            put(out, 1);
            put(out, FUEL as u128);
        }
        Node::Budget => put(out, 2),
        Node::Levers => put(out, 3),
        Node::NoOut => put(out, 4),
        Node::Dead => put(out, 5),
        Node::NoTorch(k, x, y) => {
            put(out, 6);
            put(out, k as u128);
            put(out, x as u128);
            put(out, y as u128);
        }
        Node::Fix(_) => put(out, 8),
        Node::Ref(i) => {
            put(out, 9);
            put(out, i as u128);
        }
        Node::Split { cell, mask, .. } => {
            put(out, 11);
            put(out, cell as u128);
            put(out, mask as u128);
            put(out, skip as u128);
        }
        Node::Sem(h) => {
            put(out, 12);
            put_states(out, cert, h);
        }
        Node::Comp(km, h) => {
            put(out, 13);
            put(out, km as u128);
            put_states(out, cert, h);
        }
        Node::Reach => put(out, 14),
        Node::XSem(h) => {
            put(out, 15);
            put_exact(out, cert, h);
        }
        Node::XComp(km, h) => {
            put(out, 16);
            put(out, km as u128);
            put_exact(out, cert, h);
        }
        Node::XDrv(i) => {
            let x = &cert.drives[i as usize];
            put(out, 17);
            put(out, x.lever as u128);
            put(out, x.walks.len() as u128);
            for w in &x.walks {
                put(out, w.len() as u128);
                for &c in w {
                    put(out, c as u128);
                }
            }
            let (tag, at) = match x.end {
                XEnd::Lever(e) => (0, e),
                XEnd::TorchTop(e) => (1, e),
                XEnd::TorchLev(e) => (2, e),
            };
            put(out, tag);
            put(out, at as u128);
        }
        Node::MRef(_) => panic!("S5 trees have no mref"),
        Node::Task(_) => unreachable!("task placeholders are merged away"),
    }
}

/// Byte size of every subtree (children come before parents in `cert.nodes`).
fn sizes(cert: &Cert) -> Vec<u64> {
    let mut sz = vec![0u64; cert.nodes.len()];
    let mut buf = Vec::new();
    for (k, &n) in cert.nodes.iter().enumerate() {
        sz[k] = match n {
            Node::Fix(t) => 1 + sz[t as usize],
            Node::Split { cell, mask, yes, no } => {
                let y = sz[yes as usize];
                1 + vlen(cell as u128) + vlen(mask as u128) + vlen(y as u128) + y + sz[no as usize]
            }
            _ => {
                buf.clear();
                header(&mut buf, cert, n, 0);
                buf.len() as u64
            }
        };
    }
    sz
}

/// Write the subtree at `root` in pre-order.
fn emit(out: &mut Vec<u8>, cert: &Cert, sz: &[u64], root: u32) {
    let mut stack = vec![root];
    while let Some(k) = stack.pop() {
        let n = cert.nodes[k as usize];
        match n {
            Node::Fix(t) => {
                header(out, cert, n, 0);
                stack.push(t);
            }
            Node::Split { yes, no, .. } => {
                header(out, cert, n, sz[yes as usize]);
                stack.push(no);
                stack.push(yes);
            }
            _ => header(out, cert, n, 0),
        }
    }
}

/// Write `cert` (an S5 certificate) as `s5-search-tree-bin/1`; returns the byte size.
pub(super) fn write(inst: &Instance, budget: usize, cert: &Cert, path: &Path) -> std::io::Result<u64> {
    assert!(cert.exact, "s5-search-tree-bin/1 holds S5 certificates");
    let sz = sizes(cert);
    let mut body: Vec<u8> = Vec::new();
    let mut offs: Vec<u64> = Vec::with_capacity(cert.lemmas.len());
    for (m, r) in &cert.lemmas {
        offs.push(body.len() as u64);
        for &x in m {
            put(&mut body, x as u128);
        }
        let before = body.len() as u64;
        emit(&mut body, cert, &sz, *r);
        debug_assert_eq!(body.len() as u64 - before, sz[*r as usize]);
    }
    let root_off = body.len() as u64;
    emit(&mut body, cert, &sz, cert.root);
    let mut head = b"S5TB".to_vec();
    put(&mut head, 1);
    let (sx, sy, sz_) = inst.size;
    for v in [sx, sy, sz_, inst.n] {
        put(&mut head, v as u128);
    }
    put(&mut head, inst.outs.len() as u128);
    for &o in &inst.outs {
        put(&mut head, o as u128);
    }
    put(&mut head, budget as u128);
    put(&mut head, offs.len() as u128);
    for &o in &offs {
        put(&mut head, o as u128);
    }
    put(&mut head, root_off as u128);
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    f.write_all(&head)?;
    f.write_all(&body)?;
    f.flush()?;
    Ok((head.len() + body.len()) as u64)
}

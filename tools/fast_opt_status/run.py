#!/usr/bin/env python3
"""Fast-optimality status table (docs/fast_optimal_status.md).

One command recomputes every cheap SAT-free lower bound (static physical bound,
geo_bound class-network enumerator in both Φ modes, S3 search driver within a
node cap) and joins it with the documented optima, then rewrites the table
between the status markers of docs/fast_optimal_status.md.

    python3 tools/fast_opt_status/run.py               # run the bench, update the doc
    python3 tools/fast_opt_status/run.py --from FILE   # reuse FS_JSON lines, no cargo
    python3 tools/fast_opt_status/run.py --no-doc      # print the table only

Besides the markdown table it writes docs/fast_optimal_status.json (same rows as
JSON, schema "fast-opt-status/1"), which the /status page of the site reads.

Environment passed through to the bench: FS_ONLY, FS_MODES, FS_MAX_VISITS, FS_UNCAPPED,
FS_THREADS, FS_S_CAP, FS_S_THREADS, FS_SKIP_GEO, FS_SKIP_S, FS_CHECKER.
FS_LOCK=<path> runs cargo under the shared CPU lock (flock.py next to it or
FS_FLOCK=<flock.py>).

No SAT solver is run. Known optima are quoted from the docs (KNOWN below):
update KNOWN when a document changes an optimum or an interval.
"""
import argparse
import datetime
import json
import os
import pathlib
import platform
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "target" / "fast-opt-status"
DOC = ROOT / "docs" / "fast_optimal_status.md"
# Machine-readable copy of the same table, read by the /status page
# (docs/formal_site_design.md section 8). Rewritten together with DOC.
DOC_JSON = ROOT / "docs" / "fast_optimal_status.json"
BEGIN = "<!-- status:begin -->"
END = "<!-- status:end -->"

# Documented optima and intervals per (case, mode). `upper`: best known layout
# (cost); `lower_sat`: best lower bound including SAT-based refutations; `opt`:
# closed optimum. Evidence strings say where the number comes from and how it is
# backed (증명 = Lean theorem, 검사 = LRAT/search-check VERIFIED, 측정 = run,
# 논증 = argument in a doc, 가정 = trusted).
#
# `vocab=True`: the lower half of `opt`/`lower_sat` holds only for layouts whose signals
# lie in the netlist vocabulary (geo: `hvoc`; Rust/class CNF: `VocabCore`). The Lean
# free-pin Φ (`PhiAdm`) has no such restriction, so these are vocabulary-relative
# bounds, not Φ bounds (`A-netlist-vocab`). `vocab_false=True`: a kernel-checked `PhiAdm`
# solution lies below the geo value, so geo is not a lower bound of that row at all and
# is left out of the best lower bound (merged MUX: `mux14_phiAdm_merged`, 14 < 17).
# `vocab_ok=True`: the optimum also has a vocabulary-free SAT-free proof (default NAND2:
# the S6 tree `nand9_phiOpt_default` is about `PhiOpt`), so a geo winner does not demote it.
KNOWN = {
    ("not", "default"): dict(opt=3, ev="물리 하한 3 = Exact 배치 (`fast_optimal_a_tier.md` 3.2, 측정); LRAT `VERIFIED` (`certified_optimum_library.md` 1.4, 검사)"),
    ("not", "merged"): dict(opt=3, ev="물리 하한 3 = 배치 (`fast_optimal_a_tier.md` 3.2, 측정)"),
    ("nor2-1x4x2", "default"): dict(opt=4, ev="물리 하한 4 = 배치 (측정); LRAT `VERIFIED` (검사)"),
    ("nor2-1x4x2", "merged"): dict(opt=4, ev="물리 하한 4 = 배치 (측정)"),
    ("nor2-2x5x3", "default"): dict(opt=4, ev="물리 하한 4 = 배치 (측정); LRAT `VERIFIED` (검사)"),
    ("nor2-2x5x3", "merged"): dict(opt=4, ev="물리 하한 4 = 배치 (측정)"),
    ("or2", "default"): dict(opt=4, ev="물리 하한 4 = 배치 (측정); LRAT `VERIFIED` (검사)"),
    ("or2", "merged"): dict(opt=4, ev="물리 하한 4 = 배치 (측정)"),
    ("and2", "default"): dict(opt=9, ev="물리 하한 9 (`and2_needs_nine_blocks`, 증명) = 배치 (측정); LRAT `VERIFIED` (검사)"),
    ("and2", "merged"): dict(opt=9, ev="물리 하한 9 (증명) = 배치 (측정); LRAT `VERIFIED` (검사)"),
    ("nand2", "default"): dict(opt=9, vocab_ok=True, ev="Φ 하한: LRAT `VERIFIED` (검사, `BudgetFaithful` 가정) / 클래스 하한 9; 배치 9 (측정). 물리 최적은 8. SAT 없이: S6 탐색 트리 Lean 검사 `VERIFIED` (`nand9_phiOpt_default`, `search_driver.md` 10.4, 측정), 9칸 증인 `nand9_phiWit_default` (증명)"),
    ("nand2", "merged"): dict(opt=8, ev="물리 하한 8 (`nand2_needs_eight_blocks`, 증명) = 배치 (측정); LRAT `VERIFIED` (검사)"),
    ("xor2", "default"): dict(opt=20, lower_sat=20, vocab=True, ev="하한 20은 넷리스트 어휘 상대(Rust CNF의 신호 어휘, `VocabCore`). 상한: N2 20칸 배치 (`fast_optimal_xor.md`, 측정). 하한: N3 큐브 + N4 위치 분할 UNSAT (`fast_optimal_xor_closed.md`; CaDiCaL 가정, `BudgetFaithful` 가정, 클래스 CNF 사영은 논증, 거울 Φ-닫힘은 Lean Φ에서 증명 `yz_split_refutes`); L0 잎 7,401/7,518 LRAT `VERIFIED` (`xor_split_certificate.md`). SAT 없는 Lean 사슬 ≥ 16: geo-cert2 b16 `VERIFIED` + `phi_cert_bound_default'` (`geometric_network_bound.md` 14.7.2, 측정)"),
    ("xor2", "merged"): dict(opt=14, vocab=True, ev="하한 14는 넷리스트 어휘 상대(geo·geo-cert2의 `hvoc`); 어휘 없는 하한은 `Spec` 12(전체 어휘 `ClassNetM` 인증서, `spec_relations.md` 8절). 상한 14: 손 증인 `xor14`(= `mx_merged_phi` 배치)가 자유 핀 병합 Φ 해 (`xor14_phiAdm_merged`, `spec_relations.md` 4절, 증명; 전사 안 된 rsdsl 제한은 논증). 생존 증인 `xorAuto14`는 스위치 옆 금지를 어겨 Φ 해가 아니다(`survivor_switchSide_fails`). Lean 사슬 하한 14: geo-cert2 병합 b14 `VERIFIED` + `phi_cert2_bound_merged` (14.7.2, 측정)"),
    ("xnor2", "default"): dict(ev="상자·최적 기록 없음 (하한 16은 G6 일반 목록 규칙, `geometric_network_bound.md` 15.4)"),
    ("xnor2", "merged"): dict(box="2x6x4", ev="Φ 상한 모름: 2x6x4 생존 증인 `xnor15`(15칸)는 S0 배치이고 Spec 원소지만 rsdsl 스위치 옆 금지를 어겨 자유 핀 Φ 해가 아니다(`survivor_switchSide_fails`, `spec_relations.md` 4절, 증명). 하한 15는 geo"),
    ("half_adder", "default"): dict(upper=37, lower_sat=18, vocab=True, ev="하한 18은 넷리스트 어휘 상대. 상한 37 (N2, 측정). SAT 하한 18: 층 + 예산 17 UNSAT 5.1 s (`fast_optimal_class_cnf.md` 3.3, CaDiCaL 가정)"),
    ("half_adder", "merged"): dict(upper=40, ev="상한 40: `apply_fast_optimal` 60 s 배치 (`fast_optimal_a_tier.md` 3.3, 측정). `haM18_certified` 18칸은 S0 배치이자 eager 병합 Φ 해이지만 레버 b가 상자 안쪽이라 자유 핀 Φ 해가 아니다(`interior_lever_not_phi`, `survivor_witness.md` 6.4) — Φ 상한이 아니다"),
    ("mux", "default"): dict(opt=18, vocab=True, ev="하한 18은 넷리스트 어휘 상대(geo의 `hvoc`): 어휘 밖 신호를 쓰는 기본 Φ 배치가 18칸 미만인지는 모른다(14칸 `mux14`는 병합 가루라 기본 Φ 해가 아니다). 상한: 층 + 예산 18 배치 18칸 (`fast_optimal_class_cnf.md` 3.3, 측정·시뮬레이터 검증); 기본 Φ 증인 `muxD18b_phiAdm` (`survivor_witness.md` 6.3, 증명). 하한: 클래스/기하 하한 18"),
    ("mux", "merged"): dict(upper=14, vocab_false=True, ev="상한 14: 애니타임 드라이버 LNS가 찾은 `mux14`가 자유 핀 병합 Φ 해 (`mux14_phiAdm_merged`, 커널; `anytime_driver.md` 3.2, `spec_relations.md` 4절; 전사 안 된 rsdsl 제한은 논증). 이 배치의 병합 가루 신호(0xfa, 0xcf, 0x05, 0x30)는 넷리스트 어휘 밖이라 geo 17(`phi_interference_bound_merged`, 가설 `hvoc`)은 넷리스트 어휘 상대 하한일 뿐 Φ 하한이 아니다: 그래서 최선 하한에서 뺐다. 이전 상한 18: `muxD18b_phiAdm_merged`. `mux17_certified` 17칸은 S0 배치이자 eager 병합 Φ 해이지만 레버가 상자 안쪽이라 자유 핀 Φ 해가 아니다(`interior_lever_not_phi`, `survivor_witness.md` 1절·6.4). 하한 17은 geo (`class_network_projection.md` 9.4)"),
    ("and3", "default"): dict(ev="상자·최적 기록 없음"),
    ("and3", "merged"): dict(box="3x6x4", ev="Φ 상한 모름: 3x6x4 생존 증인 `and3_12`(12칸)는 S0 배치이고 Spec 원소지만 rsdsl 스위치 옆 금지를 어겨 자유 핀 Φ 해가 아니다(`survivor_switchSide_fails`, `spec_relations.md` 4절, 증명). 하한 12: 병합 geo (`class_network_projection.md` 9.4, `phi_interference_bound_merged`) = 정적 3입력 값(가정)"),
    ("maj3", "default"): dict(lower_sat=22, vocab=True, ev="상자·최적 기록 없음. SAT 클래스 하한 22(넷리스트 어휘 상대) (`geometric_network_bound.md` 3절, CaDiCaL 가정)"),
    ("maj3", "merged"): dict(ev="상자·최적 기록 없음"),
}

THREE_INPUT = {"mux", "and3", "maj3"}

ORDER = ["not", "nor2-1x4x2", "nor2-2x5x3", "or2", "and2", "nand2", "xor2", "xnor2",
         "half_adder", "mux", "and3", "maj3"]

BACKING = {
    "static": "증명 `block_bound_support` (S0, `Staged`, `DustOnSolid`); Φ 해 ⇒ staged S0는 G1 (`GateAcyclic` 설정은 측정, `Reach15`는 예산 ≤ 15에서 `phiAdm_of_L`로 증명); 값은 2입력이면 Lean 커널 표(`blockBound_table2`), 3입력이면 Rust 값뿐(가정, `block_lower_bound.md` 2·5절)",
    "geo-default": "넷리스트 어휘 상대(가설 `hvoc`, 가정 `A-netlist-vocab`: Lean `PhiAdm`에는 어휘 제한이 없다). Lean 정리 `phi_interference_bound_default`(+ XOR2 `phi_xor2_survivor_bound`), 가설 `GateAcyclic`(설정, 측정)과 `Reach15`(예산 ≤ 15면 `phiAdm_of_L`, 넘으면 가정); 논증: 열거 완전성, Rust 평가기 = Lean `ClassNet` (D1–D9, D11). 가장 약한 고리는 논증(값 ≥ 17이면 가정)",
    "geo-merged": "넷리스트 어휘 상대(가설 `hvoc`, 가정 `A-netlist-vocab`; 병합 MUX에서는 거짓: `mux14_phiAdm_merged`). Lean 정리 `phi_interference_bound_merged` (`ClassNetM`), 가설 `GateAcyclic`(설정, 측정)과 `Reach15`(예산 ≤ 15면 `phiAdm_of_L`, 넘으면 가정); 논증: 열거 완전성, Rust 평가기 = Lean (D1–D9, D11). 가장 약한 고리는 논증(값 ≥ 17이면 가정)",
    "s3": "증명 `checkS3_sound` (S0 물리, Φ 무관); 신뢰: JSON 파서, 컴파일된 `search-check`",
}


def run_bench(raw: pathlib.Path) -> None:
    cmd = ["cargo", "test", "--release", "--lib", "fast_opt_status_bench", "--", "--ignored", "--nocapture"]
    lock = os.environ.get("FS_LOCK")
    if lock:
        flock = os.environ.get("FS_FLOCK") or str(pathlib.Path(lock).with_name("flock.py"))
        cmd = [sys.executable, flock, lock] + cmd
    OUT.mkdir(parents=True, exist_ok=True)
    print("running:", " ".join(cmd), file=sys.stderr)
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    lines = [l[len("FS_JSON "):] for l in p.stdout.splitlines() if l.startswith("FS_JSON ")]
    if p.returncode != 0 or not lines:
        sys.stderr.write(p.stdout[-4000:] + p.stderr[-4000:])
        sys.exit(f"bench failed (exit {p.returncode})")
    raw.write_text("\n".join(lines) + "\n")
    # cargo test may rewrite fixtures under test/; never keep them.
    subprocess.run(["git", "checkout", "--", "test/"], cwd=ROOT, capture_output=True)


def load(raw: pathlib.Path):
    static, geo, s3 = {}, {}, {}
    for line in raw.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["kind"] == "static":
            static[r["case"]] = r
        elif r["kind"] == "geo":
            geo[(r["case"], r["mode"])] = r
        elif r["kind"] == "s3":
            s3.setdefault(r["case"], []).append(r)
    return static, geo, s3


def fmt_s(x):
    if x is None:
        return "—"
    if x < 0.001:
        return "<1 ms"
    if x < 1:
        return f"{x * 1000:.0f} ms"
    return f"{x:.1f} s"


def rows(static, geo, s3):
    out = []
    for case in ORDER:
        if case not in static:
            continue
        st = static[case]
        for mode in ["default", "merged"]:
            k = KNOWN.get((case, mode), {})
            cands = []  # (value, method, secs, backing, note, rank); rank: lower = fewer argued links
            # 3-input static values have no Lean kernel table (assumed), so geo (argued) ranks first there
            cands.append((st["value"], "정적 물리 `blockBoundSupp`", st["secs"], BACKING["static"], "",
                          3 if case in THREE_INPUT else 0))
            g = geo.get((case, mode))
            if g and "lower" in g and not k.get("vocab_false"):
                v = g["exact"] if g["exact"] is not None else g["lower"]
                note = "" if g["exact"] is not None else f"한도 {g['visits']:,} 방문에서 멈춤 (≥)"
                cands.append((v, "geo_bound (G0–G3" + (", D10b" if mode == "merged" else "") + ", 어휘 상대)", g["secs"],
                              BACKING["geo-" + mode], note, 2))
            s3_cert = [r for r in s3.get(case, []) if r.get("cert") and r.get("budget") is not None]
            for r in s3_cert:
                ok = r.get("verified")
                tag = "VERIFIED" if ok else ("검사 안 함" if ok is None else "FAILED")
                if ok is False:
                    continue
                secs = r["search_s"] + r.get("write_s", 0) + (r.get("check_s") or 0)
                cands.append((r["budget"] + 1, f"S3 인증서 (예산 {r['budget']}, {r['nodes']:,} 노드, {tag})", secs,
                              BACKING["s3"], "", 1))
            best = max(c[0] for c in cands)
            # among methods reaching the best value: the best-backed one, then the fastest
            winner = min((c for c in cands if c[0] == best), key=lambda c: (c[5], c[2]))
            capped = winner[4] != ""
            opt = k.get("opt")
            upper = opt if opt is not None else k.get("upper")
            lower_sat = opt if opt is not None else k.get("lower_sat")
            if opt is not None:
                known = f"**{opt}**"
            elif upper is not None or lower_sat is not None:
                known = f"[{lower_sat if lower_sat is not None else '?'}, {upper if upper is not None else '?'}]"
            else:
                known = "모름"
            # vocabulary-relative lower bounds (geo, Rust/class CNF): see KNOWN
            # `vocab_ok`: a quoted SAT-free proof of the same value has no vocabulary restriction
            vocab = (bool(k.get("vocab")) or "어휘 상대" in winner[1]) and not k.get("vocab_ok")
            if k.get("vocab"):
                known += " (하한 어휘 상대)"
            gap = (upper - best) if upper is not None else None
            closed = gap == 0 and not vocab
            closed_vocab = gap == 0 and vocab
            box = k.get("box") or st.get("box") or "—"
            out.append(dict(
                case=case, mode=mode, box=box, known=known, evidence=k.get("ev", ""),
                # structured KNOWN values; prepare-status.mjs cross-checks the /status catalog against them
                known_opt=opt, known_upper=upper, known_lower_sat=lower_sat,
                lower=best, lower_ge=capped, method=winner[1], secs=winner[2], backing=winner[3], note=winner[4],
                gap=gap, closed=closed, closed_vocab=closed_vocab, vocab_relative=vocab,
                vocab_false=bool(k.get("vocab_false")),
                geo=(None if not g else dict(exact=g.get("exact"), lower=g.get("lower"), secs=g.get("secs"),
                                             visits=g.get("visits"), aborted=g.get("aborted"))),
                static=st["value"],
            ))
    return out


def s3_rows(s3):
    out = []
    for case in ORDER:
        for r in s3.get(case, []):
            out.append(r)
    return out


def markdown(rs, s3, meta):
    L = []
    L.append(f"측정: {meta['when']}, `{meta['host']}`, 커밋 `{meta['commit']}`. "
             f"geo 방문 한도 {meta['max_visits']}, S3 노드 상한 {meta['s_cap']}. SAT 실행 없음.")
    L.append("")
    L.append("| 인스턴스 | 상자 | Φ | 알려진 최적 / 구간 | SAT 없는 최선 하한 | 방법 | 시간 | 틈 | 정적 | geo |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in rs:
        lo = ("≥ " if r["lower_ge"] else "") + str(r["lower"])
        gap = "—" if r["gap"] is None else ("**0 (닫힘)**" if r["closed"] else
                                            "0 (어휘 상대 닫힘)" if r["closed_vocab"] else str(r["gap"]))
        g = r["geo"]
        if g is None:
            gs = "—"
        elif g["exact"] is not None:
            gs = f"{g['exact']} ({fmt_s(g['secs'])})"
        else:
            gs = f"≥ {g['lower']} (한도, {fmt_s(g['secs'])})"
        if g is not None and r["vocab_false"]:
            gs += " — Φ 하한 아님"
        L.append(f"| {r['case']} | {r['box']} | {r['mode']} | {r['known']} | {lo} | {r['method']} | "
                 f"{fmt_s(r['secs'])} | {gap} | {r['static']} | {gs} |")
    L.append("")
    L.append("S3 탐색 (물리 S0, Φ 무관; 예산 = 정적 하한 − 1은 뿌리 `bound` 잎, 예산 = 정적 하한은 첫 실제 탐색):")
    L.append("")
    L.append("| 인스턴스 | 예산 | 결과 | 노드 | 탐색 | Lean 검사 |")
    L.append("|---|---|---|---|---|---|")
    for r in s3:
        if "skipped" in r:
            L.append(f"| {r['case']} | — | 건너뜀: {r['skipped']} | | | |")
            continue
        if r.get("cert"):
            chk = "없음 (검사기 없음)" if r.get("verified") is None else (
                f"{'VERIFIED' if r['verified'] else 'FAILED'} ({fmt_s(r.get('check_s'))})")
            L.append(f"| {r['case']} | {r['budget']} | 인증서 | {r['nodes']:,} | {fmt_s(r['search_s'])} | {chk} |")
        else:
            why = ("Open: 어떤 잎도 닫지 못하는 완전 배정" if r["fail"] == "Open"
                   else f"Cap: 노드 상한 {r['cap']:,}")
            L.append(f"| {r['case']} | {r['budget']} | {why} | — | {fmt_s(r['search_s'])} | — |")
    L.append("")
    L.append("근거 (행별):")
    L.append("")
    for r in rs:
        L.append(f"- **{r['case']} / {r['mode']}**: 최적 — {r['evidence'] or '기록 없음'}. "
                 f"하한 {('≥ ' if r['lower_ge'] else '')}{r['lower']} — {r['backing']}"
                 + (f" ({r['note']})" if r['note'] else "") + ".")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src", help="FS_JSON lines (without prefix) from an earlier run")
    ap.add_argument("--no-doc", action="store_true")
    a = ap.parse_args()
    raw = pathlib.Path(a.src) if a.src else OUT / "raw.jsonl"
    if not a.src:
        run_bench(raw)
    static, geo, s3 = load(raw)
    rs = rows(static, geo, s3)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    meta = dict(
        when=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        host=f"{platform.system()} {platform.machine()}, load {os.getloadavg()[0]:.1f}",
        commit=commit,
        max_visits=os.environ.get("FS_MAX_VISITS", "30000000"),
        s_cap=os.environ.get("FS_S_CAP", "2000000"),
    )
    md = markdown(rs, s3_rows(s3), meta)
    OUT.mkdir(parents=True, exist_ok=True)
    status = json.dumps(dict(schema="fast-opt-status/1", meta=meta, rows=rs, s3=s3_rows(s3)),
                        ensure_ascii=False, indent=1) + "\n"
    (OUT / "status.json").write_text(status)
    (OUT / "status.md").write_text(md)
    if a.no_doc:
        print(md)
        return
    doc = DOC.read_text()
    i, j = doc.index(BEGIN), doc.index(END)
    DOC.write_text(doc[: i + len(BEGIN)] + "\n" + md + doc[j:])
    DOC_JSON.write_text(status)
    print(md)
    print(f"updated {DOC.relative_to(ROOT)}", file=sys.stderr)


if __name__ == "__main__":
    main()

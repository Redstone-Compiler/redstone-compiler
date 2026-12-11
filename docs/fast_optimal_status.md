# 빠른 최적성 상태표 (모든 인스턴스, 한 명령으로 다시 계산)

목표는 Exact placer의 최적을 1초 안에, Lean 기반 위에서, SAT 없이 증명하는 것이다. 이 문서는 지금까지
알려진 모든 fast-optimality 인스턴스의 상태를 한 표에 모은다. 표의 SAT 없는 숫자는 명령 하나로 다시 계산한다.
그래서 병합할 때마다 무엇이 움직였는지 바로 보인다.

```bash
FS_LOCK="<공유 노트>/cpu.lock" FS_FLOCK=<flock.py> python3 tools/fast_opt_status/run.py
```

`FS_LOCK`이 없으면 잠금 없이 돈다. 명령은 다음 일을 한다.

1. ignored 테스트 `fast_opt_status_bench`(`exact/fast_opt_status.rs`)를 release로 돌린다.
2. 아래 `status:begin`과 `status:end` 사이를 새 표로 바꾼다.
3. 원자료를 `target/fast-opt-status/{raw.jsonl,status.json,status.md}`에 남긴다.
4. `git checkout -- test/`로 테스트가 고친 픽스처를 되돌린다.
5. 같은 표를 `docs/fast_optimal_status.json`(스키마 `fast-opt-status/1`)으로 쓴다. 사이트의 `/status/` 페이지가 이 파일을 읽는다(`docs/formal_site_design.md` 8절).

`--from target/fast-opt-status/raw.jsonl`을 주면 cargo 없이 표만 다시 만든다. `--no-doc`을 주면 문서를 건드리지 않는다.

**SAT은 한 번도 돌리지 않는다.** CaDiCaL 실행도, 새 SAT 인코딩도 없다. SAT에 기댄 숫자(알려진 최적, SAT 하한)는
문서에서 인용한다. 인용 값은 `run.py`의 `KNOWN`에 있고 출처 문서를 적어 두었다. 문서가 최적이나 구간을 바꾸면 `KNOWN`도 고친다.

분류 기호는 다른 fast-opt 문서와 같다.

- **증명**: Lean 정리이고, `Audit.lean`이 공리를 고정한다.
- **검사**: LRAT `lrat-check` 또는 `search-check`가 `VERIFIED`를 냈다.
- **측정**: 실행에서 본 값이다.
- **논증**: 문서의 손 논증이고, Lean 정리가 아니다.
- **가정**: 믿고 쓰는 것이다.

"최적"은 (상자, 자유 핀 `ExactPlacerConfig::new(dim)`, Φ 모드)에 상대적이다. 단 물리 하한과 S3 인증서는 S0 물리
기준이라 Φ와 무관하다.

## 1. 무엇을 계산하나

| 열 | 계산 | 시간 규모 | 뒷받침 |
|---|---|---|---|
| 정적 | `block_bound::block_bound`(= Lean `blockBoundSupp`) | µs | **증명** `block_bound_support`. 2입력 값은 `matches_lean_tables`로 Lean 커널 표와 같다는 것을 **측정**했다. 3입력은 커널 계산이 없다 |
| geo | `geo_bound::geo_bound`. 기본 Φ에는 받침, 간섭, 토치 받침, `xor_tight`를 켜고, 병합 Φ에는 받침, 간섭, 토치 받침, `merged_rep_src`를 켠다 | ms – 수십 s | **증명**: 기본 Φ는 `phi_interference_bound_default`, XOR2는 `phi_xor2_survivor_bound`, 병합 Φ는 `phi_interference_bound_merged`. **논증**: 열거 완전성, Rust 평가기와 Lean `ClassNet`/`ClassNetM`의 대응(D1–D9, D11). **가정**: Φ의 Lean 옮겨 적기(`lean_rule_drift`가 지킨다) |
| S3 | `fast_opt_s2::search`, `Leaves::Sem`, lookahead, 거울 `mref`, 노드 상한. 예산은 정적 하한 − 1과 정적 하한 둘이다 | ms – 수 s | **증명** `checkS3_sound`. `search-check`가 있으면 **검사**한다(`FS_CHECKER`, 기본은 `formal/.lake/build/bin/search-check`) |

"SAT 없는 최선 하한"은 세 열의 최댓값이다. "방법"과 "시간"은 그 값에 닿은 가장 빠른 방법의 것이다. geo가 방문 한도에서
멈추면 그때까지 빈 것으로 확인한 예산 + 1을 "≥"로 적는다. "틈"은 알려진 최적(없으면 상한) − SAT 없는 최선 하한이다.
틈 0은 **SAT 없이 하한이 닫힌다**는 뜻이다. 상한 쪽 배치는 대부분 과거 SAT 탐색이 찾은 것이고, 시뮬레이터로 검증했다
(인용, 다시 찾지 않음).

S3 탐색은 2입력까지만 돈다. `exact_core::block_bound_supp`가 `n ≤ 2`에서만 값을 내고, S 트랙의 인스턴스도 거기까지다.
MUX, AND3, maj3는 건너뛴다(4절 빈틈).

## 2. 상태표

<!-- status:begin -->
측정: 2026-12-11 21:25, `Darwin arm64, load 4.0`, 커밋 `22fc073`. geo 방문 한도 30000000, S3 노드 상한 2000000. SAT 실행 없음.

| 인스턴스 | 상자 | Φ | 알려진 최적 / 구간 | SAT 없는 최선 하한 | 방법 | 시간 | 틈 | 정적 | geo |
|---|---|---|---|---|---|---|---|---|---|
| not | 1x3x2 | default | **3** | 3 | 정적 물리 `blockBoundSupp` | <1 ms | **0 (닫힘)** | 3 | 3 (<1 ms) |
| not | 1x3x2 | merged | **3** | 3 | 정적 물리 `blockBoundSupp` | <1 ms | **0 (닫힘)** | 3 | 3 (<1 ms) |
| nor2-1x4x2 | 1x4x2 | default | **4** | 4 | 정적 물리 `blockBoundSupp` | <1 ms | **0 (닫힘)** | 4 | 4 (<1 ms) |
| nor2-1x4x2 | 1x4x2 | merged | **4** | 4 | 정적 물리 `blockBoundSupp` | <1 ms | **0 (닫힘)** | 4 | 4 (<1 ms) |
| nor2-2x5x3 | 2x5x3 | default | **4** | 4 | 정적 물리 `blockBoundSupp` | <1 ms | **0 (닫힘)** | 4 | 4 (<1 ms) |
| nor2-2x5x3 | 2x5x3 | merged | **4** | 4 | 정적 물리 `blockBoundSupp` | <1 ms | **0 (닫힘)** | 4 | 4 (<1 ms) |
| or2 | 2x4x3 | default | **4** | 4 | 정적 물리 `blockBoundSupp` | <1 ms | **0 (닫힘)** | 4 | 4 (<1 ms) |
| or2 | 2x4x3 | merged | **4** | 4 | 정적 물리 `blockBoundSupp` | <1 ms | **0 (닫힘)** | 4 | 4 (<1 ms) |
| and2 | 2x4x3 | default | **9** | 9 | 정적 물리 `blockBoundSupp` | <1 ms | **0 (닫힘)** | 9 | 9 (<1 ms) |
| and2 | 2x4x3 | merged | **9** | 9 | 정적 물리 `blockBoundSupp` | <1 ms | **0 (닫힘)** | 9 | 9 (<1 ms) |
| nand2 | 2x4x3 | default | **9** | 9 | geo_bound (G0–G3) | 4 ms | **0 (닫힘)** | 8 | 9 (4 ms) |
| nand2 | 2x4x3 | merged | **8** | 8 | 정적 물리 `blockBoundSupp` | <1 ms | **0 (닫힘)** | 8 | 8 (2 ms) |
| xor2 | 2x6x4 | default | **20** | ≥ 17 | geo_bound (G0–G3) | 46.2 s | 3 | 9 | ≥ 17 (한도, 46.2 s) |
| xor2 | 2x6x4 | merged | **14** | 14 | geo_bound (G0–G3, D10b) | 27.2 s | **0 (닫힘)** | 9 | 14 (27.2 s) |
| xnor2 | — | default | 모름 | 16 | geo_bound (G0–G3) | 6.2 s | — | 11 | 16 (6.2 s) |
| xnor2 | — | merged | **15** | 15 | geo_bound (G0–G3, D10b) | 5.1 s | **0 (닫힘)** | 11 | 15 (5.1 s) |
| half_adder | 3x6x4 | default | [18, 37] | 18 | geo_bound (G0–G3) | 204.6 s | 19 | 11 | 18 (204.6 s) |
| half_adder | 3x6x4 | merged | [?, 18] | ≥ 15 | geo_bound (G0–G3, D10b) | 36.4 s | 3 | 11 | ≥ 15 (한도, 36.4 s) |
| mux | 3x6x4 | default | **18** | 18 | geo_bound (G0–G3) | 9.9 s | **0 (닫힘)** | 12 | 18 (9.9 s) |
| mux | 3x6x4 | merged | **17** | 17 | geo_bound (G0–G3, D10b) | 124.7 s | **0 (닫힘)** | 12 | 17 (124.7 s) |
| and3 | — | default | 모름 | 13 | geo_bound (G0–G3) | 17 ms | — | 12 | 13 (17 ms) |
| and3 | — | merged | **12** | 12 | 정적 물리 `blockBoundSupp` | 5 ms | **0 (닫힘)** | 12 | 12 (5 ms) |
| maj3 | — | default | 모름 | ≥ 21 | geo_bound (G0–G3) | 54.7 s | — | 12 | ≥ 21 (한도, 54.7 s) |
| maj3 | — | merged | 모름 | ≥ 18 | geo_bound (G0–G3, D10b) | 57.9 s | — | 12 | ≥ 18 (한도, 57.9 s) |

S3 탐색 (물리 S0, Φ 무관; 예산 = 정적 하한 − 1은 뿌리 `bound` 잎, 예산 = 정적 하한은 첫 실제 탐색):

| 인스턴스 | 예산 | 결과 | 노드 | 탐색 | Lean 검사 |
|---|---|---|---|---|---|
| not | 2 | 인증서 | 1 | <1 ms | VERIFIED (1.2 s) |
| not | 3 | Open: 어떤 잎도 닫지 못하는 완전 배정 | — | <1 ms | — |
| nor2-1x4x2 | 3 | 인증서 | 1 | <1 ms | VERIFIED (21 ms) |
| nor2-1x4x2 | 4 | Open: 어떤 잎도 닫지 못하는 완전 배정 | — | <1 ms | — |
| nor2-2x5x3 | 3 | 인증서 | 1 | <1 ms | VERIFIED (19 ms) |
| nor2-2x5x3 | 4 | Open: 어떤 잎도 닫지 못하는 완전 배정 | — | 5 ms | — |
| or2 | 3 | 인증서 | 1 | <1 ms | VERIFIED (18 ms) |
| or2 | 4 | Open: 어떤 잎도 닫지 못하는 완전 배정 | — | 3 ms | — |
| and2 | 8 | 인증서 | 1 | <1 ms | VERIFIED (23 ms) |
| and2 | 9 | Open: 어떤 잎도 닫지 못하는 완전 배정 | — | 61 ms | — |
| nand2 | 7 | 인증서 | 1 | <1 ms | VERIFIED (19 ms) |
| nand2 | 8 | Open: 어떤 잎도 닫지 못하는 완전 배정 | — | 60 ms | — |
| xor2 | 8 | 인증서 | 1 | <1 ms | VERIFIED (23 ms) |
| xor2 | 9 | Cap: 노드 상한 2,000,000 | — | 1.6 s | — |
| half_adder | 10 | 인증서 | 1 | <1 ms | VERIFIED (40 ms) |
| half_adder | 11 | Cap: 노드 상한 2,000,000 | — | 2.3 s | — |
| mux | — | 건너뜀: S driver covers at most 2 inputs | | | |

근거 (행별):

- **not / default**: 최적 — 물리 하한 3 = Exact 배치 (`fast_optimal_a_tier.md` 3.2, 측정); LRAT `VERIFIED` (`certified_optimum_library.md` 1.4, 검사). 하한 3 — 증명 `block_bound_support` (S0, `Staged`, `DustOnSolid`); Φ 해 ⇒ staged S0는 G1 (`GateAcyclic`, 병합은 `Reach15` 가정); 값은 Rust `block_bound` (2입력은 Lean 표와 측정 일치, 3입력은 커널 계산 없음).
- **not / merged**: 최적 — 물리 하한 3 = 배치 (`fast_optimal_a_tier.md` 3.2, 측정). 하한 3 — 증명 `block_bound_support` (S0, `Staged`, `DustOnSolid`); Φ 해 ⇒ staged S0는 G1 (`GateAcyclic`, 병합은 `Reach15` 가정); 값은 Rust `block_bound` (2입력은 Lean 표와 측정 일치, 3입력은 커널 계산 없음).
- **nor2-1x4x2 / default**: 최적 — 물리 하한 4 = 배치 (측정); LRAT `VERIFIED` (검사). 하한 4 — 증명 `block_bound_support` (S0, `Staged`, `DustOnSolid`); Φ 해 ⇒ staged S0는 G1 (`GateAcyclic`, 병합은 `Reach15` 가정); 값은 Rust `block_bound` (2입력은 Lean 표와 측정 일치, 3입력은 커널 계산 없음).
- **nor2-1x4x2 / merged**: 최적 — 물리 하한 4 = 배치 (측정). 하한 4 — 증명 `block_bound_support` (S0, `Staged`, `DustOnSolid`); Φ 해 ⇒ staged S0는 G1 (`GateAcyclic`, 병합은 `Reach15` 가정); 값은 Rust `block_bound` (2입력은 Lean 표와 측정 일치, 3입력은 커널 계산 없음).
- **nor2-2x5x3 / default**: 최적 — 물리 하한 4 = 배치 (측정); LRAT `VERIFIED` (검사). 하한 4 — 증명 `block_bound_support` (S0, `Staged`, `DustOnSolid`); Φ 해 ⇒ staged S0는 G1 (`GateAcyclic`, 병합은 `Reach15` 가정); 값은 Rust `block_bound` (2입력은 Lean 표와 측정 일치, 3입력은 커널 계산 없음).
- **nor2-2x5x3 / merged**: 최적 — 물리 하한 4 = 배치 (측정). 하한 4 — 증명 `block_bound_support` (S0, `Staged`, `DustOnSolid`); Φ 해 ⇒ staged S0는 G1 (`GateAcyclic`, 병합은 `Reach15` 가정); 값은 Rust `block_bound` (2입력은 Lean 표와 측정 일치, 3입력은 커널 계산 없음).
- **or2 / default**: 최적 — 물리 하한 4 = 배치 (측정); LRAT `VERIFIED` (검사). 하한 4 — 증명 `block_bound_support` (S0, `Staged`, `DustOnSolid`); Φ 해 ⇒ staged S0는 G1 (`GateAcyclic`, 병합은 `Reach15` 가정); 값은 Rust `block_bound` (2입력은 Lean 표와 측정 일치, 3입력은 커널 계산 없음).
- **or2 / merged**: 최적 — 물리 하한 4 = 배치 (측정). 하한 4 — 증명 `block_bound_support` (S0, `Staged`, `DustOnSolid`); Φ 해 ⇒ staged S0는 G1 (`GateAcyclic`, 병합은 `Reach15` 가정); 값은 Rust `block_bound` (2입력은 Lean 표와 측정 일치, 3입력은 커널 계산 없음).
- **and2 / default**: 최적 — 물리 하한 9 (`and2_needs_nine_blocks`, 증명) = 배치 (측정); LRAT `VERIFIED` (검사). 하한 9 — 증명 `block_bound_support` (S0, `Staged`, `DustOnSolid`); Φ 해 ⇒ staged S0는 G1 (`GateAcyclic`, 병합은 `Reach15` 가정); 값은 Rust `block_bound` (2입력은 Lean 표와 측정 일치, 3입력은 커널 계산 없음).
- **and2 / merged**: 최적 — 물리 하한 9 (증명) = 배치 (측정); LRAT `VERIFIED` (검사). 하한 9 — 증명 `block_bound_support` (S0, `Staged`, `DustOnSolid`); Φ 해 ⇒ staged S0는 G1 (`GateAcyclic`, 병합은 `Reach15` 가정); 값은 Rust `block_bound` (2입력은 Lean 표와 측정 일치, 3입력은 커널 계산 없음).
- **nand2 / default**: 최적 — Φ 하한: LRAT `VERIFIED` (검사, `BudgetFaithful` 가정) / 클래스 하한 9; 배치 9 (측정). 물리 최적은 8. SAT 없이: S6 탐색 트리 Lean 검사 `VERIFIED` (`nand9_phiOpt_default`, `search_driver.md` 10.4, 측정), 9칸 증인 `nand9_phiWit_default` (증명). 하한 9 — 증명 `phi_interference_bound_default`(+ XOR2 `phi_xor2_survivor_bound`); 논증: 열거 완전성, Rust 평가기 = Lean `ClassNet` (D1–D9, D11); 가정: Φ의 Lean 옮겨 적기 (`lean_rule_drift`).
- **nand2 / merged**: 최적 — 물리 하한 8 (`nand2_needs_eight_blocks`, 증명) = 배치 (측정); LRAT `VERIFIED` (검사). 하한 8 — 증명 `block_bound_support` (S0, `Staged`, `DustOnSolid`); Φ 해 ⇒ staged S0는 G1 (`GateAcyclic`, 병합은 `Reach15` 가정); 값은 Rust `block_bound` (2입력은 Lean 표와 측정 일치, 3입력은 커널 계산 없음).
- **xor2 / default**: 최적 — 상한: N2 20칸 배치 (`fast_optimal_xor.md`, 측정). 하한: N3 큐브 + N4 위치 분할 UNSAT (`fast_optimal_xor_closed.md`, CaDiCaL 가정, 거울 Φ-닫힘 가정); L0 잎 7,401/7,518 LRAT `VERIFIED` (`xor_split_certificate.md`). SAT 없는 Lean 사슬 ≥ 16: geo-cert2 b16 `VERIFIED` + `phi_cert_bound_default'` (`geometric_network_bound.md` 14.7.2, 측정). 하한 ≥ 17 — 증명 `phi_interference_bound_default`(+ XOR2 `phi_xor2_survivor_bound`); 논증: 열거 완전성, Rust 평가기 = Lean `ClassNet` (D1–D9, D11); 가정: Φ의 Lean 옮겨 적기 (`lean_rule_drift`) (한도 30,000,022 방문에서 멈춤 (≥)).
- **xor2 / merged**: 최적 — 상한 14: 병합 Φ 증인 `mx_merged_phi` (`geometric_network_bound.md` 10절, 증명), `xorAuto14_certified` (`survivor_witness.md` 1절). Lean 사슬 하한 14: geo-cert2 병합 b14 `VERIFIED` + `phi_cert2_bound_merged` (14.7.2, 측정). 하한 14 — 증명 `phi_interference_bound_merged` (`ClassNetM`, `Reach15`·`GateAcyclic` 가정); 논증: 열거 완전성, Rust 평가기 = Lean (D1–D9, D11).
- **xnor2 / default**: 최적 — 상자·최적 기록 없음 (하한 16은 G6 일반 목록 규칙, `geometric_network_bound.md` 15.4). 하한 16 — 증명 `phi_interference_bound_default`(+ XOR2 `phi_xor2_survivor_bound`); 논증: 열거 완전성, Rust 평가기 = Lean `ClassNet` (D1–D9, D11); 가정: Φ의 Lean 옮겨 적기 (`lean_rule_drift`).
- **xnor2 / merged**: 최적 — 2x6x4 생존 증인 15칸 `xnor15_certified` (`survivor_witness.md` 1절, 증명). 하한 15 — 증명 `phi_interference_bound_merged` (`ClassNetM`, `Reach15`·`GateAcyclic` 가정); 논증: 열거 완전성, Rust 평가기 = Lean (D1–D9, D11).
- **half_adder / default**: 최적 — 상한 37 (N2, 측정). SAT 하한 18: 층 + 예산 17 UNSAT 5.1 s (`fast_optimal_class_cnf.md` 3.3, CaDiCaL 가정). 하한 18 — 증명 `phi_interference_bound_default`(+ XOR2 `phi_xor2_survivor_bound`); 논증: 열거 완전성, Rust 평가기 = Lean `ClassNet` (D1–D9, D11); 가정: Φ의 Lean 옮겨 적기 (`lean_rule_drift`).
- **half_adder / merged**: 최적 — 상한 18: `haM18_certified` (`survivor_witness.md` 6.4, 증명; 레버 b가 상자 안쪽이라 자유 핀 Φ 해는 아님). 이전 상한 40 (`apply_fast_optimal` 60 s, `fast_optimal_a_tier.md` 3.3, 측정). 하한 ≥ 15 — 증명 `phi_interference_bound_merged` (`ClassNetM`, `Reach15`·`GateAcyclic` 가정); 논증: 열거 완전성, Rust 평가기 = Lean (D1–D9, D11) (한도 30,000,134 방문에서 멈춤 (≥)).
- **mux / default**: 최적 — 상한: 층 + 예산 18 배치 18칸 (`fast_optimal_class_cnf.md` 3.3, 측정·시뮬레이터 검증); 기본 Φ 증인 `muxD18b_phiAdm` (`survivor_witness.md` 6.3, 증명). 하한: 클래스/기하 하한 18. 하한 18 — 증명 `phi_interference_bound_default`(+ XOR2 `phi_xor2_survivor_bound`); 논증: 열거 완전성, Rust 평가기 = Lean `ClassNet` (D1–D9, D11); 가정: Φ의 Lean 옮겨 적기 (`lean_rule_drift`).
- **mux / merged**: 최적 — 3x6x4 생존 증인 17칸 `mux17_certified` (`survivor_witness.md` 1절, 증명). 하한 17 — 증명 `phi_interference_bound_merged` (`ClassNetM`, `Reach15`·`GateAcyclic` 가정); 논증: 열거 완전성, Rust 평가기 = Lean (D1–D9, D11).
- **and3 / default**: 최적 — 상자·최적 기록 없음. 하한 13 — 증명 `phi_interference_bound_default`(+ XOR2 `phi_xor2_survivor_bound`); 논증: 열거 완전성, Rust 평가기 = Lean `ClassNet` (D1–D9, D11); 가정: Φ의 Lean 옮겨 적기 (`lean_rule_drift`).
- **and3 / merged**: 최적 — 3x6x4 생존 증인 12칸 `and3_12_certified` (`survivor_witness.md` 1절, 증명). 하한 12 — 증명 `block_bound_support` (S0, `Staged`, `DustOnSolid`); Φ 해 ⇒ staged S0는 G1 (`GateAcyclic`, 병합은 `Reach15` 가정); 값은 Rust `block_bound` (2입력은 Lean 표와 측정 일치, 3입력은 커널 계산 없음).
- **maj3 / default**: 최적 — 상자·최적 기록 없음 (SAT 클래스 하한 22, `geometric_network_bound.md` 3절). 하한 ≥ 21 — 증명 `phi_interference_bound_default`(+ XOR2 `phi_xor2_survivor_bound`); 논증: 열거 완전성, Rust 평가기 = Lean `ClassNet` (D1–D9, D11); 가정: Φ의 Lean 옮겨 적기 (`lean_rule_drift`) (한도 30,000,030 방문에서 멈춤 (≥)).
- **maj3 / merged**: 최적 — 상자·최적 기록 없음. 하한 ≥ 18 — 증명 `phi_interference_bound_merged` (`ClassNetM`, `Reach15`·`GateAcyclic` 가정); 논증: 열거 완전성, Rust 평가기 = Lean (D1–D9, D11) (한도 30,001,451 방문에서 멈춤 (≥)).
<!-- status:end -->

## 3. 읽는 법 (2026-12-06 첫 실행 기준)

- **SAT 없이 하한이 닫힌 것은 13개 (인스턴스, Φ) 쌍이다.** A 등급 6개 인스턴스 × 두 모드 12쌍과 기본 Φ MUX 3x6x4다.
  - A 등급 12쌍 가운데 10쌍은 정적 물리 하한 하나로 µs 안에 닫힌다. 남은 둘 가운데 병합 Φ NAND(8)도 정적 하한으로 닫힌다.
  - 기본 Φ NAND(9)는 물리 하한(8)으로는 원리상 닫히지 않는다(8칸 물리 배치가 있다). geo의 Φ 상대 하한이 수 ms에 9를 낸다.
  - 기본 Φ MUX(18)는 geo가 약 10 s에 닫는다. 1초 목표 밖이다.
  - 상한 쪽 배치는 과거 SAT 탐색이 찾은 것을 인용한다. 그러므로 "닫힘"은 **하한 증명에 SAT이 필요 없다**는 뜻이다.
    "최적을 SAT 없이 찾았다"는 뜻은 아니다.
- **증명 강도.** 정적 하한은 Lean 정리 하나로 선다. 거기에 Φ 해 ⇒ staged S0(G1) 연결과 Rust 값 = Lean 값(측정)이 붙는다.
  geo 하한은 Lean 정리에 두 개의 **논증**이 더 붙는다: 열거 완전성, 그리고 평가기와 Lean 술어의 대응이다.
  그래서 표는 같은 값이면 정적 → S3 → geo 순으로 방법을 고른다.
- **S3 열.** 예산 = 정적 − 1의 인증서는 뿌리 `bound` 잎 하나다. `search-check`가 20–40 ms에 `VERIFIED`를 낸다.
  첫 실행은 실행 파일을 읽느라 약 1 s 걸린다. 이 열은 정적 하한을 Lean 검사기로 다시 확인할 뿐이고, 값을 올리지 못한다.
  - 예산 = 정적에서 A 등급은 모두 `Open`이다. 의미 잎이 반박하지 못하는 완전 배정, 곧 그 예산의 물리 배치가 있다는 뜻이다(**논증**).
    물리 최적 = 정적 하한과 맞는다.
  - XOR2와 반가산기는 `Cap`이다. 2백만 노드 안에 끝나지 않았다. `docs/search_driver.md` 7.4절의 결론과 같다:
    XOR의 남은 문제는 잎의 힘이 아니라 잎에 닿기 전 가지치기다.
- **틈이 큰 곳.** 틈은 알려진 최적이나 상한에서 SAT 없는 최선 하한을 뺀 값이다.
  - XOR2 기본: 20 − 16 = 4. 최적 20은 SAT 큐브 반박에 기대고, L0 LRAT 인증은 부분적이다.
  - XOR2 병합: 17 − 14 = 3. SAT로도 14를 반박하지 못했다.
  - 반가산기 기본: 37 − 18. 하한 18은 SAT 하한과 같다. 틈은 상한 쪽이다.
  - 반가산기 병합: 40 − 15 이상. 하한은 한도에 걸렸다.
  - MUX 병합: 3x6x4 상한 기록이 없다.
- **시간.** 1초 목표 안에 닫히는 것은 A 등급뿐이다(µs–ms). geo는 XNOR2 기본 0.8 s, MUX 기본 10 s, XOR2 기본 24 s,
  MUX 병합 130 s, 반가산기 기본 223 s(둘 다 한도 없음)다. maj3와 반가산기 병합은 3천만 방문 한도에서 약 40–60 s에 멈춘다. 시간은 4개 사례를 병렬로 돌린 벽시계다. 공유 CPU 잠금 아래였지만 다른 세션의
  부하가 섞였다(load는 표 머리에 적었다). 단일 실행 시간은 `docs/geometric_network_bound.md`의 표가 더 정확하다.

## 4. 빈틈과 다음 일

- **S3는 3입력을 못 돈다.** `exact_core::block_bound_supp`는 `n > 2`에서 0을 돌려준다. S3 경로의 뿌리 `bound` 잎도 2입력 인스턴스만 다룬다.
  MUX, AND3, maj3의 S3 열은 비어 있다. 하니스는 그 파일들을 고치지 않았다.
- **3입력 정적 하한의 Lean 값.** `blockBoundSupp`는 커널로 2입력까지만 계산했다(`block_lower_bound.md` 5절). 3입력 값(12)은
  정리의 Rust 계산이고, Lean 표와 대조하지 않았다.
- **geo 한도.** 기본 방문 한도는 3천만이다. 문서 값이 그보다 많은 방문을 요구하는 두 경우(반가산기 기본 18, MUX 병합 17)는
  `FS_UNCAPPED`로 한도 없이 돈다. maj3와 반가산기 병합은 한도에 걸린 "≥" 값이다.
- **상한은 인용이다.** 이 표는 배치를 다시 찾지 않는다. SAT 없이 상한을 내는 탐색(S 트랙이 배치를 찾는 쪽)이 생기면
  `fast_opt_status.rs`에 열을 더한다.
- **상자 없는 인스턴스.** XNOR2, AND3, maj3는 알려진 상자·최적이 없다. geo 값은 상자와 무관한 하한이다.

## 5. 하니스와 공개 API

`exact/fast_opt_status.rs`는 `#[cfg(test)]` 모듈이다(`mod.rs`에 두 줄을 더했다). 다른 파일은 고치지 않았다.
`pub(super)`로 이미 열려 있는 것만 쓴다.

- `geo_bound::{geo_bound, of_class_problem, Options}`
- `class_bound::ClassProblem::of_netlist`
- `block_bound::{block_bound, netlist_outputs}`
- `fast_opt_s2::{search, write, Instance, Config, Leaves, Order}`

`fast_opt_s2`의 `check`, `a_tier`는 비공개라서 검사기 호출을 하니스 안에 따로 적었다. 알려진 위험이 하나 있다.
`geo_bound::Options`에 필드가 늘면 이 하니스의 구조체 리터럴이 컴파일되지 않는다(`Options`에 `Default`가 없다).
그때는 `lean_backed`에 새 필드를 더한다.

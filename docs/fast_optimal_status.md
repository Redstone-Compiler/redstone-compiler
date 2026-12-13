# 빠른 최적성 상태표 (모든 인스턴스, 한 명령으로 다시 계산)

> 과거 실험의 환경변수 명령은 [설정 변환 도구](../tools/spec_search/README.md#실험-설정)로 JSON으로 옮긴 뒤 실행한다.
> 최신 프로필과 하한은 [Spec 탐색](spec_search.md)에서 확인할 수 있다.


목표는 Exact placer의 최적을 1초 안에, Lean 기반 위에서, SAT 없이 증명하는 것이다. 이 문서는 지금까지
알려진 모든 fast-optimality 인스턴스의 상태를 한 표에 모은다. 표의 SAT 없는 숫자는 명령 하나로 다시 계산한다.
그래서 병합할 때마다 무엇이 움직였는지 바로 보인다.

```bash
FS_LOCK="<공유 노트>/cpu.lock" FS_FLOCK=<flock.py> python3 tools/fast_opt_status/run.py
```

`FS_LOCK`이 없으면 잠금 없이 돈다. 명령은 다음 일을 한다.

1. ignored 테스트 `fast_opt_status_bench`(`spec_search/fast_opt_status.rs`)를 release로 돌린다.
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

**넷리스트 어휘 (2026-12-12).** geo 하한(`hvoc`)과 Rust·클래스 CNF의 SAT 하한(`VocabCore`)은 모든 칸의 신호가 넷리스트 어휘
안에 있는 배치에만 성립한다. Lean 자유 핀 Φ(`PhiAdm`)에는 그 제한이 없다. 그래서 이 하한들은 **넷리스트 어휘 상대**이고 표에
"어휘 상대"로 적는다(가정 `A-netlist-vocab`, `formal/site/claims.json`). 병합 MUX에서는 실제로 깨진다: 14칸 `mux14`가 자유 핀
병합 Φ 해(`mux14_phiAdm_merged`, 커널)인데 geo는 17이다. 그 행에서는 geo를 최선 하한에서 뺐다(`KNOWN`의 `vocab_false`).
"닫힘"은 하한이 어휘 없는 근거(정적 물리 하한, S3/S6 트리)일 때만 쓰고, 어휘 상대 하한으로 닫히면 "어휘 상대 닫힘"이라 쓴다.

## 1. 무엇을 계산하나

| 열 | 계산 | 시간 규모 | 뒷받침 |
|---|---|---|---|
| 정적 | `block_bound::block_bound`(= Lean `blockBoundSupp`) | µs | **증명** `block_bound_support`. 2입력 값은 `matches_lean_tables`로 Lean 커널 표와 같다는 것을 **측정**했다. 3입력은 커널 계산이 없다 |
| geo | `geo_bound::geo_bound`. 기본 Φ에는 받침, 간섭, 토치 받침, `xor_tight`를 켜고, 병합 Φ에는 받침, 간섭, 토치 받침, `merged_rep_src`를 켠다. 어휘는 넷리스트 어휘다 | ms – 수십 s | **넷리스트 어휘 상대**(가설 `hvoc`). **증명**: 기본 Φ는 `phi_interference_bound_default`, XOR2는 `phi_xor2_survivor_bound`, 병합 Φ는 `phi_interference_bound_merged`. **논증**: 열거 완전성, Rust 평가기와 Lean `ClassNet`/`ClassNetM`의 대응(D1–D9, D11). **가정**: Φ의 Lean 옮겨 적기(`lean_rule_drift`가 지킨다) |
| S3 | `fast_opt_s2::search`, `Leaves::Sem`, lookahead, 거울 `mref`, 노드 상한. 예산은 정적 하한 − 1과 정적 하한 둘이다 | ms – 수 s | **증명** `checkS3_sound`. `search-check`가 있으면 **검사**한다(`FS_CHECKER`, 기본은 `formal/.lake/build/bin/search-check`) |

"SAT 없는 최선 하한"은 세 열의 최댓값이다. "방법"과 "시간"은 그 값에 닿은 가장 빠른 방법의 것이다. geo가 방문 한도에서
멈추면 그때까지 빈 것으로 확인한 예산 + 1을 "≥"로 적는다. "틈"은 알려진 최적(없으면 상한) − SAT 없는 최선 하한이다.
틈 0은 **SAT 없이 하한이 닫힌다**는 뜻이다. 상한 쪽 배치는 대부분 과거 SAT 탐색이 찾은 것이고, 시뮬레이터로 검증했다
(인용, 다시 찾지 않음).

S3 탐색은 2입력까지만 돈다. `exact_core::block_bound_supp`가 `n ≤ 2`에서만 값을 내고, S 트랙의 인스턴스도 거기까지다.
MUX, AND3, maj3는 건너뛴다(4절 빈틈).

## 2. 상태표

<!-- status:begin -->
측정: 2026-12-12 11:09, `Darwin arm64, load 4.3`, 커밋 `753c2d0`. geo 방문 한도 30000000, S3 노드 상한 2000000. SAT 실행 없음.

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
| nand2 | 2x4x3 | default | **9** | 9 | geo_bound (G0–G3, 어휘 상대) | 3 ms | **0 (닫힘)** | 8 | 9 (3 ms) |
| nand2 | 2x4x3 | merged | **8** | 8 | 정적 물리 `blockBoundSupp` | <1 ms | **0 (닫힘)** | 8 | 8 (2 ms) |
| xor2 | 2x6x4 | default | **20** (하한 어휘 상대) | ≥ 17 | geo_bound (G0–G3, 어휘 상대) | 41.8 s | 3 | 9 | ≥ 17 (한도, 41.8 s) |
| xor2 | 2x6x4 | merged | **14** (하한 어휘 상대) | 14 | geo_bound (G0–G3, D10b, 어휘 상대) | 24.5 s | 0 (어휘 상대 닫힘) | 9 | 14 (24.5 s) |
| xnor2 | — | default | 모름 | 16 | geo_bound (G0–G3, 어휘 상대) | 5.0 s | — | 11 | 16 (5.0 s) |
| xnor2 | 2x6x4 | merged | 모름 | 15 | geo_bound (G0–G3, D10b, 어휘 상대) | 4.9 s | — | 11 | 15 (4.9 s) |
| half_adder | 3x6x4 | default | [18, 37] (하한 어휘 상대) | 18 | geo_bound (G0–G3, 어휘 상대) | 202.2 s | 19 | 11 | 18 (202.2 s) |
| half_adder | 3x6x4 | merged | [?, 40] | ≥ 15 | geo_bound (G0–G3, D10b, 어휘 상대) | 33.7 s | 25 | 11 | ≥ 15 (한도, 33.7 s) |
| mux | 3x6x4 | default | **18** (하한 어휘 상대) | 18 | geo_bound (G0–G3, 어휘 상대) | 8.5 s | 0 (어휘 상대 닫힘) | 12 | 18 (8.5 s) |
| mux | 3x6x4 | merged | [?, 14] | 12 | 정적 물리 `blockBoundSupp` | 6 ms | 2 | 12 | 17 (122.9 s) — Φ 하한 아님 |
| and3 | — | default | 모름 | 13 | geo_bound (G0–G3, 어휘 상대) | 17 ms | — | 12 | 13 (17 ms) |
| and3 | 3x6x4 | merged | 모름 | 12 | geo_bound (G0–G3, D10b, 어휘 상대) | 3 ms | — | 12 | 12 (3 ms) |
| maj3 | — | default | [22, ?] (하한 어휘 상대) | ≥ 21 | geo_bound (G0–G3, 어휘 상대) | 54.9 s | — | 12 | ≥ 21 (한도, 54.9 s) |
| maj3 | — | merged | 모름 | ≥ 18 | geo_bound (G0–G3, D10b, 어휘 상대) | 52.5 s | — | 12 | ≥ 18 (한도, 52.5 s) |

S3 탐색 (물리 S0, Φ 무관; 예산 = 정적 하한 − 1은 뿌리 `bound` 잎, 예산 = 정적 하한은 첫 실제 탐색):

| 인스턴스 | 예산 | 결과 | 노드 | 탐색 | Lean 검사 |
|---|---|---|---|---|---|
| not | 2 | 인증서 | 1 | <1 ms | VERIFIED (1.2 s) |
| not | 3 | Open: 어떤 잎도 닫지 못하는 완전 배정 | — | <1 ms | — |
| nor2-1x4x2 | 3 | 인증서 | 1 | <1 ms | VERIFIED (21 ms) |
| nor2-1x4x2 | 4 | Open: 어떤 잎도 닫지 못하는 완전 배정 | — | <1 ms | — |
| nor2-2x5x3 | 3 | 인증서 | 1 | <1 ms | VERIFIED (18 ms) |
| nor2-2x5x3 | 4 | Open: 어떤 잎도 닫지 못하는 완전 배정 | — | 5 ms | — |
| or2 | 3 | 인증서 | 1 | <1 ms | VERIFIED (16 ms) |
| or2 | 4 | Open: 어떤 잎도 닫지 못하는 완전 배정 | — | 3 ms | — |
| and2 | 8 | 인증서 | 1 | <1 ms | VERIFIED (21 ms) |
| and2 | 9 | Open: 어떤 잎도 닫지 못하는 완전 배정 | — | 58 ms | — |
| nand2 | 7 | 인증서 | 1 | <1 ms | VERIFIED (17 ms) |
| nand2 | 8 | Open: 어떤 잎도 닫지 못하는 완전 배정 | — | 54 ms | — |
| xor2 | 8 | 인증서 | 1 | <1 ms | VERIFIED (21 ms) |
| xor2 | 9 | Cap: 노드 상한 2,000,000 | — | 1.4 s | — |
| half_adder | 10 | 인증서 | 1 | <1 ms | VERIFIED (40 ms) |
| half_adder | 11 | Cap: 노드 상한 2,000,000 | — | 2.1 s | — |
| mux | — | 건너뜀: S driver covers at most 2 inputs | | | |

근거 (행별):

- **not / default**: 최적 — 물리 하한 3 = Exact 배치 (`fast_optimal_a_tier.md` 3.2, 측정); LRAT `VERIFIED` (`certified_optimum_library.md` 1.4, 검사). 하한 3 — 증명 `block_bound_support` (S0, `Staged`, `DustOnSolid`); Φ 해 ⇒ staged S0는 G1 (`GateAcyclic` 설정은 측정, `Reach15`는 예산 ≤ 15에서 `phiAdm_of_L`로 증명); 값은 2입력이면 Lean 커널 표(`blockBound_table2`), 3입력이면 Rust 값뿐(가정, `block_lower_bound.md` 2·5절).
- **not / merged**: 최적 — 물리 하한 3 = 배치 (`fast_optimal_a_tier.md` 3.2, 측정). 하한 3 — 증명 `block_bound_support` (S0, `Staged`, `DustOnSolid`); Φ 해 ⇒ staged S0는 G1 (`GateAcyclic` 설정은 측정, `Reach15`는 예산 ≤ 15에서 `phiAdm_of_L`로 증명); 값은 2입력이면 Lean 커널 표(`blockBound_table2`), 3입력이면 Rust 값뿐(가정, `block_lower_bound.md` 2·5절).
- **nor2-1x4x2 / default**: 최적 — 물리 하한 4 = 배치 (측정); LRAT `VERIFIED` (검사). 하한 4 — 증명 `block_bound_support` (S0, `Staged`, `DustOnSolid`); Φ 해 ⇒ staged S0는 G1 (`GateAcyclic` 설정은 측정, `Reach15`는 예산 ≤ 15에서 `phiAdm_of_L`로 증명); 값은 2입력이면 Lean 커널 표(`blockBound_table2`), 3입력이면 Rust 값뿐(가정, `block_lower_bound.md` 2·5절).
- **nor2-1x4x2 / merged**: 최적 — 물리 하한 4 = 배치 (측정). 하한 4 — 증명 `block_bound_support` (S0, `Staged`, `DustOnSolid`); Φ 해 ⇒ staged S0는 G1 (`GateAcyclic` 설정은 측정, `Reach15`는 예산 ≤ 15에서 `phiAdm_of_L`로 증명); 값은 2입력이면 Lean 커널 표(`blockBound_table2`), 3입력이면 Rust 값뿐(가정, `block_lower_bound.md` 2·5절).
- **nor2-2x5x3 / default**: 최적 — 물리 하한 4 = 배치 (측정); LRAT `VERIFIED` (검사). 하한 4 — 증명 `block_bound_support` (S0, `Staged`, `DustOnSolid`); Φ 해 ⇒ staged S0는 G1 (`GateAcyclic` 설정은 측정, `Reach15`는 예산 ≤ 15에서 `phiAdm_of_L`로 증명); 값은 2입력이면 Lean 커널 표(`blockBound_table2`), 3입력이면 Rust 값뿐(가정, `block_lower_bound.md` 2·5절).
- **nor2-2x5x3 / merged**: 최적 — 물리 하한 4 = 배치 (측정). 하한 4 — 증명 `block_bound_support` (S0, `Staged`, `DustOnSolid`); Φ 해 ⇒ staged S0는 G1 (`GateAcyclic` 설정은 측정, `Reach15`는 예산 ≤ 15에서 `phiAdm_of_L`로 증명); 값은 2입력이면 Lean 커널 표(`blockBound_table2`), 3입력이면 Rust 값뿐(가정, `block_lower_bound.md` 2·5절).
- **or2 / default**: 최적 — 물리 하한 4 = 배치 (측정); LRAT `VERIFIED` (검사). 하한 4 — 증명 `block_bound_support` (S0, `Staged`, `DustOnSolid`); Φ 해 ⇒ staged S0는 G1 (`GateAcyclic` 설정은 측정, `Reach15`는 예산 ≤ 15에서 `phiAdm_of_L`로 증명); 값은 2입력이면 Lean 커널 표(`blockBound_table2`), 3입력이면 Rust 값뿐(가정, `block_lower_bound.md` 2·5절).
- **or2 / merged**: 최적 — 물리 하한 4 = 배치 (측정). 하한 4 — 증명 `block_bound_support` (S0, `Staged`, `DustOnSolid`); Φ 해 ⇒ staged S0는 G1 (`GateAcyclic` 설정은 측정, `Reach15`는 예산 ≤ 15에서 `phiAdm_of_L`로 증명); 값은 2입력이면 Lean 커널 표(`blockBound_table2`), 3입력이면 Rust 값뿐(가정, `block_lower_bound.md` 2·5절).
- **and2 / default**: 최적 — 물리 하한 9 (`and2_needs_nine_blocks`, 증명) = 배치 (측정); LRAT `VERIFIED` (검사). 하한 9 — 증명 `block_bound_support` (S0, `Staged`, `DustOnSolid`); Φ 해 ⇒ staged S0는 G1 (`GateAcyclic` 설정은 측정, `Reach15`는 예산 ≤ 15에서 `phiAdm_of_L`로 증명); 값은 2입력이면 Lean 커널 표(`blockBound_table2`), 3입력이면 Rust 값뿐(가정, `block_lower_bound.md` 2·5절).
- **and2 / merged**: 최적 — 물리 하한 9 (증명) = 배치 (측정); LRAT `VERIFIED` (검사). 하한 9 — 증명 `block_bound_support` (S0, `Staged`, `DustOnSolid`); Φ 해 ⇒ staged S0는 G1 (`GateAcyclic` 설정은 측정, `Reach15`는 예산 ≤ 15에서 `phiAdm_of_L`로 증명); 값은 2입력이면 Lean 커널 표(`blockBound_table2`), 3입력이면 Rust 값뿐(가정, `block_lower_bound.md` 2·5절).
- **nand2 / default**: 최적 — Φ 하한: LRAT `VERIFIED` (검사, `BudgetFaithful` 가정) / 클래스 하한 9; 배치 9 (측정). 물리 최적은 8. SAT 없이: S6 탐색 트리 Lean 검사 `VERIFIED` (`nand9_phiOpt_default`, `search_driver.md` 10.4, 측정), 9칸 증인 `nand9_phiWit_default` (증명). 하한 9 — 넷리스트 어휘 상대(가설 `hvoc`, 가정 `A-netlist-vocab`: Lean `PhiAdm`에는 어휘 제한이 없다). Lean 정리 `phi_interference_bound_default`(+ XOR2 `phi_xor2_survivor_bound`), 가설 `GateAcyclic`(설정, 측정)과 `Reach15`(예산 ≤ 15면 `phiAdm_of_L`, 넘으면 가정); 논증: 열거 완전성, Rust 평가기 = Lean `ClassNet` (D1–D9, D11). 가장 약한 고리는 논증(값 ≥ 17이면 가정).
- **nand2 / merged**: 최적 — 물리 하한 8 (`nand2_needs_eight_blocks`, 증명) = 배치 (측정); LRAT `VERIFIED` (검사). 하한 8 — 증명 `block_bound_support` (S0, `Staged`, `DustOnSolid`); Φ 해 ⇒ staged S0는 G1 (`GateAcyclic` 설정은 측정, `Reach15`는 예산 ≤ 15에서 `phiAdm_of_L`로 증명); 값은 2입력이면 Lean 커널 표(`blockBound_table2`), 3입력이면 Rust 값뿐(가정, `block_lower_bound.md` 2·5절).
- **xor2 / default**: 최적 — 하한 20은 넷리스트 어휘 상대(Rust CNF의 신호 어휘, `VocabCore`). 상한: N2 20칸 배치 (`fast_optimal_xor.md`, 측정). 하한: N3 큐브 + N4 위치 분할 UNSAT (`fast_optimal_xor_closed.md`; CaDiCaL 가정, `BudgetFaithful` 가정, 클래스 CNF 사영은 논증, 거울 Φ-닫힘은 Lean Φ에서 증명 `yz_split_refutes`); L0 잎 7,401/7,518 LRAT `VERIFIED` (`xor_split_certificate.md`). SAT 없는 Lean 사슬 ≥ 16: geo-cert2 b16 `VERIFIED` + `phi_cert_bound_default'` (`geometric_network_bound.md` 14.7.2, 측정). 하한 ≥ 17 — 넷리스트 어휘 상대(가설 `hvoc`, 가정 `A-netlist-vocab`: Lean `PhiAdm`에는 어휘 제한이 없다). Lean 정리 `phi_interference_bound_default`(+ XOR2 `phi_xor2_survivor_bound`), 가설 `GateAcyclic`(설정, 측정)과 `Reach15`(예산 ≤ 15면 `phiAdm_of_L`, 넘으면 가정); 논증: 열거 완전성, Rust 평가기 = Lean `ClassNet` (D1–D9, D11). 가장 약한 고리는 논증(값 ≥ 17이면 가정) (한도 30,000,022 방문에서 멈춤 (≥)).
- **xor2 / merged**: 최적 — 하한 14는 넷리스트 어휘 상대(geo·geo-cert2의 `hvoc`); 어휘 없는 하한은 `Spec` 12(전체 어휘 `ClassNetM` 인증서, `spec_relations.md` 8절). 상한 14: 손 증인 `xor14`(= `mx_merged_phi` 배치)가 자유 핀 병합 Φ 해 (`xor14_phiAdm_merged`, `spec_relations.md` 4절, 증명; 전사 안 된 rsdsl 제한은 논증). 생존 증인 `xorAuto14`는 스위치 옆 금지를 어겨 Φ 해가 아니다(`survivor_switchSide_fails`). Lean 사슬 하한 14: geo-cert2 병합 b14 `VERIFIED` + `phi_cert2_bound_merged` (14.7.2, 측정). 하한 14 — 넷리스트 어휘 상대(가설 `hvoc`, 가정 `A-netlist-vocab`; 병합 MUX에서는 거짓: `mux14_phiAdm_merged`). Lean 정리 `phi_interference_bound_merged` (`ClassNetM`), 가설 `GateAcyclic`(설정, 측정)과 `Reach15`(예산 ≤ 15면 `phiAdm_of_L`, 넘으면 가정); 논증: 열거 완전성, Rust 평가기 = Lean (D1–D9, D11). 가장 약한 고리는 논증(값 ≥ 17이면 가정).
- **xnor2 / default**: 최적 — 상자·최적 기록 없음 (하한 16은 G6 일반 목록 규칙, `geometric_network_bound.md` 15.4). 하한 16 — 넷리스트 어휘 상대(가설 `hvoc`, 가정 `A-netlist-vocab`: Lean `PhiAdm`에는 어휘 제한이 없다). Lean 정리 `phi_interference_bound_default`(+ XOR2 `phi_xor2_survivor_bound`), 가설 `GateAcyclic`(설정, 측정)과 `Reach15`(예산 ≤ 15면 `phiAdm_of_L`, 넘으면 가정); 논증: 열거 완전성, Rust 평가기 = Lean `ClassNet` (D1–D9, D11). 가장 약한 고리는 논증(값 ≥ 17이면 가정).
- **xnor2 / merged**: 최적 — Φ 상한 모름: 2x6x4 생존 증인 `xnor15`(15칸)는 S0 배치이고 Spec 원소지만 rsdsl 스위치 옆 금지를 어겨 자유 핀 Φ 해가 아니다(`survivor_switchSide_fails`, `spec_relations.md` 4절, 증명). 하한 15는 geo. 하한 15 — 넷리스트 어휘 상대(가설 `hvoc`, 가정 `A-netlist-vocab`; 병합 MUX에서는 거짓: `mux14_phiAdm_merged`). Lean 정리 `phi_interference_bound_merged` (`ClassNetM`), 가설 `GateAcyclic`(설정, 측정)과 `Reach15`(예산 ≤ 15면 `phiAdm_of_L`, 넘으면 가정); 논증: 열거 완전성, Rust 평가기 = Lean (D1–D9, D11). 가장 약한 고리는 논증(값 ≥ 17이면 가정).
- **half_adder / default**: 최적 — 하한 18은 넷리스트 어휘 상대. 상한 37 (N2, 측정). SAT 하한 18: 층 + 예산 17 UNSAT 5.1 s (`fast_optimal_class_cnf.md` 3.3, CaDiCaL 가정). 하한 18 — 넷리스트 어휘 상대(가설 `hvoc`, 가정 `A-netlist-vocab`: Lean `PhiAdm`에는 어휘 제한이 없다). Lean 정리 `phi_interference_bound_default`(+ XOR2 `phi_xor2_survivor_bound`), 가설 `GateAcyclic`(설정, 측정)과 `Reach15`(예산 ≤ 15면 `phiAdm_of_L`, 넘으면 가정); 논증: 열거 완전성, Rust 평가기 = Lean `ClassNet` (D1–D9, D11). 가장 약한 고리는 논증(값 ≥ 17이면 가정).
- **half_adder / merged**: 최적 — 상한 40: `apply_fast_optimal` 60 s 배치 (`fast_optimal_a_tier.md` 3.3, 측정). `haM18_certified` 18칸은 S0 배치이자 eager 병합 Φ 해이지만 레버 b가 상자 안쪽이라 자유 핀 Φ 해가 아니다(`interior_lever_not_phi`, `survivor_witness.md` 6.4) — Φ 상한이 아니다. 하한 ≥ 15 — 넷리스트 어휘 상대(가설 `hvoc`, 가정 `A-netlist-vocab`; 병합 MUX에서는 거짓: `mux14_phiAdm_merged`). Lean 정리 `phi_interference_bound_merged` (`ClassNetM`), 가설 `GateAcyclic`(설정, 측정)과 `Reach15`(예산 ≤ 15면 `phiAdm_of_L`, 넘으면 가정); 논증: 열거 완전성, Rust 평가기 = Lean (D1–D9, D11). 가장 약한 고리는 논증(값 ≥ 17이면 가정) (한도 30,000,134 방문에서 멈춤 (≥)).
- **mux / default**: 최적 — 하한 18은 넷리스트 어휘 상대(geo의 `hvoc`): 어휘 밖 신호를 쓰는 기본 Φ 배치가 18칸 미만인지는 모른다(14칸 `mux14`는 병합 가루라 기본 Φ 해가 아니다). 상한: 층 + 예산 18 배치 18칸 (`fast_optimal_class_cnf.md` 3.3, 측정·시뮬레이터 검증); 기본 Φ 증인 `muxD18b_phiAdm` (`survivor_witness.md` 6.3, 증명). 하한: 클래스/기하 하한 18. 하한 18 — 넷리스트 어휘 상대(가설 `hvoc`, 가정 `A-netlist-vocab`: Lean `PhiAdm`에는 어휘 제한이 없다). Lean 정리 `phi_interference_bound_default`(+ XOR2 `phi_xor2_survivor_bound`), 가설 `GateAcyclic`(설정, 측정)과 `Reach15`(예산 ≤ 15면 `phiAdm_of_L`, 넘으면 가정); 논증: 열거 완전성, Rust 평가기 = Lean `ClassNet` (D1–D9, D11). 가장 약한 고리는 논증(값 ≥ 17이면 가정).
- **mux / merged**: 최적 — 상한 14: 애니타임 드라이버 LNS가 찾은 `mux14`가 자유 핀 병합 Φ 해 (`mux14_phiAdm_merged`, 커널; `anytime_driver.md` 3.2, `spec_relations.md` 4절; 전사 안 된 rsdsl 제한은 논증). 이 배치의 병합 가루 신호(0xfa, 0xcf, 0x05, 0x30)는 넷리스트 어휘 밖이라 geo 17(`phi_interference_bound_merged`, 가설 `hvoc`)은 넷리스트 어휘 상대 하한일 뿐 Φ 하한이 아니다: 그래서 최선 하한에서 뺐다. 이전 상한 18: `muxD18b_phiAdm_merged`. `mux17_certified` 17칸은 S0 배치이자 eager 병합 Φ 해이지만 레버가 상자 안쪽이라 자유 핀 Φ 해가 아니다(`interior_lever_not_phi`, `survivor_witness.md` 1절·6.4). 하한 17은 geo (`class_network_projection.md` 9.4). 하한 12 — 증명 `block_bound_support` (S0, `Staged`, `DustOnSolid`); Φ 해 ⇒ staged S0는 G1 (`GateAcyclic` 설정은 측정, `Reach15`는 예산 ≤ 15에서 `phiAdm_of_L`로 증명); 값은 2입력이면 Lean 커널 표(`blockBound_table2`), 3입력이면 Rust 값뿐(가정, `block_lower_bound.md` 2·5절).
- **and3 / default**: 최적 — 상자·최적 기록 없음. 하한 13 — 넷리스트 어휘 상대(가설 `hvoc`, 가정 `A-netlist-vocab`: Lean `PhiAdm`에는 어휘 제한이 없다). Lean 정리 `phi_interference_bound_default`(+ XOR2 `phi_xor2_survivor_bound`), 가설 `GateAcyclic`(설정, 측정)과 `Reach15`(예산 ≤ 15면 `phiAdm_of_L`, 넘으면 가정); 논증: 열거 완전성, Rust 평가기 = Lean `ClassNet` (D1–D9, D11). 가장 약한 고리는 논증(값 ≥ 17이면 가정).
- **and3 / merged**: 최적 — Φ 상한 모름: 3x6x4 생존 증인 `and3_12`(12칸)는 S0 배치이고 Spec 원소지만 rsdsl 스위치 옆 금지를 어겨 자유 핀 Φ 해가 아니다(`survivor_switchSide_fails`, `spec_relations.md` 4절, 증명). 하한 12: 병합 geo (`class_network_projection.md` 9.4, `phi_interference_bound_merged`) = 정적 3입력 값(가정). 하한 12 — 넷리스트 어휘 상대(가설 `hvoc`, 가정 `A-netlist-vocab`; 병합 MUX에서는 거짓: `mux14_phiAdm_merged`). Lean 정리 `phi_interference_bound_merged` (`ClassNetM`), 가설 `GateAcyclic`(설정, 측정)과 `Reach15`(예산 ≤ 15면 `phiAdm_of_L`, 넘으면 가정); 논증: 열거 완전성, Rust 평가기 = Lean (D1–D9, D11). 가장 약한 고리는 논증(값 ≥ 17이면 가정).
- **maj3 / default**: 최적 — 상자·최적 기록 없음. SAT 클래스 하한 22(넷리스트 어휘 상대) (`geometric_network_bound.md` 3절, CaDiCaL 가정). 하한 ≥ 21 — 넷리스트 어휘 상대(가설 `hvoc`, 가정 `A-netlist-vocab`: Lean `PhiAdm`에는 어휘 제한이 없다). Lean 정리 `phi_interference_bound_default`(+ XOR2 `phi_xor2_survivor_bound`), 가설 `GateAcyclic`(설정, 측정)과 `Reach15`(예산 ≤ 15면 `phiAdm_of_L`, 넘으면 가정); 논증: 열거 완전성, Rust 평가기 = Lean `ClassNet` (D1–D9, D11). 가장 약한 고리는 논증(값 ≥ 17이면 가정) (한도 30,000,030 방문에서 멈춤 (≥)).
- **maj3 / merged**: 최적 — 상자·최적 기록 없음. 하한 ≥ 18 — 넷리스트 어휘 상대(가설 `hvoc`, 가정 `A-netlist-vocab`; 병합 MUX에서는 거짓: `mux14_phiAdm_merged`). Lean 정리 `phi_interference_bound_merged` (`ClassNetM`), 가설 `GateAcyclic`(설정, 측정)과 `Reach15`(예산 ≤ 15면 `phiAdm_of_L`, 넘으면 가정); 논증: 열거 완전성, Rust 평가기 = Lean (D1–D9, D11). 가장 약한 고리는 논증(값 ≥ 17이면 가정) (한도 30,001,451 방문에서 멈춤 (≥)).
<!-- status:end -->

## 3. 읽는 법 (2026-12-11 실행 기준, 커밋 `ad913a0`; 2026-12-12 넷리스트 어휘 정정)

등급은 손으로 붙이지 않는다. `/status/` 페이지(`docs/formal_site_design.md` 8절)가 `formal/site/claims.json`의 고리에서
가장 약한 것을 계산하고, 아래는 그 계산 결과를 옮긴 것이다. `prepare-status.mjs`가 이 표(`fast_optimal_status.json`)와
catalog의 값이 어긋나면 빌드를 멈춘다.

- **SAT 없이 닫힌 쌍(SAT 없는 하한 = 알려진 최적)은 어휘 없는 의미로 12개다.** A 등급 6개 인스턴스 × 두 모드 12쌍(기본 Φ
  NAND2 9 포함: geo 9는 어휘 상대지만 S6 트리 `nand9_phiOpt_default`가 어휘 없이 같은 값을 준다). 2026-12-11 판이 함께 센
  기본 Φ MUX(18)와 병합 XOR2(14)는 하한이 넷리스트 어휘 상대라 "어휘 상대 닫힘"으로 내렸다. 병합 MUX는 `mux14_phiAdm_merged`로
  상한이 14가 됐고 geo 17은 Φ 하한이 아니므로(14 < 17) 최선 하한에서 빠져 정적 12, 틈 2다. 기본 XOR2(20)는 하한이 SAT 반박(가정)이라 SAT 없이는 [17, 20]이다. 병합 XNOR2(하한 15)와
  병합 AND3(하한 12)는 Φ 상한이 없어 닫히지 않았다(아래 "이번에 고친 것").
- **SAT 없는 하한의 강도.**
  - 정적 하한은 Lean 정리(`block_bound_support`, 2입력 값은 커널 표)와 G1, 설정 `GateAcyclic`(측정) 위에 선다: **측정**.
    3입력 값(MUX, AND3, maj3의 12)은 Lean 커널 계산이 없어 **가정**(`block_lower_bound.md` 2·5절). 그래서 3입력에서는 같은
    값이면 geo를 고른다(병합 AND3: 방법이 geo로 바뀌었다).
  - geo 하한은 Lean 정리 + 열거 완전성·평가기 대응(**논증**)이다. 그리고 `Reach15`가 가설이다. 하한 L은 예산 L − 1을 반박하므로
    L ≤ 16이면 `phiAdm_of_L`이 `Reach15`를 주고(증명) 강도는 **논증**, L ≥ 17이면(기본 XOR2 17, 반가산기 기본 18, MUX 기본 18,
    MUX 병합 17, maj3) `Reach15`가 남아 **가정**이다.
  - A 등급의 하한은 정적 하한(측정) 말고도 라이브러리 opt-check(측정)와 커널 정리(NOT, 병합 NAND: **증명**)가 받친다.
- **상한의 강도.** 배치기가 낸 배치(시뮬레이터 검증)는 **측정**. 라이브러리 증인은 전사 안 된 rsdsl 제한을 조회 때 재풀이로 확인하므로
  **측정**. 손·생존 증인 `xor14`(병합 XOR2 14)와 `muxD18b`(기본·병합 MUX 18), `mux14`(병합 MUX 14)는 Lean으로 자유 핀 Φ 해(`PhiAdm`)임을 증명했지만
  전사 안 된 제한이 **논증**이다(`A-untranscribed-surv`).
- **이번에 고친 것 (Spec 감사).** 생존 증인 `xnor15`, `and3_12`(그리고 `xorAuto14`)는 S0 배치이자 eager 병합 Φ 해이지만 rsdsl
  스위치 옆 금지를 어겨 자유 핀 Φ 해가 아니다(`survivor_switchSide_fails`, `spec_relations.md` 4절, 증명). 그래서 병합 XNOR2 15와
  병합 AND3 12는 Φ 상한이 아니다(`KNOWN`에서 `opt`를 뺐다). 병합 MUX는 기본 Φ 증인 `muxD18b`가 자유 핀 병합 Φ 해이기도 해서
  (`muxD18b_phiAdm_merged`, 증명) 상한이 18이었고, 2026-12-12에 `mux14_phiAdm_merged`로 14가 됐다(`KNOWN` `upper=14`). 병합 XOR2 14는 손 증인 `xor14`(`xor14_phiAdm_merged`)가 받친다.
- **그 전에 고친 것.** 병합 MUX의 `mux17`과 병합 반가산기의 `haM18`은 안쪽 레버가 있는 S0 배치라 자유 핀 Φ 해가 아니다
  (`interior_lever_not_phi`). 그래서 병합 MUX의 상한은 17이 아니고(그 뒤 18, 지금은 위의 14), 병합 반가산기의 상한은 40(`fast_optimal_a_tier.md` 3.3)이다.
  maj3 기본의 SAT 클래스 하한 22를 `KNOWN`에 넣었다. XNOR2·AND3 병합 행에 상자(2x6x4, 3x6x4)를 적었다.
- **S3 열.** 예산 = 정적 − 1의 인증서는 뿌리 `bound` 잎 하나이고 `search-check`가 20–40 ms에 `VERIFIED`를 낸다(첫 실행은 약 1 s).
  값을 올리지는 못한다. 예산 = 정적에서 A 등급은 `Open`(그 예산의 물리 배치가 있다는 뜻, **논증**), XOR2와 반가산기는 `Cap`이다.
- **틈.** 기본 XOR2 20 − 17 = 3(SAT 반박 가정, L0 LRAT 부분 인증), 반가산기 기본 37 − 18 = 19(틈은 상한 쪽),
  반가산기 병합 40 − 15 이상(하한은 방문 한도), 병합 MUX 14 − 12 = 2(geo 17은 어휘 상대라 뺐다). 병합 XNOR2·AND3, 그리고 상자 없는 XNOR2·AND3·maj3 기본은
  Φ 상한이 없다.
- **시간.** 1초 안에 닫히는 것은 A 등급뿐이다(µs–ms). geo는 XNOR2 기본 약 6 s, MUX 기본 약 8 s, XOR2 기본 약 45 s(한도),
  MUX 병합 약 2분, 반가산기 기본 약 3분 20초(둘 다 한도 없음)다. 시간은 4개 사례를 병렬로 돈 벽시계이고 공유 CPU 잠금 아래였다.

## 4. 빈틈과 다음 일

- **S3는 3입력을 못 돈다.** `exact_core::block_bound_supp`는 `n > 2`에서 0을 돌려준다. S3 경로의 뿌리 `bound` 잎도 2입력 인스턴스만 다룬다.
  MUX, AND3, maj3의 S3 열은 비어 있다. 하니스는 그 파일들을 고치지 않았다.
- **3입력 정적 하한의 Lean 값.** `blockBoundSupp`는 커널로 2입력까지만 계산했다(`block_lower_bound.md` 5절). 3입력 값(12)은
  정리의 Rust 계산이고, Lean 표와 대조하지 않았다(가정 `A-static-3input`).
- **geo 한도.** 기본 방문 한도는 3천만이다. 문서 값이 그보다 많은 방문을 요구하는 두 경우(반가산기 기본 18, MUX 병합 17)는
  `FS_UNCAPPED`로 한도 없이 돈다. maj3와 반가산기 병합은 한도에 걸린 "≥" 값이다.
- **상한은 인용이다.** 이 표는 배치를 다시 찾지 않는다. SAT 없이 상한을 내는 탐색(S 트랙이 배치를 찾는 쪽)이 생기면
  `fast_opt_status.rs`에 열을 더한다.
- **상자 없는 인스턴스.** XNOR2, AND3, maj3는 알려진 상자·최적이 없다. geo 값은 상자와 무관한 하한이다.

## 5. 하니스와 공개 API

`spec_search/fast_opt_status.rs`는 `#[cfg(test)]` 모듈이다(`mod.rs`에 두 줄을 더했다). 다른 파일은 고치지 않았다.
`pub(super)`로 이미 열려 있는 것만 쓴다.

- `geo_bound::{geo_bound, of_class_problem, Options}`
- `class_bound::ClassProblem::of_netlist`
- `block_bound::{block_bound, netlist_outputs}`
- `fast_opt_s2::{search, write, Instance, Config, Leaves, Order}`

`fast_opt_s2`의 `check`, `a_tier`는 비공개라서 검사기 호출을 하니스 안에 따로 적었다. 알려진 위험이 하나 있다.
`geo_bound::Options`에 필드가 늘면 이 하니스의 구조체 리터럴이 컴파일되지 않는다(`Options`에 `Default`가 없다).
그때는 `lean_backed`에 새 필드를 더한다.

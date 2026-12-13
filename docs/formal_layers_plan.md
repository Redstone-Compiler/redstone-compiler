# 형식화 계층: 물리 의미론 → 도메인 이론 → solver 모델

2026-12-05에 정한 장기 방향의 첫 단계 기록이다. 목표는 SAT 컴파일러 자체가 아니다.
물리 의미론에서 출발해 수학 지식을 아래에서 위로 쌓고, 여러 탐색기(SAT/MaxSAT,
MILP/LP, CP, B&B, beam, LNS, hybrid anytime)가 그 지식을 재사용하는 formally grounded
optimizing compiler가 목표다. 원칙은 "탐색 알고리즘은 바꿀 수 있어야 하고, 수학 지식은
누적되어야 한다"이다.

이 문서는 다음을 담는다.

1. 현재 Lean 모듈과 정리의 의존 관계, Rust 구현과의 대응(1절)
2. 기존 정리·정의의 세 층 분류(2절)
3. 증명 의무 표(3절)
4. 지식 축적 순서에 맞춘 단계별 계획(4절)
5. 첫 Domain Theory 정리 두 개: 토치 없는 세계의 단조성, 영역 사이의 비간섭(5절)

용어. **증명됨**은 Lean 커널이 검사했고 `Audit.lean`이 공리 목록을 고정한 정리다.
**부분**은 가설을 명시하고 증명한 것으로, 그 가설이 실제 구현에서 성립하는지는 따로
본다. **측정만**은 테스트나 실험으로 관찰했지만 정리가 없는 것이다. **미착수**는 진술도
없다. 정리 개수와 공리 가드 개수는 성과 지표로 쓰지 않는다.

## 1. 의존 관계

### 1.1 Lean 모듈 import 그래프

`lake exe site-export`의 JSON(1,119개 선언: 정리 639, 정의 등 480)을 읽어 모듈을 다섯
묶음으로 나눴다. 묶음 이름은 2절의 층과 같다.

| 묶음 | 모듈 | 정리/기타 |
|---|---|---|
| A 물리 의미론 | `Physics` → `Tick` → `Uniqueness` → `Convergence` → `Run` → {`Observation`, `TickExec`, `StateCut`} → `SeqObservation` | 158 / 113 |
| B 도메인 이론 (새) | `Domain/Monotone` (← `Run`), `Domain/Locality` (← `Uniqueness`, `Tick`) | 64 / 29 |
| C Φ와 인코딩 | `Phi`, `Preservation` → `Lemmas` → `Modes` → `Encoding`; `RegionCut`, `Order`, `Candidates` | 196 / 174 |
| X 다리(Φ → 물리) | `GeoPhi`(← `Phi`, `Physics`) → `GeoAgree` → `SettledA`(← `Uniqueness`) → `PhiStaged`(← `Convergence`) → `PhiBridge`(← `Order`) → `PhiCheck` → (`PhiExamples`) → `DefaultMode` | 102 / 42 |
| E 검사기·예제 | `Examples`, `TickExamples`, `PhiExamples`, `SeqExamples`, `DiffFixtures`, `Certificate`, `Audit`; 실행 파일 `DiffCheck`, `CertCheck`, `TickCheck`, `SiteExport` | 119 / 122 |

정리 단위 의존 간선(문장+증명, 중복 제거)을 묶음 쌍으로 세면 다음과 같다.

```text
A→A 2229   A→E 15 (Observation이 TickExamples를 import)
B→A  518   B→B 240
C→C 2372
X→A  866   X→C 286   X→X 480   X→E 21
E→A  952   E→C 29    E→X 79    E→E 906
```

**A와 B의 선언은 C·X의 선언에 하나도 의존하지 않는다**(스크립트로 확인). 물리 의미론은
처음부터 Φ와 분리되어 있었고, Φ와 물리를 잇는 일은 X 묶음만 한다. 따라서 층 분리를 위해
기존 파일을 옮길 필요가 없다. 새 도메인 정리는 `formal/RedstoneFormal/Domain/` 아래 새
파일로 쓰고, 기존 파일·정리 이름·`site/catalog.json`은 건드리지 않는다(`/formal` 페이지의
소스 링크와 CI를 보존).

한 가지 어긋남: `Observation`(A)이 예제 모듈 `TickExamples`(E)를 import한다. 인버터에서
도착 시각 상한이 정확함을 보이는 정리(`invRun_torch_arrives`)가 그 안에 있기 때문이다.
의존 방향만의 문제이고 의미는 섞이지 않는다. 고치려면 그 예제를 `TickExamples`로 옮겨야
하는데 정리 이름의 모듈이 바뀌므로(소스 링크) 이번에는 그대로 둔다.

### 1.2 Rust와의 대응

| Lean | Rust | 대응 방식 | 상태 |
|---|---|---|---|
| `Physics.lean`(S0 정착 상태), `Tick.lean`(S1) | `src/world/simulator.rs` | 차등 테스트 P1–P5(`tests/lean_differential.rs`, `lean_tick_differential.rs`, `lake exe diff-check`, `tick-check`) | 측정만. 남은 불일치는 분류됨(`docs/lean_differential_p1.md`, `lean_differential_p2_p4.md`) |
| `Certificate.lean` `check_sound` | `tests/lean_certificates.rs`(NBT → JSON) | Lean이 저장된 결과를 다시 판정 | 증명된 검사기 + JSON·NBT 변환은 신뢰 |
| `Phi.lean`, `Modes.lean`, `Encoding.lean`, `Order.lean`, `GeoPhi.lean` | `exact/exact_placer.rsdsl`(+`exact/dsl.rs` grounding) | 손으로 옮김. 규칙 문자열 해시로 드리프트 검출(`tests/lean_rule_drift.rs`) | 옮긴 것의 일치는 증명 안 함 |
| `Lemmas.lean`, `Candidates.lean` C12·C17·C18 | `exact/proven_pruning.rs`(`ExactTuning::proven_pruning`) | 증명된 절만 Rust에 넣음 | 절 내용 일치는 코드 리뷰 |
| `RegionCut.lean`, `Order.lean` | `exact/acyclic.rs`, `power_certificate.rs` | 같은 절의 수학적 진술 | 부분 |
| `DefaultMode.lean` `GateAcyclic` | `exact/gate_cycles.rs`(`gate_cycle_check`, 기본 켬), 수락은 `crates/stage-relax` | 수락 함수를 Aeneas로 Lean에 옮겨 "수락 ⇒ `GateAcyclic`" 증명(`formal-aeneas/`, `gateAcyclic_of_stages`) | 부분: 호 목록이 세계를 덮는다(`ArcsCover`)는 가정, 완화의 completeness 미증명([`aeneas_evaluation.md`](aeneas_evaluation.md)) |
| `Observation.lean` `s2_by_delay` | `shared/timing.rs`(정적 타이밍) | 같은 단위로 진술 | 진술 대응만 |
| (없음) | `exact/verify.rs`, `examples/support/decoder_verify.rs` | 사후 검증기. 진짜 soundness 보장은 지금 여기서 온다 | 신뢰 |
| (없음) | `src/ir/`(`logical_lowering`, NOT/OR 그래프), `exact/netlist.rs`, `synthesis.rs`, `nor_synthesis.rsdsl` | IR → 어휘(class) 집합 → Φ의 신호 클래스 | 형식화 안 함 |
| `Domain/Monotone.lean`, `Domain/TorchBound.lean` | `exact/dsl.rs` `min_torches` | 하한끼리 측정 비교(`compare_torch_lower_bounds`, `docs/torch_lower_bound.md`) | 측정만 |

## 2. 세 층 분류

층의 정의.

- **(A) 물리 의미론**: 블록 세계와 상태가 무엇이고 언제 정착·전이하는가. Lean에서는 S0
  (`Settled`), S1(`Tick`), S2(관측).
- **(B) 도메인 이론**: (A)에서 도출되고 solver·인코딩·Exact placer의 보조 변수(rank/stage,
  `Contrib`, 라벨, coverage 형태)를 언급하지 않는 성질. feasibility, 하한·상한,
  dominance, 동치, 합성.
- **(C) solver 고유 모델**: Φ와 그 인코딩. Φ는 물리적 진실의 정의가 아니라 하나의
  제약 모델이다.

X 묶음(Φ → 물리 다리)은 (C)의 해가 (A)에서 무엇을 뜻하는지 말하므로 (C)에 속한다.
다만 그 안에서 Φ 없이 쓸 수 있는 부품은 (B)로 표시했다.

### 2.1 정리군별 분류

| 정리군 (대표 정리) | 층 | 비고 |
|---|---|---|
| `Physics`: `Settled`, `settledOn`, `settled_of_settledOn` | A | 모델링 가정은 3.2절 |
| `Physics`: `torch_unlit_of_support_powered`(물리판 C12), `torch_unlit_of_lever_on_support`(물리판 C32) | B | 이미 물리판으로 진술된 국소 불변조건 |
| `Tick`: `Tick`, `FireSeq`, `settled_iff`, `settled_iff_tick_fixed` | A | |
| `Uniqueness`: `dust_unique`, `settled_unique`(S-b, `Staged` 아래), `not_staged_of_two_settled`; 합동 lemma(`*_congr`) | B | `Staged`는 Φ의 Stage 변수가 아니라 세계의 성질(존재하는 stage 함수) |
| `Convergence`: `converges`, `converges_unique`(S-c) | B | 모든 갱신 순서에 대해 |
| `Run`: `settleDust_dustSettled`, `runDet_isRun`, `settled_exists` | A(실행) + B(존재) | |
| `Observation`: `s2_observe`, `arrives`, `s2_by_delay` | B | 도착 시각 상한 = 물리적 지연 상한 |
| `TickExec`: `runFast_eq` | A | 실행 가능한 의미론 |
| `StateCut`, `SeqObservation`: `settled_iff_cut`, `realizes_classify`, `seq_forced`, `seq_hold` | B | 순차 회로의 상태 분해. cut 집합은 세계의 성질 |
| **`Domain/Monotone`(새)**: `lfp_settled`, `lfp_le`, `monotone_of_implementsAll`, `torch_of_not_monotone` | B | 5.1절 |
| **`Domain/Locality`(새)**: `cellSettled_local`, `settledOn_local`, `settled_split`, `settled_merge` | B | 5.2절 |
| **`Domain/TorchBound`(새)**: `drops_lt_pow`, `torch_lower_bound_staged`, `torchOrdered_of_staged` | B | Markov형 토치 하한, `docs/torch_lower_bound.md` |
| `Phi`, `Modes`, `Encoding`: `SoundFlags.mode`, `rule_iff_soundnessOn`, `torchRule_iff_grouped` | C | 인코딩 정확성 |
| `Preservation`: `preserving_of_implied`, `not_preserving_of_witness` | C(일반 논리) | 어떤 제약 모델에도 쓸 수 있는 메타 정리 |
| `Lemmas`: L1, L2, C04, C12, `L2_fails_mergedDust` | C | "함수 포함/동치"를 Φ의 `powered q c`로 진술 |
| `RegionCut`: `regionCut_of_founded`, `oldRegionCut_not_preserving` | C | Founded는 모델이 고른 의미(링 배제) |
| `Order`: `eager_founded`, `eager_strong_counterexample` | C | rank/stage/coverage 전용 |
| `Candidates`: C01–C48 판정 | C | 대부분 Φ 조각 위의 함의 |
| `GeoPhi`, `GeoAgree`: `Feeds` ⇔ 물리 관계 | C(다리) | `GeoAgree`의 "물리 관계가 어떤 `Feeds`로 보인다"는 (B)의 국소 관계 목록과 같은 내용 |
| `SettledA`: `decodeState_dustSettled`, `settled_of_phi`(S-a) | C(다리); `decodeState_dustSettled`는 B | BFS 거리로 가루 레벨을 만드는 부분은 Φ와 무관 |
| `PhiStaged`, `PhiBridge`, `PhiCheck`: `g1_of_eager`, `g1_combinational` | C(다리) | G1 |
| `DefaultMode`: `g1_default`, `timing_iff_gateAcyclic`, `ring_founded` | C(다리); `GateAcyclic`은 B | `GateAcyclic`은 디코딩된 세계만의 성질 |
| `Certificate`: `check_sound` | A 위의 검사기 | solver와 무관한 인증서 |

### 2.2 (C)에 있지만 물리판으로 다시 진술할 수 있는 것

Φ의 `powered q c`(행 q에서 셀 c가 켜짐)를 물리의 "정착 상태 st에서 셀이 전원을 받음"으로
바꾸면 의미가 살아남는 것들이다. 물리판은 모든 탐색기·표현에서 쓸 수 있다.

| Φ 정리 | 물리판 진술(초안) | 상태 |
|---|---|---|
| C12 | 정착 상태에서 받침이 전원을 받는 토치는 꺼져 있다 | 증명됨(`torch_unlit_of_support_powered`) |
| C32 | 받침에 붙은 켜진 레버는 토치를 끈다 | 증명됨(`torch_unlit_of_lever_on_support`) |
| L1 (solid sink의 함수가 원천 함수를 포함) | 정착 상태들의 족 `st(i)`에서, `i`마다 원천이 켜지면 블록이 전원을 받는다(행별 함의) | 미착수. 국소 규칙에서 바로 나옴 |
| L2/C04 (평범한 가루·리피터 연결의 양 끝 함수가 같음) | 리피터: 정착 상태에서 출력 = 입력(`cellSettled` 그대로). 가루: 레벨 > 0의 동치는 **거짓**(감쇠). Φ의 Boolean 가루는 거리 ≤ 15 가정(`Reach15`)을 깔고 있음 | 리피터판은 정의상 참, 가루판은 가정 명시 필요 |
| region cut / Founded | 토치 없는 영역의 켜짐은 최소 정착 상태에서 바깥 원천으로 정당화된다(최소 고정점 = 정당화된 전원) | 5.1절의 `lfp`가 첫 부품. 진술 미착수 |
| `eager_founded` | (rank/stage 의존, 물리판 없음) | 해당 없음 |
| C27·C28 (스위치·출력 자리의 Hall 하한) | 레버 k개와 출력 m개는 서로 다른 셀 k+m개가 필요(물리적으로 자명), 접근 가능한 경계 자리 수 하한 | 미착수 |
| `min_torches`(Rust, 어휘 BFS) | Markov형 하한 ⌈log₂(d+1)⌉(staged + `ImplementsAll`). `min_torches`는 이보다 강하지만 어휘 표현에 상대적(`docs/torch_lower_bound.md` 5절) | Markov 하한 증명됨, OR-closure 하한은 미검증 |

### 2.3 물리에서 새로 도출할 수 있지만 아직 없는 성질

- **토치 수 하한의 일반형**(Markov): 토치 외 부품이 단조이므로, 함수 f의 감소 횟수 d(입력 사슬을 따라 출력이 1→0으로 떨어지는 최대 횟수)에 대해
  토치가 ⌈log₂(d+1)⌉개 이상 필요하다는 진술. 회로가 토치를 NOT 게이트로 쓰는 단조
  네트워크라는 분해가 필요하다. → 증명됨(staged 세계, `ImplementsAll`): `docs/torch_lower_bound.md`.
- **신호 감쇠 상한**: 가루 경로 길이가 15를 넘으면 리피터·토치·강전원 블록이 사이에 있어야
  한다(물리판 `Reach15`).
- **지연 하한**: 레버에서 출력까지 모든 경로가 거치는 게이트 지연의 합 이상(Observation의
  상한과 짝). 
- **부피·블록 수 하한**: 레버·출력·토치 하한과 비간섭(5.2)에서 나오는 최소 간격을 합친
  하한. 합성할 때 단순 합산이 틀리는 이유도 5.2의 인터페이스로 설명된다.
- **dominance**: 같은 상자에서 한 배치가 다른 배치의 블록 집합을 포함하고 같은 함수를
  구현하면 비용상 지배된다는 류의 진술, 대칭(회전·반사)에 대한 의미론 불변성.
- **동치**: 공기 셀 중 halo 밖 셀은 의미에 영향이 없다(5.2의 따름정리로 바로 나옴).

## 3. 증명 의무 표

행마다 soundness(이 단계가 내놓은 것은 옳다)와 completeness(옳은 것을 잃지 않는다)를
따로 적는다. "근거"는 정리 이름이나 문서다.

### 3.1 컴파일 파이프라인의 의무

| 의무 | 방향 | 상태 | 근거 / 가정 |
|---|---|---|---|
| 물리적 feasibility | sound: Φ 해를 디코딩한 세계가 진리표를 물리적으로 구현 | **부분(가설 명시)** | 조합: `g1_combinational`, `g1_of_eager`(가정 `Support`, `PhiSA`, `Reach15`, timing 단계), 기본 모드는 `g1_default`(`GateAcyclic`), 병합 모드(`lazy_dust_merge`)는 `g1_merged`(같은 가설. lazy 루프 절 없이는 거짓: `merged_eager_not_physical`. founded이면 가루가 원천에 닿음: `reach_of_founded`, [`lean_merged_dust_mode.md`](lean_merged_dust_mode.md)). 순차: `realizes_classify`, SR 래치 fixture의 `follows_spec`. 실제 배포의 soundness는 여전히 사후 검증기(`verify.rs`)에서 온다 |
| | complete: 물리적으로 유효한 배치는 Φ의 해로 표현된다 | **거짓(측정)**, 정리 미착수(M6) | 알려진 표현 손실: 반복기 링·자기 유지 배치(Founded가 배제), 어휘에 없는 중간 함수(`raw_not_labelled`), Boolean 가루(15칸 초과 불가), 상자·고정 핀. 단계 0 측정([`representation_loss.md`](representation_loss.md)): 12칸 이하 상자에서 2-입력 손실의 91%가 가루 병합 OR, NAND 상자 최솟값 8 → 10. S∖V = 0 |
| 제약 모델 feasibility | sound/complete: Lean의 Φ 전사 = rsdsl 모델 | **측정만**(드리프트 검출) | 손으로 옮김. `tests/lean_rule_drift.rs`가 규칙 문자열 변경을 검출. 플래그 → 모드 표는 64조합 증명(`SoundFlags.mode`) |
| 인코딩 정확성 | sound/complete: rsdsl 인코딩(Label, SignalSubset, RawClass, 토치 묶음)이 행별 의미와 동치 | **부분** | `rule_iff_soundnessOn`, `torchRule_iff_grouped`, `labelsMatch_iff`(코드 가설 `CodeFaithful`, `CodeZero`, one-hot). 코드 가설은 Rust 테스트로만 확인. grounding(`dsl.rs`) → CNF(`cnf.rs`)는 증명 안 함 |
| solver 정확성 | sound: SAT 해 → 배치 | **측정만 + 사후 검사** | 해는 디코딩 후 시뮬레이터와 `cert-check`(39개 중 38 통과, 1 조각 밖)로 검사 |
| | complete: UNSAT·하한 주장 | **부분(인증서 검사)** | "max_blocks = opt−1이 UNSAT"을 FRAT → LRAT로 내보내 Lean의 검증된 `LRAT.check`(`lake exe lrat-check`)로 판정한다. A 등급 인스턴스 전부 통과([`certified_optimum_library.md`](certified_optimum_library.md)). CNF ↔ Φ 대응(grounding, lazy 절, 블록 수 인코딩)은 가정(`OptCert.BudgetFaithful`). core-guided 하한(`stats.lower_bound`)과 평소 탐색의 UNSAT은 여전히 검사 없이 신뢰 |
| 해 보존(가지치기) | sound: 절 추가는 해를 만들지 않음 | 자명 | |
| | complete: 절이 Φ의 해를 자르지 않음(상대적 보존) | **부분** | 증명: L1, L2(모드별), C04, C12, C17, C18, region cut(`regionCut_preserving`), C01–C48 판정(`Candidates`). 미증명: native 절(`power_certificate`, `bus_power`, `sweep_power`, `bus_origins`, graph 마스크), 대칭 제거, 구조적 하한 `min_torches`(어휘 표현 안에서만 의미). 반례로 확인된 비보존: L2·C04의 merged-dust 모드, 예전 region cut |
| | complete: 절이 물리적으로 유효한 배치를 자르지 않음(물리적 보존) | **부분(병합 모드의 전기·lazy 부분)** | `physical_merged`, `physical_regionCut`: `GateAcyclic`·`WireFed`·`NoDecay`인 물리 배치의 전원 배정은 eager 병합 Φ, 병합 가루 절, 모든 region cut을 만족한다. 그래서 lazy 루프 절·gate-cycle 검사의 손실은 게이트 고리 배치로 한정된다. 어휘(`R`)·죽은 선(`U`)·꺼진 토치 제한과 native 절은 미전사. Rust 대조: [`lean_merged_dust_mode.md`](lean_merged_dust_mode.md) 3절(시뮬레이터 수정 뒤 사후 단계가 버린 CNF∖V는 lazy/gate 단계뿐, 시뮬레이터 0). 기본 모드는 병합 OR에서 거짓(`merged_keeps_or`) |
| 최적성 보존 | sound: "최적"이라고 보고한 배치가 정말 그 문제의 최솟값 | **부분(표현 상대)** | 아래 3.3절 |
| | complete: 최적해가 탐색 공간에 남음 | **부분** | 상대적 해 보존이 증명된 절만 쓴 모델에서는 Φ_m의 최적값이 그대로다(해 집합이 같으므로). native 절·하한 절이 들어가면 보장 없음 |

### 3.2 물리 모델 자체의 의무

| 의무 | 상태 | 근거 / 가정 |
|---|---|---|
| Lean 물리 v0 ↔ Minecraft(Java) | **미착수**(인게임 대조 없음) | 바닐라 소스 요약을 손으로 옮김(`Physics.lean` 머리말). 모델링 가정: 부품은 solid·가루·토치·리피터·레버뿐, 리피터 잠금·펄스 연장 없음, 토치 burnout 없음, quasi-connectivity 없음, 가루 "점" 모양 없음, 비교기·옵저버·피스톤 없음. 같은 tick 안 갱신 순서는 임의(정리는 모든 순서에 대해) |
| Lean 물리 ↔ Rust 시뮬레이터 | **측정만** | P1(작은 상자 전수), P2–P4(표본·저장 NBT·변이), P5(tick 추적). 불일치는 Rust fresh-start 버그(수정), burnout, 진동, 시간 의존으로 분류. 병합 모드 측정의 1×4×3 OR/NOR 18개(두 레버 동시 전이 뒤 리피터가 켜진 입력을 두고 꺼진 채 정착 보고, S0 위반)는 Lean S1과 `final-differs`였고 Rust 버그로 분류해 고침(정착 시 stale 리피터 재평가, [`lean_merged_dust_mode.md`](lean_merged_dust_mode.md) 3.2절). 남은 차이: 같은 전이의 Rust 가짜 펄스(정착 상태는 같음) |
| Rust 시뮬레이터 ↔ Minecraft | **신뢰** | 별도 검증 대상. 도메인 정리의 물리적 의미는 이 행에 묶여 있다 |
| 정착 상태 선택(다중 정착 상태) | **부분** | `Staged`·`GateAcyclic` 아래 유일(S-b), 순차는 state cut. 5.1은 다중 정착 상태를 `ImplementsAll`(모든 정착 상태)과 `ImplementsLeast`(최소 정착 상태)로 명시 |

### 3.3 "최소 블록 수"류 주장이 참인 표현

`stats.optimal`(core-guided 하한이 비용과 만남)과 문서의 "proven optimal"은 다음 문제 안에서만
뜻이 있다.

```text
minimize  count(Kind[c] ≠ Air)   (스위치 제외, ExactPlacement.block_count)
s.t.      Ψₙ = Φ_m ∧ N_k(켜진 native 절) ∧ 거절 배치 차단 절 ∧ Λ(acyclic 루프 절)
          ∧ 고정 상자 크기 ∧ 고정 핀·스위치 자리 ∧ 어휘(신호 클래스 집합, IR의 NOT/OR 그래프에서 옴)
          ∧ (선택) max_blocks, min_torches, 지연 상한
```

따라서 "최소"는 (1) 이 상자·핀 배치에서, (2) Φ_m이 표현하는 배치 중(Founded, Boolean 가루,
어휘 안의 중간 함수), (3) 켜진 native 절과 하한 절이 해를 자르지 않는다는 가정 아래, (4) SAT
solver의 UNSAT 답을 믿을 때의 최솟값이다.

조건 (2)는 실제로 값을 바꾼다([`representation_loss.md`](representation_loss.md)). 1×6×2,
2×3×2, 1×4×3 상자의 NAND는 물리적 최소가 8블록이다. 기본 Φ의 최소는 10, 10, 9블록이다.
두 토치를 한 가루에 붙여 OR을 만드는 배치(가루 병합)를 기본 Φ가 표현하지 못하기 때문이다.
`lazy_dust_merge`는 이 상자들의 최솟값을 회복한다. 핀을 고정하면 2-입력 (핀 배치, 넷리스트)
쌍의 90%에서 기본 Φ가 UNSAT인데 물리 배치가 있다. 물리적으로 같은 함수를 구현하는 모든 배치 중
최소라는 주장은 아직 어디서도 증명되지 않았다. `docs/exact_global_candidates.md`가 이미
"제한 시간 내 해를 찾았다는 사실은 최소 크기 증명이 아니다"라고 적고 있고, 여기서는 해를
찾고 하한이 맞아도 위 (1)–(4) 안의 최소라는 점을 더한다.

## 4. 점진적 계획

지식 축적 순서는 국소 불변조건 → 구조적 필요·충분조건 → 구현 가능성 → 하한·상한 → 부분
배치 feasibility → 인터페이스·합성 → dominance·abstraction이다. 각 단계는 (B) 층 정리를
`formal/RedstoneFormal/Domain/` 아래 새 파일로 쓰고, 탐색기가 쓰는 형태(절, 하한 함수, 검사기)는
별도로 둔다. 범용 solver 프레임워크나 backend를 새로 만들지 않는다. 지금의 SAT 경로가 첫 소비자이고,
다른 탐색기는 그 정리를 쓸 수 있는 자리만 적는다.

| 단계 | 정리(B) | 탐색기가 쓰는 법 | 효용 측정 |
|---|---|---|---|
| 0. 표현 손실 측정 | — (실험) | — | 아래 4.1 |
| 1. 국소 불변조건 | 물리판 C12·C32(있음), 물리판 L1(행별 함의), 리피터 입출력 일치, 읽기 반경(`cellSettled_local`, 이번) | SAT: 물리판에서 Φ판으로 내려오는 보존 증명(G2)을 한 번에. 국소 검사기: LNS·beam이 바뀐 셀의 halo만 다시 판정 | 국소 재판정 셀 수 / 전체 셀 수(LNS 한 걸음당) |
| 2. 구조적 필요·충분조건 | 단조성(이번), `GateAcyclic` ⇒ 유일 정착(있음), 감쇠: 15칸 초과 가루 경로에는 중계가 필요 | SAT: 토치 개수 절(4.3). CP/B&B: 비단조 출력 콘에 토치가 없는 부분 배치를 즉시 가지치기 | infeasible 판정까지 걸린 시간, 가지치기된 노드 비율 |
| 3. 구현 가능성 | 어떤 함수 족이 주어진 부품으로 구현 가능한가(토치 없음 ⇒ 단조, 토치 있음 ⇒ 모든 함수, 상자 크기 고정 시 반례) | 어휘 생성기: 구현 불가능한 class를 미리 제거 | 어휘 크기 감소, SAT 변수 수 |
| 4. 하한·상한 | Markov형 토치 하한, 레버·출력 자리 하한, 지연 하한(Observation 상한과 짝), 부피 하한 | MaxSAT/MILP: 목적함수 하한 절. B&B·beam: admissible heuristic. anytime: 하한-상한 간격 보고 | 최적성 증명 시간(현재 `min_torches`로 AND 2x4x3 약 20% 단축 기록 있음), 하한/최적값 비 |
| 5. 부분 배치 feasibility | halo 밖이 무엇이든 부분 배치의 정착 여부가 결정되는 조건(5.2의 확장), 부분 세계의 최소 정착 상태가 완성 세계의 상태의 하계 | LNS·construct(`construct.rs` window): window 경계 계약을 정리로 | window 실패율, 재시도 수 |
| 6. 인터페이스·합성 | 간격 ≥ 5에서 비간섭(이번), 인터페이스 셀을 통한 assume-guarantee 합성, 하한의 합성 규칙(공유 자원·간섭을 명시한 합산) | Global PnR: 셀 사이 간격 규칙과 포트 계약. 하한 합산이 허용되는 조건 | 합성 후 재검증 실패 수, 간격 축소 실험 |
| 7. dominance·abstraction | 대칭 불변, 블록 포함 지배, 셀 라이브러리 추상(함수 + halo + 지연) | 대칭 제거 절의 보존 증명, 캐시 재사용 | 대칭 제거 후 탐색 노드 수 |

### 4.1 단계 0: IR 표현 손실 정량화

Φ와 IR(NOT/OR 그래프 → 어휘)이 물리적으로 유효한 배치를 얼마나 잃는지는 completeness 행의
핵심인데 측정이 없다. 제안하는 실험:

1. **작은 상자 전수**: P1이 이미 하는 것처럼 작은 상자(예: 3×3×2, 4×3×2)의 모든 세계를 S0로
   판정해, 레버 1–2개·출력 1개의 함수를 구현하는 배치를 모두 모은다(물리 정답 집합 V).
2. 같은 상자·같은 핀에서 Exact placer AllSAT(또는 블록 수 고정 반복)으로 Φ 해 집합 S를 얻는다.
3. 손실 = V \ decode(S). 함수별 최소 블록 수를 V와 S에서 따로 구해 차이를 보고한다.
4. 손실 원인을 분류한다: Founded 배제(링), 어휘 밖 중간 함수, 가루 레벨, 고정 핀, merged-dust
   모드, native 절. 분류마다 Lean 반례 정리를 하나씩 둘 수 있다.

V의 판정은 Lean `settledOn`(커널 또는 `lake exe diff-check` 같은 실행 파일)과 Rust 시뮬레이터
양쪽으로 해서 P1과 같은 차등 기준을 쓴다. 이 측정이 "최소 블록 수"의 표현 상대성을 숫자로
바꾼다.

**결과**([`representation_loss.md`](representation_loss.md)): 12칸 이하 상자 10종(레버 1개 5종, 2개 5종),
버퍼·인버터·OR·NOR·AND·NAND(XOR은 V가 빔), 모든 핀 배치를 셌다.

- S∖V = 0이다. 2-입력 상자에서는 기본 CNF 모델부터 V 안이다. 1-입력 큰 상자에서는 기본 CNF가 리피터 고리 배치를 최대 72개 허용하고, lazy 루프 절과 gate-cycle 검사(끄면 시뮬레이터)가 지운다.
- V∖S의 극소 이완은 가루 병합 `M` 91%, 상수 1 신호 `R` 31%, 죽은 가루 `U` 5%, 늘 꺼진 토치(풀 설정 없음) 2%다.
- NAND의 상자 최솟값이 8 → 10(9)으로 바뀐다. 1-입력 함수는 최솟값이 같고, irredundant 손실은 늘 켜진 칸이 얽힌 14개뿐이다(`R`로 풀림).
- Founded가 원인인 CNF 손실은 없었다. lazy 루프 절과 gate-cycle 검사는 1×4×3 인버터의 물리적으로 옳은 고리 배치 4개를 버린다(최솟값·irredundant에는 영향 없음). 거울 대칭 제거와 native 절은 이 설정에서 꺼져 있다.
- Lean: 상태를 가질 수 있는 V 배치 510,354개 모두 정착 상태가 정확히 1개다.

### 4.2 지금 하지 않는 것

- 디렉터리 재배치, 기존 정리 이름 변경(catalog·소스 링크 보존).
- 새 탐색기·backend 구현. 각 단계의 "탐색기가 쓰는 법"은 소비 자리를 적은 것이다.
- `sorry`나 근거 없는 공리로 범위를 넓히는 것.

### 4.3 토치 하한을 Rust에서 쓰는 방법(계획, 이번 범위 밖)

`dsl.rs`의 `min_torches`는 어휘 BFS로 토치 수 하한을 계산하고 rsdsl의
`require count(Kind[c] is Torch(_)) >= min_torches`(그리고 같은 수의 solid)로 넣는다. 이 하한은
**어휘 표현 안에서만** 정당하다(토치가 어휘 class의 NOR라는 Φ의 표현 가정). 5.1의 정리는
표현과 무관한 더 약한 하한이다.

1. **빠른 infeasibility**: 목표 함수 중 하나라도 레버 순서에서 단조가 아니면 토치 ≥ 1. 상자가
   토치를 둘 자리를 허용하지 않거나(`max_blocks`, 고정 Air, 경계만 남은 window) 토치 예산이
   0인 construct 단계라면 SAT를 부르지 않고 바로 실패로 판정할 수 있다. 정리:
   `torch_of_not_monotone`. 필요한 연결: Rust의 관측 방식(게이트 출력 또는 가루 > 0)이
   `MonoObs`라는 것, 검증 의미가 `ImplementsAll`(모든 정착 상태)과 일치한다는 것.
2. **표현 독립 하한의 교차 검사**: `min_torches`가 0을 돌려주는데 목표가 비단조면 BFS가 틀렸다.
   반대로 `min_torches ≥ 1`이 단조 목표에서 나오면 어휘 표현의 손실이다(단조 함수는 토치 없이
   구현 가능할 수 있음). 둘 다 디버그 assert로 넣을 수 있다.
3. **다른 탐색기**: B&B·beam에서 "아직 토치가 없는 부분 배치"의 출력 콘이 비단조 목표에 닿으면
   남은 예산에 토치 1개를 반드시 포함시키는 admissible heuristic.
4. 단계 4의 Markov형 하한이 증명되면 1개를 ⌈log₂(d+1)⌉개로 올리고, 그때 `min_torches`와의
   대소를 측정해 어휘 표현이 하한을 얼마나 부풀리는지(=표현 손실의 한 지표) 본다.
   → 증명·측정 완료: `docs/torch_lower_bound.md`(5절 비교 표, 6절 합성).

## 5. 첫 Domain Theory 정리

두 파일 모두 `Physics.lean`(S0) 위에만 있고 Φ, `Feeds`, 인코딩, rank/stage를 import하지 않는다.
`Audit.lean`이 공리 목록을 고정한다(`sorry`·`native_decide` 없음, `decide`는 커널 평가).

### 5.1 단조성: `formal/RedstoneFormal/Domain/Monotone.lean`

**순서.** `SLE w a b`: `a`에서 켜진 게이트는 `b`에서도 켜져 있고, 가루 레벨은 `a ≤ b`(게이트·가루
셀에서만 비교). `InputLE w i j`: `w`의 레버 자리에서 `i ≤ j`.

**핵심 관찰.** S0의 규칙 중 토치 규칙(`lit = !blockPowered`)만 비단조다. 나머지(강전원, 가루
전원, 가루 구동, 가루 레벨, 리피터 입력, 레버)는 상태와 입력에 대해 단조다
(`strongPowered_mono`, `dustPowered_mono`, `drivesDust_mono`, `dustTarget_mono'`,
`repeaterInput_mono`, `gateTarget_mono`). 가루 레벨의 단조성은 작은 쪽 상태의 레벨이 15 이하일
때만 성립한다(`Bounded`; 구동된 가루는 15로 고정되므로).

**Kleene 반복.** `jstep`은 모든 게이트와 가루를 동시에 목표값으로 바꾼다. 모두 꺼진 상태 `bot`에서
`16·|cells|`번 반복한 것이 `lfp`다.

| 정리 | 진술 | 가정 |
|---|---|---|
| `kiter_le`, `lfp_le` | 입력 `i`의 모든 반복은 `j ≥ i`인 입력의 **모든** 정착 상태 아래에 있다 | `TorchFree`. 유한성 불필요 |
| `lfp_settled` | `lfp`는 정착 상태다(퍼텐셜 = 켜진 게이트 수 + 가루 레벨 합 ≤ 16·\|cells\|) | `FiniteWorld`, `TorchFree` |
| `lfp_mono`, `least_settled_exists` | 최소 정착 상태가 있고 입력에 대해 단조 | 같음 |
| `monotone_of_implementsAll` | 모든 정착 상태가 출력 `f x`를 보이고 정착 상태가 존재하면, `InputLE (enc x) (enc y)`이고 `f x = true`일 때 `f y = true` | `FiniteWorld`, `TorchFree`, `MonoObs` |
| `monotone_of_implementsLeast` | 최소 정착 상태로 읽는 구현에서도 같음 | 같음 |
| `torch_of_not_monotone` | 레버 순서에서 비단조인 함수를 `ImplementsAll`로 구현하는 유한 세계에는 토치가 있다 | `FiniteWorld`, `MonoObs` |
| `not_needs_torch` | 인버터(모든 레버 = b, 출력 = ¬b)에는 토치가 필요 | 같음 |

**가정의 의미.**

- *부품 집합*: S0의 부품만. 비교기(뺄셈 모드)·옵저버·피스톤 같은 다른 반전 요소는 S0에 없으므로
  "토치 없음"은 "S0가 아는 유일한 반전 요소 없음"이다. 부품을 추가하면 그 규칙의 단조성을 다시
  보여야 한다.
- *정착 상태 선택*: `ImplementsAll`은 모든 정착 상태가 같은 출력을 보이고 하나 이상 존재할 것을
  요구한다(Exact 검증과 G1의 유일성이 주는 의미). "어떤 정착 상태 하나가 출력을 보인다"로 약하게
  읽으면 정리는 **거짓**이다: 출력을 관측하는 쌍안정 리피터 링은 모든 입력에서 켜진 정착 상태와
  꺼진 정착 상태를 다 가지므로 토치 없이 NOT을 "구현"한다. `ImplementsLeast`는 차가운 시작에서
  도달하는 상태를 염두에 둔 읽기지만, 실제 tick run이 `lfp`에 도달한다는 정리는 아직 없다(미증명).
- *관측*: 게이트 출력(`monoObs_lit`)과 "가루 레벨 > 0"(`monoObs_dust`)은 단조 관측이다.
  "가루 = 0"으로 읽는 것은 관측 자체가 반전이므로 제외된다.
- *입력 순서*: 레버 자리에서의 점별 순서다. 여러 레버가 같은 비트를 받는 인코딩도 허용된다.

### 5.2 비간섭: `formal/RedstoneFormal/Domain/Locality.lean`

**읽기 반경.** 셀 `p`의 정착 여부(`cellSettled`)는 맨해튼 거리 4 안의 블록만 읽는다
(`cellSettled_local`). 경로: 토치 → 받침(1) → 받침 옆 가루(2) → 그 가루의 연결 검사가 보는
이웃(3)의 위·아래(4). 상태는 세계의 게이트·가루 셀에서만, 레버 입력은 `p` 자신에서만 읽는다
(`cellSettled_congr_state`). 규칙별 반경: `conn`·`points`·`dustNeighbors`·`drivesDust`·
`dustTarget` 2, `strongPowered` 1, `dustPowered`·`blockPowered` 3, `repeaterInput` 4.

**인터페이스.** 영역 `A`의 halo는 `A`에서 거리 4 안의 모든 위치다(`InHalo`). `settledOn_local`:
`A`가 정착했는지는 halo 안의 세계에만 의존한다. 상태 쪽 합동과 합치면, 이웃 회로가 `A`에 줄 수
있는 영향은 **halo 안에 둔 블록과 그 블록의 상태**뿐이다. 이것이 합성에 필요한 최소 인터페이스
정의다: 인터페이스 = (halo ∩ 이웃의 셀, 그 셀들의 상태). assume-guarantee 합성은 "이웃이 halo에
이런 블록·상태를 둔다고 가정하면 A가 정착한다"의 형태가 된다(4절 단계 6).

**분리된 영역.** `Separated A B`: `A`와 `B`의 모든 셀 쌍이 거리 ≥ 5. 세계가 `A ∪ B` 밖에서 공기일 때

| 정리 | 진술 |
|---|---|
| `settled_split` | 상태 `st`가 전체 세계에서 정착 ⇔ `A`만 남긴 세계와 `B`만 남긴 세계 각각에서 정착 |
| `settled_merge` | `A`만의 세계의 정착 상태와 `B`만의 세계의 정착 상태(입력도 따로)를 이어 붙이면 전체의 정착 상태 |

즉 한 영역의 정착 상태는 다른 영역의 블록에 의존하지 않고, 분리된 두 회로의 행동은 곱이다.

**간격이 얼마나 필요한가.** 5는 충분조건으로 증명했고 최소인지는 모른다. 하한 쪽으로
`Interference` 예제(`decide`로 커널 평가)를 두었다: 레버로 구동되는 가루가 블록을 가리켜 토치를
끄는 세계에, `A`의 모든 셀과 거리 ≥ 2인 가루 하나를 대각선 아래에 두면 가루가 그쪽으로 꺾여
토치 칸의 정착 여부가 뒤집힌다(`settled_without_x`, `unsettled_with_x`). 따라서 최소 간격은 3과
5 사이다. 규칙이 읽는 칸이 모두 "비공기 중간 셀에서 거리 2 이내"라는 관찰로 3까지 내릴 수
있을 것으로 보이지만(미검증 가설), 그 증명은 읽기를 비공기 셀로 거르는 더 정밀한 합동 lemma가
필요하다.

**가정.** S0의 가정 그대로다. Minecraft의 quasi-connectivity(피스톤·디스펜서가 두 칸 위의 전원을
읽음)는 S0 부품에 없어 반경 계산에 들어가지 않는다. 리피터 잠금(옆 리피터가 잠금)도 S0에 없다.
잠금을 넣으면 리피터의 읽기 반경이 바뀌고, 단조성도 깨질 수 있다(잠긴 리피터는 입력이 켜져도 꺼진 채 남는다).

## 6. 다음 단계 제안

1. ~~**단계 0 실험**(표현 손실)~~: 완료, [`representation_loss.md`](representation_loss.md).
   ~~후속: 병합 모드(`lazy_dust_merge`) lazy 절의 보존·건전성 증명~~: 전기·lazy 부분 완료,
   [`lean_merged_dust_mode.md`](lean_merged_dust_mode.md). 남은 것은 어휘·죽은 선·꺼진 토치 제한의 전사와
   `Reach15`의 15칸 상한.
2. **물리판 L1**과 **cold-start run이 `lfp`에 도달함**(토치 없는 세계에서 `runDet` 상태 ≤ `lfp`,
   유한 시간 안에 같아짐): `ImplementsLeast`를 Rust 시뮬레이터의 fresh-start 의미와 잇는다.
3. **Markov형 토치 하한**: 토치를 끊으면(state cut과 같은 방법) 단조 네트워크 + NOT으로 분해되므로
   감소 횟수 d에 대해 ⌈log₂(d+1)⌉. 그 뒤 `min_torches`와 비교 측정. → 완료(`docs/torch_lower_bound.md`).
   이어지는 일: OR-closure 추상화 증명(AND 같은 단조 함수에서 훨씬 강한 하한), 순환 토치에서의 성립 여부.
4. **간격 3 증명** 또는 반례: 비공기 필터 합동 lemma.
5. 4.3의 1–2번(빠른 infeasibility, 교차 assert)을 Rust에 넣고 window construction에서 효과 측정.

## 파일

| 파일 | 내용 |
|---|---|
| `formal/RedstoneFormal/Domain/Monotone.lean` | 순서, 규칙별 단조성, Kleene 반복, `lfp` 존재·최소성·단조성, 구현 정의, 토치 하한 |
| `formal/RedstoneFormal/Domain/Locality.lean` | 거리·halo, 규칙별 읽기 반경, 상태 합동, `settledOn_local`, 분리·병합, 거리 2 간섭 예제 |
| `formal/RedstoneFormal/Audit.lean` | 위 정리들의 공리 가드(끝 절) |

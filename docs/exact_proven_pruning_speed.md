# Lean이 증명한 가지치기 절의 구현과 속도 (G3)

2026-12-05. Lean 판정([exact_placer_derived_lemmas.md](exact_placer_derived_lemmas.md)의
"Lean 판정" 표, [lean_exact_placer_verification.md](lean_exact_placer_verification.md) 4.2·4.5절)에서
해 보존이 증명된 후보 C01–C32를 현재 Rust/rsdsl과 대조하고, 빠진 것 가운데 대칭·순서·하한
계열을 플래그 뒤에 넣어 정확성과 속도를 측정한 기록이다. 기준 커밋은 master `3cebce1`.

코드: [`proven_pruning.rs`](../src/transform/place_and_route/local_placer/exact/proven_pruning.rs)
(`ExactTuning::proven_pruning`, 기본값 모두 끔), 벤치마크
`benchmark_proven_pruning`([`search_benchmark.rs`](../src/transform/place_and_route/local_placer/exact/search_benchmark.rs)).

## 1. 현황표

"모드"는 Lean 판정이 요구하는 조건이다. formula = 기본 Φ, merged = `merged_dust()`
(`case_rank_levels>0` 또는 `lazy_dust_merge`), mask = `graph_mask_power`.
"UP로 유도"는 전제 리터럴이 모두 배정되면 기존 CNF의 단위 전파만으로 결론이 나온다는 뜻이다.
그런 절은 해를 바꾸지 않을 뿐 아니라 새 전파도 거의 주지 않는다(대우 방향만 새로 생긴다).

| 후보 | Lean 판정 | 지금 Rust/rsdsl | 이 작업 |
|---|---|---|---|
| C01 | 증명, 모든 모드 | **있음**: `tuning.refine_torch_functions` → rsdsl `grouped_torch_truth` + native 절 "토치 신호의 보수는 받침의 신호". 경우별 토치 규칙을 대체한다(`Encoding.lean` `torchRule_iff_grouped`). 단계 경우·cut·given·physical cut rounds가 없을 때만 허용 | 변경 없음. 모든 모드에서 증명되어 안전 |
| C02 | 증명, 모든 모드 | 없음. 경우별 토치 규칙(또는 C01 절)과 `Sig` 한-개-선택에서 UP로 유도 | 넣지 않음 |
| C03, C04 | formula만(merged 반례) | 후보 절로는 없음. formula에서는 가루·리피터 sink의 양방향 soundness(L2)가 이미 같은 결론을 준다. `compact_signal_labels`·`share_pair_tests`는 L2를 간선별 라벨 동치로 다시 쓴 것이고 merged 가루 sink에는 쓰지 않는다(rsdsl 조건 `not merged_dust()`) | 넣지 않음 |
| C05–C08 | C05 formula·merged, C06–C08 formula만 | 없음 | 넣지 않음(강전원 원천 열거가 필요하고 기대 효과가 작음) |
| C09, C11 | 증명(블록 coverage) | 커버리지 규칙 자체("켜진 것은 켜진 원천이 있어야 함")가 C09의 정방향이다. `grouped_feed_coverage`는 그 재표현 | 넣지 않음 |
| C10 | 증명 | 없음 | 넣지 않음 |
| C12 | 증명(M0), formula·merged. mask 근거 없음(`Modes.lean` `graphMask_C12_fails`) | 없음. 경우별 토치 규칙이 켜져 있으면 UP로 유도되나, C01(`grouped_torch_truth`)로 토치 규칙을 대체하면 경우별 형태가 사라진다 | **추가**: `torch_support_overlap` |
| C13 | 증명, formula·merged | 없음 | **공집합 확인**: 토치와 받침은 인접하고 모든 Feeds는 인접 칸(계단 가루→가루만 대각선) 사이이므로, 토치에서 받고 받침으로 주는 중간 칸 하나는 6-이웃 격자에 없다. 구현해 보니 모든 인스턴스에서 절 0개. 같은 고리의 일반형은 C18이 다룬다 |
| C14 | Boolean 핵심만 | 없음 | 넣지 않음(링크 동치 판정이 필요) |
| C17 | 증명, `RankOn`(rank>0 ∧ ¬merged) | 없음. 두 Contrib가 모두 참이면 순서 인코딩의 UP 사슬(최대 `rank_levels`단계)로 충돌하지만, 하나가 참일 때 다른 하나를 거짓으로 만드는 전파는 없다 | **추가**: `rank_two_cycles` |
| C18 | 증명, `StageOn` | 없음(C17과 같은 이유) | **추가**: `stage_cycle_length`(단순 순환 길이 상한) |
| C19 | 증명 | **있음(같은 절)**: rsdsl의 `a<b` 순서 인코딩이 `used ⇒ b≥lo+1`, `used ⇒ ¬(a≥max)`를 그대로 만든다(`crates/rsdsl/src/ground.rs` `int_cmp`) | — |
| C20, C21, C22 | 증명 | 없음. 경로의 Contrib가 모두 배정되면 순서 인코딩의 이진 함의 사슬로 UP 유도 | 넣지 않음 |
| C23, C24, C26 | 증명(절 형태, timing) | 없음 | 넣지 않음(timing 벤치마크 밖) |
| C32 | 증명, formula·merged | 없음 | C12의 특수형(`f = FromSwitch`)이라 C12 플래그가 포함 |
| C15, C16, C25, C27–C31 | 범위 밖 | C29 비슷한 `min_torches`("구조적 하한")가 `optimize`일 때 켜져 있다. Lean 근거는 없다(범위 밖) | — |

### 안전성 발견

이미 들어가 있는 증명 후보는 C01(`refine_torch_functions`)과 C19(순서 인코딩)뿐이고 둘 다
모든 모드에서 증명되었으므로, **증명되지 않은 모드에서 켜진 후보 절은 없다.** merged 반례가
있는 C03·C04·C06–C08과 mask에서 근거가 없는 C12·L1은 Rust에 후보 절로 들어가 있지 않다.
merged에서 쓰이는 `bus_label_equality`(가루→가루 라벨 동치)는 후보 절이 아니라 Φ 모드를
바꾸는 파라미터이며, Lean의 `Mode.mergedDust`는 이 파라미터가 거짓인 경우만 정의한다
(이 모드 자체의 물리 타당성은 Lean 조각 밖). 반례를 Rust 인스턴스로 재현할 필요가 있는
안전성 문제는 찾지 못했다.

## 2. 구현

모두 grounding 뒤 native 절로 넣는다(`dsl.rs`의 `proven_pruning::encode` 호출). 모드 판정은
`proven_pruning::Modes`가 하고, Lean 가설이 성립하지 않는 모드에서는 그 계열을 조용히 건너뛴다.
사용자 모델 파일(`model_file`)에서는 모두 끈다.

| 플래그 | 절 | 켜지는 조건(Lean 가설) | 근거 정리 |
|---|---|---|---|
| `torch_support_overlap` (C12) | 토치 `t`(부착 `a`), 받침 `b`로 들어오는 `Feeds(u,b,f,SolidSink)`, 검사되는 경우 `q`마다 `¬T ∨ ¬F ∨ ¬P(q,t) ∨ ¬P(q,u)` | 고체 sink soundness가 가드 없이 존재: ¬`graph_mask_power`, ¬`relax_soundness`, `physical_cut_rounds = 0`. 단계 경우(`WarmCase`) 없음. 생략된 전기 행은 건너뜀 | `Lemmas.lean` `C12`, `C12_preserving`; `Candidates.lean` `C32` |
| `rank_two_cycles` (C17) | `RankEdge(u,v)`, `RankEdge(v,u)` 쌍마다 `¬Contrib₁ ∨ ¬Contrib₂`. RankEdge = Contrib, 대상 비given, sink≠리피터 | `rank_levels > 0` ∧ ¬merged | `Candidates.lean` `C17`, `C17_preserving` |
| `stage_cycle_length = L` (C18) | 단계 간선 그래프의 길이 ≤ L 단순 순환 중 엄격 간선이 있는 것마다 간선 리터럴의 부정 | `stage_levels > 0`, state cut 없음(¬Cut 조건이 신호 선택이 되므로) | `Candidates.lean` `C18`, `C18_preserving`, `StageStep` |

C18의 단계 간선은 Lean `StageStep`과 같다: 리피터로 들어가는 Contrib(δ=1), 그 밖의 Contrib(δ=0),
받침→토치(δ=1, 리터럴은 `T(t,a)`); 대상이 given이면 뺀다. 길이 3 순환은 C13과 같은 이유로
기하학적으로 없고, 가장 짧은 것은 길이 4다(토치→가루→가루→받침→토치 등).
`ProvenPruning::all()`은 L = 4다. L = 6은 2×3×2 인버터에서 절이 약 100만 개라 쓰지 않는다.

## 3. 정확성

`cargo test --release --lib proven_pruning` (4개):

- `proven_pruning_keeps_every_layout`: formula 모드에서 inverter 1×3×2, NOR 1×4×2,
  inverter 2×3×2, OR 1×4×2, 불가능한 XOR 1×4×2의 CNF 해를 `Kind`로 사영해 모두 열거(AllSAT)하고,
  C12·C17·C18(L=6)·전부를 켠 각 경우의 집합이 끈 경우와 같음을 확인. 배치 수 91, 50, 47904, 32, 0.
  세 계열 모두 절이 실제로 생성됨을 함께 확인.
- `proven_pruning_keeps_merged_dust_layouts`: `lazy_dust_merge`에서 inverter 2×3×2(55705개),
  OR 1×4×2(266개)의 집합이 같고, C17은 0개(RankOn 아님), C12·C18은 생성됨.
- `proven_pruning_skips_unproven_modes`: `relax_soundness`에서 C12가 0개.
- `proven_pruning_keeps_the_optimum`: AND·OR 2×4×3의 최소 블록 수가 끈 경우와 같음.

기존 회귀: `cargo test --release --lib` 514 통과, 실패 1은 master에서 이미 실패하는 D-latch
`world_to_logic` 테스트(범위 밖). `tests/lean_rule_drift.rs` 통과(rsdsl 모델은 바꾸지 않았다).
플래그 기본값이 꺼져 있어 기존 검증 NBT·디코더 경로의 CNF는 그대로다.

loop nogood와 시뮬레이터 검사는 CNF 밖에서 걸리므로, CNF 수준의 집합 동일성은 그 뒤 단계의
결과도 바꾸지 않는다.

## 4. 측정

### 4.1 CNF 단일 스레드 A/B

조건: `PRUNE_BENCH_MODE=cnf`. 인스턴스마다 `Encoding::build` 후 CaDiCaL 하나(seed = 실행 seed)로
첫 해 또는 UNSAT까지 푼다(loop nogood·시뮬레이터 없음). 시드 1, 2, 3, 11, 23, 제한 30초,
rank/stage = 24, 기본 설정(대칭 제거·`optimize` 끔). 같은 시드 안에서 변형 순서를 교대한다.
학습절 수는 CaDiCaL learn 콜백으로 센 것(충돌 하나에 하나, 충돌 수의 대리값)이다.
2026-12-05 17:49–18:16 실행, 측정 중 다른 세션의 Lean 작업으로 부하 평균 약 6–8.
`ratio`는 두 설정이 모두 끝난 시드의 시간 비 기하평균(1보다 작으면 빠름).
`*_unsat`은 블록 예산을 최적보다 낮춘 UNSAT 인스턴스다(AND·OR 2×4×3 예산 3·2, XOR 2×6×4 예산 6).
원자료: [proven_pruning_results/cnf.json](../tools/pruning_lab/proven_pruning_results/cnf.json).

| 인스턴스 | 변형 | 완료 | 중앙값 s | PAR2 s | ratio | 학습절 중앙값 | CNF 절 | 추가 절 |
|---|---|---|---:|---:|---|---:|---:|---:|
| NOR 1×4×2 | off | 5/5 | 0.008 | 0.01 | — | 776 | 7856 | 0 |
| | c12 | 5/5 | 0.003 | 0.00 | 0.32 | 254 | 8128 | 272 |
| | c17 | 5/5 | 0.003 | 0.00 | 0.36 | 303 | 8043 | 187 |
| | c18_4 | 5/5 | 0.002 | 0.00 | 0.23 | 192 | 8931 | 1075 |
| | all | 5/5 | 0.002 | 0.00 | 0.20 | 178 | 9390 | 1534 |
| AND 2×4×3 | off | 5/5 | 0.034 | 0.03 | — | 1445 | 44800 | 0 |
| | c12 | 5/5 | 0.285 | 0.30 | 8.74 | 7423 | 46912 | 2112 |
| | c17 | 5/5 | 0.260 | 0.27 | 7.97 | 6930 | 45926 | 1126 |
| | c18_4 | 5/5 | 0.437 | 0.38 | 10.99 | 10121 | 139154 | 94354 |
| | all | 5/5 | 0.086 | 0.09 | 2.57 | 3256 | 142392 | 97592 |
| OR 2×4×3 | off | 5/5 | 0.064 | 0.06 | — | 2522 | 44800 | 0 |
| | c12 | 5/5 | 0.012 | 0.01 | 0.19 | 510 | 46912 | 2112 |
| | c17 | 5/5 | 0.056 | 0.06 | 0.87 | 2319 | 45926 | 1126 |
| | c18_4 | 5/5 | 0.021 | 0.02 | 0.33 | 920 | 139154 | 94354 |
| | all | 5/5 | 0.036 | 0.04 | 0.57 | 1419 | 142392 | 97592 |
| XOR 2×6×4 | off | 1/5 | 11.675 | 50.34 | — | 504267 | 112232 | 0 |
| | c12 | 1/5 | 2.368 | 48.47 | — | 502095 | 117528 | 5296 |
| | c17 | 2/5 | 6.799 | 38.72 | — | 490499 | 115120 | 2888 |
| | c18_4 | 0/5 | — | 60.00 | — | 481702 | 438352 | 326120 |
| | all | 1/5 | 7.318 | 49.46 | — | 443723 | 446536 | 334304 |
| 반가산기 2×7×5 | off | 0/5 | — | 60.00 | — | 417909 | 178985 | 0 |
| | c12 | 0/5 | — | 60.00 | — | 425839 | 187441 | 8456 |
| | c17 | 0/5 | — | 60.00 | — | 435537 | 183656 | 4671 |
| | c18_4 | 0/5 | — | 60.00 | — | 387530 | 755129 | 576144 |
| | all | 1/5 | 12.764 | 50.55 | — | 382097 | 768256 | 589271 |
| AND UNSAT | off | 5/5 | 0.067 | 0.07 | — | 1864 | 44956 | 0 |
| | c12 / c17 / c18_4 / all | 5/5 | 0.063 / 0.069 / 0.077 / 0.077 | | 0.95 / 1.03 / 1.15 / 1.17 | | | |
| OR UNSAT | off | 5/5 | 0.015 | 0.01 | — | 352 | 44914 | 0 |
| | c12 / c17 / c18_4 / all | 5/5 | 0.014 / 0.015 / 0.015 / 0.015 | | 0.93 / 1.01 / 1.03 / 1.05 | | | |
| XOR UNSAT | off | 5/5 | 11.346 | 11.38 | — | 199329 | 112814 | 0 |
| | c12 | 5/5 | 11.722 | 11.65 | 1.02 | 201795 | 118110 | 5296 |
| | c17 | 5/5 | 11.431 | 11.42 | 1.00 | 198678 | 115702 | 2888 |
| | c18_4 | 5/5 | 13.746 | 13.38 | 1.18 | 206230 | 438934 | 326120 |
| | all | 5/5 | 12.243 | 12.83 | 1.12 | 176937 | 447118 | 334304 |

인버터 1×3×2는 모든 변형이 1ms 미만(학습절 7)이라 표에서 뺐다.
XOR·반가산기의 SAT 성공은 시드별로 흩어져 있다(XOR: off는 seed 2, c12는 seed 3, c17은 seed 1·3,
all은 seed 3; 반가산기: all만 seed 11). 성공 1–2개의 차이로 우열을 정할 수 없다.

읽기:

- **유일하게 일관된 신호는 C18(L=4)의 비용이다.** CNF가 2.5–4배 커지고(XOR 112k → 438k 절)
  가장 어려운 UNSAT(XOR 예산 6)에서 18% 느리다. 학습절 수는 거의 같다(+3%).
- C12·C17은 어려운 UNSAT에서 시간·학습절이 ±2% 안이다. 이 문제의 증명은 이 절들이 다루는
  국소 모티프에서 막히지 않는다.
- 작은 SAT 인스턴스(NOR, AND, OR)의 큰 배율(0.19–11×)은 ms 단위의 첫 해 탐색이 분기 순서에
  따라 크게 흔들리는 것이다. 같은 c12가 AND에서 8.7배 느리고 OR에서 5배 빠르다. 속도 향상의
  근거로 쓰지 않는다.

### 4.2 배치기 8-worker A/B (첫 검증 배치까지)

조건: `PRUNE_BENCH_MODE=place`. 실제 `ExactLocalPlacer::place`(포트폴리오 8 worker, loop nogood,
시뮬레이터 검증 포함), 제한 15초, `optimize` 끔, 시드 1, 2, 3, 11, 23. 2026-12-05 18:18–18:29 실행.
상위 세션의 테스트 창(18:17:27–18:18:18)과 겹친 첫 실행은 버렸다. 이 실행 동안에도 다른 세션들의
작업으로 부하 평균이 약 12–13이었다. 원자료:
[place.json](../tools/pruning_lab/proven_pruning_results/place.json).

| 인스턴스 | off | c12 | c17 | c18_4 | all |
|---|---|---|---|---|---|
| inverter 1×3×2 중앙값 | 4ms | ratio 0.95 | 0.93 | 0.96 | 0.99 |
| NOR 1×4×2 중앙값 | 8ms | 1.00 | 0.99 | 1.06 | 1.08 |
| AND 2×4×3 중앙값 | 42ms | 1.13 | 0.94 | 1.73 | 3.29 |
| OR 2×4×3 중앙값 | 29ms | 0.99 | 1.01 | 1.99 | 1.85 |
| XOR 2×6×4 성공 (PAR2 s) | 1/5 (25.9) | 2/5 (20.9) | 3/5 (18.1) | 3/5 (15.2) | 0/5 (30.0) |
| 반가산기 2×7×5 성공 (PAR2 s) | 1/5 (26.9) | 2/5 (22.6) | 3/5 (17.1) | 1/5 (25.9) | 1/5 (26.3) |

작은 인스턴스의 ratio는 5시드 모두 끝난 쌍의 기하평균이다. C18은 grounding 뒤 순환 열거와
3배 큰 CNF 때문에 작은 인스턴스에서 1.7–2배 느리다.

C17만 두 큰 인스턴스에서 같은 방향이었으므로 새 시드 10개(4–10, 12–14)로 off/C17만 다시 쟀다
(18:29–18:38, 부하 평균 약 12; [place_c17_seeds.json](../tools/pruning_lab/proven_pruning_results/place_c17_seeds.json)).

| 인스턴스 | off | c17 |
|---|---|---|
| XOR 2×6×4 | 6/10, 중앙값 9.86s, PAR2 17.6s | 5/10, 중앙값 3.15s, PAR2 16.7s |
| 반가산기 2×7×5 | 0/10, PAR2 30.0s | 3/10, 중앙값 11.1s, PAR2 24.5s |

15시드 합계: XOR off 7/15, C17 8/15; 반가산기 off 1/15, C17 6/15. 반가산기 쪽은 같은 방향이 두 번
나왔지만 15초 제한에 걸린 실행이 대부분이고, 시드에 따라 성공이 흩어지며(off의 유일한 성공은
seed 2, C17은 seed 8, 9, 11, 12, 23) 기계 부하가 높았다. 6/15 대 1/15의 Fisher 정확 검정 양측
p ≈ 0.08로, 통계적으로 확정된 향상이라고 하지 않는다.

### 4.3 최적화 모드 (최소 블록 증명까지)

`PRUNE_BENCH_OPTIMIZE=1`, 제한 60초, 8 worker, 시드 5개, 18:38–18:39
([optimize.json](../tools/pruning_lab/proven_pruning_results/optimize.json)).
모든 실행이 끝났고 최소 블록 수는 모든 변형에서 같다(NOR 2, AND 7, OR 2).

| 인스턴스 | off 중앙값 | c12 | c17 | c18_4 | all |
|---|---|---|---|---|---|
| NOR 1×4×2 | 0.011s | 0.99 | 0.98 | 1.05 | 1.02 |
| AND 2×4×3 | 2.687s | 0.99 | 0.97 | 1.26 | 1.19 |
| OR 2×4×3 | 0.081s | 1.04 | 0.97 | 1.55 | 1.46 |

## 5. 결론과 기본값

- **기본값은 바꾸지 않는다.** 확실히 빠르고 정확성 테스트를 통과한 절은 없다.
- C12: 정확성 통과. 어려운 UNSAT·최적화 증명에서 ±4% 안, 첫 해 탐색은 잡음 수준. 효과 없음.
- C17: 정확성 통과. 최적화 증명 0.97배, 어려운 UNSAT 1.00배. 반가산기 첫 해 성공률이 off보다
  높은 경향(15시드 6 대 1)이 있으나 확정하지 못했다. 다음 후보로 부하 없는 기계에서 더 긴 제한
  시간과 더 많은 시드로 다시 잴 가치가 있다. 그 전에는 끈 채로 둔다.
- C18(L=4): 정확성 통과. CNF가 2.5–4배 커지고 UNSAT·최적화·작은 인스턴스 모두에서 느리다
  (1.2–2배). XOR 첫 해 3/5는 off 1/5보다 많지만 `all`은 0/5여서 일관되지 않다. 부정적 결과.
  순환 수를 줄이려면 절을 미리 열거하지 말고 탐색 중 위반 순환만 더하는 lazy 방식이 필요하다.
- C13은 이 모델에서 공집합이라 효과를 낼 수 없다(1절). Lean 쪽 다음 정리로 중간 칸이 둘 이상인
  Feeds 경로(토치→가루→가루→받침)를 다루는 C13의 경로 일반형이 의미가 있다. 지금 그 고리는
  Contrib가 선택된 경우에만 C18이 잡는다.
- 경험칙(이전 기록과 같음): 해를 보존하는 절도 CNF를 키우고 분기 순서를 바꿔 느려질 수 있다.
  이미 UP로 유도되는 절(C02, C19–C22)은 넣지 않았고, 넣은 세 계열도 대우 방향 전파만 새로 준다.

## 6. 재현

```sh
# 정확성 (AllSAT 사영 비교, 최적 비용)
cargo test --release --lib proven_pruning
# CNF 단일 스레드 A/B (4.1)
PRUNE_BENCH_LABEL=cnf PRUNE_BENCH_SECONDS=30 PRUNE_BENCH_MODE=cnf \
  cargo test --release --lib benchmark_proven_pruning -- --ignored --nocapture
# 배치기 8-worker A/B (4.2)
PRUNE_BENCH_LABEL=place PRUNE_BENCH_MODE=place PRUNE_BENCH_CASES=inverter,nor,and,or,xor,half_adder \
  cargo test --release --lib benchmark_proven_pruning -- --ignored --nocapture
PRUNE_BENCH_LABEL=place-c17 PRUNE_BENCH_MODE=place PRUNE_BENCH_CASES=xor,half_adder \
  PRUNE_BENCH_VARIANTS=c17 PRUNE_BENCH_SEEDS=4,5,6,7,8,9,10,12,13,14 \
  cargo test --release --lib benchmark_proven_pruning -- --ignored --nocapture
# 최적화 모드 (4.3)
PRUNE_BENCH_LABEL=optimize PRUNE_BENCH_MODE=place PRUNE_BENCH_OPTIMIZE=1 PRUNE_BENCH_SECONDS=60 \
  PRUNE_BENCH_CASES=nor,and,or cargo test --release --lib benchmark_proven_pruning -- --ignored --nocapture
# 요약
python3 tools/pruning_lab/summarize_proven_pruning.py target/proven-pruning/cnf/results.json
```

벤치마크는 한 번에 하나만 돌린다. 코드에서 켜려면
`config.tuning.proven_pruning = ProvenPruning { rank_two_cycles: true, ..Default::default() }`.

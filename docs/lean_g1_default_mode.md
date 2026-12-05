# 기본 모드(timing 끔)의 조합 회로 G1

`docs/lean_g1_sa.md` 4.1절은 기본 모드에서 Φ ⇏ `Staged`임을 리피터 고리로 보였다. 이 문서는
(1) 그 고리가 실제 Exact placer에서 해로 나오는지, 무엇이 걸러내는지 Rust로 확인하고,
(2) 해결책을 비교해 하나를 Rust(플래그 뒤)와 Lean으로 구현·증명하고,
(3) 기본 모드 G1의 최종 진술과 남은 가설을 적는다.

| 파일 | 내용 |
|---|---|
| `src/transform/place_and_route/local_placer/exact/default_mode_ring.rs` | 고리 세계를 고정 칸으로 넣은 회귀 테스트, 설정별 조사, Φ 해 전수 조사, 배치기 A/B 벤치마크 |
| `src/transform/place_and_route/local_placer/exact/gate_cycles.rs` | 구조적 게이트 고리 검사(`ExactTuning::gate_cycle_check`, 2026-12-05부터 기본값 켬)와 단계 인증서 |
| `formal/RedstoneFormal/DefaultMode.lean` | `GateAcyclic`, `g1_default`, `timing_iff_gateAcyclic`, `ring_founded_not_unique` |

## 1. 실제 위험 확인

### 1.1 실험

모든 칸을 `fixed_cells`로 고정한 세계 세 개를 `out = OR(a)`(버퍼) 넷리스트로 `place`에 넣었다
(`default_mode_ring.rs`, z가 위).

- **latch@out**: 레버 `a`가 블록 B에 붙고, B → 리피터 → 블록 C, C 위의 가루가 y = 1 줄을 돌아
  B 위 가루로 온다(가루는 아래 블록을 약하게 켬). 출력은 고리 끝(B 위 가루)에서 관측.
- **latch hidden**: 같은 세계, 출력은 고리 밖(레버 옆 가루)에서 관측.
- **repeater ring**: `PhiExamples.lean`의 고리 그대로(리피터 넷, 블록 넷, 레버 → B)에 레버 옆 출력 가루.

세 세계 모두 레버가 한 번 켜지면 꺼져도 고리가 계속 켜져 있다(래치). 즉 레버 off에서 정착 상태가 둘이다.

결과(`cargo test --release --lib default_mode_ring_survey -- --ignored --nocapture`, 각 실행 0.1초 이내):

| 설정 | latch@out | latch hidden | repeater ring |
|---|---|---|---|
| 기본(rank/stage 24, 박스 대칭 제거) | CNF 해 1 → **시뮬레이터 거절** `output out wrong after transition 1->0` | **Placed** | **Placed** |
| 대칭 제거 끔 | 시뮬레이터 거절 | Placed | Placed |
| `require_useful` | 시뮬레이터 거절 | Placed | Infeasible(R4가 기여 없음) |
| lazy(rank = stage = 0) | 시뮬레이터 거절 | Placed | Placed |
| `timing` | Infeasible(CNF) | Infeasible | Infeasible |
| `gate_cycle_check`(새 플래그) | 고리 절 1개 → Infeasible | 고리 절 1개 → Infeasible | 고리 절 1개 → Infeasible |

모든 기본 계열 행에서 lazy 절(loop formula, feedback cut)은 0개였다.

### 1.2 무엇이 걸러내고 무엇이 못 거르는가

- **Φ(CNF)**: 기본 모드에서 세 고리를 모두 허용한다. Lean 반례(`ring_eager`)가 실제 grounding에서도 해다.
- **lazy 절**(`acyclic.rs`): 막지 못한다. unfounded set 검사는 Φ가 켰다고 한 칸이 원천에서 닿는지만
  본다. Φ의 배정은 레버가 꺼지면 고리 전체가 꺼짐이라 정당화할 것이 없고, 켜지면 B를 거쳐 정당하다.
  feedback cut은 토치 받침을 지나는 고리만 다룬다. Lean으로도 고리의 Φ 전력이 두 경우 모두
  Founded임을 증명했다(`ring_founded`, 3.3절).
- **박스 대칭 제거**: 고정 칸 인스턴스에서 영향 없음(미러가 고정 칸과 충돌하지 않음). 일반 탐색에서
  고리를 고르는지 여부와는 무관한 장치다.
- **`require_useful`**: 고리를 닫는 마지막 원소가 다른 것에 기여하지 않을 때만 막는다(repeater ring).
  닫는 원소가 출력이거나 다른 정당한 기여가 있으면 통과한다(latch hidden).
- **사후 시뮬레이션**(`verify.rs`): 경우별 라벨 검사는 매번 "모두 꺼진 정착 상태에서 시작"(`settle_case`)
  하므로 두 번째 정착 상태를 보지 못한다. 전이 검사는 모든 경우 쌍 `from → to`를 확인하지만,
  `from` 자체가 새로 정착한 상태에서 한 번 구동한 것이고 **출력만** 본다. 그래서
  - 고리 상태가 한 번의 전이로 출력에 드러나면 잡는다(latch@out의 `1 -> 0`).
  - 출력에 드러나지 않는 고리는 통과한다(latch hidden, repeater ring이 Placed).
  - 두 번 이상의 전이를 거쳐야 드러나는 래치는 검사 범위 밖이다. 예: 입력 하나 `a`, 래치 R1을 `a`가
    켜고, 래치 R2를 `R1 ∧ ¬a`가 켜고, 출력이 `a ∧ ¬R2`이면 `1→0` 전이에서 R2가 켜지지만 그때 출력(`a = 0`)은
    맞고, 틀린 출력은 `1→0→1`에서만 나온다. 단일 전이 검사는 이 열을 보지 않는다. 이런 배치를 Exact가
    실제로 낸 것은 관측하지 않았고 Rust 세계로 만들어 확인하지도 않았다(필요한 토치 수가 많다).

### 1.3 판단

- **G1(모든 게이트·가루의 유일성)에는 실제 구멍이다.** 기본 설정의 Exact가 두 정착 상태를 가진 세계를
  검증 통과로 내놓는다(latch hidden, repeater ring). 이 세계에서 `g1_combinational`의 S-b는 거짓이다.
- **출력 soundness**: 관측한 두 사례는 출력이 고리와 무관해 입출력 동작은 맞다. 출력에 영향을 주는
  고리는 한 번의 전이로 드러나는 한 시뮬레이터가 잡는다. 여러 전이를 거쳐야 드러나는 래치는 Φ도
  검사도 막지 않으므로 잠재적 구멍이다(관측하지 않음).
- Φ 해 공간에서의 빈도(2절 전수 조사): 작은 상자에서 기본 모드 Φ 해의 0.06–0.08%가 구조적 게이트
  고리를 가진다. 모두 최소 블록 수보다 큰 배치다(최소 3·3·4블록, 고리가 있는 가장 작은 해는 9·9·12블록).

## 2. 해결책 비교

| 길 | 내용 | 결과 |
|---|---|---|
| (a) 더 약한 가설 | Founded/region cut 등 Φ 배정에 대한 조건으로 유일성 | **불가.** 두 번째 정착 상태는 Φ의 배정이 아니므로 Φ 배정에 대한 조건으로는 배제할 수 없다. 고리는 모든 경우 Founded인데 정착 상태가 둘이다(`ring_founded_not_unique`). 필요한 것은 세계의 구조 조건이다 |
| (b) Φ에 제한 절 | 모든 `Feeds`에 단계 순서 = 이미 있는 `timing` 규칙 | 정리 `timing_iff_gateAcyclic`: timing이 잃는 해는 정확히 구조적 게이트 고리가 있는 해(와 게이트 깊이가 `stage_levels`를 넘는 해). 전수 조사로 확인 |
| (c) Rust 검사 + Lean 의미 | `gate_cycle_check`: 해마다 `Feeds`·토치 받침 그래프에서 엄격 간선이 있는 강연결 성분을 찾아 그 고리를 금지하는 절을 추가. 통과하면 단계 함수(인증서)를 계산 | Lean `GateAcyclic`, `gateAcyclicCheck`, `g1_default`, `g1_default_of_check`. 구현·측정함 |

(b)와 (c)는 같은 해 집합을 남긴다(단계 상한 제외). 차이는 비용이다. `timing`은 모든 관계에 순서 절을
grounding하고 `canonical_source_ranks` 대칭 제거를 끈다(`exact_placer.rsdsl`, `if canonical_source_ranks
and not timing`). `gate_cycle_check`는 CNF를 바꾸지 않고 해가 나올 때만 선형 시간 검사를 한다.

### 2.1 Φ 해 전수 조사 (잃는 해)

`default_mode_gate_cycle_census`: 기본 설정 CNF의 해를 `Kind` 사영으로 모두 열거하고(lazy 절·시뮬레이터
전), 각 해의 `Feeds`·토치 받침 그래프에 엄격 간선 고리가 있는지 `gate_cycles::stages`로 판정했다.
같은 상자를 `timing`으로도 열거했다.

| 인스턴스 | 기본 Φ 해 | 게이트 고리 | timing Φ 해 | 최소 블록(전체 / 고리 없음) | 고리 있는 최소 블록 |
|---|---:|---:|---:|---|---:|
| inverter 1×3×2 | 91 | 0 | 91 | 3 / 3 | — |
| NOR 1×4×2 | 100 | 0 | 100 | 4 / 4 | — |
| OR 1×4×2 | 64 | 0 | 64 | 4 / 4 | — |
| buffer 2×3×2 | 67393 | 42 | 67351 | 3 / 3 | 9 |
| inverter 2×3×2 | 47904 | 33 | 47871 | 3 / 3 | 9 |
| OR 2×4×2 | 478104 | 384 | 477720 | 4 / 4 | 12 |

세 인스턴스 모두 **timing 해 수 = 기본 해 수 − 게이트 고리 해 수**이고, timing 해에는 게이트 고리가
없다. `timing_iff_gateAcyclic`이 예측하는 그대로다(상자가 작아 단계 상한 24에 걸리지 않음).
제한은 최소 블록 수를 바꾸지 않았다.

### 2.2 배치기 A/B

조건: `benchmark_gate_cycle_check`, 실제 `place`(8 worker 포트폴리오, lazy 절·시뮬레이터 포함), 첫 검증 배치까지,
제한 15초, 시드 1, 2, 3, 11, 23, 변형 순서는 시드마다 교대. 2026-12-05 19:33–19:40, 다른 세션 작업으로
부하 평균 약 8–12. ratio는 두 설정이 모두 끝난 시드의 시간 비 기하평균(off 대비).
원자료: [place.json](../tools/pruning_lab/gate_cycle_results/place.json).

| 인스턴스 | off | `gate_cycle_check` | `timing` |
|---|---|---|---|
| inverter 1×3×2 | 5/5, 3ms, 블록 4 | 5/5, ratio 0.92, 고리 절 0 | 5/5, ratio 0.97 |
| NOR 1×4×2 | 5/5, 8ms, 블록 3 | 5/5, ratio 0.98, 고리 절 0 | 5/5, ratio 1.04 |
| AND 2×4×3 | 5/5, 43ms, 블록 7 | 5/5, ratio 1.03, 블록 7, 고리 절 0 | 5/5, ratio 1.03, **블록 17** |
| OR 2×4×3 | 5/5, 29ms, 블록 3 | 5/5, ratio 1.06, 고리 절 0 | 5/5, ratio 1.15, 블록 3·3·3·3·21 |
| XOR 2×6×4 | 1/5, PAR2 26.2s | 1/5, PAR2 26.0s(같은 시드, 같은 블록 41) | 2/5, PAR2 22.4s |
| 반가산기 2×7×5 | 1/5, PAR2 26.8s | 1/5, PAR2 26.8s(같은 시드, 같은 블록 61) | 1/5, PAR2 25.9s |

(inverter의 gate_cycle_check 한 시드는 블록 2를 냈다. 절이 0개라 CNF가 같으므로 포트폴리오 경쟁의 차이다.)

읽기:

- `gate_cycle_check`는 30개 실행 모두에서 **고리 절 0개**였다. 첫 해에 게이트 고리가 나온 적이 없어서
  탐색 경로가 off와 같고, 시간 차이(0.92–1.06)는 잡음이다. 비용은 해마다 한 번의 그래프 검사뿐이다.
- `timing`은 첫 해의 품질을 떨어뜨린다(AND 7 → 17블록, OR 한 시드 21블록). 큰 인스턴스의 성공률 차이
  (XOR 2/5 대 1/5)는 시드 하나 차이라 결론 내리지 않는다.

최적화 모드(`GATE_BENCH_OPTIMIZE=1`, 최소 블록 증명까지, 제한 60초, 8 worker, 같은 시드 5개, 19:40–19:42,
부하 평균 약 10–13; [optimize.json](../tools/pruning_lab/gate_cycle_results/optimize.json)). 모든 실행이 최적성을
증명했고 최소 블록 수는 세 변형이 같다.

| 인스턴스 | 최소 블록 | off 중앙값 | `gate_cycle_check` ratio | `timing` ratio |
|---|---:|---:|---:|---:|
| inverter 1×3×2 | 2 | 0.003s | 0.89 | 0.97 |
| NOR 1×4×2 | 2 | 0.011s | 1.00 | 1.03 |
| AND 2×4×3 | 7 | 2.885s | 0.95 | 0.87 |
| OR 2×4×3 | 2 | 0.078s | 1.02 | 1.04 |

최적화 중에 나온 모든 개선 해에서도 고리 절은 0개였다. 측정한 범위에서 두 제한 모두 최소 블록 수를
바꾸지 않았고 `gate_cycle_check`의 비용은 측정 잡음 안이다.

처음 PR(#84)에서는 기본값을 바꾸지 않았다. 측정이 작고(시드 5개, 작은 상자) 부하가 높았기 때문이다.
그 뒤 사용자 결정으로 **기본값을 켰다**(2026-12-05). 근거는 위 측정에서 속도·품질 손실이 보이지 않았고,
잃는 해가 정확히 게이트 고리 해이며(`timing_iff_gateAcyclic`), 켜면 기본 모드 G1이 성립한다는 것이다.
더 큰 인스턴스(디코더·ALU 경로)에서 고리 절이 실제로 생길 때의 비용은 아직 측정하지 않았다. 문제가 보이면
`ExactTuning { gate_cycle_check: false, .. }`로 끌 수 있다. 1절의 조사 테스트는 검사를 명시적으로 끈 배치기를
기록하고, `default_tuning_rejects_hidden_rings`가 기본 설정에서 두 고리가 거절되는지 고정한다.

## 3. Lean 정리 (`DefaultMode.lean`)

### 3.1 정의

```text
GateAcyclic w stage ≔ FeedsStaged w stage ∧ TorchStaged w stage
gateAcyclicCheck w cells stage ≔ stagedCheck w cells stage && torchStagedCheck w cells stage
```

`FeedsStaged`(모든 present `Feeds`에서 단계가 줄지 않고 리피터 sink에서는 엄격히 증가)와
`TorchStaged`(토치 받침 < 토치)는 `PhiStaged.lean`의 정의 그대로다. `GateAcyclic`은 decode한 세계만의
성질이고, Rust `gate_cycles.rs`가 검사하는 조건과 같다: 단계 함수가 있다 ⇔ 엄격 간선이 같은 강연결
성분 안에 없다(Rust는 이 판정으로 절을 만들고, 통과하면 longest-path로 단계 함수를 계산한다).
Lean 쪽은 그 단계 함수를 받는 검사기로 연결한다(`gateAcyclic_of_check`). Rust 코드 자체는 증명하지 않았다.

### 3.2 기본 모드 G1

- `g1_default`: `FiniteWorld ∧ Support ∧ ModeOK m ∧ EagerPhi m cfg …(given 없음) ∧ Reach15 ∧ GateAcyclic w stage`
  이면 모든 경우 `q`에서 (1) decode 상태가 Settled, (2) 모든 Settled 상태가 그것과 게이트·가루 전부 일치,
  (3) 단계 상한 `S`(위의 `stage`), 지연 상한 `D`이면 모든 S1 run이 tick `(S+1)(D+1)`부터 그것과 일치.
  `cfg`는 아무것이나(rank/stage 켜짐·꺼짐 모두). `TimingRules`가 필요 없다.
- `g1_default_of_check`: 같은 결론의 (1)(2)를 `gateAcyclicCheck w cells stage = true`로.
- `staged_of_gateAcyclic`: `GateAcyclic` ⇒ 모든 입력에서 `Staged`.

### 3.3 timing이 잃는 것, Founded로는 부족함

- `gateAcyclic_of_timing`: `TimingRules`와 토치 단계 규칙이면 해의 `Stage`가 `GateAcyclic` 증인.
- `timing_of_gateAcyclic`: 기본 모드 eager 해와 `stage_levels` 이하의 `GateAcyclic` 단계 함수가 있으면
  `Stage`만 그 함수로 바꾼 것이 여전히 eager 해이고 `TimingRules`도 만족한다.
- `timing_iff_gateAcyclic`(`StageOn`): "`Stage`만 바꿔 timing 해로 만들 수 있다" ⇔ "`stage_levels` 이하의
  `GateAcyclic` 단계 함수가 있다". 즉 (b)가 잃는 해는 구조적 게이트 고리를 가진 해와 게이트 깊이가
  `stage_levels`를 넘는 해뿐이다. Rust timing 모드의 다른 차이(`canonical_source_ranks`를 끔, 출력 지연
  규칙 `output_delay`)는 이 정리 밖이다.
- `ring_not_gateAcyclic`: 고리 세계에는 `GateAcyclic` 단계 함수가 없다.
- `ring_founded`, `ring_founded_not_unique`: 고리의 Φ 전력은 두 경우 모두 relay graph에서 Founded이고
  (`eager_founded` 적용), 레버 off에서 decode 상태와 `ringOn`이 모두 Settled이며 R1에서 다르다.
- `inv_gateAcyclic`: 인버터의 timing 단계가 `GateAcyclic` 증인.

공리 가드 11개를 `Audit.lean`에 더했다(`propext`, `Quot.sound`, `Classical.choice` 외 없음, `sorry`·`native_decide` 없음).
기존 정의와 정리는 바꾸지 않았다.

## 4. 최종 진술과 남은 가설

기본 모드에서 조합 회로 G1은 **`GateAcyclic`을 가설로 둘 때** 성립한다(`g1_default`). 이 가설은
Φ에서 나오지 않으며(반례 `ring_eager` + `ring_not_gateAcyclic`), 다음 중 하나로 채운다.

1. `timing = true`: Φ가 직접 준다(`g1_of_eager`, `gateAcyclic_of_timing`).
2. `ExactTuning::gate_cycle_check = true`: Rust가 출력 전에 검사하고 단계 함수를 계산한다. Lean은
   `gateAcyclicCheck`로 그 인증서를 받는다(`g1_default_of_check`). Rust 검사기와 Lean 검사기의 일치는
   증명이 아니라 같은 정의를 옮긴 것이다(신뢰 기반).
3. 둘 다 끈 설정(2026-12-05 이전의 기본값): G1의 S-b는 보장되지 않는다(1절의 Placed 사례). 출력은 단일 전이
   시뮬레이션 검사만 받는다. 지금 기본값은 2번이다.

나머지 가설은 `docs/lean_g1_sa.md` 6절과 같다: `FiniteWorld`, `Support`, `ModeOK`(graph_mask_power 제외),
case rank 없는 coverage 형태(`EagerPhi`), `given` 칸 없음, `Reach15`, 모든 경우 검사, `Physics.lean` v0.
`gate_cycle_check`는 순차 넷리스트(state cut이 있는 경우)에는 적용하지 않는다(래치 고리는 의도된 것).

기본값은 바꾸지 않았다(2.2절).

## 5. 재현

```bash
cargo test --release --lib default_mode_ring
cargo test --release --lib gate_cycles
cargo test --release --lib default_mode_ring_survey -- --ignored --nocapture
cargo test --release --lib default_mode_gate_cycle_census -- --ignored --nocapture
cargo test --release --lib benchmark_gate_cycle_check -- --ignored --nocapture
cd formal && ~/.elan/bin/lake build
```

벤치마크 환경 변수: `GATE_BENCH_SEEDS`, `GATE_BENCH_SECONDS`, `GATE_BENCH_WORKERS`, `GATE_BENCH_OPTIMIZE`,
`GATE_BENCH_CASES`, `GATE_BENCH_LABEL`(결과는 `target/gate-cycle/<label>/results.json`).

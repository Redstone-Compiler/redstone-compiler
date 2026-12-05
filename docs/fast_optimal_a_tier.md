# A 등급 1초 최적 증명 (fast-optimal 트랙 N1)

목표: A 등급 인스턴스(인버터 1x3x2, NOR 1x4x2·2x5x3, OR·AND·NAND 2x4x3)의 최적을 이 머신(16코어 Mac)에서
`optimize`로 **1초 안에 증명**한다. `workers = 1`과 `workers = 8`을 둘 다 잰다.

결과: 프리셋 `ExactPlacerConfig::apply_fast_optimal()`이 A 등급 6개 인스턴스 모두를 시드 3개,
workers 1·8에서 **0.43 s 이하**로 최적 증명한다(3절). 여섯 개 모두 해의 비용이 Lean으로 증명한 정적
하한과 같아서, 최적성은 UNSAT이 아니라 **Lean 정리**에 기대고 상자·핀·Φ와 무관하다.

## 0. "최적"의 기준

- **물리 최적(staged)**: 하한이 Lean 정리 `block_bound_support`(1절)이고 해의 비용이 그 하한과 같다.
  상자·핀·Φ와 무관하게, 정리의 가정(1.3절)을 만족하는 **모든 staged S0 배치** 가운데 최소다.
  해 자체는 Exact가 낸 배치이고 시뮬레이터 검증을 거친다(정리는 하한만 준다).
- **Φ 최적(상자, 핀, 모드)**: 하한이 SAT UNSAT(CaDiCaL을 신뢰)이다. 그 상자·자유 핀·그 Φ 모드 안에서만 최소다.

이 문서의 A 등급 결과는 모두 첫째다. 기본 Φ의 NAND(9)는 둘째로만 말할 수 있다(4절).

## 1. 정리: 출력 선의 받침 블록 (`formal/RedstoneFormal/Domain/SupportBound.lean`)

`blockBound n fs = n + N + max 1 N + w`(`BlockBound.lean`)는 레버, 토치, 토치 받침 블록, 선 하나를 센다.
선(가루)의 받침 블록은 세지 않았다. NAND의 하한 7과 물리 최적 8의 차이가 정확히 이 블록이었다
(`block_lower_bound.md` 3.1).

### 1.1 조건과 하한

```lean
def suppOk (n S f : Nat) : Bool :=
  !S.testBit f && (members n S).all (fun m => f &&& m != 0) &&
    !((0 :: members n S).any fun h => (cloOf n (inputMasks n ++ [h])).testBit f)

def supportForced (n : Nat) (fs : List Nat) (N : Nat) : Bool :=
  decide (1 ≤ N) && (lvl n N).all fun S =>
    !(fs.all fun f => (closure n S).testBit f) || fs.any (suppOk n S)

def blockBoundSupp (n : Nat) (fs : List Nat) (fuel : Nat) : Nat :=
  blockBound n fs fuel + (if supportForced n fs (minGatesUpTo n fs 0 fuel) then 1 else 0)
```

N ≥ 1이고, 출력을 덮는 **모든** N개 토치 함수 집합 S에 대해 어떤 출력 f가

1. S의 원소가 아니고(출력 칸은 토치가 아니다 → 가루나 리피터),
2. S의 모든 원소와 겹치고(`f &&& m ≠ 0`),
3. 입력들과 S의 원소 하나 이하의 OR이 아니면

하한에 1을 더한다.

### 1.2 증명 (`block_bound_support`)

토치 함수가 d > N개면 이미 `n + 2d ≥ n + 2N + 2`개 블록이다. d = N이면 실제 토치 함수 집합이 덮는
집합 S이고, 조건의 출력 f를 보는 칸 o를 잡는다(조건 1 때문에 o는 토치가 아니다).

- **o가 가루**: 받침 s = o 아래 칸은 고체다(`DustOnSolid`). s가 어떤 대표 토치 r의 받침이라면, 조건 2의 경우
  x(f x와 r x가 둘 다 참)에서 가루 레벨이 양수이고, 가루는 아래 블록을 약전원하므로(`dustPowered`)
  s가 켜지고 r은 꺼진다(`torch_unlit_of_support_powered`). 모순. 그러므로 s는 새 블록이다: `n + N + N + 2`.
- **o가 리피터**: 다른 가루·리피터가 있으면 그것이 둘째 선이다: `n + N + N + 2`. 없으면(`lone_repeater`)
  리피터 뒤 칸은 공기, 레버, 토치, 또는 고체다. 가루가 없고 유일한 리피터 o는 그 블록을 바라보지 않으므로
  (`step4_step4_ne`), 그 블록은 바로 아래 토치와 붙은 레버로만 켜진다. 그러면 f는 입력과 토치 함수 하나
  이하의 OR이라 조건 1·3에 모순이다.

`block_bound_support_staged`는 `TorchOrdered` 대신 `Staged`를 받는다. `nand2_needs_eight_blocks`가 NAND 인스턴스다.

### 1.3 가정과 공리

`block_bound_sound`의 가정(유한 세계, staged/`TorchOrdered`, 입력마다 레버 하나 = 세계의 스위치 전부,
토치·레버가 고체에 붙음, 출력은 함수 전체를 가루·리피터·토치에서 관측)에 **`DustOnSolid`**(가루 아래 칸은
고체) 하나를 더한다. Exact 내장 모델의 규칙 "가루·리피터·바닥 토치는 아래 칸이 블록이어야 함"이 이것을 보장한다.
`sorry`·`native_decide` 없음. `Audit.lean`의 "Output wire support block" 절이 공리를 고정한다:
정리는 `propext`, `Classical.choice`, `Quot.sound`, 커널 계산 값(`blockBoundSupp_nand2`, `blockBoundSupp_table2`)은 `propext`만.

기존 `block_bound_sound`, `blockBound_*` 정리는 이름·진술 그대로 두었다(더 약한 하한으로 남는다).

### 1.4 값

| 함수 | `blockBound` | `blockBoundSupp` |
|---|---|---|
| 1입력 4함수 | 3 | 3 |
| NAND2 | 7 | **8** |
| 다른 2입력 15함수 | 그대로 | 그대로 (`blockBoundSupp_table2`) |
| 반가산기 | 11 | 11 |

2입력 표: `[4, 4, 6, 4, 6, 4, 9, 8, 9, 11, 4, 5, 4, 5, 4, 4]`. Rust `block_bound.rs`(`BlockBound::support`)가
같은 조건을 계산하고 `matches_lean_tables` 테스트가 같은 표를 확인한다. NAND의 8은 `block_lower_bound.md` 3.1의
8블록 배치가 만족하므로 물리 최적이다.

## 2. 바닥 규칙 분리 (`ExactTuning::static_block_floor`)

`static_block_bound`는 (a) incumbent의 증명된 하한 시작값, (b) `max_blocks < 하한`이면 즉시 Infeasible,
(c) 모델 param `min_blocks`(기수 제약 바닥)를 한꺼번에 켰다. (c)만 `static_block_floor`(기본 참, 기존 동작
유지)로 떼었다. 끄면 (a)(b)만 남는다. 종료 조건은 같다(첫 해가 하한과 같으면 즉시 최적).

측정(3절 표 `sb` = 바닥 켬, `sbn` = 바닥 끔, 기본 Φ):

| 인스턴스 | w=1 sb | w=1 sbn | w=8 sb | w=8 sbn |
|---|---|---|---|---|
| NOR2 2x5x3 | 0.46–0.66 | **0.07** | 0.04 | 0.03 |
| OR2 2x4x3 | 0.35–0.36 | **0.06** | 0.03 | 0.03 |
| AND2 2x4x3 | 1.68–2.13 | **1.45** | 0.40–0.82 | 0.32–0.74 |
| NAND2 2x4x3 | 5.7–5.9 | 5.6–6.7 | 5.0–7.5 | 4.5–6.2 |

바닥을 빼면 작은 인스턴스의 workers=1 느려짐(0.11 → 0.36 s)이 사라지고 오히려 기준선보다 빠르다.
병합 Φ에서는 바닥이 NAND workers=1에 조금 도움이 된다(m+sb 0.45 vs m+sbn 0.64 s). 기본값은 바꾸지 않았다.

## 3. 측정

하니스: `src/transform/place_and_route/local_placer/exact/fast_opt_n1.rs`(`fast_opt_n1_bench`, ignored),
요약: `tools/fast_opt_n1/summarize.py`. 설정 이름은 `+`로 잇는다: `sb`, `sbn`, `m`(=`lazy_dust_merge`),
`dom`(`Dominance::all()`), `pp`(`ProvenPruning::all()`), `fast`(프리셋).

```bash
N1_CONFIGS=base,sb,sbn,m,m+sb,m+sbn,m+sbn+dom,m+sbn+pp,m+sbn+dom+pp,sbn+dom \
N1_SEEDS=1,2,3 N1_WORKERS=1,8 N1_SECONDS=20 \
cargo test --release --lib fast_opt_n1_bench -- --ignored --nocapture | grep '^N1' > target/n1/matrix.jsonl
python3 tools/fast_opt_n1/summarize.py target/n1/matrix.jsonl
```

모두 자유 핀(`ExactPlacerConfig::new(dim)`), `optimize`, 시간 제한 20 s. 시간은 최적 증명까지 벽시계 초.
모든 실행이 `optimal = true`였다.

### 3.1 설정 비교 (2026-12-06 00:54–00:59 KST, CPU 잠금 안, load average 8.7–17.3)

인버터·NOR2 1x4x2는 모든 설정에서 0.00–0.01 s라 생략한다. 칸은 시드 3개의 최댓값(s).

| 설정 | NOR2 2x5x3 w1/w8 | OR2 w1/w8 | AND2 w1/w8 | NAND2 w1/w8 | NAND 비용 | 최대 |
|---|---|---|---|---|---|---|
| base | 0.14 / 0.10 | 0.11 / 0.07 | 3.72 / 3.54 | 6.70 / 5.54 | 9 | 6.70 |
| sb | 0.66 / 0.04 | 0.36 / 0.03 | 2.13 / 0.82 | 5.90 / 7.52 | 9 | 7.52 |
| sbn | 0.07 / 0.03 | 0.06 / 0.03 | 1.45 / 0.74 | 6.71 / 6.24 | 9 | 6.71 |
| sbn+dom | 0.14 / 0.08 | 0.06 / 0.04 | 1.15 / 0.85 | 5.93 / 4.46 | 9 | 5.93 |
| m | 0.39 / 0.10 | 0.15 / 0.07 | 4.62 / 3.83 | 2.88 / 2.39 | 8 | 4.62 |
| m+sb | 0.46 / 0.03 | 0.05 / 0.03 | 0.94 / 0.15 | 0.46 / 0.32 | 8 | 0.94 |
| m+sbn | 0.19 / 0.03 | 0.10 / 0.03 | 0.66 / 0.19 | 0.65 / 0.17 | 8 | 0.66 |
| m+sbn+dom | 0.17 / 0.06 | 0.27 / 0.06 | 1.12 / 0.38 | 1.14 / 0.05 | 8 | 1.14 |
| **m+sbn+pp** | 0.15 / 0.08 | 0.16 / 0.07 | **0.37 / 0.38** | **0.44 / 0.31** | 8 | **0.44** |
| m+sbn+dom+pp | 0.86 / 0.14 | 0.09 / 0.07 | 1.04 / 0.07 | 1.85 / 0.36 | 8 | 1.85 |

관찰:

- **병합 Φ + 정적 하한이 핵심이다.** 기본 Φ의 NAND 최적은 9라서 하한 8과 틈이 있고, 9를 증명하려면 UNSAT
  (4.5–7.5 s)이 필요하다. 병합 Φ의 NAND 최적 8은 새 하한과 같아 첫 8블록 해에서 끝난다.
- **바닥 규칙을 빼는 것(sbn)이 작은 인스턴스를 빠르게 한다**(2절).
- **proven pruning(C12, C18; 병합 모드에서는 C17이 자동으로 꺼짐)은 AND·NAND workers=1을 약 1.5–2배 줄인다.**
- **T3 dominance는 이 설정에서 이득이 없다.** 일부 workers=8 칸은 빠르지만 workers=1이 느려진다.
  하한이 닫히면 남은 일은 하한과 같은 해를 찾는 것이고, 대칭 제거는 그 탐색을 줄이지 못한다.

### 3.2 프리셋 `fast` (2026-12-06 01:05:13–01:05:19 KST, CPU 잠금 안, load average 17.4–18.1)

`apply_fast_optimal()` = `m+sbn+pp` + `gate_cycle_check = true`(기본값).

| 인스턴스 | 상자 | 비용 = 하한 | w=1 (시드 1,2,3) | w=8 (시드 1,2,3) | 근거 |
|---|---|---|---|---|---|
| 인버터 | 1x3x2 | 3 | 0.01 0.00 0.00 | 0.00 0.00 0.00 | Lean `block_bound_support` (값 3) |
| NOR2 | 1x4x2 | 4 | 0.01 0.01 0.01 | 0.01 0.01 0.01 | 같음 (값 4) |
| NOR2 | 2x5x3 | 4 | 0.15 0.14 0.14 | 0.08 0.07 0.07 | 같음 (값 4) |
| OR2 | 2x4x3 | 4 | 0.16 0.16 0.16 | 0.07 0.06 0.07 | 같음 (값 4) |
| AND2 | 2x4x3 | 9 | 0.36 0.36 0.37 | 0.20 0.23 0.30 | 같음 (값 9, `and2_needs_nine_blocks`) |
| NAND2 | 2x4x3 | 8 | 0.43 0.43 0.43 | 0.19 0.20 0.30 | 같음 (값 8, `nand2_needs_eight_blocks`) |

모든 칸이 ≤ 0.43 s. 다른 세션 작업 때문에 load average가 17–26이었다.

### 3.3 B 등급 (한 번, workers=8, 시드 1, 60 s 제한)

측정: 2026-12-06 01:05:19–01:11:20 KST, CPU 잠금 안, load average 12.4–17.4. 상자는 하니스에 고정한 값이다
(XOR 2x6x4는 공통 목록, MUX 2x6x4·반가산기 3x6x4는 이 하니스가 정한 상자이고 "첫 해가 나오는 가장 작은 상자"인지는
확인하지 않았다).

| 인스턴스 | 상자 | base 비용 | fast 비용 | fast 하한 | 최적 증명 |
|---|---|---|---|---|---|
| XOR2 | 2x6x4 | 해 없음 | 21 | 9 | 아니오(60 s) |
| MUX | 2x6x4 | 25 | 20 | 12 | 아니오(60 s) |
| 반가산기 | 3x6x4 | 42 | 40 | 11 | 아니오(60 s) |

프리셋은 세 인스턴스 모두 기준선보다 싼 해를 찾았지만(XOR은 기준선이 해를 못 찾음) 어느 것도 최적을 증명하지
못했다. 하한(9/12/11)과 해(21/20/40) 사이 틈이 너무 크다.

## 4. 건전성과 최적성의 근거

프리셋의 "최적"이 기대는 것:

1. **해의 건전성(G1).** 병합 모드 G1은 `g1_merged`(`docs/lean_merged_dust_mode.md`): 가설은 `GateAcyclic`
   (= `gate_cycle_check`, 기본 켬이고 프리셋도 켬), lazy 루프 절(병합 모드에서 host가 항상 돌림), `Reach15`
   (가루 거리 15 이하; 정리 밖 가정), eager Φ, `given` 칸 없음. 그리고 모든 해는 Rust 시뮬레이터 검증을 거친다.
   proven pruning은 절을 더할 뿐이라 G1을 깨지 않는다.
2. **하한.** `block_bound_support`(Lean, 물리 S0). Rust `static_floor`는 정리의 가정이 맞는 경우(내장 모델,
   조합, carry·absent_inputs·관측·care 없음, 1 ≤ n ≤ 6)에만 켜진다. 해가 gate-acyclic이므로 정리 범위의
   staged 배치다. 남는 범위 밖: gate-cyclic(리피터 고리) 배치가 하한보다 쌀 수 있는지는 미해결이다.
3. **종료.** 해의 비용 = 하한이면 `Incumbent::closed()`가 즉시 최적을 보고한다. A 등급은 모두 이 경로다.
   비용 > 하한으로 끝나는 인스턴스(B 등급)는 마지막 UNSAT에 기대며, 그때 "최적"은 (상자, 핀, 병합 Φ +
   proven pruning) 상대다. proven pruning의 해 보존은 `docs/exact_proven_pruning_speed.md`의 Lean 판정
   (병합 모드에서 C12·C18만)에 기댄다.

기본값은 바꾸지 않았다. 병합 모드를 기본으로 하면 다른 테스트·고정 픽스처의 해가 바뀌고, B 등급 이상에서
이 설정이 나은지 증거가 없다. 프리셋은 opt-in이다.

## 5. 남은 것

- **기본 Φ의 NAND(9).** 물리 하한 8로는 원리상 닫을 수 없다(8블록 물리 해가 있다). Φ 상대 하한(가루 OR 금지를
  쓰는 정리)이 필요하다.
- **gate-cyclic 배치.** 하한이 리피터 고리 배치에도 맞는지 증명하지 않았다.
- **3입력 값의 Lean 계산.** `blockBoundSupp`도 2입력까지만 커널로 계산한다(`block_lower_bound.md` 5절).
- **B 등급.** 3.3절. XOR·MUX·반가산기는 하한과 해 사이 틈이 커서 UNSAT이 병목이다. 연결성/Steiner 하한
  (`block_lower_bound.md` 3.2)이나 여러 선을 세는 하한이 다음 후보다.

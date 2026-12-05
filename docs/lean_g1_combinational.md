# G1 조합 회로: S1 tick 의미론, S-b 유일성, S-c 수렴 (Lean, M4)

`docs/lean_exact_placer_verification.md` 4.4절의 G1 분해 중 S-b(유일성)와 S-c(수렴)를
조합 회로에 대해 Lean으로 증명한 기록이다. S-a(Φ ⇒ Settled)는 범위 밖이다.
모든 정리는 `lake build`의 공리 가드(`formal/RedstoneFormal/Audit.lean`)에 묶여 있고
`propext`, `Quot.sound`, `Classical.choice` 외의 공리, `sorry`, `native_decide`를 쓰지 않는다.

| 파일 | 내용 |
|---|---|
| `formal/RedstoneFormal/Tick.lean` | S1: 게이트, `gateTarget`, `DustSettled`, `TState`, `FireStep`/`FireSeq`, `Tick`, S0 ↔ S1 |
| `formal/RedstoneFormal/Uniqueness.lean` | 합동 lemma, 가루 레벨 유일성(유한 세계), `Staged`, S-b |
| `formal/RedstoneFormal/Convergence.lean` | run, stage 귀납, S-c(리피터 지연 포함), S-b+S-c |
| `formal/RedstoneFormal/TickExamples.lean` | 인버터(Staged, 유일성, 수렴, 커널 검사한 구체 run), 래치·클럭 반례 |

`Physics.lean`의 기존 정의는 바꾸지 않았다. 새 정의는 모두 위 네 파일에 있다.

## 1. S1 tick 의미론 (`Tick.lean`)

- **게이트**: 토치·리피터·레버(`isGate`). `gateTarget w input st p`는 게이트가 지금 가질
  값이고 `cellSettled`의 우변과 같다(토치 `!blockPowered(지지 블록)`, 리피터
  `repeaterInput`, 레버 `input p`). 게이트가 아닌 칸은 자기 값을 유지한다.
- **가루·블록 0rt**: tick 경계 상태와 두 발화 사이의 모든 상태는 `DustSettled`
  (모든 가루가 `dustTarget`)다. 블록 전원은 상태가 아니라 lit/level에서 계산되므로
  자동으로 0rt다.
- **`FireStep w input p a b`**: 게이트 `p`가 상태 `a`에서 현재 target을 취하고 다른
  출력은 그대로, 그 뒤 가루는 *어떤* 가루 정착 상태로 간다(관계; 정착 상태의
  유일성을 가정하지 않는다). 가루가 아닌 칸의 level은 유지.
- **예약**: `TState = (st, pend)`, `pend p = some k`는 k tick 뒤에 실행될 갱신.
  `gateDelay`는 토치·레버 1, 리피터 `max 1 (rep p)`(`rep`은 리피터 지연 설정).
- **`Tick s s'`**: 카운터가 1 이하인 갱신(`isDue`)을 **임의의 순서**(`order`, 중복 없음,
  정확히 due 집합)로 하나씩 발화한다. 각 발화는 앞선 발화의 결과를 읽는다(Minecraft의
  scheduled tick이 실행 시점에 입력을 다시 읽는 것과 같다). 그다음 `nextPend`:
  2 이상 카운터는 1 감소, 나머지(발화했거나 예약 없음)는 발화 후 상태에서 불안정하면
  `gateDelay`로 다시 예약, 안정하면 비운다.
- 모든 정리는 `Tick`의 모든 순서에 대해 성립한다(순서를 ∃로 받은 뒤 임의로 쓴다).

모델에서 뺀 것(명시): 토치 burnout, 리피터 잠금, **리피터 펄스 연장**(Minecraft
리피터는 켜지기 시작하면 입력이 꺼져도 펄스를 끝까지 낸다; 여기서는 발화한
리피터가 토치처럼 입력을 다시 읽는다), 예약 판정은 tick 경계(모든 발화 뒤)에서 한다.
레버 입력은 1rt 게이트로 다룬다(입력을 바꾼 뒤 첫 tick에 예약, 다음 tick에 반영).

### S0 ↔ S1

| 정리 | 내용 |
|---|---|
| `settled_iff` | `Settled ↔ GatesStable ∧ DustSettled` |
| `tick_of_settled` | 정착 상태 + 예약 없음(`quiet`)은 자기 자신으로 tick한다 |
| `tick_from_settled` | 그리고 어떤 순서로도 다른 상태로 가지 않는다 |
| `settled_of_tick_self` | 가루 정착 상태가 `quiet`로 자기 자신에 tick하면 정착 상태 |
| `settled_iff_tick_fixed` | 가루 정착 상태에서 `Settled ↔ (Tick (quiet st) (quiet st) ∧ quiet st의 모든 Tick 후속이 quiet st)` |

예약이 남은 상태의 고정점(예: 카운터가 남아 있으면 tick마다 바뀐다)은 진술하지 않았다.

## 2. S-b 유일성 (`Uniqueness.lean`)

### 가설

- **`FiniteWorld w cells`**: 공기가 아닌 칸이 유한(`cells` 밖은 공기).
- **`Staged w input stage`**: 게이트마다 stage 번호가 있고, 가루 정착 상태에서 게이트의
  target은 stage가 *엄격히 낮은* 게이트의 출력에만 의존한다. "토치·리피터 stage 순서가
  비순환"의 의미론적 형태다. 레버의 target은 입력이라 상수이므로 어떤 stage여도 된다.
  입력은 레버뿐이다(v0 물리와 같다).

`Staged`는 의미론적 가설이다. Φ의 stage 변수·`Founded`(`Order.lean`, `RegionCut.lean`)에서
`Staged`를 유도하는 것은 기하 일치 lemma가 필요하며 S-a와 같은 일이다(5절).

### 정리

| 정리 | 가설 | 결론 |
|---|---|---|
| `strongPowered_congr` 등 합동 lemma | 게이트 출력 일치(`GateAgree`), 가루 레벨 일치(`DustAgree`) | `strongPowered`·`drivesDust`는 게이트 출력만, `dustPowered`는 가루 레벨만, `dustTarget`·`blockPowered`·`repeaterInput`·`gateTarget`(게이트에서)은 둘만 읽는다 |
| `dust_unique` | `FiniteWorld`, `GateAgree`, 둘 다 `DustSettled` | `DustAgree`: 게이트 출력이 같으면 가루 정착 레벨이 유일 |
| `settled_gates_unique` | `Staged`, 둘 다 `Settled` | `GateAgree` (유한성 불필요) |
| `settled_unique` (**S-b**) | `FiniteWorld`, `Staged`, 둘 다 `Settled` | `GateAgree ∧ DustAgree` |
| `not_staged_of_two_settled` | 게이트 출력이 다른 두 정착 상태 | 어떤 stage 함수도 `Staged`가 아니다 |

`dust_unique`의 증명은 최댓값 논증이다. 두 상태가 다른 가루 중 레벨이 가장 큰 칸은
구동되지 않으므로 레벨이 이웃 최대값 − 1이고, 그 이웃은 더 높은 레벨에서 두 상태가
같아야 해서 모순이다. 유한성은 최댓값이 있게 하려고 쓴다. 무한한 가루 직선에서는
레벨 `x ↦ max x 0` 같은 무한 증가 고정점이 0 고정점과 공존할 수 있다고 보지만
Lean으로 증명하지는 않았다.

## 3. S-c 수렴 (`Convergence.lean`)

**run**: `IsRun w input rep r := ∀ t, Tick (r t) (r (t+1))`. tick마다 순서가 달라도 된다.
시작 상태는 임의의 가루 정착 상태이며 예약 카운터가 지연 이하(`PendOK`)면 된다.
게이트 출력·가루 레벨·예약은 그 밖에 아무래도 좋다.

| 정리 | 가설 | 결론 |
|---|---|---|
| `converges` (**S-c**) | `Staged`, 모든 게이트 stage ≤ `S`, stage `j` 게이트의 `gateDelay + 1 ≤ cost j`, run, 시작이 `DustSettled ∧ PendOK` | `t ≥ cost 0 + … + cost S`이면 `Settled (r t).st` |
| `converges_uniform` | 위와 같고 모든 `gateDelay ≤ D` | `t ≥ (S+1)(D+1)`이면 정착. 리피터가 없으면 `D = 1`, 즉 `2(S+1)` tick |
| `converges_unique` (**S-b + S-c**) | 위 + `FiniteWorld`, 임의의 정착 상태 `st` | `t ≥ costSum`이면 `(r t).st`가 `st`와 모든 게이트 출력·가루 레벨에서 일치(유일 정착 상태에 도달하고 머무름) |

증명은 설계 문서의 stage 귀납이다. 보조 정리:

- `target_frozen`: stage `< k` 게이트가 기준 상태 `R`의 값으로 고정(`Frozen`)이면 stage
  `≤ k` 게이트의 target은 어느 가루 정착 상태에서나 `R`에서와 같다.
- `fireStep_frozen`, `fireSeq_frozen`, `tick_frozen`: 고정은 모든 발화·모든 순서에서 유지된다.
- `fireSeq_gate`, `tick_gate`: target이 `v`로 고정된 게이트는 발화하면 `v`, `v`이면 유지,
  발화 안 하면 그대로. 틀린 상태면 한 tick에 `v`가 되거나 카운터가 줄거나 새로 예약된다.
- `run_gate`: 기다림 측도(`wait`: 맞으면 0, 예약 `some j`면 `max j 1`, 없으면
  `gateDelay + 1`)가 tick마다 줄어 `gateDelay + 1` tick 안에 `v`에 닿고 머문다.
- `run_stage`: `costSum cost k` tick 뒤 stage `< k` 게이트가 모두 고정·안정.

시간 상한은 stage마다 그 stage 최대 지연 + 1의 합이다. 시작 상태가 "불안정 ⇒ 예약됨"을
만족하지 않을 수 있어 stage마다 1 tick을 더 잡는다. 리피터 지연은 `gateDelay`로 들어가
있으므로 리피터가 있는 회로도 이 정리 안에 있다(펄스 연장 제외 모델).
상한의 최적성(임계 경로 길이로 좁히기)은 증명하지 않았다.

**run의 존재(진행)는 증명하지 않았다.** `Tick`은 발화 뒤 가루 정착 상태의 존재와 due
집합이 유한 리스트임을 요구한다. 유한 세계에서 이것들이 항상 성립한다는 정리는 없다.
수렴 정리는 "모든 run에 대해"의 형태이고, 인버터에서는 run을 실제로 만들어 확인했다.

## 4. 구체 예와 반례 (`TickExamples.lean`)

### 인버터 (`Examples.lean`의 레버 → 블록 → 토치 → 가루 2칸)

| 정리 | 내용 |
|---|---|
| `inverter_gates` | 게이트는 레버와 토치뿐 |
| `inverter_torch_target` | 모든 상태에서 토치 target = `!lit lever` (기호 상태에 대한 `simp` 평가) |
| `inverter_staged` | stage(레버 0, 토치 1)로 `Staged` |
| `inverter_unique` | 입력 `b`의 모든 정착 상태는 `inverterState b`와 게이트·가루에서 일치 |
| `inverter_converges` | 모든 run이 4 tick 이후 `inverterState b`에 있다 |
| `invRun_isRun` | 입력 `false`의 정착 상태에서 레버를 켠 구체 run: tick 0에 레버 예약, tick 1에 레버 발화(토치 불안정·예약), tick 2에 토치 발화와 가루 소등. 각 tick의 순서·발화·가루 정착·예약을 커널 `decide`로 확인 |
| `invRun_settles`, `invRun_not_settled_2` | tick 3부터 정착, tick 2에는 아직 아님(상한 4가 공허하지 않다) |

### `Staged` 없이 깨지는 예

| 정리 | 세계 | 깨지는 것 |
|---|---|---|
| `latchX_settled`, `latchY_settled`, `latch_not_staged` | 두 토치가 서로의 지지 블록을 가루로 켜는 래치(16칸) | 정착 상태가 둘(T1만 켜짐 / T2만 켜짐) → 유일성 실패, 어떤 stage 함수도 없음 |
| `clock_no_settled` | 토치 위 가루가 지지 블록 위 가루를 켜는 자기 반전 토치(4칸) | 어떤 상태도 정착하지 않음 → 수렴 대상이 없다(클럭) |

래치는 `Staged`의 비순환성이 빠지면 S-b가, 클럭은 S-c가 깨짐을 보인다. 래치·클럭의
S1 진동 run 자체는 만들지 않았다.

## 5. 남은 G1 조각

1. **S-a 고정점**: `Φ_m(I,E) ∧ Adm ∧ Reach15 ⇒ ∀q. Settled(decode E, in(q), st_q)`. rsdsl의
   `Feeds`/`Sink` 조건과 `drivesDust`·`blockPowered`·`dustNeighbors`가 Domain·Support 아래에서
   같다는 기하 일치 lemma가 필요하다.
2. **Φ의 stage/Founded ⇒ `Staged`**: Φ 해의 stage 변수(또는 `Founded`)에서 의미론적
   `Staged`를 유도하는 것. 이것도 기하 일치 lemma 위에 선다. 이게 있으면
   `settled_unique`·`converges_unique`가 Exact 해의 정리가 된다.
3. **진행(run 존재)**: 유한 세계에서 발화 후 가루 정착 상태가 존재한다(벨만-포드식 반복의
   종료)는 정리와 due 집합의 유한성.
4. **S2 관측**: 입력 a의 정착 상태에서 입력을 b로 바꾼 run의 출력을 읽는 의미. 위 수렴 정리로
   "충분히 기다리면 출력이 정착 상태의 출력"까지는 바로 나온다. `timing`의 도착 시각 ≤
   `output_delay`는 상한을 임계 경로로 좁혀야 한다.
5. **모델 충실도**: 리피터 펄스 연장·잠금, 토치 burnout, 같은 tick 안의 예약 시점(여기서는
   tick 경계) — Rust 시뮬레이터와의 S1 전이 차등 테스트(설계 문서 6절 P2·P3)로 확인할 일이다.
   3–5는 [`lean_g1_run_observation.md`](lean_g1_run_observation.md)(M4c)에서 다뤘다: run 존재
   (`converges_runWith`, `settled_exists`), S2 관측과 도착 시각 상한(`s2_observe`,
   `s2_by_delay`), tick 단위 차등 테스트 P5. 리피터 펄스 연장·잠금과 burnout은 여전히 S1 밖이다.
6. **순차 회로**: 래치·플립플롭은 정착 상태가 여럿이다. state cut(저장 상태를 입력으로 보는
   분할) 의미를 따로 정의해야 한다.
   이것은 [`lean_g1_sequential.md`](lean_g1_sequential.md)에서 다뤘다.

## 6. 재현

```sh
cd formal
~/.elan/bin/lake build
```

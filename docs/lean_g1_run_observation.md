# G1 실행과 관측: run 존재, S2 관측, tick 전이 차등 테스트 P5 (Lean, M4c)

[`lean_g1_combinational.md`](lean_g1_combinational.md) 5절의 남은 G1 조각 3(진행),
4(S2 관측), 5(모델 충실도: S1 전이 차등 테스트)를 다룬다. 기준은 master `3cebce1`,
Lean `v4.36.0`이다.

- 모든 정리는 `formal/RedstoneFormal/Audit.lean`의 공리 가드(`#guard_msgs`)에 묶여 있다.
  `propext`, `Quot.sound`, `Classical.choice` 외의 공리, `sorry`, `native_decide`는 없다.
- 기존 정의(`Physics.lean`, `Tick.lean`, `Convergence.lean` 등)는 바꾸지 않았다.
  새 내용은 아래 세 파일과 실행 파일 하나다.

| 파일 | 내용 |
|---|---|
| `formal/RedstoneFormal/Run.lean` | 가루 완화의 종료, 발화의 전체성, due 집합의 유한성, 모든 순서의 run 존재, 무조건 S-c, 정착 상태 존재 |
| `formal/RedstoneFormal/Observation.lean` | S2 관측(`readOut`, `s2_observe`), 도착 시각(`Timed`, `arrives`), static timing 단위의 상한(`s2_by_delay`), 인버터에서 상한이 정확함 |
| `formal/RedstoneFormal/TickExec.lean` | 실행 가능한 run `runFast`와 `runFast = runDet`의 증명, 진단용 동기 갱신 `syncStep` |
| `formal/TickCheck.lean` | `lake exe tick-check`: Rust cycle trace와 Lean run 비교(P5) |
| `tests/lean_tick_differential.rs` | P5 fixture 작성(P1·P2와 같은 세계), Rust cycle 지연 고정 테스트 |

## 1. 진행: run은 항상 있다 (`Run.lean`)

`Convergence.lean`의 `converges`는 "run `r`이 있으면"의 형태였다. `Tick`에는 발화마다
가루 정착 상태가 있어야 하고, due 집합이 중복 없는 리스트여야 한다. 유한 세계에서 둘 다
성립함을 증명했다.

### 가설

- `FiniteWorld w cells`: `cells` 밖은 공기.
- `PendGates w pend`: 예약은 게이트(토치·리피터·레버)에만 있다. 모든 tick이 보존하고
  (`tick_pendGates`), `quiet st`와 `startState`가 만족한다.

### 정리

| 정리 | 내용 |
|---|---|
| `settleDust_dustSettled` | **가루 완화 종료.** 가루를 0에서 시작해 모든 가루에 `dustTarget`을 한꺼번에 적용(Jacobi, 벨만-포드식)하면 `15·|cells|`번 안에 `DustSettled`. 레벨은 단조 증가하고 15 이하이므로 칸 합이 고정점까지 매번 1 이상 오른다 |
| `fireStep_fireOne`, `fireSeq_fireAll`, `fireSeq_exists` | 발화 하나(게이트가 target을 취한 뒤 가루 완화)는 `FireStep`이고, 어떤 게이트 리스트도 끝까지 발화할 수 있다 |
| `due_finite` | **due 집합 유한.** `PendGates`면 due 갱신이 정확히 들어 있는 중복 없는 리스트(`dueList`, 칸 순서)가 있다 |
| `tick_exists_order` | **임의 순서의 진행.** due 집합의 중복 없는 나열 아무것이나 주면 그 순서로 발화하는 `Tick`이 있다 |
| `tick_exists` | 모든 tick 경계 상태에 후속 상태가 있다 |
| `runWith_isRun` | 스케줄러 `ord t s due`가 tick마다 due 리스트의 아무 순열을 골라도(시각·상태에 의존해도 된다) `runWith`는 `IsRun`이다 |
| `runDet_isRun` | 칸 순서로 발화하는 결정적 run |
| `converges_runWith` | **무조건 S-c.** `converges`의 가설에서 run 가정을 뺐다: 유한·`Staged` 세계의 모든 스케줄러 run이 `costSum` tick 뒤 정착 |
| `run_exists_settles` | 시작 상태에서 run이 존재하고 정착한다 |
| `settled_exists` | **정착 상태 존재.** 유한 `Staged` 세계는 모든 레버 입력에 정착 상태가 있다(stage·지연 상한은 유한성에서 나온다). `settled_unique`와 합치면 게이트·가루에서 유일 |

`settled_exists`는 S-a(Φ ⇒ Settled) 없이 의미론만으로 얻은 존재 정리다. Φ의 해에서
`Staged`를 유도하는 일(기하 일치 lemma)은 여전히 남아 있다.

## 2. S2 관측 (`Observation.lean`)

### 정의

- 회로가 입력 `a`의 정착 상태 `sa`에 있고, tick 0에 레버를 `b`로 바꾼다. 예약은 없다
  (`quiet sa`). 레버는 1rt 게이트이므로 tick 0이 바뀐 레버를 예약하고 tick 1이 발화한다.
- `readOut w st o`: 게이트면 출력, 가루면 `level > 0`. `IsOutput`은 게이트 또는 가루.
- `s2Run`: `quiet sa`에서 입력 `b`로 칸 순서 run. `s2_run_exists`가 존재를 준다.

### 단계(stage) 상한

`s2_observe`: 유한 세계, 입력 `b`에서 `Staged`, `sa`가 가루 정착. 그러면 `quiet sa`에서
시작하는 **모든** run(모든 순서)이 `costSum cost (S+1)` tick부터 모든 출력에서 입력 `b`의
**모든** 정착 상태와 같은 값을 읽는다. `converges_unique`의 따름정리다.

### 도착 시각 상한 (임계 경로)

`Timed w input rep arr`:

- 게이트 `g`는 (가루 정착 상태에서) `arr h + gateDelay g ≤ arr g`인 게이트 `h`의 출력만 읽고,
- `1 + gateDelay g ≤ arr g`.

이를 만족하는 가장 작은 `arr`는 게이트 의존 그래프에서 각 게이트를 지연으로 잰 최장 경로
+ 1이다(첫 tick 하나). `Timed`는 `Staged`를 함의한다(`timed_staged`, stage = `arr`).

| 정리 | 내용 |
|---|---|
| `tick_sched` | 어떤 tick 뒤에도 불안정한 게이트에는 예약이 있다 |
| `run_gate_sched` | 불변식 `F`가 tick `T ≥ 1`부터 유지되고 `F`에서 게이트 `g`의 target이 `v`로 고정이면 `T + gateDelay g`부터 `g = v` |
| `arrives`, `arrives_gate` | **도착.** 가루 정착·`PendOK` 시작의 모든 run, 모든 순서에서 게이트 `g`는 tick `arr g`부터 정착 상태 `ref`의 값 |
| `arrives_dust` | 가루 `o`가 `arr ≤ T`인 게이트만 읽으면(`DustTimed`) tick `T`부터 `ref`의 레벨 |
| `converges_timed` | 유한 세계에서 모든 `arr ≤ A`면 tick `A`부터 정착(기준 상태는 `settled_exists`가 준다) |
| `s2_arrives` | S2 run에서 게이트 출력은 `arr o`부터, `DustTimed` 가루 출력은 `T`부터 정착 값 |
| `s2_by_delay` | static timing 단위(`shared/timing.rs`: 레버 0, 토치·리피터는 지연만큼, 가루·블록 0)의 도착 `tarr`가 같은 의존 조건을 만족하고 `tarr o ≤ d`면 S2 run은 tick `d + 2`부터 정착 값을 읽는다 |
| `inverter_timed`, `invRun_torch_arrives`, `invRun_torch_late_2` | 인버터: 레버 2, 토치 3. `invRun`에서 토치는 tick 3부터 맞고 tick 2에는 틀리다. 상한이 정확히 달성된다 |

`converges`의 상한은 stage마다 1 tick을 더 잡았다(시작 상태에서 불안정한 게이트가 예약되지
않았을 수 있어서). 도착 시각 판본은 `tick_sched`로 그 여유를 첫 tick 하나로 줄인다.

`s2_by_delay`의 `+2`는 레버를 게이트로 모델한 값이다. tick 0이 레버를 예약하고 tick 1이
발화한다. timing은 레버를 tick 0에 바뀐 것으로 센다.

### 남은 것

- `Timed`의 의존 조건은 의미론적 가설이다. `timing.rs`의 `Feeds` 관계(와 토치의 지지
  블록)에서 이 조건을 유도하는 것은 기하 일치 lemma가 필요하다(S-a와 같은 일).
- 가루 출력은 `DustTimed` 가설로만 다뤘다. 가루가 읽는 게이트 집합(같은 가루망과 강전원
  블록)을 기하로 계산하는 정리는 없다.
- 리피터 펄스 연장과 잠금은 S1에 없다(설계 문서 2.3절). 아래 P5에서 Rust와의 차이로 나타난다.

## 3. 실행 가능한 S1 (`TickExec.lean`)

`runDet`을 그대로 평가하면 상태가 함수라서 가루 완화마다 이전 상태를 감싼 closure가 쌓이고,
완화 상한 `15·|cells|`를 늘 다 쓴다. `runFast`는 다음 두 가지만 다르고, 같음을 증명했다.

- `tabulate cells st`는 `st`를 칸 리스트에 저장하고 칸 밖에서는 `st`로 넘긴다
  (`tabulate_eq : tabulate cells st = st`, `tabulateT_eq`).
- `relax`는 가루가 칸 위에서 정착하면 멈춘다. `dustIter_stays`로 끝까지 돈 결과와 같다
  (`relax_eq`, `settleFast_eq`).

| 정리 | 내용 |
|---|---|
| `runFast_eq` | 유한 세계에서 `runFast … t = runDet … t` |
| `runFast_isRun` | 따라서 `runFast`는 `IsRun` |
| `startState_ok` | `startState`(가루 완화, 불안정한 게이트를 지연으로 예약)는 `DustSettled ∧ PendOK ∧ PendGates`: `converges_runWith`·`arrives`의 시작 조건 |

`tick-check`가 실행하는 것은 이 `runFast`다. 즉 P5의 Lean 쪽 trace는 증명된 run 자체다.

컴파일 함정 두 가지를 기록해 둔다(둘 다 run 길이에 지수 시간이 들었다).

- `fun _ => fb.lit p` 같은 thunk는 컴파일러가 `fb.lit p`를 밖으로 끌어내 매번 평가한다.
  `@[noinline] def fbLit fb p (_ : Unit)`의 부분 적용으로 막았다.
- 함수를 돌려주는 `def`(`Pos → Option Nat`)는 그 인자까지 받는 함수로 컴파일되어,
  부분 적용할 때마다 표를 다시 만든다. 표를 받는 쪽이 구조체(`TState`)를 돌려주게
  했다(`withPend`). DiffCheck의 `blockMap` 주석과 같은 현상이다.

`syncStep`은 진단용이다. due 게이트가 모두 tick 시작 상태에서 target을 읽는다(Rust의 cycle과
같다). 일반적으로 `Tick`이 아니고, 이에 대한 정리는 없다.

## 4. P5: tick 단위 차등 테스트

P1·P2와 같은 세계에서 Rust 시뮬레이터의 cycle trace와 Lean `runFast`의 tick trace를
매 tick 비교한다. P1–P4는 정착 상태(S0)만 비교했으므로 "시간 의존"으로 남은 불일치를
판정하지 못했다. P5는 그 판정을 tick 단위로 한다.

### 방법

- 세계: P1 생성기의 3×1×2, 2×2×2, 3×1×3, 4×1×2 상자(대칭류 대표, 세계 수를 P1 생성기와
  같은 값으로 고정)와 P2의 4×4×3 seed 표본 10,000개. 생성기는 `tests/lean_differential.rs`
  에서 복사했고 고정한 세계 수가 둘을 묶는다.
- Rust 기록(`tests/lean_tick_differential.rs`): cycle마다 켜진 토치·리피터·레버의 bitmask.
  - `fresh`: 입력 `k`마다 `from_settled_with_limits_and_trace`(모든 토치 켜짐, burnout 끔).
  - `trans`: 입력 `j`의 fresh 정착 상태에서 레버를 `k`로(`drive_inputs_with_limits`,
    burnout 셈). 스위치 3개 이하면 모든 쌍, 그 밖에는 0↔k.
- Lean(`lake exe tick-check`): 같은 시작 lit(레버 = 새 입력, fresh는 토치 켜짐·리피터 꺼짐,
  trans는 Rust 시작 mask)에서 `startState`(가루 완화, 불안정 게이트 예약)로 시작해
  `runFast`(칸 순서 run)를 돌린다. Rust snapshot `k`는 Lean tick `k`와 맞춘다.
  - 진단으로 `syncStep` run도 돌린다(due 게이트가 tick 시작 상태를 읽음).
  - 정착(조용함)과 진동((mask, 예약) 반복)을 2,048 tick 안에서 판정한다.
- **Rust cycle 지연**(`rust_cycle_latencies`로 고정): 토치는 입력이 바뀐 뒤 1 cycle에
  뒤집힌다. 지연 `d` 리피터는 `d + 2` cycle에 켜진다(그 뒤 토치는 `d + 3`). 그래서 Lean
  쪽 리피터 지연을 `rep = d + 2`로 둔다. 이 값은 Rust의 이벤트 구현에서 나온 것이고
  게임의 리피터 지연(2·d game tick = d redstone tick)과 같은지는 여기서 판정하지 않는다.

### 판정

| 판정 | 뜻 |
|---|---|
| `exact` | 모든 tick의 mask가 같다(Rust 기록이 끝난 뒤 Lean이 더 늦게 정착하면 `lean-later`) |
| `same-final` | 같은 정착 상태, trace가 중간에 다름. 세부: `det`/`sync` run이 처음 다른 tick과 게이트 종류 |
| `both-oscillate` | Rust가 cycle 한도까지 진동, Lean도 진동. 세부: `frames-exact`(칸 순서 run과 trace 일치), `sync-frames-exact`(동기 run과 일치), `frames-differ` |
| `rust-oscillates-lean-settles` | Rust만 진동. 세부: 동기 run의 결과 |
| `burnout` | Rust가 토치를 burnout시킴(S1 밖). 세부: Lean 결과 |
| finding | `final-differs`, `rust-settles-lean-*`, `rust-oscillates-lean-open`, `rust-error`: 하나라도 있으면 exit 1 |

### 결과

run 수(fresh는 세계 × 입력, trans는 세계 × 입력 쌍). 합계 fresh 239,192, trans 716,451,
모두 955,643 run이다. finding은 0건이다(`final-differs`, `rust-settles-lean-*`,
`rust-oscillates-lean-open`, `rust-error` 모두 0, exit 0).

| 경로 | 판정 | 3×1×2 | 2×2×2 | 3×1×3 | 4×1×2 | P2 4×4×3 |
|---|---|---:|---:|---:|---:|---:|
| | 세계 | 982 | 5,344 | 49,418 | 15,077 | 10,000 |
| fresh | `exact` | 2,021 | 16,871 | 143,626 | 39,516 | 30,614 |
| fresh | `same-final` | 4 | 52 | 777 | 127 | 267 |
| fresh | `both-oscillate` | 22 | 197 | 2,059 | 559 | 2,430 |
| fresh | `rust-oscillates-lean-settles` | 0 | 4 | 1 | 0 | 45 |
| trans | `exact` | 4,176 | 54,249 | 434,786 | 111,032 | 109,020 |
| trans | `same-final` | 0 | 0 | 40 | 4 | 55 |
| trans | `burnout` | 5 | 152 | 1,364 | 214 | 1,354 |

세부(첫 차이):

| 판정 / 세부 | 3×1×2 | 2×2×2 | 3×1×3 | 4×1×2 | P2 |
|---|---:|---:|---:|---:|---:|
| fresh `same-final`: `det t=1 torch; sync exact` | 2 | 52 | 356 | 41 | 135 |
| fresh `same-final`: `det t=3 repeater; sync t=3 repeater` | 2 | 0 | 363 | 82 | 114 |
| fresh `same-final`: 그 밖(순서 + 펄스 복제) | 0 | 0 | 58 | 4 | 18 |
| fresh `both-oscillate`: `frames-exact` | 19 | 145 | 1,639 | 441 | 1,706 |
| fresh `both-oscillate`: `sync-frames-exact` | 3 | 52 | 404 | 90 | 578 |
| fresh `both-oscillate`: `frames-differ` | 0 | 0 | 16 | 28 | 146 |
| fresh `rust-oscillates-lean-settles`: `sync-oscillates` | 0 | 4 | 1 | 0 | 13 |
| ↳ 그중 동기 run과 trace 일치 | 0 | 4 | 1 | 0 | 8 |
| fresh `rust-oscillates-lean-settles`: `sync-settles` | 0 | 0 | 0 | 0 | 32 |
| trans `same-final`: `det t=3 repeater; sync t=3 repeater` | 0 | 0 | 40 | 4 | 5 |
| trans `same-final`: `det t=1·2 torch; sync exact` | 0 | 0 | 0 | 0 | 16 |
| trans `same-final`: `det t=1 torch; sync t=1 torch` | 0 | 0 | 0 | 0 | 34 |
| trans `burnout`: Lean 진동 | 5 | 152 | 1,364 | 214 | 1,346 |
| trans `burnout`: Lean이 Rust 최종 상태에 정착 | 0 | 0 | 0 | 0 | 8 |

두 번 실행해 같은 수를 얻었다(fixture를 다시 쓴 뒤 포함).

### 해석

- **finding 0건.** Rust가 정착한 모든 run에서 Lean 칸 순서 run도 정착했고, 정착 상태가 같다
  (burnout run 제외).
- **`same-final`의 원인**(세부의 첫 차이로 분류):
  - `det t=1 torch; sync exact`: Rust cycle은 동기 갱신이다. Lean 동기 run은 trace까지 같고
    칸 순서 run만 첫 tick에서 다르다. 순서가 바뀌는 것뿐이고 S-c가 다룬다.
  - `det t=3 repeater; sync t=3 repeater`: 리피터가 짧은 펄스를 받은 경우다. Rust 리피터는
    입력 이벤트를 지연만큼 뒤에 그대로 복제하고, Lean S1의 리피터는 발화 시각에 입력을
    다시 읽는다(펄스 연장 없음, 설계 문서 2.3절). 둘 다 같은 정착 상태로 간다.
  - 나머지(`sync t=1/t=4 …`)는 순서 차이와 펄스 복제가 겹친 경우다(예: 3×1×3-046913).
  - P2의 trans 34건(`det t=1 torch; sync t=1 torch`)과 fresh 7건(`det t=3 repeater; sync t=1
    torch`)은 동기 run으로도 첫 tick이 맞지 않는다. 원인을 개별로 확인하지 않았다. 아래
    가루 글리치가 후보다.
- **`both-oscillate`**: Lean도 정착 상태가 없는 클럭이다. P1의 "all-off 클럭"처럼 Lean에
  정착 상태가 없는 입력에서는 Lean run이 정착할 수 없으므로(조용한 상태는 정착 상태다)
  finding이 0인 한 이 판정에 들어간다. 대부분 칸 순서 또는 동기 run과 trace까지 같다.
  `frames-differ`는 펄스 복제·순서 차이가 진동 중에 누적된 경우다.
- **`burnout`**: trans run에서 Rust가 클럭을 burnout으로 멈춘 경우다. Lean은 거의 다
  계속 진동한다(burnout은 S1 밖). P2의 8건은 Lean이 같은 상태에 정착한다.
- **`rust-oscillates-lean-settles`**(P1·P2 문서의 "전부 켜진 시작의 동기 진동"):
  - `sync-oscillates`: Lean 동기 run도 진동한다. 즉 Rust 진동은 동기 갱신의 산물이고
    순서 있는 S1 run은 정착한다(`converges_runWith`가 보장하는 것과 같다).
  - `sync-settles`(P2에서 32건): Lean 동기 run도 정착한다. 동기 갱신으로는 설명되지 않는다.
    한 건(p2-4x4x3-00168, 입력 0)을 trace로 확인했다. 토치 (2,1,0)의 지지 블록 (2,0,0) 위
    가루 (2,0,1)은 다른 토치 (0,1,1)에서 오는 가루망으로 늘 켜져 있으므로 토치는 꺼진 채
    정착해야 한다. Rust에서는 그 가루가 토치 위 블록 (2,1,1)에서도 강전원을 받는다. 토치가
    꺼지면 Rust 가루 갱신이 그 cycle 안에서 가루를 한 번 끄고(RedstoneOff) 다시 켠다
    (RedstoneOn 13). 그 사이 지지 블록이 SoftOff→SoftOn을 받고, 토치는 순 변화가 없는데도
    반전을 예약한다. 이것이 3 cycle 주기로 반복된다. 즉 Rust 이벤트 구현의 가루 글리치다.
    나머지 31건이 같은 원인인지는 개별로 확인하지 않았다.
  - 따라서 P2 문서의 fresh "동기 진동 45"는 tick 단위로 보면 동기 갱신 13건(그중 trace까지
    일치 8)과 동기 갱신으로 설명되지 않는 32건으로 나뉜다. P1 상자의 5건은 모두 동기 갱신이다.

### 추가 fixture: 병합 모드 리피터 버그 (2026-12-05)

`p5-merged-dust-1x4x3.jsonl`(`p5_merged_dust_rejects_write_tick_fixtures`)은 병합 모드 측정에서 Rust 시뮬레이터가
버린 1×4×3 배치 14개다. 수정 전에는 검증기 시작 상태에서 `1→2` 전이 18 run이 P5 처음의 `final-differs`였다.
Rust 리피터가 같은 cycle에 입력 가장자리를 On→Off 순서로 받아 켜진 입력을 두고 꺼진 채 멈췄다(S0 위반).
`Simulator::run_inner`가 정착 전에 stale 리피터를 다시 평가하도록 고친 뒤 이 파일은 fresh 56·trans 154
`exact`, trans 14 `same-final`(`det t=3 repeater; sync t=3 repeater`, Rust 쪽 가짜 펄스)이다. 위 표의 다른
파일은 수정 뒤에도 판정 수가 모두 같다. 자세한 기록은
[`lean_merged_dust_mode.md`](lean_merged_dust_mode.md) 3.2절이다.

### 시간

- Rust fixture 작성: `cargo test --release --test lean_tick_differential` 2.2 s(빌드 제외,
  rayon 병렬). fixture는 `target/lean-tick/`에 5개 파일, 104 MB.
- `lake exe tick-check ../target/lean-tick`: 81 s(두 번 측정 81.1, 80.9 s, 단일 스레드, 빌드 제외).

## 5. 재현

```sh
cargo test --release --test lean_tick_differential   # fixture 작성 + Rust 지연 테스트
cd formal
~/.elan/bin/lake build                              # 증명 + 공리 가드 + tick-check
~/.elan/bin/lake exe tick-check ../target/lean-tick  # P5 판정 (--examples N: 판정별 예)
```

- `LEAN_TICK_DIR`로 fixture 위치를 바꿀 수 있다.
- tick-check는 finding이 있으면 exit 1이다.

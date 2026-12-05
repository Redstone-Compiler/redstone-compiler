# 차등 테스트 P1: 작은 상자 전수 열거 (Lean 의미론 ↔ Rust 시뮬레이터)

[`lean_exact_placer_verification.md`](lean_exact_placer_verification.md) 6절 P1의
결과다. 작은 상자의 모든 허용 세계를 Rust 시뮬레이터로 정착시킨다. 그 상태를
Lean `RedstoneFormal.Physics.settledOn`으로 판정한다. 불일치는 분류만 하고
고치지 않았다.

기준: PR #71(`2ed9438`) 위, Lean `v4.36.0`.

> 이후: 아래의 Rust 버그(fresh 시작 토치 갱신 누락, 26건)는 고쳤다. 재실행에서 비대칭
> 이미지 0개, Rust 버그 0건이다. Rust 테스트 이름은
> `fresh_start_reevaluates_torch_whose_support_changed_source`로 바뀌었다.
> [`lean_differential_p2_p4.md`](lean_differential_p2_p4.md) 1절을 보라. 이 문서의 수치는
> 수정 전 기록이다.

## 요약

| 항목 | 값 |
|---|---|
| 상자 | 3×1×2, 2×2×2, 3×1×3, 4×1×2 |
| 허용 세계 | 170,514 |
| 대칭 동치류(기록한 세계) | 70,821 |
| 추가로 기록한 비대칭 이미지 | 20 (3×1×3) |
| Rust 기록(세계 × 레버 입력 × 경로) | 881,361 |
| Lean과 일치 (`agree`) | 874,226 |
| 둘 다 정착 없음 (`both-unstable`) | 5,642 |
| 불일치 | 1,493 |
| 정착 상태가 둘 이상인 (세계, 입력) | 0 |

불일치 1,493건의 분류는 다음과 같다.

| 분류 | 기록 수 | 내용 |
|---|---|---|
| Rust 버그 | 26 | fresh 시작에서 토치 갱신 누락. 방향에 따라 다르다. 3×1×3의 비대칭 이미지 20개 |
| 시간 의존: 레버 전부 off 상태의 클럭 | 1,367 | 검증기 경로가 all-off 정착부터 시작한다. all-off에 정착 상태가 없으면 이후 입력에 도달하지 못한다 |
| 시간 의존: burnout | 89 | Rust가 클럭을 토치 burnout으로 멈춘다(88). burnout이 영구라서 해제 뒤 정착 상태와 다르다(1) |
| 시간 의존: 전부 켜진 시작의 동기 진동 | 11 | Lean에는 정착 상태가 하나 있지만, 모든 토치가 켜진 시작에서 Rust가 진동한다 |
| Lean 명세 버그 | 0 | |
| 허용 조각 밖 | 0 | 생성 단계에서 허용 세계만 만든다 |

NBT 왕복 뒤 가루 모양 27,242칸이 Lean `points`와 모두 같다. 블록 종류와 방향도
모두 보존된다. 다만 왕복하면 모든 세계의 크기가 각 축으로 1씩 커진다.

일치 874,226건은 **Rust와 Lean v0가 서로 같다는 것**만 보인다. 둘 다 Minecraft와
다를 가능성은 이 테스트가 다루지 않는다. 인게임 확인은 하지 않았다.

## 재현

```sh
cargo test --release --test lean_differential
cd formal
~/.elan/bin/lake build
~/.elan/bin/lake exe diff-check ../target/lean-diff
```

측정 환경과 결과는 다음과 같다.

- Rust 테스트 6개가 모두 통과한다. 테스트 시간은 4.1–6.7 s다(두 번 측정, 빌드 제외, 병렬 rayon).
- fixture 4개는 합계 약 155 MB다. 세 번 실행했을 때 sha가 같았다(결정적).
- `diff-check`는 약 5.4 s(단일 스레드)이고 exit 0이다.
- `lake build`는 `diff-check`를 기본 대상으로 함께 빌드한다.

`diff-check [DIR] [--examples N]`의 종료 코드는 다음과 같다.

| 코드 | 뜻 |
|---|---|
| 0 | 정상 |
| 1 | fixture 파싱 오류, 또는 내부 불변식 위반(`internal-not-enumerated`) |
| 2 | `.jsonl` 파일이 없음 |

`diff-check`의 출력 형식은 다음과 같다.

- 각 판정의 예시를 N개 출력한다(기본 3).
- 끝에 `파일|class 또는 image|경로|판정 개수` 요약을 정렬해서 출력한다.
- 이 문서의 숫자는 모두 이 요약에서 가져왔다.

## 세계 생성 (`tests/lean_differential.rs`)

**블록**: Exact placer가 내놓는 블록 여섯 종류다.

- `Air`, `Solid`, `Dust`
- `Torch(a)`, `Repeater(d)`, `Switch(a)`
- `a`는 바닥(floor) 또는 벽 방향(`E/W/N/S`)이다.

**허용 규칙**: `exact_placer.rsdsl`의 규칙을 테스트 안에 다시 구현했다.
rsdsl CNF와 직접 대조하지는 않았다.

- Support
  - 가루, 리피터, 바닥 토치는 아래에 고체가 있어야 한다.
  - 벽 토치와 모든 스위치는 붙은 쪽에 고체가 있어야 한다.
- Domain
  - 가루는 아래 칸이 상자 안에 있어야 한다.
  - `Repeater(d)`는 아래 칸, 입력 칸 `c+d`, 출력 칸 `c−d`가 모두 상자 안에 있어야 한다.
- NoLock: `Repeater(d)`의 출력 칸에 축이 수직인 리피터를 둘 수 없다.
- SwitchGap: 스위치에서 붙은 방향이 아닌 이웃 칸을 `t`라 하면, 다음이 금지된다.
  - `t`를 지지대로 쓰는 토치
  - `t`가 고체일 때 `t`를 읽는 리피터

**대칭 축약**

- 수평 대칭 8개(x·y 교환, x 반전, y 반전의 조합) 중 상자 크기를 보존하는 것으로
  동치류를 만든다. 각 동치류에서 사전순 최소 세계를 기록한다.
- `symmetry_classes_partition_admissible_worlds`는 동치류 크기의 합이 허용 세계
  수와 같음을 검사한다.
- 상자를 바꾸는 대칭(3×1×3 → 1×3×3)을 포함해 모든 대칭 이미지를 Rust로 다시
  시뮬레이션한다. 결과가 대표의 결과를 옮긴 것과 다른 이미지는 `<id>-symXYZ`로
  따로 기록한다.
  - `XYZ`는 각각 교환, x 반전, y 반전 여부다.
- 따라서 Rust 쪽에서 축약이 숨기는 것은 없다.
- Lean 규칙의 대칭성은 증명하지 않았다. 그래서 기록하지 않은 이미지는 Lean으로
  판정하지 않은 셈이다.

**상자와 고정된 수**: 수가 바뀌면 테스트가 실패한다.

| 상자 | 허용 세계 | 동치류 | 비대칭 이미지 | 기록 |
|---|---|---|---|---|
| 3×1×2 | 1,883 | 982 | 0 | 7,211 |
| 2×2×2 | 40,609 | 5,344 | 0 | 76,753 |
| 3×1×3 | 98,006 | 49,418 | 20 | 630,894 |
| 4×1×2 | 30,016 | 15,077 | 0 | 166,503 |

각 상자를 넣은 이유는 다음과 같다.

- 3×1×3: 가루 계단
- 4×1×2: 리피터→리피터

계획의 3×2×2는 돌리지 않았다. 세계 수와 시간을 측정하지 않았다.

**Rust 실행 경로**

모든 경로의 한계는 Exact 검증기 기본값인 256 cycle, 50,000 event다.

| 경로 | 시작 | 구동 | 비고 |
|---|---|---|---|
| `settle` | 레버를 모두 끈 세계를 `from_settled_with_limits_and_trace`로 정착 | `drive_inputs_with_limits`로 입력 k를 건다 | Exact 검증기 `settle_case`와 같다 |
| `fresh` | 레버가 이미 k로 놓인 세계를 바로 `from_settled_*` | 없음 | |
| `j>k` | settle j | `advance_idle_cycles(MANUAL_INPUT_IDLE_CYCLES)` 뒤 k를 건다 | 검증기의 전이 |

전이 `j>k`의 범위는 다음과 같다.

- 레버가 3개 이하인 세계는 모든 j≠k(j≠0)를 기록한다.
- 레버가 더 많은 세계는 k=0만 기록한다.
- 시작 정착 j가 실패했거나 idle이 실패하면 그 전이는 기록하지 않는다. 그런 전이의
  수는 세지 않았다.

NBT 왕복은 all-off 정착 세계를 대상으로 한다. 정착이 실패하면 초기 세계를 쓴다.
`NBTRoot::from` → gzip → `from_nbt_bytes` → `to_world` 순서로 왕복한다.

## fixture 형식 (`target/lean-diff/p1-<상자>.jsonl`)

한 줄이 세계 하나다. 좌표는 Rust와 같다(`x` 동, `y` 북, `z` 위).

```json
{"id":"2x2x2-004258","dim":[2,2,2],
 "blocks":[{"pos":[0,0,0],"kind":"solid"},
           {"pos":[0,1,0],"kind":"torch","attach":"south"},
           {"pos":[1,1,0],"kind":"switch","attach":"south"}, ...],
 "switches":["1,1,0"],
 "nbt":{"status":"ok","dim":[3,3,3],"shape":{"0,0,1":["east","north"]},"kind_mismatch":[]},
 "cases":[{"via":"settle","inputs":{"1,1,0":true},
           "rust":{"status":"ok","lit":["1,1,0"],"level":{"0,0,1":0},
                   "burned_out":["0,1,0","1,1,1"],"locked":[]}},
          {"via":"1>0","inputs":{"1,1,0":false},"rust":{...}},
          {"via":"fresh","inputs":{...},"rust":{"status":"limit","message":"..."}}]}
```

- `kind`가 `repeater`면 `attach` 대신 `dir`(입력 쪽)을 쓴다.
- `lit`는 켜진 토치·리피터·레버다. `level`은 모든 가루의 레벨이다.
- `burned_out`은 Rust가 burnout시킨 토치다. `locked`는 잠긴 리피터다.
- `status`는 `ok`, `limit`(cycle·event 한계), `error` 중 하나다.
  - settle 경로의 초기 정착이 실패하면 `message`가 `initial settle:`로 시작한다.
- `nbt.shape`는 왕복 뒤 가루 칸에 저장된 연결 방향이다.

## Lean 판정 (`formal/DiffCheck.lean`)

세계마다 다음을 계산한다.

1. **Lean의 모든 정착 상태**
   - 토치와 리피터의 켜짐 Bool 배정 2^n개를 전부 열거한다(n ≤ 16, 넘으면 건너뜀).
     실제로 건너뛴 경우는 0이다.
   - 레버는 입력값으로 고정한다.
   - 가루 레벨은 0에서 시작해 `dustTarget`을 고정점까지 반복해 푼다.
   - 그 결과가 `settledOn`을 만족하면 정착 상태로 남긴다.
2. **Rust 기록의 판정**: Rust 상태(켜짐과 가루 레벨)에 `settledOn`을 평가한다.
   - 참이면 그 상태가 1에서 열거한 집합에 있어야 한다. 없으면
     `internal-not-enumerated`로 기록하고 exit 1이다. 발생 0건.
   - 거짓이면 실패한 칸의 종류를 서명으로 남긴다(전부 `torch`였다).
3. **NBT**: 저장된 가루 모양이 `Dir4.all.filter (points w p)`와 같은지 칸마다 본다.

가루 레벨이 켜짐 배정마다 하나뿐이라는 가정은 Lean에서 증명하지 않았다.
근거는 정착 상태에서 구동되지 않는 가장 높은 가루가 더 높은 이웃을 가져야 한다는
표준 논증이다. "정착 상태 둘 이상 0건"은 이 가정에 기댄다.

**판정 이름**

| 판정 | 뜻 |
|---|---|
| `agree` / `agree-ambiguous` | Rust 상태가 정착 상태다. Lean 정착 상태가 하나 / 여럿 |
| `both-unstable` | Rust가 한계에 걸렸고 Lean 정착 상태가 없다 |
| `rust-unstable` | Rust가 한계에 걸렸지만 Lean 정착 상태가 있다 |
| `rust-unstable-initial(all-off lean none)` | settle 경로의 all-off 초기 정착이 실패했다. Lean도 all-off에는 정착 상태가 없지만 이 입력에는 있다 |
| `rust-unstable-initial(all-off lean settled)` | 위와 같지만 Lean은 all-off에도 정착 상태가 있다 |
| `mismatch-unique` / `mismatch-ambiguous` | Rust가 멈춘 상태를 `settledOn`이 거부한다. Lean 정착 상태가 하나 / 여럿 |
| `rust-settled-lean-none` | Rust가 멈춘 상태를 거부한다. Lean 정착 상태가 없다 |
| `burnout-…` | 위 거부 판정 중 Rust에 burnout된 토치가 있는 것 |

## 결과

### 경로별 판정

0이 아닌 판정만 적었다.

**settle 경로**

| 상자 | agree | both-unstable | initial(all-off lean none) | initial(all-off lean settled) | burnout-lean-none |
|---|---|---|---|---|---|
| 3×1×2 | 2,020 | 22 | 5 | | |
| 2×2×2 | 16,803 | 192 | 119 | 5 | 5 |
| 3×1×3 | 143,321 | 2,035 | 1,082 | 1 | 24 |
| 4×1×2 | 39,482 | 556 | 161 | | 3 |
| 3×1×3 이미지 | 30 | | | | 22 |

**fresh 경로**

| 상자 | agree | both-unstable | rust-unstable | rust-settled-lean-none | mismatch-unique |
|---|---|---|---|---|---|
| 3×1×2 | 2,025 | 22 | | | |
| 2×2×2 | 16,923 | 197 | 4 | | |
| 3×1×3 | 144,403 | 2,059 | 1 | | |
| 4×1×2 | 39,643 | 559 | | | |
| 3×1×3 이미지 | 26 | | | 22 | 4 |

**전이 경로 `j>k`**

| 상자 | agree | burnout-lean-none | burnout-mismatch-unique | agree 중 burnout 있음 |
|---|---|---|---|---|
| 3×1×2 | 3,117 | | | |
| 2×2×2 | 42,502 | 2 | 1 | 6 |
| 3×1×3 | 337,780 | 16 | | 36 |
| 4×1×2 | 86,099 | | | 3 |
| 3×1×3 이미지 | 52 | 16 | | 34 |

(세계, 입력) 쌍 205,888개에서 Lean 정착 상태 수는 다음과 같다.

| 정착 상태 수 | 쌍의 수 |
|---|---|
| 0개 | 2,859 |
| 1개 | 203,029 |
| 2개 이상 | 0 |

작은 상자에 래치가 없어서 모호 분류는 실제로 쓰이지 않았다.

비대칭 이미지 20개의 경로 차이는 다음과 같다.

- 이미지 20개 모두 fresh 경로만 대표와 다르다.
- settle과 전이 경로는 대칭 불변 요약이 대표와 같다. 요약은 켜진 수, burnout 수,
  가루 레벨 다중집합이다.
- 그래서 이미지의 settle·전이 판정은 동치류의 판정과 겹친다. 이미지 쪽 표의 burnout
  수는 동치류의 것을 다시 센 것이다.

### 분류

**Rust 버그: fresh 시작의 토치 갱신 누락 (26건)**

발생 범위는 다음과 같다.

- 3×1×3 동치류 10개(`047586`–`047589`, `047647`–`047652`)의 이미지 `sym010`과
  `sym101`에서 일어난다.
- fresh 경로만 해당한다. 기록은 `mismatch-unique` 4건과 `rust-settled-lean-none` 22건이다.
- 같은 세계의 대표 방향에서는 fresh 경로가 `agree`나 `both-unstable`로 Lean과 맞는다.
- 두 이미지는 모두 회로가 +x(동) 또는 +y(북)로 흐르는 방향이다. 반대 방향에서는
  일어나지 않는다.

공통 구조는 다음과 같다.

- 레버가 고체 A에 붙어 있고, A의 토치 T₀가 그 위 고체 B를 강전원으로 켠다.
- B에 붙은 토치 T₁이 위 고체 C를 켜고, C 옆이면서 B 위인 가루 D가 B를 약전원으로 켠다.
- 레버를 켜면 B의 전원이 T₀의 강전원에서 D의 약전원으로 바뀐다. Lean에서 T₁은
  꺼져야 한다.
  - 레버 하나: 정착 상태가 없는 클럭이다.
  - C에 레버가 하나 더 있음: 정착 상태는 T₁ off 하나뿐이다.
- Rust는 T₁을 켠 채 멈춘다.

원인은 대표 하나(`3x1x3-047589-sym010`, 레버 둘 다 on)의 trace로 추적했다.

- T₀가 꺼지는 같은 cycle에 B의 `on_count`가 T₀의 낡은 강전원에서 D의 약전원으로
  옮겨 간다. 그래서 `on_count`가 0을 거치지 않는다.
- 그 결과 T₁에 이벤트가 가지 않는다.
- 큐가 빈 뒤의 `normalize_signal_levels`는 count가 바뀐 경우에만 토치를 다시 평가하므로
  T₁을 놓친다.

나머지 25건은 실패 칸(T₁)과 구조가 같지만 trace는 보지 않았다.

이것을 Rust 버그로 보는 근거는 세 가지다.

1. 같은 세계를 대칭으로 옮기면 Rust 자신의 답이 바뀐다.
2. 남긴 상태는 Rust 자신의 토치 규칙(지지대가 켜진 토치는 꺼짐)에도 어긋난다.
3. 레버 둘 경우에는 Lean 정착 상태가 유일하다.

영향 범위는 다음과 같다.

- Exact 검증기의 `settle_case`(all-off 정착 뒤 구동)와 전이 경로에서는 P1 안에서
  나타나지 않았다.
- 레버를 켠 채 `from_settled_*`로 시작하는 다른 호출자는 조사하지 않았다.

**시간 의존 (1,467건)**

1. **all-off 클럭 (1,367건, settle 경로)**
   - 레버를 모두 끄면 정착 상태가 없는 세계다(Lean도 all-off에 정착 상태 없음).
   - 검증기 경로는 all-off 정착부터 하므로 다른 입력에 도달하지 못한다. Lean은 그
     입력들에 정착 상태가 있다.
   - 상자별로 3×1×2 5, 2×2×2 119, 3×1×3 1,082, 4×1×2 161건이다.
   - 검증기가 이런 세계를 거부하는 것은 보수적이며 soundness 문제는 아니다.
2. **burnout (89건)**
   - Lean에 정착 상태가 없는 클럭을 Rust가 토치 burnout으로 멈춰 "정착"으로 보고한다.
     88건이다.
     - settle: 2×2×2 5, 3×1×3 24, 4×1×2 3, 이미지 22
     - 전이: 2×2×2 2, 3×1×3 16, 이미지 16
     - 이 중 이미지 38건은 동치류 기록과 겹친다.
   - burnout은 영구다(`burned_out_torches`를 지우지 않음). 그래서 레버를 다시 끈 뒤
     유일한 정착 상태(토치 켜짐)로 돌아가지 않는다. `2x2x2-004258` `1>0` 1건이다.
   - S0 의미론에는 burnout이 없다.
3. **전부 켜진 시작의 동기 진동 (11건)**
   - 해당 세계는 `2x2x2-001998`, `003215`, `004055`, `004251`, `3x1x3-030566`이다.
   - 기록은 settle 경로 `initial(all-off lean settled)` 6건과 fresh `rust-unstable`
     5건이다.
   - 두 토치가 서로의 지지대를 끄는 고리다. Lean 정착 상태는 하나뿐이다
     (`twoTorchLoop_unique`).
   - `from_settled_*`는 모든 토치를 켠 채 시작하므로, 두 토치가 함께 꺼지고 켜지기를
     반복한다.
   - 정착 상태의 유일성이 수렴을 주지 않는 예다. Minecraft에서의 동작은 갱신 순서에
     달려 있고, 확인하지 않았다.

**Lean 명세 버그: 0건**

- `settledOn`이 Rust 상태를 거부한 기록은 115건이다. 모두 burnout(89건) 또는
  방향 의존 Rust 버그(26건)로 설명된다.
- Rust가 한계에 걸렸지만 Lean 정착 상태가 있는 기록은 1,378건이다. 모두 위의 시간
  의존 1과 3이다.
- burnout 없이, 두 방향 모두에서 Rust와 Lean이 갈리는 기록은 없다.

**허용 조각 밖: 0건**

생성기가 허용 세계만 만든다. 2.5절의 "스위치 옆 블록의 약전원" 차이는 SwitchGap이
막으므로 관측 대상이 아니다.

### 양쪽에 남긴 fixture

확정된 불일치마다 Rust 쪽은 오늘의 동작을 고정한다. Lean 쪽은 같은 세계의 정착
상태를 커널 평가(`decide` / `decide +kernel`)로 증명한다. 공리 목록은 `Audit.lean`에
고정했다. `native_decide`는 쓰지 않았다.

| 분류 | Rust 테스트 | Lean 정리 (`DiffFixtures.lean`) |
|---|---|---|
| 동기 진동 | `divergence_two_torch_loop_oscillates_from_all_lit_start` | `twoTorchLoop_settled`, `twoTorchLoop_unique` |
| burnout으로 멈춘 클럭 | `divergence_clock_burns_out_under_lever` | `leverClock_unsettled_on` |
| 영구 burnout | `divergence_burnout_is_permanent_after_release` | `burnoutWorld_settled_off`, `burnoutWorld_rejects_rust` |
| fresh 갱신 누락 | `divergence_fresh_start_misses_torch_update_in_one_orientation` | `missedTorch_settled`, `missedTorch_unique`, `missedTorch_rejects_rust` |

- Rust 동작이 바뀌면(예: 버그 수정) 해당 `divergence_*` 테스트가 실패한다. 그때 이
  문서와 fixture를 함께 갱신해야 한다.
- all-off 클럭 분류는 검증기 경로의 성질이다. 따로 fixture를 두지 않았다.

### NBT 왕복

| 상자 | 가루 칸 모양 일치 | 불일치 | 종류·방향 보존 | 크기 증가 |
|---|---|---|---|---|
| 3×1×2 | 251 | 0 | 982 / 982 | 982 / 982 |
| 2×2×2 | 1,663 | 0 | 5,344 / 5,344 | 5,344 / 5,344 |
| 3×1×3 | 20,416 (+이미지 22) | 0 | 49,438 / 49,438 | 49,438 / 49,438 |
| 4×1×2 | 4,890 | 0 | 15,077 / 15,077 | 15,077 / 15,077 |

- 크기 증가는 `to_world`가 각 축에 1을 더하기 때문이다. 입출력 특성이며 의미론
  불일치는 아니다.
- 이 왕복은 쓰기와 읽기가 서로 맞는지, Rust의 모양 계산이 Lean `points`와 같은지를
  본다. 쓰기와 읽기의 방향 대응이 같은 방식으로 틀렸다면 잡지 못한다. Minecraft
  속성 이름과의 대응은 확인하지 않았다.

### 덮은 상호작용

수는 그 관계가 있는 동치류 수다(존재만 셈, 켜졌는지는 보지 않음).

| 관계 | 3×1×2 | 2×2×2 | 3×1×3 | 4×1×2 |
|---|---|---|---|---|
| dust→dust flat | 11 | 114 | 730 | 233 |
| dust→dust stair | 0 | 0 | 365 | 0 |
| dust→solid below | 228 | 1,476 | 17,759 | 4,341 |
| dust→solid pointed | 97 | 526 | 9,130 | 1,999 |
| dust→repeater | 11 | 0 | 752 | 299 |
| repeater→dust | 10 | 0 | 659 | 270 |
| repeater→solid | 40 | 0 | 3,940 | 1,225 |
| repeater→repeater | 0 | 0 | 0 | 110 |
| solid→repeater | 33 | 0 | 3,268 | 991 |
| solid→torch (support) | 581 | 3,948 | 36,175 | 10,627 |
| strong solid→dust | 71 | 702 | 8,333 | 1,521 |
| torch→dust | 33 | 418 | 3,222 | 724 |
| torch→repeater | 11 | 0 | 703 | 418 |
| torch→solid above | 159 | 1,291 | 17,992 | 3,351 |
| switch→solid (attached) | 573 | 3,948 | 35,575 | 10,411 |
| switch→dust | 33 | 444 | 3,391 | 764 |
| switch→repeater | 11 | 0 | 719 | 418 |
| switch→torch support (C32) | 132 | 1,289 | 9,134 | 2,624 |

덮지 못한 것은 다음과 같다.

- 2×2×2에는 리피터가 없다(Domain).
- N/S 축 리피터는 교환 대칭 이미지로 Rust에서만 돌았다. 비대칭인 것이 없어 Lean으로
  판정한 기록이 없다.
- 수직 리피터 쌍이 없으므로 리피터 잠금(NoLock 경계)은 다루지 않았다. 잠긴 리피터
  기록은 0건이다.

## 한계와 측정하지 않은 것

- 3×2×2(계획), P2 무작위, P3 실제 출력, P4 회귀는 하지 않았다.
- 리피터 지연은 1로 고정했다. Lean v0는 지연, 잠금, dot 모양, QC, burnout을 다루지
  않는다.
- 비교 대상은 켜짐과 가루 레벨뿐이다. Rust 고체의 `on_count`와 가루 `strength` 같은
  내부 값은 직접 비교하지 않았다.
- 허용 규칙은 테스트에서 다시 구현했다. rsdsl 모델과의 일치는 검사하지 않았다.
- 레버 4개 이상인 세계는 전이 `j>0`만 기록한다. 시작이나 idle이 실패한 전이는
  세지 않고 빠진다.
- Lean 규칙의 수평 대칭성은 증명하지 않았다. 기록하지 않은 대칭 이미지는 Lean으로
  판정하지 않았다.
- 일치는 Lean v0와 Rust의 일치다. Minecraft와의 일치는 확인하지 않았다.

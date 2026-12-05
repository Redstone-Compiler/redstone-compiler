# 차등 테스트 P2–P4와 fresh-start 토치 수정

[`lean_exact_placer_verification.md`](lean_exact_placer_verification.md) 6절 M2의
나머지다. [P1](lean_differential_p1.md)이 찾은 Rust 버그를 고치고, 같은 파이프라인
(`tests/lean_differential.rs` → `lake exe diff-check`)으로 다음을 판정했다.

- P2: 4×4×3 무작위 세계
- P3: 저장소의 NBT 출력
- P4: PR #69 회귀

기준은 master `60e0997`, Lean `v4.36.0`이다.

## 요약

| 항목 | P1(재실행) | P2 | P3 | P4 |
|---|---|---|---|---|
| 세계 | 70,821 동치류 | 10,000 | 60 (NBT 67개 중) | 3 |
| Rust 기록 | 881,189 | 153,586 | 2,665 | 27 |
| `agree`(+`agree-ambiguous`) | 874,118 | 147,982 | 397 | 27 |
| `unenumerated-rust-settled` | | | 2,232 | |
| `both-unstable` | 5,642 | 4,837 | | |
| 불일치 | 1,429 | 767 | 36 | 0 |
| └ Rust 버그 | **0** (전 26) | 0 | 0 | 0 |
| └ Lean 명세 버그 | 0 | 0 | 0 | 0 |
| └ 시간 의존 | 1,429 | 767 | 35 | 0 |
| └ 판정 불가 | | | 1 | |
| 비대칭 이미지 | 0 (전 20) | 0 | | |
| 조각 밖 / 범위 밖 NBT | | | 3 / 4 | |

- "Rust 버그 0"과 "Lean 명세 버그 0"의 근거는 하나다. `settledOn`이 Rust 상태를
  거부한 기록은 모두 burnout이 있는 기록이다. burnout 없이 거부된 기록은 P1–P4
  어디에도 없다.
- Rust가 한계에 걸렸지만 Lean에 정착 상태가 있는 기록은 59건이다(P1 5, P2 45,
  P3 9). 이 기록들에서 Rust를 다른 토치 시작 배정으로 다시 돌렸다. 모든 기록이
  burnout 없이 Lean 정착 상태 중 하나에 도달했다(`alt-agree`). 아래 "alt" 절을
  보라.
- 일치는 Lean v0와 Rust의 일치다. Minecraft와의 일치는 확인하지 않았다.

## 1. Rust 버그 수정: fresh 시작의 토치 갱신 누락

**원인**(P1 문서의 추적과 같음)

- 고체 B의 전원이 같은 cycle 안에 토치의 낡은 강전원에서 가루의 약전원으로 옮겨 간다.
- 그동안 `on_count`가 0을 거치지 않으므로 B에 붙은 토치 T₁에 이벤트가 가지 않는다.
- 큐가 빈 뒤 `run_inner`는 `normalize_signal_levels`가 바뀐 것이 없다고 하면 바로
  끝냈다. 정규화는 가루 세기와 고체 count의 변화만 본다.

**수정**: `src/world/simulator.rs`의 `run_inner`

- 정규화가 아무것도 바꾸지 않았더라도 `has_stale_torch()`가 참이면 토치 재평가를
  예약하고 계속 돈다.
- `has_stale_torch()`는 켜짐 상태가 지지대 전원과 어긋난 토치가 있는지 본다.
- burnout으로 꺼진 채 남은 토치는 어긋난 것으로 보지 않는다.
- 재평가 이벤트는 기존 `enqueue_torch_reevaluations`를 쓴다.

**결과**

- P1 3×1×3의 비대칭 이미지가 20에서 0으로 줄었다. 따라서 기록도 630,894에서
  630,722로 줄었다(이미지 기록 172건이 빠짐).
- 동치류 대표의 판정 수는 바뀌지 않았다. P1의 상자별·경로별 표는 이미지 줄을 빼면
  그대로다.
- Rust 테스트는 이름과 단언을 바꿨다. `divergence_fresh_start_misses_torch_update_in_one_orientation`이
  `fresh_start_reevaluates_torch_whose_support_changed_source`가 되었다. 이제 두 방향
  모두 Lean의 유일한 정착 상태(`missedTorch_settled`, `missedTorch_unique`)와 같다.
- Lean `missedTorch_rejects_rust`는 그대로 둔다. 옛 Rust 기록이 정착 상태가 아님을
  증명한 정리이며, 주석만 "fixed"로 고쳤다.
- 변이 `mfresh`(이 수정만 되돌림)로 다시 돌리면 다음과 같다.
  - P1 3×1×3 이미지가 정확히 20개로 돌아온다(기록 630,894).
  - P2에서 비대칭 이미지 5개가 나온다(기록 153,911).
  - 수정본에서는 둘 다 0이다.

**다른 테스트에 대한 영향**

- `cargo test --release --workspace --all-targets --no-fail-fast`: 통과 557, 실패 2,
  ignored 58.
  - 실패 하나는 master에서 이미 실패하는 `world_to_logic_extracts_d_latch_nbt_as_sequential_node`다.
  - 다른 하나는 그 실행 시점에 P2 고정 수를 아직 넣지 않은 `p2_random_4x4x3_write_fixtures`였다.
    고정 수를 넣은 뒤 `lean_differential` 9개가 모두 통과한다.
- 검증된 NBT, 디코더, DFF, full adder 테스트는 lib 테스트 안에서 모두 통과했다.
- 성능 영향은 측정하지 않았다. `has_stale_torch()`는 큐가 빌 때마다 토치 수에
  비례하는 검사를 한 번 한다.

## 2. P2: 4×4×3 무작위

**샘플러**: `p2_sample`, seed `0x5EED_0002_4443`, SplitMix64

1. 칸마다 아래에서부터 Domain 안의 종류를 가중치로 뽑는다. 가중치는 공기 24,
   고체 24, 가루 16, 토치 4, 리피터 2, 레버 2이고, 방향마다 따로 센다. 아래가
   고체여야 하는 종류는 아래가 고체일 때만 후보다.
2. Support·NoLock·SwitchGap을 어기는 칸을 모두 공기로 바꾸고, 어기는 칸이 없을
   때까지 반복한다. 공기는 다른 칸의 규칙을 깨지 않으므로 결과는 허용 세계다
   (`cell_admissible`).
3. 레버를 3개 이하, 토치·리피터를 8개 이하로 무작위로 줄인다. 이 상한은 Lean 열거
   비용(2^부품 × 입력)을 묶는다.
4. 레버와 부품이 하나 이상 있고, 대칭 동치류가 처음 나온 세계만 쓴다.

- 16,890번 뽑아 10,000개를 얻었다. 분포는 허용 세계 위의 균등 분포가 아니다.
- 세계마다 P1과 같은 세 경로와 NBT 왕복을 기록한다. 대칭 이미지 8개도 모두
  Rust로 돌린다.

**판정** (기록 153,586)

| 경로 | agree | both-unstable | 불일치 |
|---|---|---|---|
| settle | 30,339 | 2,407 | all-off 클럭 547, 동기 진동 40, burnout 23 |
| fresh | 30,881 | 2,430 | 동기 진동 45 (`alt-agree` 45) |
| 전이 | 86,762 | | burnout 112 |

- (세계, 입력) 33,356쌍 중 Lean 정착 상태가 0개인 쌍은 2,430, 1개인 쌍은 30,926이다.
  2개 이상인 쌍은 없다.
- settle 경로의 동기 진동 40건은 13개 세계에서 나왔다. 그 13개 세계는 모두 fresh
  `rust-unstable` 목록에도 있다.
- NBT 가루 모양 19,337칸이 모두 `points`와 같다. 종류·방향은 10,000개 세계 모두에서
  보존된다.

## 3. P3: 저장소의 NBT

**대상**: `test/` 아래 모든 `.nbt` 67개(하위 디렉터리 포함)

- `NBTRoot::to_world`로 읽는다. 블록이 Lean v0 조각 안이면 P1 경로로 돌린다.
- 리피터 지연은 NBT 값을 쓴다. 지연이 2 이상인 리피터는 1개였다. Lean v0는 지연을
  무시한다.
- 시뮬레이터 한도는 긴 디코더 검증기의 4,096 cycle / 2,000,000 event다
  ([`whole_decoder_construct.md`](whole_decoder_construct.md)).
  - Exact 기본값(256 / 50,000)으로 돌리면 `decoder-coordinates-*` 두 개와
    `decoder-whole-exact`의 모든 기록이 한계에 걸린다.
- 레버 수에 따른 입력 범위는 다음과 같다.
  - 8개 이하: 모든 입력 배정
  - 9–63개: seed 고정 walk 65단계. all-off, all-on, 무작위 62개, all-off 순서이며,
    전이는 walk에서 이웃한 쌍이다.
  - walk를 쓴 세계: `adder-carry-chain4` 9개, `alu`, `alu-export` 12개,
    `alu-display-adder8-verified` 16개
- Support·SwitchGap 등을 어기는 세계 11개는 `p3-nbt-inadmissible.jsonl`에 따로 쓴다.
  - 예: `and-gate`, `d-latch`, `rs-latch`, `decoder-digit/exact/layered-verified`,
    `adder8`, `adder2-verified`, `counter/d-flip-flop-global-smoke`
  - 이 세계들은 Rust와 Lean v0가 다를 수 있는 배치를 포함한다. 그래도 아래 표처럼
    불일치는 없었다.

**판정에 쓰지 않은 NBT 7개**

| 분류 | 개수 | 파일 |
|---|---|---|
| 조각 밖: 천장 레버 | 1 | `wall-nor-lane-step-primitive` |
| 조각 밖: `to_world`가 모르는 블록 | 2 | `level`, `test` (예: `minecraft:shroomlight`) |
| 범위 밖: 레버 63개 초과 | 4 | `half-adder`(300), `xor-gate-complex/shortest/simple`(200) |

- 레드스톤 블록, 피스톤, 리피터 잠금 배치(리피터가 수직 리피터 옆구리를 침)는 0개였다.

**열거 상한**

- Lean 정착 상태는 `2^부품 × 점유 칸 ≤ 2^20`일 때만 모두 열거한다.
- 더 큰 세계는 Rust 상태 하나에만 `settledOn`을 평가한다(`unenumerated-*`).
- 그런 세계에서는 "정착 상태가 유일한지"와 "Rust가 한계에 걸렸을 때 Lean 정착
  상태가 있는지"를 판정하지 않는다.

**판정** (판정한 세계 60개, 기록 2,665)

| 판정 | 허용 49개 세계 | 비허용 11개 세계 |
|---|---|---|
| `agree` / `agree-ambiguous` | 291 / 68 | 38 / 0 |
| `unenumerated-rust-settled` | 1,851 | 381 |
| `rust-unstable-ambiguous` (fresh, 전부 `alt-agree`) | 5 | 4 |
| `rust-unstable-initial(all-off lean settled)` | 4 | 8 |
| `burnout-mismatch-ambiguous` (전이) | 5 | |
| `unenumerated-rust-unstable` | | 10 |

- 디코더 9개, 가산기, full adder, NOR·래치·DFF 조각 등 Exact 결과의 모든 기록은
  `settledOn`이 받아들였다.
  - 디코더 9개: `native-exact`, `whole-exact`, `whole-voxel-sat`, `matrix`,
    `coordinates-*` 2개, `digit/exact/layered-verified`
  - 예외는 아래 시간 의존 기록뿐이다.
- 정착 상태가 2개 이상인 (세계, 입력)은 23쌍이다. 모두 래치·DFF·RS 래치다. 순차
  회로에서는 Rust 상태가 그중 하나인지만 보았고, 모두 그중 하나였다.
- 시간 의존 35건의 내용은 다음과 같다.
  - 래치·DFF·RS 래치의 전부 켜진 시작 동기 진동: fresh 9, settle 12
  - 래치·DFF의 전이 5건: 두 입력을 동시에 바꾸는 `j>k` 전이에서 Rust가 토치를
    burnout시킨다. Exact 검증기는 순차 셀에 순서 있는 입력 계획을 쓰므로 이 전이를
    걷지 않는다.
  - `d-flip-flop-global-smoke` 6건(settle 4, fresh 2)과 `counter-global-smoke` 3건
    (settle 2, fresh 1): 전부 켜진 시작에서 한계에 걸린다. NBT에 저장된 토치 상태로
    시작하면 정착하고, `settledOn`이 그 상태를 받아들인다(`alt-rust-settled`).
    - `d-flip-flop-global-smoke`를 단위 테스트가 그 시작으로 여는 것과 같다.
    - settle 경로는 all-off 정착부터 시작하므로 이 경로로 다시 판정하지 않았다.
- 판정 불가 1건: `counter-global-smoke` fresh, 레버 on. 저장 상태 시작에서도
  정착하지 않는다. 토치 63개라 Lean 열거도 하지 않았다.
  - 이 NBT는 "고체를 통과하는 약전원"에 기대는 옛 fixture다. Rust 단위 테스트도
    `#[ignore]`다.
- NBT 가루 모양 13,572칸이 모두 일치한다.

## 4. P4: PR #69 "물리 경로에서 발견한 문제" 1·8·9

출처: [`alu_display_compiler_progress.md`](alu_display_compiler_progress.md)

| 문제 | 내용 | 원래 회귀 테스트 |
|---|---|---|
| 1 | 외부 Cobble 입력의 self hard-power가 정규화·토치 재평가에서 빠짐 | `externally_driven_cobble_survives_normalization_and_controls_torch` |
| 8 | 가루 정규화의 마지막 ON 복구가 전달되지 않음(8bit 가산기 전이 실패) | `normalized_dust_recovery_notifies_downstream_repeater` |
| 9 | Cobble count 정정이 consumer에 전달되지 않음(디코더 NBT 48개 전이 실패) | `normalized_cobble_release_notifies_both_downstream_repeaters` |

**fixture** (`p4_pr69_regressions_write_fixtures`, `p4-pr69.jsonl`)

- 원래 테스트들은 고체나 가루를 외부에서 직접 구동한다. Lean v0의 입력은 레버뿐이라서
  외부 구동 자리에 레버를 둔 세계 3개를 만들었다.
  - 1: 레버 → 지지대 → 바닥 토치
  - 8: 고체 위 가루·가루·가루·리피터·가루, 첫째·셋째 가루 옆에 레버
  - 9: 레버 → 고체 → 수직 리피터 둘
- 같은 테스트가 원래 테스트의 입력 순서를 레버로 다시 걸고 결과를 단언한다.
  사이에 검증기처럼 idle cycle을 둔다.
- 판정: 기록 27건 모두 `agree`다.
- 문제 1의 외부 self hard-power 입력 자체는 v0 입력 밖이다(설계 문서 2.3절).

**변이 실험**: 수정이 없었다면 이 파이프라인이 잡았는가

`tools/lean_diff/simulator_mutants.py`로 수정 하나씩을 되돌리고 P1–P4 fixture를 다시
만들어 판정했다.

| 변이 | 해당 단위 테스트 | `lean_differential` Rust 테스트 | fixture 변화 | Lean 판정 |
|---|---|---|---|---|
| m1 (문제 1) | 2개 실패 | 9개 통과 | 없음 | 기준과 같음 |
| m8 (문제 8) | 1개 실패 | 9개 통과 | 없음 | 기준과 같음 |
| m9 (문제 9) | 1개 실패 | 9개 통과 | `p3-nbt-inadmissible.jsonl` | 전이 16건 `unenumerated-rust-rejected`(실패 칸: 리피터) |

- m9의 16건은 `decoder-digit-verified` 8건과 `decoder-exact-verified` 8건이다.
  꺼진 고체 옆 리피터가 켜진 채 남은 상태를 `settledOn`이 거부했다. PR #69가 디코더
  전이에서 본 증상과 같은 종류다.
- m1은 레버 입력 fixture에서 쓰이지 않는 코드 경로다.
- m8은 정착 값을 바꾸는 기록을 만들지 못했다. 저장된 8bit 가산기의 실패 전이는 알려져
  있지 않다. P3 walk(65단계)와 P4 레버 세계는 그 전이를 지나지 않았거나 레버
  구동에서는 이벤트 경로가 이미 복구를 전달한다. 둘 중 어느 쪽인지는 가리지 않았다.
- 결론: 8·9는 전이 중 이벤트 전달 버그다. S0 판정은 그 결과 정착 값이 틀린 전이가
  기록에 있을 때만 잡는다. 9는 저장소 NBT로 잡았고 8은 잡지 못했다. 8 같은 버그를
  잡으려면 전이 의미론(S1) 비교가 필요하다(설계 문서 6절 P4 계획).

## 5. alt: 한계에 걸린 fresh 기록의 다른 시작

fresh 경로가 cycle·event 한계에 걸리면 `alt_starts`가 같은 레버 입력으로 다른 시작을
시도한다.

- `from_preserving_torch_states_with_limits_and_trace`로 시작한다.
- 토치 10개 이하: 전부 켜진 배정을 뺀 모든 토치 배정을 시도한다.
- 토치가 더 많은 P3 세계: NBT에 저장된 토치 상태 하나만 시도한다.
- burnout 없이 정착한 첫 시작을 기록한다. 없으면 burnout이 있는 첫 시작을 기록한다.

`diff-check`는 그 상태를 `settledOn`으로 판정한다.

| `alt` 판정 | 뜻 | P1 | P2 | P3 |
|---|---|---|---|---|
| `alt-agree` | Lean 정착 상태 중 하나에 burnout 없이 도달 | 5 | 45 | 9 |
| `alt-rust-settled` | 열거하지 않은 세계에서 `settledOn`이 받아들임 | | | 3 |
| `alt-none-settled` | 시도한 시작 모두 한계 | | | 1 |
| `burnout-alt-rejected` | `both-unstable` 클럭: 토치 burnout으로만 멈춤 | 2,837 | 2,430 | |

- 그러므로 "Rust 한계, Lean 정착 상태 있음"의 원인은 시작 상태다. 정착 상태가 없어서가
  아니다.
- P1의 "전부 켜진 시작의 동기 진동" 분류를 기록마다 기계적으로 확인한 셈이다.

## 6. `diff-check` 변경

- **세계 조회**: `World.ofList`(리스트 탐색) 대신 `blockMap`(HashMap)을 쓴다.
  - `def … : World`로 만들면 2인자 함수로 컴파일되어, 부분 적용이 조회마다 맵을 다시
    만들었다. 맵을 값으로 먼저 만든다.
  - 디코더 한 줄의 판정이 4.1 s에서 0.08 s가 되었다.
- **Rust 상태 조회**: HashSet/HashMap을 쓴다.
- **판정 칸**: 박스 전체 대신 점유 칸만 검사한다. 공기 칸은 어떤 상태에서나
  정착이므로 같은 판정이다(`settled_of_settledOn`).
- **열거 상한**: `2^부품 × 칸 ≤ 2^20`. 넘으면 `unenumerated-rust-settled` /
  `-rejected` / `-unstable`로 판정한다.
- **alt**: 레코드의 선택 필드 `alt`(`tried`, `settled`, `rust`)를 읽고
  `…|alt|<판정>|<alt 판정>`으로 센다.
- `World.ofList`와 HashMap 세계가 같은 함수라는 것은 Lean에서 증명하지 않았다.
  fixture가 칸마다 블록을 한 번만 적는다는 가정에 기댄다.

## 재현

```sh
cargo test --release --test lean_differential
cd formal
~/.elan/bin/lake build
~/.elan/bin/lake exe diff-check ../target/lean-diff
```

- Rust 테스트 9개가 모두 통과한다. 8.7–10.6 s, 빌드 제외, 여섯 번 측정.
  - P2만 따로 돌리면 4.8–5.5 s다.
- fixture 8개는 합계 약 210 MB다. P1 156 MB, P2 38 MB, P3 16 MB, P4 6 KB.
- `diff-check`는 13.6–13.9 s(두 번 측정, 단일 스레드)이고 exit 0이다.
- 이 문서의 수치는 모두 `diff-check` 요약에서 가져왔다.

변이 실험은 다음 순서로 한다.

```sh
python3 tools/lean_diff/simulator_mutants.py m9
LEAN_DIFF_DIR=/tmp/lean-diff-m9 cargo test --release --test lean_differential
(cd formal && ~/.elan/bin/lake exe diff-check /tmp/lean-diff-m9 --examples 0)
git checkout -- src/world/simulator.rs
```

## 한계와 측정하지 않은 것

- P2 분포는 균등하지 않다. 레버 ≤ 3, 부품 ≤ 8로 자른 세계만 본다.
- P3 대형 세계는 Rust 상태 하나만 판정한다. 그 세계들의 정착 상태 유일성은 판정하지
  않았다.
- 레버가 많은 P3 세계는 walk 65단계만 걷는다.
- 리피터 지연·잠금, burnout, 전이 순서는 S0 밖이다. 문제 8 같은 전이 버그는 위
  변이 실험처럼 놓칠 수 있다.
- 설계 문서 2.5절의 "고치지 않았다" 문장은 이 PR에서 고치지 않았다. 다른 세션과의
  충돌을 줄이려고 설계 문서는 6·7절만 바꿨다.
- 인게임 확인은 하지 않았다.

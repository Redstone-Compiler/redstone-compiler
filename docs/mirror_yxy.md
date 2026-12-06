# S0의 y거울·xy거울 불변성과 Φ의 거울 닫힘

Exact 배치기의 기본 거울 lex-leader 규칙(`box_symmetry`, `dsl::mirror_tuples`)은 x거울,
y거울, xy거울(180° 회전) 세 사상을 쓴다. 지금까지는 S0의 x거울만 Lean으로 증명했고
(`Mirror.settled_mirror_iff`, [`exact_dominance.md`](exact_dominance.md) 3절 "B 거울"),
y·xy는 가정이었다. 이 문서는 그 가정을 정리로 바꾼 결과와, 아직 남은 가정을 정리한다.

## 1. 결과 요약

- **S0의 y거울 불변성 증명.** `MirrorY.settled_mirror_iff`, `MirrorY.implementsAll_mirror`.
  x거울과 같은 틀이다. 남↔북을 바꾸는 방향 재명명 `f4`, `f6`, `fA`, `fB`와 칸 사상
  `refl p = (x, −y, z)`를 두고, 관계마다 `conn`, `points`, `strongPowered`, `dustPowered`,
  `blockPowered`, `drivesDust`, `dustNeighbors`, `dustTarget`, `repeaterInput`,
  `cellSettled`의 거울 보존을 보였다. `dustNeighbors`는 목록 순서가 바뀌므로
  `[east, west, north, south]`가 `Dir4.all`의 순열임(`MirrorY.all4_perm`)에서 순열을 얻고,
  `Mirror.foldl_max_perm`으로 `foldl max`에 넘겼다.
- **S0의 xy거울(180° 회전) 불변성 증명.** `MirrorXY.settled_mirror_iff`,
  `MirrorXY.implementsAll_mirror`. 모든 수평 방향을 반대(`Dir4.opposite`)로 바꾸는 사상을
  직접 정의하고, 그것이 y거울 다음 x거울과 같음(`MirrorXY.mw_eq`)을 보여 두 정리를
  합성했다.
- **Φ의 거울 닫힘은 측정이다.** Lean 정리가 아니다. 작은 상자 12개에서 Φ(기본 Φ, 거울
  규칙 끔)의 해 집합 S를 전수 열거해 x·y·xy 거울 상이 모두 S 안임을 확인했다(반례 0).
  같은 테스트가 기본 거울 규칙이 S의 부분집합만 남기고 모든 궤도에서 하나 이상 남기며
  최솟값을 바꾸지 않음도 확인한다.
- **시뮬레이터의 "거울 비대칭"(exact_dominance.md 4.3절)은 물리 비대칭이 아니었다.**
  리피터가 낡은 값을 남기던 Rust 시뮬레이터 버그(99b75e9, merged-dust 18건과 같은 버그)
  때문이었다. 버그는 레버 두 개를 한 번에 바꿀 때 **구동 순서**에 반응했다. 거울과는
  무관하게 원 배치도 레버 순서를 바꾸면 같은 전이에서 떨어진다. 고친 뒤에는 그 V 배치
  2개가 V에 들어오고(NOR 34,830 → 34,832), 거울 상이 V를 벗어나는 경우는 0이다.

모두 `sorry`·`native_decide` 없이 `lake build`와 `lake exe site-export`를 통과한다. 새
정리는 `Audit.lean`에 공리 가드(`propext`, `Quot.sound`)를 더했다.

## 2. Lean 정리

파일: `formal/RedstoneFormal/Domain/MirrorY.lean`(기존 `Domain/Dominance.lean`의 `Mirror`는
건드리지 않았다).

| 정리 | 내용 |
|---|---|
| `MirrorY.{conn,points,strongPowered,dustPowered,blockPowered,drivesDust,repeaterInput,cellSettled}_mirror` | 관계별 y거울 보존 |
| `MirrorY.all4_perm`, `MirrorY.dustNeighbors_mirror` | 가루 이웃 목록은 거울 뒤 순열 |
| `MirrorY.dustTarget_mirror` | `foldl max`의 순열 불변(`Mirror.foldl_max_perm`)으로 가루 목표 준위 보존 |
| `MirrorY.settled_mirror_iff` | `Settled (mw w) (stComp st refl) (input ∘ refl) ↔ Settled w st input` |
| `MirrorY.implementsAll_mirror` | 거울 세계가 같은 함수를 구현(레버·관측도 거울) |
| `MirrorXY.fB_eq`, `MirrorXY.mw_eq` | 180° 회전 = x거울 ∘ y거울 |
| `MirrorXY.settled_mirror_iff`, `MirrorXY.implementsAll_mirror` | 180° 회전 불변성 |

`lex_leader_preserving`(Dominance.lean)에 넣을 사상 족 {x, y, xy}의 S0 쪽 조건은 이제 모두
정리다.

## 3. Φ의 거울 닫힘: 측정과 남은 가정

lex-leader가 최적값을 보존하려면 (1) 비용이 같고(블록 수: 자명), (2) S가 각 사상에 닫혀
있어야 한다. (2)의 S는 물리 정답 집합 V가 아니라 **Φ의 해 집합**이다. S0 불변성은
"V가 거울에 닫혀 있다"를 주지만 "Φ가 닫혀 있다"는 주지 않는다. Φ의 문장 하나하나가 방향
대칭인지는 rsdsl 모델(`exact_placer.rsdsl`)과 접지(`dsl.rs`)의 성질이고, 그 Lean 전사
(`GeoPhi.lean` 등)로 닫힘을 증명하는 일은 이번 범위 밖이다.

측정: `exact/mirror_closure.rs::box_mirrors_keep_phi_closed_exhaustively`(기본 테스트,
약 26초). 자유 핀, 기본 설정, `box_symmetry = None`으로 S를 열거한다. 2026-12-06 측정.

| 상자 | 넷리스트 | \|S\| | 최소 | 적용 거울 | 상이 S 밖 | 규칙이 남긴 수 | 궤도 누락 |
|---|---|---|---|---|---|---|---|
| 1×3×2 | 인버터 | 136 | 3 | y | 0 | 91 | 0 |
| 2×2×2 | 인버터 | 2,060 | 3 | x, y, xy | 0/0/0 | 544 | 0 |
| 2×3×2 | 인버터 | 144,946 | 3 | x, y, xy | 0/0/0 | 47,904 | 0 |
| 1×4×3 | 인버터 | 78,542 | 3 | y | 0 | 39,505 | 0 |
| 2×3×2 | 버퍼 | 121,450 | 3 | x, y, xy | 0/0/0 | 67,393 | 0 |
| 1×4×2 | NOR | 200 | 4 | y | 0 | 100 | 0 |
| 1×4×2 | OR | 64 | 4 | y | 0 | 64 | 0 |
| 2×3×2 | NOR | 40,248 | 4 | x, y, xy | 0/0/0 | 13,956 | 0 |
| 2×3×2 | OR | 15,136 | 4 | x, y, xy | 0/0/0 | 9,864 | 0 |
| 1×5×2 | OR | 392 | 4 | y | 0 | 388 | 0 |
| 1×6×2 | AND | 48 | 9 | y | 0 | 24 | 0 |
| 1×6×2 | NAND | 32 | 10 | y | 0 | 16 | 0 |

dx = 1인 상자에는 x·xy 거울이 없다(`mirror_tuples`와 같다). 모든 행에서 규칙이 남긴 최솟값은
S의 최솟값과 같다.

남은 가정(정확한 진술):

1. **기본 Φ의 거울 닫힘.** 자유 인스턴스(`dominance::free_instance`)에서, 기본 설정의 Φ 해
   집합이 x·y·xy 거울에 닫혀 있다. 위 상자들에서 전수로 확인했고 Lean 정리는 없다.
2. **다른 모드의 닫힘.** merged dust(`lazy_dust_merge`, A 등급 `apply_fast_optimal`)는 지연
   루프 절이 해마다 추가되어 CNF 열거로 S를 얻을 수 없어 이 테스트가 덮지 않는다.
   `timing`, `class_cnf` 등 다른 플래그도 측정하지 않았다.
3. **고정 핀 인스턴스.** 거울 규칙은 자유 인스턴스에서만 켜진다. XOR2 = 20의 N4처럼 입력
   자리를 쪼개 거울 규칙을 켠 채 두는 논증(`split_input_sites`)은 쪼갠 자리 집합이 거울에
   닫혀 있다는 별도 조건을 쓴다([`fast_optimal_xor_closed.md`](fast_optimal_xor_closed.md)).
   그 조건은 이 문서가 다루지 않는다.

그래서 "y/xy 거울을 가정한다"던 최적성 주장(A 등급, XOR2 = 20, S 탐색)의 가정은 이제
"S0는 x·y·xy 거울 불변(증명됨) + Φ가 그 거울에 닫혀 있음(측정)"이다.

## 4. 시뮬레이터 비대칭의 원인

exact_dominance.md 4.3절의 1×4×3 NOR 배치(리피터 북향, 레버 두 개가 z = 2 고체에 붙음,
출력은 (0,0,2) 토치)를 `mirror_closure.rs::mirror_asymmetry_nor_1x4x3`(ignored 진단)로
다시 돌렸다. 출력 토치의 전이 `j → k`(사이에 idle) 표에서, 99b75e9 이전 시뮬레이터는
전이 1 → 2(한 레버가 꺼지고 다른 레버가 켜짐)에서 NOR 출력이 1로 남는 경우가 있었다.

| 시뮬레이터 | 원 배치, 레버 순서 (y1, y3) | 원 배치 (y3, y1) | y거울 (y2, y0) | y거울 (y0, y2) |
|---|---|---|---|---|
| 99b75e9 이전 | 정상 | 1 → 2에서 1 | 정상 | 1 → 2에서 1 |
| 현재 | 정상 | 정상 | 정상 | 정상 |

`drive_inputs_with_limits`는 레버를 목록 순서대로 바꿔 같은 틱에 넣는다. V 열거는 레버를
칸 번호 순서로 나열하므로, 거울을 거치면 먼 쪽 레버가 먼저 구동되어 버그가 드러났다.
현상은 레버 순서에 달려 있었고 거울에 달려 있지 않았다. 현재 master에서
`DOM_V_DEBUG=1 REPR_BOXES=1x4x3:2 dominance_v_census`는 NOR |V_free| = 34,832, 거울 반례
0이다(99b75e9 이전 시뮬레이터로 되돌리면 34,830, 거울 반례 2로 재현된다).

물리 해석: 실제 게임에서 레버 둘을 같은 틱에 뒤집는 일은 없고, 전이 검사가 보는 것은
시뮬레이터의 사건 순서다. S0(정착 의미론)에는 갱신 순서가 없어 거울 불변이 정리로
성립한다. 틱 의미론(S1, `Tick.lean`·`Run.lean`)의 거울 불변성은 증명하지 않았다.

## 5. 재현

```sh
cd formal && ~/.elan/bin/lake build && ~/.elan/bin/lake exe site-export
cargo test --release --lib mirror_closure -- --nocapture
cargo test --release --lib mirror_asymmetry_nor_1x4x3 -- --ignored --nocapture
# V 전수(공유 CPU 잠금 안에서)
DOM_V_DEBUG=1 REPR_BOXES=1x4x3:2 cargo test --release --lib dominance_v_census -- --ignored --nocapture
```

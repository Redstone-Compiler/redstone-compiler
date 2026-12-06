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
  **후속(트랙 T3b, 6절):** Lean으로 옮긴 Φ에 대해서는 이제 증명이다
  (`PhiMirror.PhiSol.map`, `PhiMirror.mirror_rule_preserving`). 기본 모드와 merged-dust
  모드, timing, 지연 루프 절을 모두 덮는다. 남은 신뢰는 6.4절에 적었다.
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

**후속(트랙 T3b):** 1과 2는 Lean으로 옮긴 Φ에 대해 증명됐다(6절). 위 측정은 이제 Rust
CNF가 Lean 전사와 같은 집합을 낸다는 쪽의 교차 확인으로 남는다. 3은 6.3절에서 핀 집합에
대한 조건 하나로 줄었다.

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

## 6. Lean Φ의 거울 닫힘 (트랙 T3b, 2026-12-06)

3절의 가정 1·2를 Lean으로 옮긴 Φ에 대한 정리로 바꿨다. SAT는 쓰지 않았다. 파일은
`formal/RedstoneFormal/Domain/PhiMirror.lean`이다. 기존 파일은 고치지 않았고(`Audit.lean`,
`RedstoneFormal.lean`에 import와 공리 가드만 더함), `sorry`·`native_decide` 없이
`lake build`와 `lake exe site-export`(sorry 0, native 0, audited 594/594)를 통과한다.

### 6.1 무엇을 증명했나 (증명됨)

세 층으로 나눴다.

1. **추상층(기하 없음).** 칸의 대합(involution) σ를 따라 해를 옮기는 `elecMap`, `justMap`,
   `kindsMap`, `torchesMap`을 정의했다. 칸 c는 σ c가 지던 값을 진다.
   - `eagerPhi_map`: `EagerPhi m cfg K T E J`(건전성, 토치 규칙, `StrongExplained`, 정당화
     순서, 토치 단계, 정수 범위, 커버리지, `Unpowered`, `KindsCover`)는 **임의의 모드 m과
     순서 설정 cfg**에서 보존된다.
   - `timing_map`: 규칙 "타이밍"이 보존된다.
   - `founded_strong_map`: 강전원 그래프에서의 기초성(지연 루프 절, 모든 region cut과
     동치: `founded_iff_regionCut`)이 보존된다.
2. **기하층.** `HInv`는 수평 대합이다. σ와 네 수평 방향의 순열 g를 묶고, 다음을 요구한다.
   - `σ (p.step e) = (σ p).step (g6 g e)`(위·아래 고정)
   - g는 반대 방향을 보존하고, 수직 방향 쌍을 보존한다.
   
   `img`는 세계를 거울에 비춘다(토치·레버·리피터 방향도 돌림). 다음을 증명했다.
   - `feeds_img`: rsdsl의 여섯 규칙 "전원 관계: …"(`GeoPhi.feeds`)가 거울과 교환한다.
     `hard_img`, `strong_img`, `conn_img`, `points_img`도 같다.
   - 그 결과 `toElectrical_img`, `kindsOf_img`, `torchesOf_img`가 성립한다. 거울 세계의
     Φ 어휘는 원래 어휘를 σ로 옮긴 것과 **같다**(구조체 등식).
   - 다음도 보존된다.
     - `support_img`: 받침 규칙 두 개
     - `dustCovered_img`: merged-dust의 경우별 가루 절
     - `noRepeaterLock_img`, `noSwitchSide_img`: 이번에 새로 전사한 방향 의존 금지 규칙
       두 개(rsdsl "리피터가 다른 리피터 옆구리를 치면 잠김 → 금지", "스위치 옆 블록의
       약전원은 …")
3. **인스턴스와 핀.** `Pins`는 인스턴스의 공개 계약이다. 상자, 클래스 진리표, 입력 클래스와
   레버 자리, 출력 자리와 클래스를 담는다. `PhiSol m cfg fl P κ pw J`는 한 인스턴스의 Lean Φ
   전체다.
   - 상자 밖은 공기(`@outside(Air)`)이고, 리피터의 입출력 칸은 상자 안이다(`Kind` 정의역).
   - 받침 규칙, 위의 금지 규칙 두 개, `EagerPhi`
   - 스위치는 자기 입력 신호만 싣는다. 레버 자리 제한이 있고, 입력마다 스위치가 정확히
     하나다.
   - 출력 관측
   - 플래그로 켜는 규칙(`Flags`): 타이밍, 지연 루프 절, 가루 경우별 절
   
   **`PhiSol.map`**: 인스턴스 P의 해를 H로 비추면 **비춘 인스턴스 `P.map H`**의 해다. 레버
   자리·출력 자리·상자를 σ로 옮긴 인스턴스이고, 같은 m, cfg, fl을 쓴다. 핀이 비대칭인
   인스턴스에서도 성립한다. 닫힘에 필요한 것은 `P.map H = P` 하나다.

자유 인스턴스(`freePins`)는 다음과 같다.

- 입력 자리: 기본 자리, 즉 수평 경계의 모든 칸 × 다섯 붙는 방향
- 출력 자리: 상자 안 아무 데나
- 고정·주어진·막힌 칸 없음

세 상자 거울은 다음과 같다.

| 거울 | 정의 | `mirror_tuples` |
|---|---|---|
| `mirrorX W` | x ↦ W−1−x, 동↔서 | `flip_x` |
| `mirrorY L` | y ↦ L−1−y, 남↔북 | `flip_y` |
| `mirrorXY W L` | (x, y) ↦ (W−1−x, L−1−y), 모든 수평 방향 반대 | 180° |

| 정리 | 내용 |
|---|---|
| `freePins_map_x`, `_y`, `_xy` | 세 거울이 자유 인스턴스를 바꾸지 않음 |
| `phiSet_closed` | **자유 인스턴스의 Lean Φ 배치 집합(`PhiSet`, `Kind` 사영)이 세 거울에 닫혀 있음** |
| `blocks_mirror` | 비공기 블록 수(레버 포함, `OptCert.boxCost`)가 같음 |
| `mirror_rule_preserving` | 세 거울의 임의 부분 목록 gs, 임의 키 K, "모든 g ∈ gs에 K κ ≤ K (g κ)"가 함의하는 임의 규칙 R은 Lean Φ 위에서 최적성 보존(`lex_leader_partial`) |
| `mirror_rule_budget` | 같은 내용의 예산 형태: 규칙을 더해도 "블록 ≤ k인 배치가 있음"의 참거짓이 같음 |
| `mirrorX_img` | x 상자 거울은 S3의 `OptCert.mirrorWorld`(블록은 `Mirror.fB`)와 같은 사상 |

`mirror_rule_preserving`의 R에는 Rust 규칙이 그대로 들어간다. Rust 규칙
"대칭 제거: 상자를 뒤집은 배치 가운데 사전순으로 앞선 것만"은 다음과 같이 동작한다.

- 비교 대상: 칸 순서대로 채움 비트(또는 `mirror_torches`일 때 토치 비트)를 c와 m(c) 사이에서
  비교한다.
- 위의 `kmap`: c의 비트를 σ c의 비트로 옮긴다.
- 그래서 그 절은 "bits(κ) ≤lex bits(g κ)"이다.
- 이것이 `lexLe_iff_bin_le`로 `K κ ≤ K (g κ)`가 된다.
- dx = 1이나 dy = 1이면 거울을 건너뛴다. 이것은 gs가 부분 목록인 경우다.

이 대응 자체는 **논증**이다(절의 비트 사슬은 Lean으로 전사하지 않았다).

### 6.2 모드

| 설정 | `PhiSol` 인자 | 덮음 |
|---|---|---|
| 기본 Φ | `Mode.formula`, rank/stage 켬 | 증명됨 |
| `rank_levels = 0`(지연 비순환) | `fl.lazy = true` | 증명됨 |
| merged dust(`lazy_dust_merge`, A 등급 `apply_fast_optimal`) | `Mode.mergedDust`, `cfg.mergedDust`, `fl.lazy`, `fl.dustCover` | 증명됨 |
| `timing` | `fl.timing = true` | 증명됨 |
| `graph_mask_power`, `bus_label_equality` | `EagerPhi`의 m이 임의이므로 `Modes.lean`의 모드 모두 | 증명됨(전사된 부분) |
| `case_rank_levels > 0` | 규칙 "경우별 전원 순위"는 전사 안 됨 | 덮지 않음 |

### 6.3 고정 핀 인스턴스(N4의 `split_input_sites`)

`PhiSol.map`은 핀을 함께 옮긴다. 그래서 거울 규칙을 켠 채 입력 자리를 쪼개는 논증에
필요한 조건은 정확히 "쪼갠 자리 집합으로 만든 `Pins`가 그 거울에서 `P.map H = P`"이다.
자리 목록에 대한 유한 사실이다. N4·L0의 구체적 자리 집합에 대해서는 이번에 확인하지 않았다
([`fast_optimal_xor_closed.md`](fast_optimal_xor_closed.md)의 기존 논증 그대로).

### 6.4 남은 신뢰

정확한 목록이다. 앞의 것일수록 무겁다.

1. **Rust CNF = Lean 전사 (가정, 일부 감시).** 증명된 것은 Lean `PhiSol`이 닫혀 있다는
   것이다. 실제 해 집합은 Rust 접지기가 `exact_placer.rsdsl`에서 만든 CNF의 해 집합이다.
   - **해시 감시:** `Phi.lean`의 `transcribedRsdsl` 목록에 든 rsdsl 항목은
     `tests/lean_rule_drift.rs`가 본문 해시로 감시한다. 본문이 바뀌면 테스트가 실패한다.
     - 건전성, 토치 규칙, 전원 관계 6개, 받침 규칙 2개
     - 스위치 입력, 커버리지, 정당화, 타이밍
     - `Strong`/`Hard`/`Stick`/`Conn`/`Points`
   - **해시가 잡지 못하는 것:** 해시는 변경만 잡는다. 전사가 처음부터 맞는지는 손 검토다.
     접지(`dsl.rs`)가 규칙을 문면대로 펼치는지도 가정이다. `mirror_closure.rs` 측정(3절)이
     이 가정의 교차 확인이다.
2. **이번에 새로 전사한 항목 (가정, 해시 감시 없음).** `transcribedRsdsl`에 넣지 않았다. 넣으려면
   Rust 테스트가 출력하는 해시가 필요하다.
   - `NoRepeaterLock`, `NoSwitchSide`
   - "입력마다 스위치는 정확히 하나"
   - "출력: 허용된 위치에서 관측"(클래스 진리표와 같은 전원으로 단순화)
   - `@outside(Air)`, 리피터 `Kind` 정의역의 `has(step(c, ±d))`
   - 자유 인스턴스의 자리 정의(`default_input_sites`, 출력은 모든 칸)
3. **전사하지 않은 rsdsl 규칙 (논증).** 자유 인스턴스에서 활성일 수 있는 규칙들이다.
   모두 칸별이거나 개수 조건이다. 칸 종류를 `gK`가 보존하는 술어(공기·고체·가루·토치·
   리피터·스위치 여부, 클래스)로만 읽고, 관계는 두 끝이 σ로 함께 옮겨진다. 그래서 σ로
   옮긴 해가 그대로 만족한다. 대상 규칙은 다음과 같다.
   - 신호 클래스 층: `Sig`/`Carries`/`Label`/`LabelsMatch`/`SignalSubset`, "차 있는 칸만
     신호를 실음", "'꺼짐' 신호는 블록만", "토치는 반드시 꺼짐이 아닌 신호를 실음"
   - "받침의 켜짐을 설명하는 희소 신호 집합은 이웃에 있어야 함"
   - 대칭 제거 4개: 기여 원천 하나, 순위·단계 0 정규화 3개
   - 하한(`min_torches`, `min_blocks`), 개수 상한(`max_blocks`, `max_repeaters`)
   - `require_useful`, "타이밍: 출력은 정해진 틱 안에 도착"
   
   Lean 정리는 없다. 다만 위 `eagerPhi_map`과 같은 모양이라 옮기기 쉽다.
4. **Rust가 더하는 함의 절 (증명됨/측정, 별도 문서).** proven pruning(C12/C17/C18),
   `static_block_bound`, region cut, `class_cnf`는 해를 보존한다고 주장하는 절이다. 해를
   하나도 버리지 않으면 S는 Φ 집합 그대로라 닫힘이 유지된다. C12/C17/C18과 region cut은
   Lean 정리([`exact_proven_pruning_speed.md`](exact_proven_pruning_speed.md),
   `regionCut_of_founded`), 블록 하한은 `block_bound_sound`(정착 배치 대상)이다.
   `class_cnf`는 [`fast_optimal_class_cnf.md`](fast_optimal_class_cnf.md)의 근거를 따른다.
5. **D1/D2/D3와의 합성.** `dominance_pipeline`에서 거울이 D1·D2 조건을 지킨다는 가정은
   이번 범위 밖이다(측정: [`exact_dominance.md`](exact_dominance.md) 4.1절).
6. **물리 대응.** Lean Φ의 해가 물리적으로 맞는지(G1, `Reach15` 등)는 거울 닫힘과
   무관하다. 거울 규칙의 최적성 보존은 "Φ 안의 최솟값"에 대한 것이다.

요약하면 다음과 같다.

- 바뀐 것: 거울 lex-leader 규칙이 기대던 "Φ가 x·y·xy 거울에 닫혀 있음"이 측정에서 정리가
  됐다. Lean 전사된 Φ에 대해, 기본·merged·timing·지연 루프 모든 모드에서다.
- 남은 것: 전사의 충실성(1, 2), 전사 밖 규칙의 대칭(3, 논증)이다.

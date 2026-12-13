# 탐색 증명 트리와 증명된 검사기 (트랙 S0)

`docs/fast_optimal_roadmap.md` 3절 트랙 S의 첫 단계다. 자체 최적 배치 탐색기가 내놓을 **증명 트리**의 문법과,
그 트리를 받아 "예산 `b` 이하의 배치가 없다"를 판정하는 **Lean 검사기**와 그 건전성 정리를 만들었다.
LRAT과 같은 구조를 절(clause) 대신 도메인 수준(칸 종류, 받침, 하한 정리)에서 만든 것이다.

| 파일 | 내용 |
|---|---|
| `formal/RedstoneFormal/SearchSpec.lean` | 종류 번호, 상자, 부분 배정 `Dom`, 확장 `Ext`, 명세 `Realizes`/`NoLayoutWithin` |
| `formal/RedstoneFormal/SearchCheck.lean` | 전파기 등록부, 트리 문법 `Tree`, 검사기 `check`, `check_sound`, 커널 예제 |
| `formal/SearchTreeCheck.lean` | `lake exe search-check`: JSON 트리 → `VERIFIED`/`REJECTED` |
| `src/.../spec_search/fast_opt_s0.rs` | 시험 전용 Rust 방출기(검증되지 않은 탐색), `target/search-trees/*.json`을 쓴다 |

## 1. 명세: 트리가 반박하는 것

인스턴스 `I = (상자 sx×sy×sz, 입력 수 n, 출력 함수 목록)`과 예산 `b`에 대해

```lean
def NoLayoutWithin (I : Instance) (b : Nat) : Prop :=
  ¬ ∃ w, Realizes I w ∧ blocks w I.box.cells ≤ b
```

`Realizes I w`는 `block_bound_support_staged`(`Domain/SupportBound.lean`)의 가정과 **같은 것**에 하나를 더한 것이다.

- 상자 밖은 공기(유한 세계, 칸 목록은 상자 칸 `Box.cells`, 중복 없음 `Box.cells_nodup`).
- `Staged w i0 stage`(어떤 `i0`, `stage`), `Attached w`(토치·레버는 블록에 붙음), `DustOnSolid w`.
- **추가:** `RepeaterOnSolid w`. 리피터 아래 칸은 블록이다. rsdsl 규칙("가루·리피터·바닥 토치는 아래 칸이 블록이어야 함")과
  같고, Exact가 내는 모든 배치가 만족한다. 이 가정이 붙으므로 정리의 주장은 그만큼 약하다(이 가정을 어기는 배치는 다루지 않는다).
- 레버 목록 `ls`(중복 없음, 길이 `n`, 레버 `k`는 입력 비트 `k`를 읽음 `LeverBits`), 모든 입력에서 정착 상태 존재,
  출력 `outs : List (Pos × (Nat → Bool))`, `outs.map Prod.snd = I.outs`, 각 출력은 가루·리피터·토치 칸에서 모든 정착 상태가 함수값을 보임
  (`OutCell`, `ImplementsAll`).

토치 목록은 명세에 넣지 않고 상자 칸에서 걸러 만든다(`bound_sound` 안). 출력 위치는 존재 양화라 탐색이 정하지 않아도 된다.

## 2. 부분 배정과 확장

칸마다 아직 허용된 블록 종류 17개의 비트 마스크를 둔다(`Dom := Pos → Nat`).

| 비트 | 종류 |
|---|---|
| 0 | 공기 |
| 1 | 블록 |
| 2 | 가루 |
| 3–7 | 토치(바닥, 동, 서, 남, 북 벽) |
| 8–11 | 리피터(동, 서, 남, 북) |
| 12–16 | 스위치(바닥, 동, 서, 남, 북 벽) |

`Ext d w := ∀ p, (d p).testBit (kindIdx (w p))`. 뿌리 배정 `baseDom I`는 상자 안 모든 종류, 밖은 공기만이며,
`ext_baseDom : Realizes I w → Ext (baseDom I) w`. `Dom.restrict d q m`은 칸 `q`를 `d q ∩ m`으로 좁힌다.

## 3. 트리 문법

```lean
inductive Tree where
  | bound (fuel : Nat)                 -- 잎 (a): blockBoundSupp n fs fuel > b
  | budget                             -- 잎 (c): 공기를 뺀 칸 수 > b
  | levers                             -- 스위치를 허용하는 칸 수 < n
  | noOut                              -- 출력이 있는데 가루·토치·리피터를 허용하는 칸이 없음
  | noTorch (k x y : Nat)              -- 출력 k가 x ⊆ y에서 1 → 0이고 토치를 허용하는 칸이 없음
  | empty (p : Pos)                    -- d p = 0
  | prop (r : Nat) (p : Pos) (t : Tree) -- 잎 (b): 전파기 r을 칸 p에서 실행하고 t로
  | split (p : Pos) (m : Nat) (yes no : Tree) -- 칸 p를 m과 그 여집합으로 나눔
```

- **분할은 이진이고 항상 빠짐없다.** `yes`는 `d p ∩ m`, `no`는 `d p ∖ m`을 본다. 여러 갈래는 `split`의 사슬로 쓴다.
  따로 확인할 조건이 없다(유한 분할 검사가 필요 없음).
- **하한 잎 `bound`**: `block_bound_support_staged`(`blockBoundSupp`, 레버·토치·토치 받침·배선·배선 받침)를 그대로 쓴다.
  `noTorch`는 `Domain/Monotone.lean`의 `torch_of_not_monotone`(토치 없는 세계는 단조 함수만 구현)을 쓴다.
  `TorchBound.lean`의 `drops < 2^k`는 아직 잎으로 넣지 않았다(토치 개수 하한이 1보다 큰 경우에만 쓸모가 있어 S2에서 붙인다).
- **예산 잎 `budget`**: 공기를 허용하지 않는 상자 칸이 `b`보다 많다.
- **전파 `prop`**: 등록부 `props`의 `r`번 전파기를 부른다. 지금 둘이다.
  - `prune-unsupported`(0번): 칸 `p`에서, 받침 칸(`needs`: 가루·리피터·바닥 토치·바닥 스위치는 아래, 벽 토치·벽 스위치는 붙은 쪽)이
    블록을 허용하지 않는 종류를 지운다.
  - `force-support`(1번): `p`에 허용된 모든 종류가 같은 방향 `e`의 블록을 필요로 하면(`Dir6.all` 순서로 첫 방향),
    `p.step e`를 블록으로 좁힌다. 상자 밖이면 그 칸이 빈 집합이 되어 `empty` 잎으로 닫힌다.
- **대칭**: 이번 단계에서는 넣지 않았다. `Mirror.settled_mirror_iff`(x 거울)를 쓰는 규칙
  `mirror t`("거울상 부분 배정에 대한 트리")는 상자 좌표를 `x ↦ sx-1-x`로 옮기는 정리가 따로 필요해서 S2로 미룬다.

## 4. 검사기와 정리

```lean
def checkWith (reg : List Propagator) (I : Instance) (b : Nat) (t : Tree) : Bool :=
  checkAt reg I b (baseDom I) t
def check (I : Instance) (b : Nat) (t : Tree) : Bool := checkWith props I b t

theorem checkWith_sound {reg : List Propagator} {I : Instance} {b : Nat} {t : Tree}
    (h : checkWith reg I b t = true) : NoLayoutWithin I b

theorem check_sound {I : Instance} {b : Nat} {t : Tree} (h : check I b t = true) :
    NoLayoutWithin I b

theorem optimal_of_check {I b t} (h : check I b t = true) {w : World} (_hw : Realizes I w)
    (hcount : blocks w I.box.cells = b + 1) :
    (∀ w', Realizes I w' → b + 1 ≤ blocks w' I.box.cells) ∧ blocks w I.box.cells = b + 1
```

증명은 `checkAt_sound`(트리에 대한 귀납, 불변식 "현재 배정을 확장하는 예산 안의 실현 배치는 없다")와 잎별 보조정리
(`budget_sound`, `levers_sound`, `noOut_sound`, `noTorch_sound`, `bound_sound`)로 되어 있다.
`sorry`·`native_decide`가 없고, `Audit.lean`이 `check_sound`, `checkWith_sound` 등 12개의 공리를 `[propext, Classical.choice, Quot.sound]`
(전파기 둘은 `[propext, Quot.sound]`)로 고정한다.

커널 예제(`decide +kernel`):

- `inverter132_no_two_blocks : NoLayoutWithin inverter132 2` — 인버터 1x3x2, 뿌리의 `bound 6` 잎 하나.
- `inverter111_none : NoLayoutWithin inverter111 5` — 1칸 상자에서 `split`, `prop`, `empty`, `noTorch`를 모두 쓰는 손 트리.

최적성 주장은 "예산 `b` 트리가 `check`를 통과" + "`b+1` 배치가 `Realizes`"다. 뒤쪽은 지금 M3 cert-check(정착 상태 존재)가 일부만
덮는다. `ImplementsAll`의 "모든 정착 상태" 부분과 `Staged`는 Lean의 `PhiStaged`/G1 결과로 Exact 해에 대해 얻을 수 있으나,
이 둘을 JSON 배치 하나에 대해 자동으로 엮는 실행 파일은 아직 없다.

## 5. JSON 형식과 `lake exe search-check`

```json
{"format": "s0-search-tree/1", "box": [1, 3, 2], "inputs": 1, "outputs": [1], "budget": 2,
 "nodes": [ {"leaf": "budget"},
            {"prop": "prune-unsupported", "cell": [0, 0, 0], "then": 0},
            {"split": [0, 1, 0], "mask": 1, "yes": 1, "no": 0} ]}
```

- `outputs`는 진리표 마스크(비트 `c` = 입력 경우 `c`의 값, 입력 `k` = `c`의 비트 `k`). 검사기는 `f x = mask.testBit (x % 2^n)`으로 함수를 만든다.
- `nodes`는 자식이 먼저 나오고 앞 번호만 참조하며, 마지막 노드가 뿌리다. 같은 하위 트리를 여러 번 참조할 수 있다(DAG).
  깊은 JSON 중첩을 피하고, 공유를 허용하기 위해서다. 검사는 공유된 하위 트리를 부모마다 다시 검사한다.
- 잎: `{"leaf": "bound", "fuel": k}`, `"budget"`, `"levers"`, `"noOut"`, `{"leaf": "noTorch", "out": k, "x": x, "y": y}`,
  `{"leaf": "empty", "cell": [x, y, z]}`. 전파는 등록부 이름(`name`)으로 부른다.

```bash
cd formal && ~/.elan/bin/lake build search-check && .lake/build/bin/search-check ../target/search-trees
```

`search-check`는 기본 대상(`defaultTargets`)에 넣지 않았다(lakefile은 끝에 덧붙이기만 했다). 신뢰 기반: Lean 커널·컴파일러, `SearchSpec`의 명세,
JSON → `Tree`/`Instance` 변환(`SearchTreeCheck.lean`), 그리고 `Realizes`가 뜻하는 물리 S0 자체.
CNF 생성과 CNF ↔ Φ 대응은 들어가지 않는다.

## 6. Rust 방출기와 측정

`fast_opt_s0.rs`는 검사기와 같은 표현(칸마다 17비트 마스크, 상자 밖은 공기)을 쓰는 작은 깊이 우선 탐색이다.
전파 둘을 고정점까지 돌리고(단계마다 `prop` 노드), 잎 규칙(`empty`, `budget`, `levers`, `noOut`, `noTorch`)을 보고,
닫히지 않으면 종류 묶음(공기 | 스위치 | 토치 | 블록 | 가루 | 리피터)으로 첫 미정 칸을 `split` 사슬로 나눈다.
`bound` 모드는 뿌리에서 `block_bound`(Lean `blockBoundSupp`의 Rust 거울, fuel 6)가 예산을 넘으면 잎 하나로 끝낸다.
`search` 모드는 `bound` 잎을 쓰지 않는다.

```bash
cargo test --release --no-default-features --lib local_placer::spec_search::fast_opt_s0 -- --nocapture
```

측정(16코어 Mac, 단일 스레드, 2026-12-06). 예산은 모두 최적 − 1이다.

| 인스턴스 | 모드 | 예산 | 노드 | 깊이 | 방출 | Lean 검사(파싱 + 검사) | 결과 |
|---|---|---|---|---|---|---|---|
| 인버터 1x3x2 | bound | 2 | 1 | 1 | 0.1 ms | 0 + 0 ms | VERIFIED |
| 인버터 1x3x2 | search | 2 | 613 | 7 | 0.2 ms | 1 + 1 ms | VERIFIED |
| NOR2 1x4x2 | bound | 3 | 1 | 1 | 0.01 ms | 0 + 0 ms | VERIFIED |
| NOR2 1x4x2 | search | 3 | 4,122 | 9 | 1.5 ms | 3 + 7 ms | VERIFIED |
| NOR2 2x5x3 | bound | 3 | 1 | 1 | 0.01 ms | 0 + 0 ms | VERIFIED |
| NOR2 2x5x3 | search | 3 | 926,930 | 31 | 0.95 s | 618 + 24,627 ms | VERIFIED |

`search` 트리의 노드 구성:

| 트리 | split | prune | force | budget | levers | noOut |
|---|---|---|---|---|---|---|
| 인버터 1x3x2 | 208 | 160 | 36 | 163 | 35 | 11 |
| NOR2 1x4x2 | 1,270 | 1,289 | 292 | 990 | 271 | 10 |
| NOR2 2x5x3 | 249,027 | 320,681 | 108,194 | 238,556 | 10,354 | 118 |

관찰.

- A 등급은 정의상 하한 = 최적이라 `bound` 잎 하나로 닫힌다. 트리 검사는 0 ms이고, 이때 신뢰 기반은 SAT 경로의
  CNF ↔ Φ 대신 Lean 정리 하나다.
- `search` 모드는 받침 전파와 개수 잎만으로 인버터·NOR의 최적 − 1을 닫는다. 이 예산에서는 레버·토치(또는 출력 배선)·받침 블록을
  세기만 해도 넘치기 때문이다. `noTorch`, `empty` 잎은 이 트리들에서 쓰이지 않았고 커널 예제 `inverter111_tree`에서만 쓰인다.
- 큰 상자(30칸)의 `search` 트리는 93만 노드, Lean 검사 24.6 s다. 검사 비용은 대부분 `Dom`을 함수 합성(`restrict` 사슬)으로
  둔 데서 온다. 칸 조회가 트리 깊이에 비례하고, `budget`·`levers` 잎이 칸 30개를 매번 센다. S1에서 배열 표현과 증분 개수로 바꾼다.
- 변조 시험: 인버터 트리의 예산을 3으로(실제 3칸 배치가 있음), 전파 노드 하나를 빼기, NOR 트리의 상자를 1x5x2로 바꾸기는
  모두 REJECTED. 출력을 버퍼(마스크 2)로 바꾼 인버터 트리, `noTorch` 잎을 `levers`로 바꾼 트리는 VERIFIED였는데,
  버퍼도 3칸이 필요하고(레버·받침·배선) 그 트리에는 `noTorch` 잎이 없으므로 맞는 판정이다.
- `fast_opt_s0_no_tree_at_optimum`: 최적 예산 3의 인버터에는 두 모드 모두 트리를 내지 않는다.

## 7. S1을 위한 인터페이스(Aeneas)

전파기는 등록부의 항목이다.

```lean
structure Propagator where
  name : String
  run : Instance → Dom → Pos → Option (Pos × Nat)
  sound : ∀ I d p q m w, run I d p = some (q, m) → Ext d w → Realizes I w →
    m.testBit (kindIdx (w q)) = true
```

트리는 전파기를 이름(JSON)·번호(Lean)로만 부르고, 결과 마스크는 검사기가 스스로 계산한다(트리에 적지 않는다).
그래서 S1에서 `crates/exact-core`의 Rust 전파 함수를 Charon/Aeneas로 옮기면, 옮긴 함수를 `run`에, `formal-aeneas/`에서 증명한
건전성을 `sound`에 넣은 `Propagator`를 등록부에 하나 더하는 것으로 끝난다. 필요한 것은 둘이다.

1. 표현 동치: Rust의 칸 마스크 배열(상자 칸 순서는 `Box.cells`와 같이 x 바깥, z 안쪽)과 `Dom`이 같은 배정을 뜻함.
2. 건전성: Rust 함수가 내놓은 `(q, m)`이 모든 확장 실현 배치의 `q` 종류를 포함함.

하한 잎도 같은 방식으로 일반화할 수 있다(`bound`의 값 계산을 Rust `block_bound`의 번역으로 바꾸고 `blockBoundSupp`와 값 동치를 증명).
검사기는 등록부를 인자로 받는다(`checkWith reg`, 건전성 `checkWith_sound`는 어떤 등록부에도 성립한다. 각 항목이 자기 `sound`를 지니기 때문이다).
Mathlib 의존은 `formal-aeneas/`에만 둔다는 원칙에 따라, 그쪽에서 `props ++ [옮긴 전파기]`로 `checkWith`를 부르면 된다
(`formal/`은 그대로 둔다). Aeneas 작업은 이번에 시작하지 않았다.

## 8. 남은 일

- 잎: 거울 대칭(x), `TorchBound`의 토치 개수, G0–G3 기하 하한, SAT 잎(LRAT + 작은 창의 CNF ↔ 물리 대응).
- 검사 속도: 배열 `Dom`, 증분 개수(위 표의 24.6 s).
- 방출기: 클래스 네트워크 큐브(N3)에서 시작하는 S2 드라이버, B 등급(XOR2 2x6x4 예산 19).

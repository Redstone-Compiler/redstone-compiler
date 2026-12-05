# G1의 핵심 고리: S-a (Φ ⇒ Settled)와 Φ ⇒ `Staged` (Lean, M4b)

`docs/lean_exact_placer_verification.md` 4.4절의 G1 분해에서 남아 있던 두 고리를
Lean으로 증명한 기록이다.

- **S-a**: Φ의 해를 블록 세계로 decode하면 모든 입력 경우에 정착 상태다.
- **Φ ⇒ `Staged`**: `timing` 모드의 Φ는 `Uniqueness.lean`의 `Staged`를 준다. 기본 모드(`Contrib`만
  순서를 매김)에서는 거짓이며 반례를 Lean으로 고정했다.

이 둘과 M4의 S-b·S-c(`docs/lean_g1_combinational.md`)를 묶은 최종 정리는
`g1_combinational`/`g1_of_eager`다. 모든 정리는 `lake build`의 공리 가드
(`formal/RedstoneFormal/Audit.lean`, 23개 추가)에 묶여 있고 `propext`, `Quot.sound`,
`Classical.choice` 외의 공리, `sorry`, `native_decide`를 쓰지 않는다. 기존 Lean 정의는
바꾸지 않았다(`Phi.lean`에는 해시 목록 항목과 주석만 더했다).

| 파일 | 내용 |
|---|---|
| `formal/RedstoneFormal/GeoPhi.lean` | rsdsl `Kind`, `decode`, `inputOf`, 기하 `feeds`(여섯 "전원 관계" 규칙), `hard`, `strong`, `Support`, 추상 `Electrical`로의 사영 `toElectrical`, `torchesOf` |
| `formal/RedstoneFormal/GeoAgree.lean` | 기하 일치 lemma: 물리 관계 ⇔ 전달하는 원천의 `Feeds` |
| `formal/RedstoneFormal/SettledA.lean` | 거리 기반 가루 레벨 `decodeState`, `PhiSA`, `ModeOK`, `Reach15`, S-a |
| `formal/RedstoneFormal/PhiStaged.lean` | `FeedsStaged`, `TorchStaged`, 국소 가루 유일성, Φ ⇒ `Staged`, `g1_combinational` |
| `formal/RedstoneFormal/PhiBridge.lean` | `Order.lean`의 `EagerPhi`/`TimingRules`에서 위 가설로, `strongExplained_geo`, `g1_of_eager` |
| `formal/RedstoneFormal/PhiCheck.lean` | 유한 세계에서 각 가설을 Bool 검사로 바꾸는 검사기와 그 soundness |
| `formal/RedstoneFormal/PhiExamples.lean` | 인버터(커널 검사한 Φ 배정 → decode → Settled, G1), 리피터 고리 반례 |

## 1. 정의

### 1.1 decode

rsdsl `choice Kind[c]`는 `Physics.Block`과 같은 구성원을 갖고 `Switch(a, k)`만 입력 클래스
`k`를 더 갖는다. `decodeKind`는 `k`를 버리고, `decode κ = decodeKind ∘ κ`가 블록 세계다.
입력은 `inputOf κ on q p = on(k, q)`(레버 `p`가 `Switch(_, k)`일 때)이다.

상태는 Φ가 Boolean 전원만 주므로 다음처럼 만든다.

```text
decodeState w lit = ⟨lit, level⟩
reach 0 c     = c는 가루 ∧ ∃e. drivesDust(c, e)          (직접 구동)
reach (k+1) c = reach k c ∨ ∃n ∈ dustNeighbors c. reach k n
dist c        = min {k < 15 | reach k c}  (없으면 15)
level c       = 가루이면 15 - dist c, 아니면 0
```

`decodeState_dustSettled`: 이 레벨은 **어떤 lit에 대해서도** `DustSettled`다(가설 없음, 유한성도
필요 없음). 이웃 관계의 대칭도 쓰지 않는다. 따라서 S-a에서 남는 일은 게이트뿐이다.

### 1.2 기하 Φ

`feeds w s t f j`는 rsdsl 여섯 규칙 "전원 관계: …"의 `|=` 절을 그대로 옮긴 Bool이다
(`points`는 `Physics.lean`의 것으로 rsdsl `Points`/`Conn`/`Stick`과 같은 식이다).
grounder의 `where not known_air(c)`는 뺐다. known air 칸은 `Kind = Air`라서 그 절이 어차피 거짓이다.
`hard`, `strong`은 rsdsl `Hard`, `Strong`이고 `strong_eq : strong w st.lit = strongPowered w st`는 `rfl`이다.

`toElectrical w pw : Electrical Pos Case`는 `feeds`를 기하로, `powered q c := pw q c`,
`strong`을 rsdsl `Strong`으로, `cut`을 공집합으로 둔 사영이다. 그래서 `Phi.lean`의 `Soundness m`,
`TorchRule`, `Order.lean`의 `EagerPhi`, `TimingRules`를 기하 해에 그대로 쓴다.

`Support w`(Adm의 일부)는 두 규칙 "가루·리피터·바닥 토치는 아래 칸이 블록이어야 함",
"벽 토치·스위치는 붙은 쪽 칸이 블록이어야 함"이다.

## 2. 기하 일치 lemma (`GeoAgree.lean`; `strongPowered_iff`는 `PhiStaged.lean`, `strongExplained_geo`는 `PhiBridge.lean`)

`physDelivers st s f j`: 가루 원천은 `level > 0`, 블록→가루는 `strongPowered`, 블록→그 외는
`blockPowered`, 나머지(토치·리피터·레버)는 `lit`.

| lemma | 진술 | 필요한 가설 |
|---|---|---|
| `drivesDust_iff` | 가루 `c`에서 `drivesDust c e` ⇔ `∃f ≠ dust. Feeds(c+e, c, f, DustSink) ∧ physDelivers` | `Support` |
| `dustNeighbors_iff` | 가루 `c`에서 `n ∈ dustNeighbors c` ⇔ `Feeds(n, c, FromDust, DustSink)` | `Support`(←) |
| `blockPowered_iff` | 블록 `b`에서 `blockPowered b` ⇔ `∃s f. Feeds(s, b, f, SolidSink) ∧ physDelivers` | 없음 |
| `strongPowered_iff` | 블록 `b`에서 `strongPowered b` ⇔ 토치·리피터·레버 원천의 `SolidSink` 관계가 켜짐 | 없음 |
| `repeaterInput_iff` | `Repeater(d)`인 `r`에서 `repeaterInput r d` ⇔ `∃s f. Feeds(s, r, f, RepeaterSink) ∧ physDelivers` | `Support` |
| `strong_eq` | rsdsl `Strong` = `strongPowered` | 없음(`rfl`) |
| `strongExplained_geo` | `Order.lean`의 가설 `StrongExplained`가 기하에서 정리로 성립 | 없음 |

`Support`가 필요한 곳은 rsdsl 규칙이 방향 하나를 빼고, 그 방향이 `Support` 때문에 불가능한 경우다.

- 토치→가루 관계는 `d ≠ Up`만 만든다. 물리는 토치 바로 위 가루도 구동한다. 가루 아래는 블록이어야
  하므로 그런 가루는 없다.
- 토치·레버가 붙은 칸 방향으로는 관계가 없다(레버→가루는 `d ≠ dir(a)`, 레버→리피터도). 붙은 칸은
  블록이므로 가루·리피터가 아니다.
- 계단 관계(`stair`)는 `step(c, d)`가 블록이라는 조건이 없다. 물리 `dustNeighbors`는 그 칸이 블록일 때만
  위 계단을 본다. 위 가루의 받침이 그 칸이므로 `Support`가 같게 만든다.

이 세 군데 말고 불일치는 없었다. 반례는 남지 않았다(Adm에 더 넣을 조건은 `Support`뿐이다).

## 3. S-a (`SettledA.lean`)

```text
ModeOK m  ≔ ∀f j. forward f j  ∧  ∀f. reverse f RepeaterSink      (Mode.formula, Mode.mergedDust 충족)
PhiSA m w pw ≔
  sound           : (toElectrical w pw).Soundness m                (rule "건전성", cut 없음)
  torch           : TorchRule (toElectrical w pw) (torchesOf w)    (rule "토치는 받침 블록의 반대")
  solidCovered    : 켜진 블록은 그 경우에 켜진 원천의 SolidSink Feeds가 있다
  repeaterCovered : 켜진 리피터에는 RepeaterSink Feeds가 있다
Reach15 w pw ≔ ∀q c. 가루 c ∧ pw q c ⇒ reach (pw q) 14 c
```

- `settled_of_phi`: `Support ∧ ModeOK m ∧ PhiSA m w pw ∧ Reach15 ⇒ ∀q. Settled w (decodeState w (pw q)) (pw q)`.
- `settled_of_phi_kind`: 위에 rule "스위치는 자기 입력 신호만 실음"(`κ c = Switch(a,k) ⇒ pw q c = on(k,q)`)을
  더하면 입력이 `inputOf κ on q`인 `Settled (decode κ) …`.
- `phiSA_of_eager`: `EagerPhi`(given 칸 없음)는 `PhiSA`를 준다. 블록 coverage는 `Contrib ⇒ Feeds`로,
  리피터 coverage는 "¬Unpowered ⇒ Contrib"와 `UnpoweredOff`로 얻는다.

증명 순서: (1) `reach_sound`: `reach k c ⇒ pw q c`(forward 건전성과 `drivesDust_iff`,
`dustNeighbors_iff`); (2) `level_pos_iff`: 가루에서 `level > 0 ⇔ pw`(← 방향이 `Reach15`);
(3) `solid_iff`: 블록에서 `blockPowered ⇔ pw`(→ forward, ← solidCovered); (4) `repeater_iff`:
리피터에서 `repeaterInput ⇔ pw`(→ forward, ← repeaterCovered와 reverse); (5) 토치는 `TorchRule`과
`Support`(받침은 블록)와 (3).

범위: 레버·블록·토치·가루·**리피터** 모두 포함한다. 리피터는 출력이 입력과 같다는 정착 의미론(`Physics.lean`)
수준이며 지연·잠금·펄스 연장은 S1/S-c 쪽 모델의 범위다.

## 4. Φ ⇒ `Staged` (`PhiStaged.lean`, `PhiBridge.lean`)

```text
FeedsStaged w stage ≔ ∀ Feeds(s,t,f,j). stage s ≤ stage t ∧ (j = RepeaterSink ⇒ stage s < stage t)
TorchStaged w stage ≔ ∀ 토치 t. stage (support t) < stage t
```

`FeedsStaged`는 rule "타이밍: 모든 전원 관계가 도착 시각 순서를 지킴"(`timing = true`)이고
(`feedsStaged_of_timing : TimingRules ⇒ FeedsStaged`), `TorchStaged`는 토치 규칙의 단계 절과 타이밍
규칙의 given 토치 절을 합친 것이다(`torchStaged_of_rules`).

- `staged_of_timing`: `Support ∧ FiniteWorld ∧ FeedsStaged ∧ TorchStaged ⇒ Staged w input stage`(모든 입력).
  게이트의 target이 읽는 물리 관계는 모두 `Feeds`이므로(2절 lemma의 → 방향) 아래 단계의 값만 읽는다.
  가루 레벨은 `dust_agree`(국소 가루 유일성)로 다룬다: 단계 `< σ`인 가루의 구동자와 이웃 가루는
  모두 단계 `< σ`이고, `Uniqueness.lean`의 최대값 논증을 그 집합에 제한해 쓴다.
- `g1_combinational`: `FiniteWorld ∧ Support ∧ ModeOK ∧ PhiSA ∧ Reach15 ∧ FeedsStaged ∧ TorchStaged`이면 각 경우
  `q`에 대해 (1) decode 상태가 Settled(S-a), (2) 모든 Settled 상태가 그것과 게이트·가루 전부 일치(S-b),
  (3) 단계 상한 `S`, 지연 상한 `D`이면 `IsRun`의 모든 run이 tick `(S+1)(D+1)`부터 그것과 일치(S-c).
- `g1_of_eager`: 같은 결론을 `EagerPhi`(given 없음, `StageOn`) + `TimingRules` + `Reach15` + `Support`로.

### 4.1 반례: 기본 모드에서 Φ ⇏ `Staged` (`PhiExamples.lean`)

rule "정당화"는 **선택된 기여(`Contrib`)에만** 단계 순서를 건다. 고르지 않은 관계는 단계가 거꾸로
가도 된다. 리피터 네 개와 블록 네 개의 고리(B → R1 → C → R2 → D → R3 → E → R4 → B)에 레버 L을 B에 붙인다.

```text
y=2:  E ← R3 ← D        (z = 1; 리피터는 z = 0 블록 위)
y=1:  R4        R2
y=0:  B → R1 → C        레버 L은 B의 서쪽 면
```

- `ring_eager`: 모든 가드를 켠 `Mode.formula`, `rank_levels = stage_levels = 24`, merged dust 없음에서
  `EagerPhi`가 성립한다. `Contrib`은 `R4 → B`만 빼고 고리 전부와 `L → B`, Stage는 L,B=0 … R4=4.
- `ring_settled_off`: S-a가 성립한다(레버가 꺼지면 Φ는 전부 꺼짐).
- `ring_settled_on`: 레버가 꺼져도 리피터 넷이 서로를 켜는 두 번째 정착 상태가 있다.
- `ring_not_staged`: 어떤 stage 함수로도 `Staged`가 아니다. `ring_no_timing`: 어떤 `Stage`도 타이밍
  규칙을 만족하지 않는다. 즉 `timing = true`이면 이 배치는 거절된다.

이 배치가 Exact placer 실행에서 실제로 나오는지, symmetry breaking·`require_useful`·사후 시뮬레이션이
걸러내는지는 확인하지 않았다. 확인한 것은 이 문서가 옮긴 Φ 조각(`EagerPhi`, `Support`, `Reach15`)이
그것을 허용한다는 것뿐이다. `acyclic.rs`의 region cut(Founded)도 막지 못할 것으로 본다: 레버가 꺼진 경우
Φ는 모두 꺼짐이라 정당화할 켜진 칸이 없다(Lean에서 따로 증명하지 않았다).

## 5. 예제 (`PhiExamples.lean`, `PhiCheck.lean`)

`PhiCheck.lean`의 검사기(`supportCheck`, `soundCheck`, `torchCheck`, `solidCoveredCheck`,
`repeaterCoveredCheck`, `reachCheck K`, `stagedCheck`, `torchStagedCheck`, `orderCheck`, `coverageCheck`)는
각 가설을 유한 칸 목록 위의 Bool 계산으로 바꾸고, 각각 soundness 정리가 있다(신뢰 기반은 커널뿐).
관계의 양 끝은 `Support` 아래에서 모두 칸 목록 안에 있다(`feeds_mem`).

- 인버터(`Examples.lean`의 세계, `decode_inv`로 같음을 확인): Φ 배정 `invPw`(레버·받침 `q`, 토치·가루·가루 받침 `!q`)의
  가설을 `decide`로 검사 → `inv_settled`(S-a, 두 입력) → `inv_decoded`(decode한 레벨이 15, 14, 꺼지면 0;
  커널 계산) → `inv_unique`(timing 단계로 G1의 S-b).
- 리피터 고리: 4.1절.

## 6. 남은 가설과 남은 일

정리에 남은 가설(모두 명시적 인자):

1. `FiniteWorld` — 상자 안의 배치이므로 자명하지만 인자로 받는다.
2. `Support` — rsdsl 규칙 그대로. `ModeOK`가 깨지는 설정: `graph_mask_power`(비리피터 sink의 건전성이 빠짐).
   label/`share_pair_tests` 인코딩은 M1의 인코딩 lemma(`rule_iff_soundnessOn`, 인코딩 가설 아래)를 거쳐야
   `Soundness`가 된다. `grouped_torch_truth`이면 토치 규칙이 그 규칙에서 빠지므로 `TorchRule`을 다른 곳에서 얻어야 한다.
3. `PhiSA`의 coverage는 case rank 없는 형태다. `case_rank_levels > 0`이나 `lazy_dust_merge` 형태에서 이 형태가
   나온다는 것은 증명하지 않았다. `given`(동결 조각) 칸이 있으면 `phiSA_of_eager`를 쓸 수 없다.
4. `Reach15` — Φ는 15칸 감쇠를 `bus_strength_rows > 0`인 행에서만 제한하므로 가설로 둔다. 해마다 `reachCheck`로
   검사할 수 있다. 이것 없이 S-a가 실제로 깨지는 반례는 Lean으로 만들지 않았다.
5. `CheckCase`·`omitted_electrical` — 모든 경우를 검사한다고 가정한다(부분 단계 해는 범위 밖).
6. Φ ⇒ `Staged`는 `timing = true`에서만. 기본 모드는 4.1절 반례로 거짓이다. 기본 모드에서 유일성을 얻으려면
   (a) `timing`을 켜거나, (b) 비기여 관계까지 단계 순서를 거는 규칙을 더하거나, (c) 사후 검사로
   `FeedsStaged`를 확인해야 한다(검사기 `stagedCheck`가 그대로 쓰일 수 있다).
7. 물리 의미론은 `Physics.lean` v0(준연결, 리피터 잠금·지연, burnout 제외)이다.

남은 일: run 존재(M4c), 출력 관측 `Obs`와 물리 출력의 일치(G1의 마지막 조각), case rank/lazy 모드의
coverage 형태, 4.1 반례가 실제 placer 출력에서 나오는지 측정.

## 7. 재현

```bash
cd formal && ~/.elan/bin/lake build
cargo test --release --test lean_rule_drift
```

드리프트 검사(`tests/lean_rule_drift.rs`)에 이 작업이 옮긴 rsdsl 항목 16개를 더했다: 여섯 "전원 관계" 규칙,
두 받침 규칙, "스위치는 자기 입력 신호만 실음", "켜진 것은 켜진 원천이 있어야 함", "정당화", "타이밍: 모든
전원 관계…", `Stick`, `Conn`, `Points`, `Hard`. 목록은 `Phi.lean`의 `transcribedRsdsl`에 있다.

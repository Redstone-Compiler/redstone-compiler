# 배선 하한: 의존하는 핀은 블록 사슬로 이어져 있다

2026-12-12. 실제 회로의 증명된 하한 L은 레버, 서로 다른 토치 함수, 그 받침만 센다
(`docs/real_circuit_census.md` 4.2절: decoder L = 14 대 U 2,785–5,703, U/L 199–407).
실제 블록의 75–90%는 배선 가루, 그 받침, 운반 리피터인데 어느 하한도 이것을 보지 못했다.
핀 위치가 고정되면(`docs/real_circuit_lns.md` 10절의 인터페이스 계약) 배선은 기하가 강제한다.
신호는 레버에서 그 레버에 의존하는 출력까지 물리적으로 가야 한다.
이 문서는 그 사실의 첫 Lean 증명과, 실제 회로에서의 값을 적는다.

- Lean: `formal/RedstoneFormal/Domain/WireBound.lean`(S0 물리 위의 정리), `formal/RedstoneFormal/SpecWire.lean`(`Spec`과의 연결, 핀 고정 술어 `SpecAt`/`SpecAtK`, 실제 함수, 꽉 찬 예), `formal/RedstoneFormal/SpecWireInst.lean`(실제 핀 좌표를 넣은 인스턴스 정리 38개, 도구가 생성).
- 도구: `tools/wire_bound/run.py`(Python, SAT·Rust 없음).
- `sorry`, `native_decide`, 새 공리 없음. `Audit.lean`에 새 정리 131개의 공리 가드를 넣었고 `lake exe site-export`는 sorry 0, audited 1281/1281을 보고한다.

표기: **증명**(Lean 정리), **Lean 인스턴스 정리**(실제 핀 좌표를 넣은 Lean 정리; 수까지 커널이 계산), **계산**(Python이 계산, Lean이 검사하지 않음), **논증**(정리 없음), **측정**.

## 1. 요약

| 항목 | 결과 | 지위 |
|---|---|---|
| 의존 ⇒ 사슬 | 출력 칸의 정착값이 두 입력에서 다르면, 입력이 다른 레버 하나가 그 출력 칸과 **비공기 칸의 사슬**로 이어진다. 이웃한 사슬 칸은 **면을 공유**하고(맨해튼 거리 1), **고체 블록 둘이 연달아 오지 않는다** | 증명 (`dependency_sconn`) |
| 사슬 간격 r | 가루가 비공기 칸 위에 있으면 r = 1. 받침 가정이 전혀 없으면 가루 계단(옆 1 + 아래 1) 걸음이 더해져 r ≤ 2 (`dependency_wconn`). 기존 국소성 정리의 읽기 반경 4는 쓰지 않는다 | 증명 |
| 두 핀 | 블록 수 ≥ dist₁(레버, 출력) + 1 | 증명 (`lever_dist_bound`, `SpecAt.wire_dist`) |
| 여러 핀 (반둘레) | 한 사슬 성분의 단자들에 대해 블록 수 ≥ x 범위 + y 범위 + z 범위 + 1 | 증명 (`fconn_span`, `SpecAt.wire_span`) |
| 핀만 고정 (`SpecAt`) | 단자 = 핀. 표의 `hpwl` | 증명 (`SpecAt.wire_span_hub`) + Lean 인스턴스 정리 (`WireInst.<이름>.hpwl`) |
| 핀과 받침 쪽 고정 (`SpecAtK ⊆ SpecAt`) | 단자 = 핀 + 받침 쪽이 고정된 핀의 받침 칸. 표의 `hpwl+`. **`SpecAt` 위의 하한이 아니다**(`SpecAt`은 레버의 부착 방향을 고정하지 않는다) | 증명 (`SpecAtK.wire_span_hub`) + Lean 인스턴스 정리 (`WireInst.<이름>.wire`) |
| Steiner 꼴 | 블록은 모든 단자를 지나는 폴리큐브(면 연결 칸 집합)를 포함한다. 그런 폴리큐브 크기의 어떤 하한도 블록 하한이다 | 증명 (`steiner_bound`, `SpecAt.steiner`) |
| 받침을 더 세기 | 맨해튼 거리에 대해서는 **불가능**: dist₁ + 1 블록으로 꽉 차는 배치가 있다(토치 계단 5블록) | 증명 (`WireTight.specAt`, `tight_blocks`) |
| 실제 회로 | U/L(`SpecAtK` 위의 L): 큰 decoder 셋 186–292 → 17–22, native-exact decoder 25 → 16.7, 전가산기 기준선 27 → 7.2, 8비트 가산기† 139 → 14.5, 2비트 가산기† 46 → 7.8. †: 가산기의 U 배치는 레버가 가루에 붙어 있어 저장된 그대로는 `SpecAt`/`SpecAtK`의 원소가 아니다(5.1절 각주, 6절) | L은 Lean 인스턴스 정리(old L은 census), U는 측정 |

## 2. 정리

세계 `w`는 S0 물리(`Physics.lean`)의 세계, `Settled w s i`는 레버 입력 `i`에서 정착한 상태다.

### 2.1 사슬

```lean
def Link  (w) (p q) : Prop := w p ≠ .air ∧ w q ≠ .air ∧ ∃ e : Dir6, q = p.step e   -- 면을 공유하는 비공기 두 칸
def SLink (w) (p q) : Prop := Link w p q ∧ (w p ≠ .solid ∨ w q ≠ .solid)             -- 둘 다 고체는 아님
def Diag  (w) (p q) : Prop := 가루 두 칸이 옆으로 1, 아래로 1 떨어짐 (계단)

inductive FConn w p : Pos → Prop   -- Link 걸음의 사슬 (계수용)
inductive SConn w p : Pos → Prop   -- SLink 걸음의 사슬 (신호 사슬)
inductive WConn w p : Pos → Prop   -- SLink 또는 Diag 걸음 (배치 가정 없음)
```

`SConn ⊆ FConn`(`SConn.fconn`), `SConn ⊆ WConn`, 그리고 가루가 비공기 칸 위에 있으면(`DustBased`, `DustOnSolid`가 함의)
`WConn ⊆ SConn`(`WConn.sconn`: 계단 걸음은 위쪽 가루의 받침을 거치는 면 걸음 둘이다).

### 2.2 의존 ⇒ 사슬

```lean
theorem dependency_sconn (hfin : FiniteWorld w cells) (hd : DustBased w) (hst : Staged w j stage)
    (ha : Settled w a i) (hb : Settled w b j) (ho : OutCell w o)
    (hne : obsAt w o a ≠ obsAt w o b) :
    ∃ ℓ att, w ℓ = .switch att ∧ i ℓ ≠ j ℓ ∧ SConn w ℓ o
```

- 가정은 유한성, `Staged`(조합 회로: 정착 상태의 유일성), 가루 받침뿐이다. 레버·토치의 부착(`Attached`)은 쓰지 않는다.
- `dependency_wconn`은 `DustBased` 없이 `WConn`을 준다. `dependency_closed`는 일반형이다: `o`를 포함하고 신호 걸음에 닫힌 어떤 집합도 입력이 다른 레버를 포함한다.
- 함수 꼴(`lever_sconn`): `o`가 모든 정착 상태에서 `f`를 보이고(`ImplementsAll`), `f`가 비트 `k`에 의존하며(`DependsOn f k`: 비트 `k`만 다른 두 경우에서 값이 다름), `ℓ`이 비트 `k`를 읽는 유일한 레버이면 `SConn w ℓ o`.

### 2.3 계수

```lean
inductive Poly : List Pos → Prop        -- 칸을 하나씩, 앞선 칸에 면으로 붙여 만든 목록 (폴리큐브, 세계 없음)
theorem Poly.box : Poly D → ∃ lo hi, D ⊆ 상자[lo, hi] ∧ (hi.x-lo.x) + (hi.y-lo.y) + (hi.z-lo.z) + 1 ≤ |D|

theorem steiner_bound (hfin) (h0 : w t0 ≠ .air) (hT : ∀ t ∈ T, FConn w t0 t) :
    ∃ D, Poly D ∧ D.Nodup ∧ t0 ∈ D ∧ (∀ t ∈ T, t ∈ D) ∧ D.length ≤ blocks w cells

theorem fconn_span (hfin) (h0) (hT) (h1 : p1 ∈ t0 :: T) … (h6 : p6 ∈ t0 :: T) :
    (p1.x - p2.x).natAbs + (p3.y - p4.y).natAbs + (p5.z - p6.z).natAbs + 1 ≤ blocks w cells

theorem fconn_dist (hfin) (hp : w p ≠ .air) (h : FConn w p q) : dist1 p q + 1 ≤ blocks w cells
theorem lever_dist_bound … : dist1 ℓ o + 1 ≤ blocks w cells      -- 레버와 그 비트에 의존하는 출력
```

`fconn_span`은 최소·최대를 쓰지 않고 "단자 여섯 개를 아무렇게나 골라도"로 적었다. 각 축에서 양 끝 단자를 고르면 반둘레(VLSI의 HPWL, 3차원이라 세 변의 합)가 된다.

### 2.4 핀 고정과 `Spec`

`Spec P I w`의 핀 규칙 `P`는 칸의 집합(`P.lever`, `P.out`)이고, 레버 목록·각 레버의 비트·출력 칸은 존재 한정이다.
그래서 핀 규칙은 "레버는 이 칸들 위"까지만 말할 수 있고 **"비트 k의 레버는 pₖ, 출력 j는 qⱼ에서 읽는다"는 표현할 수 없다**.
배선 하한에는 바로 그 대응이 필요하므로 증인을 고정한 술어를 따로 두었다.

```lean
structure SpecAt (I : Instance) (lev out : Nat → Pos) (w : World) : Prop where
  inBox, support, acyclic      -- Spec의 앞 세 필드 그대로
  lever : ∀ k < I.n, ∃ a, w (lev k) = .switch a
  only  : ∀ p a, w p = .switch a → ∃ k < I.n, p = lev k
  inj   : lev는 I.n 아래에서 단사
  out   : ∀ j < I.outs.length, OutCell w (out j) ∧ ImplementsAll w (pinEnc I.n lev) (obsAt w (out j)) I.outs[j]
```

- **`SpecAt.spec : SpecAt I lev out w → Spec anyPins I w`** (증명). 핀 고정 문제는 `Spec`의 부분 문제다. 그래서 기존 `Spec` 하한(정적 하한 `blockBoundSupp`, 탐색 트리)이 핀 고정 배치에도 성립한다(`SpecAt.static_bound`).
- **결합은 max다.** 사슬 칸은 기존 하한이 세는 바로 그 레버·토치·받침일 수 있다(2.7절의 토치 계단이 그 예). 서로소임을 증명하지 못했으므로 합은 주장하지 않는다.
- `SpecAt.sconn`/`fconn`: 출력 `j`가 비트 `k`에 의존하면 `lev k`와 `out j`가 사슬로 이어진다. `SpecAt.wire_dist`: dist₁ + 1 ≤ 블록.
- `DepConn`: "출력 j가 비트 k에 의존" 관계의 닫힘으로 이어진 핀들. `Terminal`: 그런 핀이거나 그 핀의 **그 배치에서** 비공기인 면 이웃. 어느 이웃이 비공기인지는 배치마다 다르므로, 모든 배치에 공통인 단자는 `SpecAt`에서는 핀뿐이다(받침 칸은 2.5절). `SpecAt.wire_span`은 단자 목록에 대한 반둘레 하한, `SpecAt.steiner`는 Steiner 꼴이다.
- **허브 기준**(`Hub n outs jh`): 출력 `jh`가 모든 입력 비트에 의존하고 모든 출력이 어떤 비트에 의존하면 모든 핀이 한 성분이다(`depConn_pin`, `SpecAt.wire_span_hub`, `SpecAt.steiner_hub`). 실제 함수 넷은 증인 경우를 커널이 계산해 확인했다: `fullAdder_hub`, `decoder_hub`(+ `decoder_full`: 모든 세그먼트가 모든 자릿수 비트에 의존), `adder2_hub`, `adder8_hub`(올림 `sum_n`이 허브). 비트 순서는 도구와 같다(가산기: `a_i` = 비트 i, `b_i` = 비트 n + i; decoder는 `examples/support/decoder_verify.rs`의 `MASKS`, 10–15는 꺼짐).

### 2.5 받침 쪽까지 고정한 핀: `SpecAtK`

`SpecAt`은 핀의 **위치**만 고정한다. 레버가 어느 블록에 붙는지, 출력 칸에 무엇이 놓이는지는 자유다.
그래서 "레버가 붙은 블록"이나 "출력 가루 아래 블록"은 `SpecAt`의 모든 배치에 공통인 칸이 아니고, 그 칸을 단자로 쓴 값은 `SpecAt` 위의 하한이 아니다.
LNS의 핀 계약(`real_circuit_lns.md` 10.1절 1항, `real_lns.rs`의 `check_contract`: 핀 칸의 블록 종류·방향과 레버 받침)은 이것까지 고정한다. 그 부분을 술어로 적었다.

```lean
def mountDir : Block → Option Dir6      -- 부품이 받침을 요구하는 쪽
  | .dust => some .down | .repeater _ => some .down
  | .torch a => some a.dir | .switch a => some a.dir | _ => none

structure SpecAtK (I) (lev out : Nat → Pos) (ld od : Nat → Option Dir6) (w : World) : Prop where
  base        : SpecAt I lev out w
  leverMount  : ∀ k e, k < I.n → ld k = some e → mountDir (w (lev k)) = some e
  outMount    : ∀ j e, j < I.outs.length → od j = some e → mountDir (w (out j)) = some e
```

- `ld k = some e`: 비트 `k`의 레버는 `e` 쪽 칸에 붙는다(레버의 부착 방향과 같은 정보). `od j = some e`: 출력 칸 `j`의 부품은 `e` 쪽에 받침을 둔다(가루·리피터는 아래, 토치는 붙은 쪽). `none`은 "고정하지 않음"이다.
  출력은 받침 쪽만 고정하므로(가루와 리피터를 구분하지 않음) `SpecAtK`는 계약이 허용하는 `SpecAt` 배치를 모두 포함한다.
- `SpecAtK.specAt : SpecAtK I lev out ld od w → SpecAt I lev out w`, `SpecAtK.spec`(→ `Spec anyPins`), `SpecAt.toK`(`ld = od = none`이면 `SpecAt`과 같다).
- `mount_solid`, `SpecAtK.lever_mount_solid`, `SpecAtK.out_mount_solid`: 받침 쪽이 고정된 핀의 받침 칸은 `Support` 때문에 고체다. 그래서 비공기이고, 핀의 면 이웃이므로 `Terminal`이다(`SpecAtK.terminal`).
- `pinTerms n m lev out ld od : List Pos`: 핀과 고정된 받침 칸의 목록. **배치 `w`를 보지 않는다.**
- **`SpecAtK.wire_span_hub`**: 허브 기준 아래, `pinTerms`의 원소 여섯으로 잰 `|Δx| + |Δy| + |Δz| + 1 ≤ blocks w I.box.cells`. `SpecAtK.steiner_hub`: 블록은 `pinTerms`를 모두 지나는 폴리큐브를 포함한다.

### 2.6 인스턴스 정리 (`SpecWireInst.lean`)

5절 두 표의 핀 기하 19개마다 이름공간 하나(`RedstoneFormal.Spec.WireInst.<이름>`)에 핀 좌표 `lev`/`out`, 받침 쪽 `ld`/`od`, 그리고 정리 둘이 있다.

```lean
-- 예: dec-matrix
theorem decMatrix.hpwl {bx : Box} {w : World}
    (h : SpecAt (ttInst bx 4 [1005, 927, 1019, 877, 325, 881, 892]) lev out w) : 125 ≤ blocks w bx.cells
theorem decMatrix.wire {bx : Box} {w : World}
    (h : SpecAtK (ttInst bx 4 [1005, 927, 1019, 877, 325, 881, 892]) lev out ld od w) : 125 ≤ blocks w bx.cells
```

- 모든 상자 `bx`에 대해 성립한다(저장 배치의 상자 포함; 하한은 상자와 무관하다). 함수는 진리표 마스크(`ttInst`; 전가산기 `[150, 232]`, decoder 7개) 또는 `adderOuts n`(가산기)이다.
- 증명은 `wire_span_hub`에 그 함수의 `*_hub`와 극단 단자 여섯을 넣은 것이고, 각 단자가 `pinTerms`의 원소임은 `decide`가, 수(예: 60 + 61 + 3 + 1 = 125)는 커널의 정의 전개가 확인한다. 수나 좌표를 바꾸면 빌드가 실패한다(둘 다 시험했다).
- 파일은 `python3 tools/wire_bound/run.py --lean`이 쓴다. 도구의 진리표에서 계산한 마스크가 문장에 들어가므로, 도구의 함수가 Lean의 `decoder_hub`/`fullAdder_hub`의 함수와 다르면 빌드가 실패한다. 가산기는 `adderOuts`를 이름으로만 쓴다(도구의 비트 순서 `a_i` = 비트 i, `b_i` = 비트 n + i와 같다는 것은 정의를 읽어 확인).
- `--check-lean`은 커밋된 파일이 도구의 출력과 글자 단위로 같은지 본다. 같으면 표의 `hpwl`, `hpwl+` 열은 Lean 문장의 수다.

### 2.7 꽉 찬 예: 토치 계단

`Spec.WireTight`: 레버 (0,0,0)(옆 블록 (1,0,0)에 부착), 블록 (1,0,0), 그 위 토치 (1,0,1), 그 위 블록 (1,0,2), 그 블록 동쪽 벽의 토치 (2,0,2).
마지막 토치는 레버와 같은 값을 낸다. `WireTight.specAt`은 이것이 `SpecAt`(항등 함수, 상자 3×1×3)의 원소임을, `tight_blocks`는 블록 수 5 = dist₁ + 1임을 증명한다.
계단을 이어 붙이면 (x+1, z+1)마다 토치 1 + 블록 1이다(논증). 따라서 **맨해튼 거리에 대해 단위당 1을 넘는 상수는 참이 아니다**.

## 3. 증명 아이디어

과제에서 제안한 길(반경 r의 연결 성분으로 자르고, 두 정착 상태를 붙이고, 국소성으로 정착을 보이고, 유일성으로 끝)을 따르되 **세계를 자르지 않는다**.

1. 칸의 규칙(`cellSettled`)이 **상태**를 읽는 곳을 본다. 세계는 그대로 두므로 `Locality.lean`의 읽기 반경 4(연결 판정이 세계를 읽는 범위)는 들어오지 않는다.
   - 레버: 자기 칸뿐.
   - 토치: 자기 칸, 그리고 받침 블록 `b`의 전원. `b`의 전원은 `b`의 면 이웃(아래 토치, `b`를 향한 리피터, `b`에 붙은 레버, 위의 가루, `b`를 가리키는 가루)의 상태다.
   - 리피터: 뒤 칸의 상태, 뒤 칸이 블록이면 그 블록의 전원(위와 같음).
   - 가루: 면 이웃의 토치·레버·리피터, 면 이웃 블록의 강전원, 평면 이웃 가루, 계단 위 가루(옆 블록 `n`을 거쳐 `n` 위), 계단 아래 가루(옆 칸 아래).
   모든 읽기는 "부품 → (면) → 부품" 또는 "부품 → (면) → 블록 → (면) → 부품"이고, 계단 아래 가루만 예외다(L1 거리 2, 사이 칸이 공기일 수 있음). 가루가 비공기 칸 위에 있으면 이 예외도 자기 받침을 거치는 면 걸음 둘이 된다. **블록–블록 걸음은 한 번도 쓰이지 않는다**(블록에는 규칙이 없다).
2. `Closed w S`: `S`가 `SLink`와 `Diag`에 닫혀 있다. 그러면 `S`의 칸은 `S` 안의 상태만 읽고 밖의 칸은 밖의 상태만 읽는다(`cellSettled_agree`와 그 보조정리 7개, 규칙마다 하나).
3. `settled_glue`: 정착 상태 `a`(입력 `i`)와 `b`(입력 `j`)를 `S`에서는 `a`, 밖에서는 `b`로 붙이면, `S`에서는 `i`, 밖에서는 `j`인 입력에 대해 정착 상태다.
4. `S` := `o`의 사슬 성분. 입력이 다른 레버가 `S`에 없다면 붙인 입력은 모든 레버에서 `j`와 같다. 유일성(`settled_unique`: 유한 + `Staged`)으로 붙인 상태가 `b`와 `o`에서 같아야 하는데, 붙인 상태는 `o`에서 `a`다. 모순.
5. 계수: 사슬 성분 안에서 단자를 하나씩 덧붙여 폴리큐브 `D`를 기른다(`Grown.extend`, `Grown.cover`). 칸 하나를 붙이면 경계 상자의 세 변의 합은 많아야 1 늘어난다(`Poly.box`). `D`의 칸은 서로 다른 비공기 칸이므로 `|D| ≤ blocks`(`length_le_blocks`).

사슬은 **무방향**이다. 붙이기 논법은 "`S`가 읽기 관계의 양방향에 닫혀 있다"만 쓰므로, 사슬은 신호가 흐르는 방향을 따르지 않을 수 있다(한 블록을 읽는 두 토치 사이로 지나갈 수 있다).
`GeoPhi.lean`의 `Feeds`(방향 있는 전원 관계)와의 관계는 증명하지 않았다.

## 4. 받침 계수: 무엇이 참인가

과제의 두 번째 계수("사슬 위 가루·리피터마다 받침을 더 센다")는 다음까지만 참이다.

- **증명된 것.** 받침 쪽이 고정된 핀의 받침 칸은 단자로 더할 수 있다(2.5절 `SpecAtK`). 핀 계약이 핀 칸의 블록 종류와 방향을 고정하고 `Support`가 그 방향의 고체를 강제하므로, 레버가 붙은 블록과 출력 가루·리피터 아래 블록, 출력 토치가 붙은 블록은 `SpecAtK`의 모든 배치에서 고체다. 표의 `hpwl+`가 이것이다(이득은 0–1).
  핀 위치만 고정한 `SpecAt`에서는 성립하지 않는다(레버를 다른 면에 붙인 배치도 `SpecAt`의 원소다). `SpecAt` 위의 값은 `hpwl`이다.
- **참이 아닌 것.** "사슬 칸 수 + 그 받침 수"는 하한이 아니다. 사슬 자체가 받침 블록을 지날 수 있고, 2.7절의 토치 계단은 dist₁ + 1에 정확히 닿는다. 그래서 맨해튼 거리 기준으로는 `dist₁ + 1`이 최선이다.
- **수평 거리에 대해서는 더 큰 상수가 있을 수 있다(논증, 정리 없음).** 가루 배선은 수평 1칸에 2블록(가루 + 받침)이다. 그보다 싼 수평 전달은 3칸 주기의 반전 사슬이다: 벽 토치 X(x), 그 받침 블록 Y(x+1), Y를 가리키는 가루 D(x+2)와 D의 받침, D를 켜는 다음 벽 토치 X′(x+3) … 3칸에 4블록, 즉 **4/3**. 이보다 싼 수평 전달은 찾지 못했다.
  한 칸짜리 열(같은 (x, y)에 블록 하나)에 올 수 있는 것은 고체, 벽 토치, 벽 레버뿐이고 가루·리피터·바닥 토치는 같은 열에 받침이 있어 2블록이다. 그래서 "수평 반둘레 × c + 1" 꼴 하한에서 c > 1이 증명 대상이 되고, 위 구성 때문에 c ≤ 4/3이다.
  어떤 c가 실제로 증명되는지는 확인하지 않았다. 무방향 사슬은 한 블록을 읽는 두 벽 토치를 지나갈 수 있어(토치–블록–토치, 한 칸짜리 열 셋) 방향 있는 사슬보다 약한 상수만 줄 것으로 보인다(추정).

## 5. 도구와 결과

```sh
python3 tools/wire_bound/run.py              # 표 두 개 + 범례 + 주석 (약 35초, 대부분 Steiner DP)
python3 tools/wire_bound/run.py --selftest   # Dreyfus–Wagner를 닫힌 꼴·전수 탐색과 대조
python3 tools/wire_bound/run.py --lean       # formal/RedstoneFormal/SpecWireInst.lean의 내용을 출력
python3 tools/wire_bound/run.py --check-lean # 커밋된 Lean 파일이 도구 출력과 다르면 실패
python3 tools/wire_bound/run.py --json out.json [--dw-max 11]
```

입력: 인터페이스(`test/real_lns/**/*.interface.json`, `test/alu_display/nbt/*.outputs.json`, 전가산기 기준선은 `.rcell`), 그 배치의 NBT(핀 칸의 블록 종류와 받침 쪽, 받침 칸이 고체인지, 블록 수; `tools/wire_bound/nbt.py`가 직접 읽는다), 함수의 진리표(전가산기, n비트 가산기, BCD decoder)에서 계산한 의존 관계.
받침 칸이 저장 배치에서 고체가 아닌 핀(가산기의 레버: 가루에 붙어 있다)은 받침 쪽을 고정하지 않는다(`ld = none`, 단자 없음).

| 열 | 뜻 | 어느 집합 위의 하한인가 | 지위 |
|---|---|---|---|
| old L | `real_circuit_census.md` 4.2절의 L (정리 있는 항) | `Spec`(따라서 `SpecAt`, `SpecAtK`) | 그 문서의 지위(수는 Rust 계산) |
| pair | 의존하는 (레버, 출력) 쌍의 dist₁ + 1의 최대. 항상 hpwl 이하라 참고용 | `SpecAt` | 증명(`SpecAt.wire_dist`) + 계산 |
| hpwl | 모든 핀의 x·y·z 범위의 합 + 1 | `SpecAt` | **Lean 인스턴스 정리** `WireInst.<Lean>.hpwl` |
| hpwl+ | 핀 + 받침 쪽이 고정된 핀의 받침 칸의 범위 합 + 1 | `SpecAtK` (`SpecAt` 아님) | **Lean 인스턴스 정리** `WireInst.<Lean>.wire` |
| **L** | max(old L, hpwl+). 합이 아니다(2.4절). `SpecAt` 위에서는 max(old L, hpwl) | `SpecAtK` | 위 둘의 max |
| U | 같은 핀 기하의 최선 배치의 블록 수 | — | 측정 (아래). `†`: 저장된 그대로는 원소가 아님 |
| steiner | 핀을 모두 지나는 가장 작은 폴리큐브의 크기 = 직교 Steiner 최소 트리 길이 + 1 | `SpecAt` | **Lean이 검사하지 않음.** 폴리큐브의 존재는 Lean(`SpecAt.steiner_hub`), 값은 Python 계산: Hanan 격자 위의 Dreyfus–Wagner(단자 ≤ 11이면 정확). 격자가 충분하다는 것은 Hanan 정리의 고차원판(Snyder 1992)에 기댄 논증 |
| steiner+ | 받침 칸까지 넣은 값(`SpecAtK.steiner_hub`의 `pinTerms`). 단자가 11을 넘으면 최원점 표본 11개의 정확값(부분집합이므로 건전) | `SpecAtK` | 같음(Lean이 검사하지 않음) |
| L+ | max(old L+, L, steiner, steiner+) | `SpecAtK` | 계산 + 논증 (Lean이 검사하지 않음) |
| Lean | `SpecWireInst.lean`의 이름공간 | | |

`*`가 붙은 steiner(8비트 가산기, 핀 25개)는 정확값이 아니라 건전한 아래 추정들의 최대다: 반둘레, 부분집합 11개의 정확값, MST/2(모든 거리 공간), xy 사영의 MST × 2/3(Hwang의 평면 Steiner 비; 사영은 칸 수를 늘리지 않는다). 셋 다 논증이다.

모든 하한은 핀 사이의 오프셋에만 의존한다. 그래서 모든 핀을 같은 벡터로 옮겨도 값이 같다. 엄격 계약이 허용하는 것이 바로 그 공통 평행 이동이므로(10.1절: 입력과 출력의 이동 벡터가 같음), 아래 L은 원래 좌표에 놓인 배치뿐 아니라 엄격 계약을 지키는 모든 배치에 대한 것이다(Lean 정리는 주어진 좌표로 적혀 있고, 옮긴 좌표에 대한 문장은 같은 증명에 옮긴 좌표를 넣은 것이다. 평행 이동 불변성 자체를 정리로 두지는 않았다).

### 5.1 핀 고정 문제 (원래 핀 기하, U = 엄격 계약 아래 최선)

핀 기하는 원래 인터페이스다(`real_circuit_lns.md` 10.1절의 엄격 계약: 모든 핀의 쌍별 오프셋 유지). U는 그 계약 아래의 최선이다.

- 엄격 계약을 만족하는 고정 파일(`fa-exopt-62`, `fa-ex13x7-109`, `pins-fixed/adder2-643`, `pins-fixed/adder8-2909`, `dec-native-350`)은 NBT를 읽어 센 값이다.
- `fa-baseline` 466, `dec-whole-exact` 4,092, `dec-voxel` 2,607은 엄격 모드 실행의 최선(`real_circuit_lns.md` 10.4절 "엄격" 열)이고, 배치는 **커밋되지 않은** `target/real-lns/<키>/pins-strict/best.nbt`다. 도구는 `test/real_lns/pins-strict/<키>-*.nbt`가 있으면 그것을, 없으면 `target/…/best.nbt`를 읽어 블록 수와 핀·받침이 제자리인지 확인하고, 둘 다 없으면 문서의 수를 쓴다. 이 문서를 쓸 때는 `target`의 세 파일을 읽어 466 / 4,092 / 2,607과 "모든 핀과 받침이 제자리"를 확인했다(`test/real_lns/pins-strict/`는 아직 없었다).
- `dec-matrix` 2,785는 원본이다(엄격 LNS가 줄이지 못함).

| 회로 | 핀 | old L | pair | hpwl | hpwl+ | **L** | U | U/old L | **U/L** | steiner | steiner+ | L+ | U/L+ | Lean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `fa-exopt` | 5 | 17 | 13 | 14 | 14 | 17 | 62 | 3.6 | 3.6 | 17 | 18 | 18 | 3.4 | `faExopt` |
| `fa-ex13x7` | 5 | 17 | 20 | 20 | 20 | 20 | 109 | 6.4 | 5.5 | 24 | 26 | 26 | 4.2 | `faEx13x7` |
| `fa-baseline` | 5 | 17 | 58 | 64 | 65 | 65 | 466 | 27.4 | 7.2 | 70 | 73 | 73 | 6.4 | `faBaseline` |
| `adder2` | 7 | 14 | 81 | 81 | 82 | 82 | 643† | 45.9 | 7.8 | 85 | 87 | 87 | 7.4 | `adder2` |
| `adder8` | 25 | 21 | 186 | 199 | 200 | 200 | 2,909† | 138.5 | 14.5 | 255* | 261 | 261 | 11.1 | `adder8` |
| `dec-native` | 11 | 14 | 14 | 21 | 21 | 21 | 350 | 25.0 | 16.7 | 35 | 36 | 36 | 9.7 | `decNative` |
| `dec-matrix` | 11 | 14 | 125 | 125 | 125 | 125 | 2,785 | 198.9 | 22.3 | 129 | 131 | 131 | 21.3 | `decMatrix` |
| `dec-whole-exact` | 11 | 14 | 231 | 243 | 244 | 244 | 4,092 | 292.3 | 16.8 | 290 | 292 | 292 | 14.0 | `decWholeExact` |
| `dec-voxel` | 11 | 14 | 135 | 135 | 135 | 135 | 2,607 | 186.2 | 19.3 | 135 | 138 | 138 | 18.9 | `decVoxel` |

†: 가산기 두 종의 U 배치는 모든 레버(4개, 16개)가 가루에 붙어 있다. `Support`를 만족하지 않으므로 저장된 그대로는 `SpecAt`/`SpecAtK`의 원소가 **아니다**(Lean의 `Staged`도 `Support`를 거쳐서만 얻으므로 2.2절 S0 꼴 정리의 가정도 이 배치에 대해 확인된 것이 없다). 따라서 이 두 행의 U/L은 같은 집합 안의 두 수가 아니다.
레버를 고체에 다시 붙이는 수리(`real_circuit_lns.md` 7절 `mount_levers`: 옆 고체에 다시 붙이거나 고체 하나를 추가, 수리 뒤 전체 절차 통과)의 측정값은 핀 자유 고정 파일에서 +4(583 → 587)와 +16(2,791 → 2,807)이다. 엄격 계약 고정 파일(643, 2,909)에서는 재지 않았다. 가산기의 인스턴스 정리는 레버의 부착 방향을 고정하지 않으므로(`ld = none`) 수리된 배치가 어느 면에 붙이든 그 정리의 대상이 된다.

- 배선 하한은 핀이 흩어진 배치에서 크다. `fa-exopt`(핀 범위 합 13)에서는 기존 L = 17이 여전히 더 크다.
- 큰 배치의 U/L은 139–292에서 14.5–22.3으로 내려간다. 남은 틈은 4절(배선 1칸이 실제로는 2블록)과 6절(핀 사이가 아닌 내부 배선)에서 온다.
- `hpwl+`가 `hpwl`보다 큰 행은 넷(`fa-baseline`, `adder2`, `adder8`, `dec-whole-exact`)이고 차이는 1이다. `SpecAt` 위의 L은 그 행에서 64, 81, 199, 243이다.
- `adder8`의 steiner 255는 25개 중 11개 단자의 정확값이다. 전체 핀의 정확값은 더 크다.

### 5.2 고정 파일마다 자기 핀으로

같은 계산을 커밋된 LNS 고정 파일 15개에 각자의 핀 기하로 돌린 값이다(핀이 옮겨진 파일은 서로 다른 핀 고정 문제다). 이 행들의 `hpwl`, `hpwl+`도 Lean 인스턴스 정리다. †는 5.1절과 같다.

| 고정 파일 | 핀 | old L | pair | hpwl | hpwl+ | **L** | U | U/old L | **U/L** | steiner | steiner+ | L+ | U/L+ | Lean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `fa-exopt-62` | 5 | 17 | 13 | 14 | 14 | 17 | 62 | 3.6 | 3.6 | 17 | 18 | 18 | 3.4 | `faExopt` |
| `fa-ex13x7-109` | 5 | 17 | 20 | 20 | 20 | 20 | 109 | 6.4 | 5.5 | 24 | 26 | 26 | 4.2 | `faEx13x7` |
| `fa-baseline-264` | 5 | 17 | 35 | 39 | 40 | 40 | 264 | 15.5 | 6.6 | 44 | 46 | 46 | 5.7 | `faBaseline_264` |
| `adder2-583` | 7 | 14 | 67 | 67 | 68 | 68 | 583† | 41.6 | 8.6 | 71 | 73 | 73 | 8.0 | `adder2_583` |
| `adder8-2791` | 25 | 21 | 163 | 173 | 174 | 174 | 2,791† | 132.9 | 16.0 | 225* | 229 | 229 | 12.2 | `adder8_2791` |
| `dec-native-350` | 11 | 14 | 14 | 21 | 21 | 21 | 350 | 25.0 | 16.7 | 35 | 36 | 36 | 9.7 | `decNative` |
| `dec-matrix-2413` | 11 | 14 | 109 | 109 | 109 | 109 | 2,413 | 172.4 | 22.1 | 113 | 116 | 116 | 20.8 | `decMatrix_2413` |
| `dec-whole-exact-3090` | 11 | 14 | 165 | 177 | 178 | 178 | 3,090 | 220.7 | 17.4 | 211 | 214 | 214 | 14.4 | `decWholeExact_3090` |
| `dec-voxel-2003` | 11 | 14 | 98 | 103 | 103 | 103 | 2,003 | 143.1 | 19.4 | 108 | 110 | 110 | 18.2 | `decVoxel_2003` |
| `pins-fixed/fa-baseline-412` | 5 | 17 | 53 | 59 | 60 | 60 | 412 | 24.2 | 6.9 | 65 | 68 | 68 | 6.1 | `pfFaBaseline_412` |
| `pins-fixed/adder2-643` | 7 | 14 | 81 | 81 | 82 | 82 | 643† | 45.9 | 7.8 | 85 | 87 | 87 | 7.4 | `adder2` |
| `pins-fixed/adder8-2909` | 25 | 21 | 186 | 199 | 200 | 200 | 2,909† | 138.5 | 14.5 | 255* | 261 | 261 | 11.1 | `adder8` |
| `pins-fixed/dec-matrix-2627` | 11 | 14 | 119 | 119 | 119 | 119 | 2,627 | 187.6 | 22.1 | 123 | 125 | 125 | 21.0 | `pfDecMatrix_2627` |
| `pins-fixed/dec-whole-exact-4060` | 11 | 14 | 229 | 241 | 242 | 242 | 4,060 | 290.0 | 16.8 | 288 | 290 | 290 | 14.0 | `pfDecWholeExact_4060` |
| `pins-fixed/dec-voxel-2254` | 11 | 14 | 116 | 116 | 116 | 116 | 2,254 | 161.0 | 19.4 | 116 | 119 | 119 | 18.9 | `pfDecVoxel_2254` |

핀 자유 LNS가 핀을 당겨 줄인 배치(`dec-matrix-2413`, `dec-voxel-2003`, `adder8-2791` 등)에서는 L도 같이 줄어 U/L이 거의 같다(예: `dec-matrix` 22.3 / 22.1 / 22.1).
즉 핀을 접어서 얻은 블록은 이 하한이 재는 양(핀 사이 거리)과 같은 비율로 줄었다.

### 5.3 도구가 알린 것

- 모든 회로에서 핀 전체가 한 의존 성분이다(Lean의 `*_hub`와 같은 결론). 전가산기와 decoder는 모든 출력이 모든 입력에 의존하고, 가산기는 올림 출력이 허브다.
- 입력 칸은 모두 레버, 출력 칸은 모두 가루·리피터·토치다.
- 가산기 두 종의 레버(4개, 16개)는 고체가 아니라 가루에 붙어 있다(`real_circuit_census.md` 4.3절 한계에 적힌 것과 같은 관찰). 그 레버의 받침 쪽은 고정하지 않았다(5.1절 각주).
- 도구는 커밋된 `SpecWireInst.lean`이 자기 출력과 같은지 매번 보고한다("in sync" 또는 "DRIFT").

## 6. 한계

- **U와 L은 엄밀히 같은 집합의 수가 아니다.** L의 정리는 `SpecAt`/`SpecAtK`의 배치에 대한 것이다. U로 쓴 저장 배치는 Rust 시뮬레이터로 검증됐고 `GateAcyclic`·받침은 Rust가 판정했다(`real_circuit_lns.md` 7절). Lean의 `SpecAt` 소속은 어느 배치에 대해서도 검사하지 않았다.
- **가산기의 U는 원소가 아니다(†).** 가산기 저장 배치는 레버가 가루에 붙어 있어 `Support`를 만족하지 않는다. `SpecAt`의 원소가 아니고, 2.2절의 S0 꼴 정리도 적용된다고 말할 수 없다: 그 정리는 레버 부착을 직접 쓰지는 않지만 `Staged`를 가정하고, 이 저장소에서 `Staged`를 얻는 길(`staged_of_gateAcyclic`)은 `Support`를 요구한다. 수리된 배치의 블록 수는 엄격 계약 고정 파일에서 재지 않았다(5.1절 각주).
- **엄격 U 셋은 커밋된 파일이 아니다.** `fa-baseline` 466, `dec-whole-exact` 4,092, `dec-voxel` 2,607은 `target/real-lns/<키>/pins-strict/best.nbt`(커밋 안 됨)에서 왔다(5.1절).
- **Lean이 계산하지 않은 수.** `hpwl`, `hpwl+`는 Lean 인스턴스 정리다. old L(census, Rust 계산), U(블록 수), Steiner 값과 L+는 Lean이 검사하지 않았다. 핀 좌표·받침 쪽이 저장 파일의 것과 같다는 것(파일 읽기)도 Python이다.
- **핀 사이만 본다.** 하한은 레버와 출력 사이의 연결만 강제한다. 게이트 사이의 내부 배선(셀 사이 거리, 팬아웃)은 보지 못한다. `dec-native`(핀 범위 합 20)에서 L = 21 대 U = 350인 것이 그 예다.
- **단위당 1블록.** 실제 가루 배선은 받침 때문에 단위당 2블록이고 15칸마다 리피터가 든다. 맨해튼 거리로는 1이 최선이고(2.7절), 수평 거리의 더 큰 상수는 증명하지 않았다(4절).
- **무방향 사슬.** 다른 레버를 거쳐 가는 사슬도 허용한다(다른 레버의 상태는 두 입력에서 같으므로 원리상 뺄 수 있지만 하지 않았다). 계수에는 영향이 없다.
- **의존 성분이 여럿인 회로**는 다루지 않았다. 성분마다 따로 폴리큐브가 있지만 서로소인지 모르므로 합할 수 없고, 도구는 가장 큰 성분만 쓴다(여기 회로에서는 생기지 않는다).
- **상자 무관.** 하한은 핀 위치에만 의존한다. 핀이 가까우면 0에 가깝다. 핀 자유 문제(`Spec phiPins`)에는 아무것도 주지 않는다.

## 7. 다음 조임

1. **부품 사슬.** 붙이기 논법은 "읽는 부품–읽히는 부품" 관계에만 닫혀 있으면 된다. 사슬을 부품(가루·토치·리피터·레버)의 목록으로 적고 걸음을 종류별로 나누면(직접 이웃 / 블록 경유 / 계단), 한 칸짜리 열이 연달아 올 수 있는 횟수를 세어 수평 반둘레에 1보다 큰 상수를 곱한 하한을 노릴 수 있다(4절; 상수는 미정). 다른 레버를 사슬에서 빼는 것도 이때 같이 한다.
2. **방향.** 정착 상태의 유일성 대신 단계(`stage`) 귀납으로 출력의 뒤쪽 원뿔만 보면 방향 있는 사슬이 된다. 4절의 4/3 구성이 상한이므로 목표는 4/3이다. 가루의 세기(15칸마다 리피터)도 방향 있는 사슬에서만 셀 수 있다.
3. **내부 단자.** 서로 다른 토치 함수(기존 하한의 N개)는 각자 레버와 출력에 이어져야 한다. 토치 위치는 고정이 아니므로, "핀 + 자유 단자 N개"의 최소 Steiner 꼴로 바꾸면 기존 하한과의 **합**에 가까운 것을 얻을 수 있다. 서로소 증명이 필요하다.
4. **Steiner 인증서.** 반둘레는 인스턴스 정리가 됐다(2.6절). Steiner 값은 아직 Python 계산이다. 폴리큐브 하한 인증서(절단 계수)를 Lean 검사기로 확인하는 형태가 필요하다.
5. **창 단위 사용.** LNS·ALU의 창 국소 최적성에서는 창의 경계 핀이 고정이다. 이 하한은 그대로 창마다 쓸 수 있다.
6. **`/status` 페이지.** `formal/site/claims.json`에 `SpecAt`/`SpecAtK` 집합과 실제 회로의 구간을 넣지 않았다(카탈로그의 인스턴스는 `fast_optimal_status.json`의 작은 회로들이고, 새 집합·인스턴스 종류를 넣으려면 `prepare-status.mjs`의 검사도 손봐야 한다). 후속 작업이다.
7. **가산기 수리 배치.** 엄격 계약 가산기(643, 2,909)의 레버를 고체에 붙인 배치를 만들어 †를 없앤다.

## 8. 파일

| 파일 | 내용 |
|---|---|
| `formal/RedstoneFormal/Domain/WireBound.lean` | `Link`/`SLink`/`Diag`, `FConn`/`SConn`/`WConn`, `Closed`, 규칙별 `*_agree`, `settled_glue`, `dependency_*`, `DependsOn`, `lever_sconn`, `Poly`/`Grown`, `Poly.box`, `steiner_bound`, `fconn_span`, `fconn_dist`, `lever_dist_bound` |
| `formal/RedstoneFormal/SpecWire.lean` | `SpecAt`, `SpecAt.spec`, `SpecAt.{sconn,fconn,wire_dist,wire_span,steiner,static_bound}`, `DepConn`, `Terminal`, `Hub`, `hubCheck`, `SpecAt.{wire_span_hub,steiner_hub}`, `mountDir`, `mount_solid`, `SpecAtK`, `SpecAtK.{specAt,spec,lever_mount_solid,out_mount_solid,terminal,wire_span_hub,steiner_hub}`, `SpecAt.toK`, `pinTerms`, `fullAdder_hub`, `decoder_hub`, `decoder_full`, `adder2_hub`, `adder8_hub`, `WireTight` |
| `formal/RedstoneFormal/SpecWireInst.lean` | 생성 파일: 핀 기하 19개의 `lev`/`out`/`ld`/`od`와 `hpwl`(`SpecAt`), `wire`(`SpecAtK`) 정리 |
| `formal/RedstoneFormal/Audit.lean` | 새 정리 131개의 공리 가드 |
| `tools/wire_bound/run.py`, `nbt.py` | 평가 도구(`--lean`, `--check-lean`), NBT 읽기 |

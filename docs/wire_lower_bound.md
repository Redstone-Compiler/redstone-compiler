# 배선 하한: 의존하는 핀은 블록 사슬로 이어져 있다

2026-12-12. 실제 회로의 증명된 하한 L은 레버, 서로 다른 토치 함수, 그 받침만 센다
(`docs/real_circuit_census.md` 4.2절: decoder L = 14 대 U 2,785–5,703, U/L 199–407).
실제 블록의 75–90%는 배선 가루, 그 받침, 운반 리피터인데 어느 하한도 이것을 보지 못했다.
핀 위치가 고정되면(`docs/real_circuit_lns.md` 10절의 인터페이스 계약) 배선은 기하가 강제한다.
신호는 레버에서 그 레버에 의존하는 출력까지 물리적으로 가야 한다.
이 문서는 그 사실의 첫 Lean 증명과, 실제 회로에서의 값을 적는다.

- Lean: `formal/RedstoneFormal/Domain/WireBound.lean`(S0 물리 위의 정리), `formal/RedstoneFormal/SpecWire.lean`(`Spec`과의 연결, 실제 함수, 꽉 찬 예).
- 도구: `tools/wire_bound/run.py`(Python, SAT·Rust 없음).
- `sorry`, `native_decide`, 새 공리 없음. `Audit.lean`에 새 정리 84개의 공리 가드를 넣었고 `lake exe site-export`는 sorry 0, audited 1234/1234를 보고한다.

표기: **증명**(Lean 정리), **Lean 정리 + 계산**(정리는 Lean에 있고 이 인스턴스의 수는 Python이 계산), **논증**(정리 없음), **측정**.

## 1. 요약

| 항목 | 결과 | 지위 |
|---|---|---|
| 의존 ⇒ 사슬 | 출력 칸의 정착값이 두 입력에서 다르면, 입력이 다른 레버 하나가 그 출력 칸과 **비공기 칸의 사슬**로 이어진다. 이웃한 사슬 칸은 **면을 공유**하고(맨해튼 거리 1), **고체 블록 둘이 연달아 오지 않는다** | 증명 (`dependency_sconn`) |
| 사슬 간격 r | 가루가 비공기 칸 위에 있으면 r = 1. 받침 가정이 전혀 없으면 가루 계단(옆 1 + 아래 1) 걸음이 더해져 r ≤ 2 (`dependency_wconn`). 기존 국소성 정리의 읽기 반경 4는 쓰지 않는다 | 증명 |
| 두 핀 | 블록 수 ≥ dist₁(레버, 출력) + 1 | 증명 (`lever_dist_bound`, `SpecAt.wire_dist`) |
| 여러 핀 (반둘레) | 한 사슬 성분의 단자들에 대해 블록 수 ≥ x 범위 + y 범위 + z 범위 + 1 | 증명 (`fconn_span`, `SpecAt.wire_span`) |
| Steiner 꼴 | 블록은 모든 단자를 지나는 폴리큐브(면 연결 칸 집합)를 포함한다. 그런 폴리큐브 크기의 어떤 하한도 블록 하한이다 | 증명 (`steiner_bound`, `SpecAt.steiner`) |
| 받침을 더 세기 | 맨해튼 거리에 대해서는 **불가능**: dist₁ + 1 블록으로 꽉 차는 배치가 있다(토치 계단 5블록) | 증명 (`WireTight.specAt`, `tight_blocks`) |
| 실제 회로 | U/L: 큰 decoder 셋 186–292 → 17–22, native-exact decoder 25 → 16.7, 8비트 가산기 139 → 14.5, 2비트 가산기 46 → 7.8, 전가산기 기준선 27 → 7.2 | Lean 정리 + 계산 (U는 측정) |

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
- **결합은 max다.** 사슬 칸은 기존 하한이 세는 바로 그 레버·토치·받침일 수 있다(2.5절의 토치 계단이 그 예). 서로소임을 증명하지 못했으므로 합은 주장하지 않는다.
- `SpecAt.sconn`/`fconn`: 출력 `j`가 비트 `k`에 의존하면 `lev k`와 `out j`가 사슬로 이어진다. `SpecAt.wire_dist`: dist₁ + 1 ≤ 블록.
- `DepConn`: "출력 j가 비트 k에 의존" 관계의 닫힘으로 이어진 핀들. `Terminal`: 그런 핀이거나 그 핀의 비공기 면 이웃(레버가 붙은 블록, 출력 가루 아래 블록). `SpecAt.wire_span`은 단자 목록에 대한 반둘레 하한, `SpecAt.steiner`는 Steiner 꼴이다.
- **허브 기준**(`Hub n outs jh`): 출력 `jh`가 모든 입력 비트에 의존하고 모든 출력이 어떤 비트에 의존하면 모든 핀이 한 성분이다(`depConn_pin`, `SpecAt.wire_span_hub`, `SpecAt.steiner_hub`). 실제 함수 넷은 증인 경우를 커널이 계산해 확인했다: `fullAdder_hub`, `decoder_hub`(+ `decoder_full`: 모든 세그먼트가 모든 자릿수 비트에 의존), `adder2_hub`, `adder8_hub`(올림 `sum_n`이 허브). 비트 순서는 도구와 같다(가산기: `a_i` = 비트 i, `b_i` = 비트 n + i; decoder는 `examples/support/decoder_verify.rs`의 `MASKS`, 10–15는 꺼짐).

### 2.5 꽉 찬 예: 토치 계단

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

- **증명된 것.** 핀의 받침은 단자로 더할 수 있다(`Terminal`). 핀 계약이 핀 칸의 블록 종류와 방향을 고정하고 `Support`가 그 방향의 고체를 강제하므로, 레버가 붙은 블록과 출력 가루·리피터 아래 블록은 모든 핀 고정 배치에서 비공기다. 표의 `hpwl+`가 이것이다(이득은 0–1).
- **참이 아닌 것.** "사슬 칸 수 + 그 받침 수"는 하한이 아니다. 사슬 자체가 받침 블록을 지날 수 있고, 2.5절의 토치 계단은 dist₁ + 1에 정확히 닿는다. 그래서 맨해튼 거리 기준으로는 `dist₁ + 1`이 최선이다.
- **수평 거리에 대해서는 더 큰 상수가 있을 수 있다(논증, 정리 없음).** 가루 배선은 수평 1칸에 2블록(가루 + 받침)이다. 그보다 싼 수평 전달은 3칸 주기의 반전 사슬이다: 벽 토치 X(x), 그 받침 블록 Y(x+1), Y를 가리키는 가루 D(x+2)와 D의 받침, D를 켜는 다음 벽 토치 X′(x+3) … 3칸에 4블록, 즉 **4/3**. 이보다 싼 수평 전달은 찾지 못했다.
  한 칸짜리 열(같은 (x, y)에 블록 하나)에 올 수 있는 것은 고체, 벽 토치, 벽 레버뿐이고 가루·리피터·바닥 토치는 같은 열에 받침이 있어 2블록이다. 그래서 "수평 반둘레 × c + 1" 꼴 하한에서 c > 1이 증명 대상이 되고, 위 구성 때문에 c ≤ 4/3이다.
  어떤 c가 실제로 증명되는지는 확인하지 않았다. 무방향 사슬은 한 블록을 읽는 두 벽 토치를 지나갈 수 있어(토치–블록–토치, 한 칸짜리 열 셋) 방향 있는 사슬보다 약한 상수만 줄 것으로 보인다(추정).

## 5. 도구와 결과

```sh
python3 tools/wire_bound/run.py            # 표 두 개 + 주석 (약 35초, 대부분 Steiner DP)
python3 tools/wire_bound/run.py --selftest # Dreyfus–Wagner를 닫힌 꼴·전수 탐색과 대조
python3 tools/wire_bound/run.py --json out.json [--dw-max 11]
```

입력: 인터페이스(`test/real_lns/**/*.interface.json`, `test/alu_display/nbt/*.outputs.json`, 전가산기 기준선은 `.rcell`), 그 배치의 NBT(핀 칸의 블록 종류와 부착 방향, 블록 수; `tools/wire_bound/nbt.py`가 직접 읽는다), 함수의 진리표(전가산기, n비트 가산기, BCD decoder)에서 계산한 의존 관계.

| 열 | 뜻 | 지위 |
|---|---|---|
| old L | `real_circuit_census.md` 4.2절의 L (정리 있는 항) | 그 문서의 지위 |
| pair | 의존하는 (레버, 출력) 쌍의 dist₁ + 1의 최대 | Lean 정리(`SpecAt.wire_dist`) + 계산 |
| hpwl | 모든 핀의 x·y·z 범위의 합 + 1 | Lean 정리(`SpecAt.wire_span_hub` + 그 함수의 `*_hub`) + 계산 |
| hpwl+ | 핀의 받침(고체인 것)을 단자로 더한 값 | 같음 (`Terminal`의 면 이웃) |
| wire L | max(pair, hpwl, hpwl+) | 같음 |
| **L = max** | max(old L, wire L). 합이 아니다(2.4절) | 같음 |
| U | 같은 핀 기하의 최선 배치의 블록 수 | 측정 (아래) |
| steiner | 핀을 모두 지나는 가장 작은 폴리큐브의 크기 = 직교 Steiner 최소 트리 길이 + 1 | 폴리큐브의 존재는 Lean(`SpecAt.steiner_hub`), **값은 Python 계산**: Hanan 격자 위의 Dreyfus–Wagner(단자 ≤ 11이면 정확). 격자가 충분하다는 것은 Hanan 정리의 고차원판(Snyder 1992)에 기댄 **논증**이고, 계산은 Lean이 검사하지 않는다 |
| steiner+ | 받침 단자까지 넣은 값. 단자가 11을 넘으면 최원점 표본 11개의 정확값(부분집합이므로 건전) | 같음 |
| L+ | max(old L+, L, steiner, steiner+) | 논증 포함 |

`*`가 붙은 steiner(8비트 가산기, 핀 25개)는 정확값이 아니라 건전한 아래 추정들의 최대다: 반둘레, 부분집합 11개의 정확값, MST/2(모든 거리 공간), xy 사영의 MST × 2/3(Hwang의 평면 Steiner 비; 사영은 칸 수를 늘리지 않는다). 셋 다 논증이다.

### 5.1 핀 고정 문제 (원래 핀 기하, U = 엄격 계약 아래 최선)

핀 기하는 원래 인터페이스다(`real_circuit_lns.md` 10.1절의 엄격 계약: 모든 핀의 쌍별 오프셋 유지). U는 그 계약 아래의 최선이다:
엄격 계약을 만족하는 고정 파일(`fa-exopt-62`, `fa-ex13x7-109`, `pins-fixed/adder2-643`, `pins-fixed/adder8-2909`, `dec-native-350`)은 NBT를 읽어 센 값이고,
`fa-baseline` 466, `dec-whole-exact` 4,092, `dec-voxel` 2,607은 그 문서 10.4절 "엄격" 열의 수(배치는 고정 파일로 두지 않았다), `dec-matrix` 2,785는 원본이다(엄격 LNS가 줄이지 못함).

| 회로 | 핀 | old L | pair | hpwl | hpwl+ | wire L | **L = max** | U | U/old L | **U/L** | steiner | steiner+ | L+ | U/L+ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fa-exopt` | 5 | 17 | 13 | 14 | 14 | 14 | 17 | 62 | 3.6 | 3.6 | 17 | 18 | 18 | 3.4 |
| `fa-ex13x7` | 5 | 17 | 20 | 20 | 20 | 20 | 20 | 109 | 6.4 | 5.5 | 24 | 26 | 26 | 4.2 |
| `fa-baseline` | 5 | 17 | 58 | 64 | 65 | 65 | 65 | 466 | 27.4 | 7.2 | 70 | 73 | 73 | 6.4 |
| `adder2` | 7 | 14 | 81 | 81 | 82 | 82 | 82 | 643 | 45.9 | 7.8 | 85 | 87 | 87 | 7.4 |
| `adder8` | 25 | 21 | 186 | 199 | 200 | 200 | 200 | 2,909 | 138.5 | 14.5 | 255* | 261 | 261 | 11.1 |
| `dec-native` | 11 | 14 | 14 | 21 | 21 | 21 | 21 | 350 | 25.0 | 16.7 | 35 | 36 | 36 | 9.7 |
| `dec-matrix` | 11 | 14 | 125 | 125 | 125 | 125 | 125 | 2,785 | 198.9 | 22.3 | 129 | 131 | 131 | 21.3 |
| `dec-whole-exact` | 11 | 14 | 231 | 243 | 244 | 244 | 244 | 4,092 | 292.3 | 16.8 | 290 | 292 | 292 | 14.0 |
| `dec-voxel` | 11 | 14 | 135 | 135 | 135 | 135 | 135 | 2,607 | 186.2 | 19.3 | 135 | 138 | 138 | 18.9 |

- 배선 하한은 핀이 흩어진 배치에서 크다. `fa-exopt`(핀 범위 합 13)에서는 기존 L = 17이 여전히 더 크다.
- 큰 배치의 U/L은 139–292에서 14.5–22.3으로 내려간다. 남은 틈은 4절(배선 1칸이 실제로는 2블록)과 6절(핀 사이가 아닌 내부 배선)에서 온다.
- `adder8`의 steiner 255는 25개 중 11개 단자의 정확값이다. 전체 핀의 정확값은 더 크다.

### 5.2 고정 파일마다 자기 핀으로

같은 계산을 커밋된 LNS 고정 파일 15개에 각자의 핀 기하로 돌린 값이다(핀이 옮겨진 파일은 서로 다른 핀 고정 문제다).

| 고정 파일 | 핀 | old L | pair | hpwl | hpwl+ | wire L | **L = max** | U | U/old L | **U/L** | steiner | steiner+ | L+ | U/L+ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fa-exopt-62` | 5 | 17 | 13 | 14 | 14 | 14 | 17 | 62 | 3.6 | 3.6 | 17 | 18 | 18 | 3.4 |
| `fa-ex13x7-109` | 5 | 17 | 20 | 20 | 20 | 20 | 20 | 109 | 6.4 | 5.5 | 24 | 26 | 26 | 4.2 |
| `fa-baseline-264` | 5 | 17 | 35 | 39 | 40 | 40 | 40 | 264 | 15.5 | 6.6 | 44 | 46 | 46 | 5.7 |
| `adder2-583` | 7 | 14 | 67 | 67 | 68 | 68 | 68 | 583 | 41.6 | 8.6 | 71 | 73 | 73 | 8.0 |
| `adder8-2791` | 25 | 21 | 163 | 173 | 174 | 174 | 174 | 2,791 | 132.9 | 16.0 | 225* | 229 | 229 | 12.2 |
| `dec-native-350` | 11 | 14 | 14 | 21 | 21 | 21 | 21 | 350 | 25.0 | 16.7 | 35 | 36 | 36 | 9.7 |
| `dec-matrix-2413` | 11 | 14 | 109 | 109 | 109 | 109 | 109 | 2,413 | 172.4 | 22.1 | 113 | 116 | 116 | 20.8 |
| `dec-whole-exact-3090` | 11 | 14 | 165 | 177 | 178 | 178 | 178 | 3,090 | 220.7 | 17.4 | 211 | 214 | 214 | 14.4 |
| `dec-voxel-2003` | 11 | 14 | 98 | 103 | 103 | 103 | 103 | 2,003 | 143.1 | 19.4 | 108 | 110 | 110 | 18.2 |
| `pins-fixed/fa-baseline-412` | 5 | 17 | 53 | 59 | 60 | 60 | 60 | 412 | 24.2 | 6.9 | 65 | 68 | 68 | 6.1 |
| `pins-fixed/adder2-643` | 7 | 14 | 81 | 81 | 82 | 82 | 82 | 643 | 45.9 | 7.8 | 85 | 87 | 87 | 7.4 |
| `pins-fixed/adder8-2909` | 25 | 21 | 186 | 199 | 200 | 200 | 200 | 2,909 | 138.5 | 14.5 | 255* | 261 | 261 | 11.1 |
| `pins-fixed/dec-matrix-2627` | 11 | 14 | 119 | 119 | 119 | 119 | 119 | 2,627 | 187.6 | 22.1 | 123 | 125 | 125 | 21.0 |
| `pins-fixed/dec-whole-exact-4060` | 11 | 14 | 229 | 241 | 242 | 242 | 242 | 4,060 | 290.0 | 16.8 | 288 | 290 | 290 | 14.0 |
| `pins-fixed/dec-voxel-2254` | 11 | 14 | 116 | 116 | 116 | 116 | 116 | 2,254 | 161.0 | 19.4 | 116 | 119 | 119 | 18.9 |

핀 자유 LNS가 핀을 당겨 줄인 배치(`dec-matrix-2413`, `dec-voxel-2003`, `adder8-2791` 등)에서는 L도 같이 줄어 U/L이 거의 같다(예: `dec-matrix` 22.3 / 22.1 / 22.1).
즉 핀을 접어서 얻은 블록은 이 하한이 재는 양(핀 사이 거리)과 같은 비율로 줄었다.

### 5.3 도구가 알린 것

- 모든 회로에서 핀 전체가 한 의존 성분이다(Lean의 `*_hub`와 같은 결론). 전가산기와 decoder는 모든 출력이 모든 입력에 의존하고, 가산기는 올림 출력이 허브다.
- 입력 칸은 모두 레버, 출력 칸은 모두 가루·리피터·토치다.
- 가산기 두 종의 레버(4개, 16개)는 고체가 아니라 가루에 붙어 있다(`real_circuit_census.md` 4.3절 한계에 적힌 것과 같은 관찰). 그 칸은 단자로 쓰지 않았다.

## 6. 한계

- **U와 L은 엄밀히 같은 집합의 수가 아니다.** L의 정리는 `SpecAt`(또는 2.2절의 S0 가정)의 배치에 대한 것이다. U로 쓴 저장 배치는 Rust 시뮬레이터로 검증됐고 `GateAcyclic`·받침은 Rust가 판정했다(`real_circuit_lns.md` 7절). Lean의 `SpecAt` 소속은 검사하지 않았다. 가산기는 레버가 가루에 붙어 있어 저장된 그대로는 `Support`를 만족하지 않는다(2.2절의 S0 꼴 정리는 레버 부착을 쓰지 않으므로 그 가정만 보면 적용된다). `dec-*`의 strict U 셋은 문서의 수다.
- **인스턴스의 수는 Lean이 계산하지 않았다.** Lean에 있는 것은 일반 정리와 네 함수의 허브 사실이다. 핀 좌표의 범위 합, Steiner 값, 블록 수는 Python이 계산했다. 핀 좌표와 함수를 넣은 인스턴스 정리는 만들지 않았다.
- **핀 사이만 본다.** 하한은 레버와 출력 사이의 연결만 강제한다. 게이트 사이의 내부 배선(셀 사이 거리, 팬아웃)은 보지 못한다. `dec-native`(핀 범위 합 20)에서 L = 21 대 U = 350인 것이 그 예다.
- **단위당 1블록.** 실제 가루 배선은 받침 때문에 단위당 2블록이고 15칸마다 리피터가 든다. 맨해튼 거리로는 1이 최선이고(2.5절), 수평 거리의 더 큰 상수는 증명하지 않았다(4절).
- **무방향 사슬.** 다른 레버를 거쳐 가는 사슬도 허용한다(다른 레버의 상태는 두 입력에서 같으므로 원리상 뺄 수 있지만 하지 않았다). 계수에는 영향이 없다.
- **의존 성분이 여럿인 회로**는 다루지 않았다. 성분마다 따로 폴리큐브가 있지만 서로소인지 모르므로 합할 수 없고, 도구는 가장 큰 성분만 쓴다(여기 회로에서는 생기지 않는다).
- **상자 무관.** 하한은 핀 위치에만 의존한다. 핀이 가까우면 0에 가깝다. 핀 자유 문제(`Spec phiPins`)에는 아무것도 주지 않는다.

## 7. 다음 조임

1. **부품 사슬.** 붙이기 논법은 "읽는 부품–읽히는 부품" 관계에만 닫혀 있으면 된다. 사슬을 부품(가루·토치·리피터·레버)의 목록으로 적고 걸음을 종류별로 나누면(직접 이웃 / 블록 경유 / 계단), 한 칸짜리 열이 연달아 올 수 있는 횟수를 세어 수평 반둘레에 1보다 큰 상수를 곱한 하한을 노릴 수 있다(4절; 상수는 미정). 다른 레버를 사슬에서 빼는 것도 이때 같이 한다.
2. **방향.** 정착 상태의 유일성 대신 단계(`stage`) 귀납으로 출력의 뒤쪽 원뿔만 보면 방향 있는 사슬이 된다. 4절의 4/3 구성이 상한이므로 목표는 4/3이다. 가루의 세기(15칸마다 리피터)도 방향 있는 사슬에서만 셀 수 있다.
3. **내부 단자.** 서로 다른 토치 함수(기존 하한의 N개)는 각자 레버와 출력에 이어져야 한다. 토치 위치는 고정이 아니므로, "핀 + 자유 단자 N개"의 최소 Steiner 꼴로 바꾸면 기존 하한과의 **합**에 가까운 것을 얻을 수 있다. 서로소 증명이 필요하다.
4. **인스턴스 정리.** 핀 좌표를 넣은 `decide` 정리(예: `dec-matrix`의 125)를 만들어 Python 산술을 신뢰 기반에서 뺀다. Steiner 값은 폴리큐브 하한 인증서(절단 계수)를 Lean 검사기로 확인하는 형태가 필요하다.
5. **창 단위 사용.** LNS·ALU의 창 국소 최적성에서는 창의 경계 핀이 고정이다. 이 하한은 그대로 창마다 쓸 수 있다.

## 8. 파일

| 파일 | 내용 |
|---|---|
| `formal/RedstoneFormal/Domain/WireBound.lean` | `Link`/`SLink`/`Diag`, `FConn`/`SConn`/`WConn`, `Closed`, 규칙별 `*_agree`, `settled_glue`, `dependency_*`, `DependsOn`, `lever_sconn`, `Poly`/`Grown`, `Poly.box`, `steiner_bound`, `fconn_span`, `fconn_dist`, `lever_dist_bound` |
| `formal/RedstoneFormal/SpecWire.lean` | `SpecAt`, `SpecAt.spec`, `SpecAt.{sconn,fconn,wire_dist,wire_span,steiner,static_bound}`, `DepConn`, `Terminal`, `Hub`, `hubCheck`, `SpecAt.{wire_span_hub,steiner_hub}`, `fullAdder_hub`, `decoder_hub`, `decoder_full`, `adder2_hub`, `adder8_hub`, `WireTight` |
| `formal/RedstoneFormal/Audit.lean` | 새 정리 84개의 공리 가드 |
| `tools/wire_bound/run.py`, `nbt.py` | 평가 도구, NBT 읽기 |

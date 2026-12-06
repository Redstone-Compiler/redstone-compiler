# 클래스 네트워크 사영 정리 (트랙 G0)

2026-12-06 작성. `docs/fast_optimal_roadmap.md` 1.2절의 G0이다.
N2(`docs/fast_optimal_xor.md` 4.2절)의 "모든 배치는 클래스 네트워크로 사영된다"를 Lean 정리로 만들었다.
분류 기호는 기존 문서와 같다(**증명됨**, **가정**, **논증**, **미검증**).

- Lean: `formal/RedstoneFormal/Domain/GeoNetwork.lean`(술어), `formal/RedstoneFormal/Domain/GeoProjection.lean`(사영과 정리)
- 공리 가드: `formal/RedstoneFormal/Audit.lean` 끝의 "Class-network projection (G0)" 절(23개, 모두 표준 공리만)
- `sorry`, `native_decide` 없음

## 0. 요약

| 무엇 | 상태 |
|---|---|
| `encode_network`의 절을 옮긴 Lean 술어 `ClassNet` | 정의(3절에 Rust와의 차이) |
| S0 물리 배치의 사영이 `ClassNet`을 만족하고 `레버 + 비용 ≤ 블록 수` | **증명됨**(`phys_projects_to_network`), 가정 2개(아래) |
| 순위 범위(Rust는 `1..levels`) | **증명됨**(`compress_classNet`) |
| 클래스 하한이 블록 하한이라는 결론 | **증명됨**(`class_network_bound_sound`) |
| 기본 모드 사영이 물리만으로 성립 | **거짓**. 8블록 NAND가 반례(2.3절) |
| Φ 해가 두 가정을 만족 | **논증**(Lean 미연결, 5절) |

결론적으로 N2·N3·N4의 "사영 논증" 고리는 이제 Lean 정리다. 대신 물리가 아닌 Φ의 표현 제한 두 개가
이름 붙은 가정으로 드러났다. 기본 모드의 클래스 하한(NAND 9, XOR 15 등)은 **Φ 상대** 하한이고, 물리 하한이 아니다.
이것은 N2 문서가 "Φ-relative"라고 부른 그대로이지만, 이번에 어디가 Φ 상대인지가 정확해졌다.

## 1. 정리

### 1.1 주 정리

```lean
theorem phys_projects_to_network
    (hfin : FiniteWorld w cells) (hS : Support w)
    (hga : GateAcyclic w stage) (hsel : ∀ k, k < N → Settled w (sel k) (enc k))
    (hll : LeverList w ls) (hln : ls.Nodup)
    (hlin : ∀ p ∈ ls, ∀ q ∈ ls, (∀ k, k < N → enc k p = enc k q) → p = q)
    {outs : List (Pos × Nat)} (hout : ∀ o ∈ outs, OutCell w o.1 ∧ o.2 ≠ 0 ∧ cls w sel N o.1 = o.2)
    {vocab : Nat → Prop} (hvoc : ∀ c, w c ≠ .air → vocab (cls w sel N c))
    (hU : DustUniform w sel N) (hW : WireRanked w sel N ρ K merged) :
    ClassNet (probOf w sel N ls (outs.map (·.2)) merged vocab)
        (proj w sel N cells (key w stage ρ K) ls merged) ∧
      ls.length + cost (proj w sel N cells (key w stage ρ K) ls merged) ≤ blocks w cells
```

- `sel k`는 경우 `k`의 안정 상태 하나다. `GateAcyclic`이면 문(gate)과 가루의 안정 상태가 유일하므로(G1) 고르는 방식은 결과에 영향이 없다.
- `merged`는 두 모드를 함께 다룬다. 기본 모드(`merged = false`)는 `WireRanked`의 정확성 조항이 추가로 필요하다(1.3절).
- `phys_projects_to_network_impl`은 출력을 `ImplementsAll`로 받는 판이다(`block_bound_sound`와 같은 형식).

### 1.2 하한으로 쓰는 형태

```lean
theorem class_network_bound_sound ... {L : Nat}
    (hL : ∀ net, ClassNet P net → (∀ x ∈ net.nodes, 1 ≤ net.rank x ∧ net.rank x ≤ cost net) →
      L ≤ P.inputs.length + cost net) :
    L ≤ blocks w cells
```

`class_floor`가 "예산 k에서 네트워크 SAT이 UNSAT"으로 얻는 하한이 바로 `hL`이다. Rust의 순위 변수는
`levels = budget − n`개라서 순위가 `1..levels`에 갇힌다. `compress_classNet`은 순위를 "더 낮은 순위의 노드 수 + 1"로
바꿔도 모든 절과 비용이 유지되고 순위가 `1..노드 수 ≤ 비용`에 들어감을 보인다. 그래서 Rust의 순위 범위는 손실이 없다.

### 1.3 가정 (물리가 아닌 것)

| 가정 | 내용 | 왜 물리가 아닌가 | Φ에서의 근거(**논증**) |
|---|---|---|---|
| `DustUniform` | 가루→가루 관계로 이어진 두 가루는 모든 경우에 같은 값을 보인다 | 물리 가루는 거리에 따라 세기가 줄어 긴 선의 칸마다 마스크가 다를 수 있다 | 기본 모드 `copy_class`(양방향 같음), 병합 모드 `merged_dust_sub`(양방향 ⊆). `Reach15`가 감쇠를 막는다 |
| `WireRanked ρ K merged` | (1) 켜진 가루마다 같은 선(`DustConn`)의 어떤 가루에 붙은 구동자(토치·레버·리피터·강전원 블록)가 그 경우에 전원을 준다. 구동자가 블록이면 `ρ 블록 < ρ 가루`. (2) 약전원으로만 켜진 블록마다 그 경우에 켜진 가루가 먹이고 `ρ 가루 < ρ 블록`. (3) 기본 모드에서는 구동자가 주는 마스크가 가루의 마스크와 같다 | 블록이 어떤 경우에는 선을 구동하고 다른 경우에는 그 선에 약전원을 받으면 일관된 `ρ`가 없다. (3)은 OR 가루(병합)를 금지한다 | Φ의 칸별 `Rank`와 규칙 "정당화"(기여 간선은 Rank가 엄격히 증가). 기본 모드의 (3)은 `copy_class` |

나머지 가정은 물리 또는 Rust 적용 조건 그대로다.

| 가정 | 대응 |
|---|---|
| `GateAcyclic w stage` | Rust `gate_cycle_check`(필수 조건). `timing_iff_gateAcyclic`으로 타이밍 규칙과 동치 |
| `Support w` | rsdsl 받침 규칙 |
| `LeverList`, `ls.Nodup`, `hlin`(레버마다 다른 함수) | 입력마다 레버 하나(`ClassProblem::inputs`) |
| `hout`(출력은 가루·리피터·토치, 마스크 ≠ 0) | `of_netlist`가 상수 출력을 거부 |
| `hvoc`(비공기 칸의 클래스가 어휘 안) | Φ의 클래스 변수 정의(넷리스트 자체 어휘) |

`dustUniform_of_no_dust`, `wireRanked_of_no_dust`: 가루가 없는 배치는 두 가정을 자동으로 만족한다(가정끼리 모순이 아님).

### 1.4 기본 모드 반례 (물리만으로는 거짓)

`docs/block_lower_bound.md` 3.1의 8블록 NAND는 `Staged`이고 S0에서 NAND를 구현한다(`nand2_needs_eight_blocks`가 등호).
기본 모드 클래스 하한은 NAND2에서 9다(`fast_optimal_xor.md` 4.3절). 그러므로 "모든 물리 배치가 비용 ≤ 블록 수인 기본 모드
네트워크로 사영된다"는 거짓이고, 기본 모드에는 Φ의 제한(가루는 원천 하나를 그대로 복사)이 반드시 필요하다.
이 배치에서 깨지는 것은 `WireRanked` (3)이다. 출력 가루가 두 토치의 OR를 싣는다.

## 2. 사영의 정의

| 대상 | 정의 |
|---|---|
| 칸의 값 `onSt` | 블록: `blockPowered`, 가루: 레벨 > 0, 토치·리피터·레버: `lit` |
| 클래스 `cls c` | `toMask (fun k => onSt (sel k) c) N` |
| 강전원 마스크 `smask c` | `strongPowered`의 마스크 |
| 노드 `nodeOf c` | 블록 → `S (cls) (smask)`, 클래스 ≠ 0인 가루·토치·리피터 → `D`·`T`·`R`. 레버·공기·죽은 칸은 노드 없음 |
| 칸 키 `key c` | `stage c * (K + 1) + (가루·블록이면 1 + ρ c, 아니면 0)` |
| 노드 순위 | 대표 칸(키가 최소인 칸, `repOf`)의 키 |
| `under` | 대표 블록 바로 아래 토치의 클래스(≠ 0일 때) |
| `below t y` | 클래스 t의 어떤 토치 바로 위 칸이 노드 y(블록 노드, `t ⊆ h`) |
| `attach i y` | 클래스 i 레버가 매달린 블록의 노드가 y |
| `repIn r y` | 클래스 r 리피터의 출력 칸이 노드 y(블록 노드, `r ⊆ h`) |
| `repDust r d` | 클래스 r 리피터의 출력 칸이 `D d`이고 모드 조건과 순위 조건을 만족 |

간선은 "물리 증인이 있는 것 전부"다. Rust 해가 고를 수 있는 것보다 많을 수 있지만, 모두 증인이 있으므로 비용 계산이 성립한다.

키 순서가 하는 일:

- 토치: 받침보다 단계가 크다(`TorchStaged`).
- 리피터: 뒤 칸보다 단계가 크다(`FeedsStaged`의 엄격 조건). 대표 리피터는 키 최소라서 뒤 칸이 같은 클래스 리피터일 수 없다. 리피터 사슬의 첫 칸이 자연히 원천이 된다.
- 가루: 같은 선의 가루는 단계가 같다(가루 관계가 대칭이고 단계가 단조이므로, `dustConn_stage`). 문(토치·리피터·레버) 구동자는 같은 단계에서도 앞선다. 블록 구동자는 `ρ`로 앞선다.
- 블록: 강전원 원천(토치·리피터·레버)은 같은 단계에서 앞서고, 약전원 가루는 `ρ`로 앞선다.

## 3. 절별 증명

| `ClassNet` 필드 | Rust 절 | Lean 보조정리 | 쓰는 물리 사실 |
|---|---|---|---|
| `torch` | 토치 → 보수 클래스 받침, 앞 순위 | `proj_torch` | `torch_on`(토치 = ¬받침), `TorchStaged` |
| `strong_sub`, `below_wf`, `attach_wf`, `repIn_wf` | 간선 변수의 존재 조건 | `proj_strong_sub`, `proj_attach_wf` | `strongPowered_iff`(문 원천이 켜지면 강전원) |
| `attach_one` | 레버는 블록 하나 | `proj_attach_one` | 레버 함수가 서로 다름 |
| `under_wf`, `strong` | 대표 칸의 강전원 덮기 | `proj_under_wf`, `proj_strong` | `strongPowered_iff`, 간선 역추적(`feeds_*_inv`) |
| `contrib` | 대표 칸의 기여자 덮기 | `proj_contrib` | 강전원 아니면 `WireRanked.weak`, `block_of_dust` |
| `dust_support` | 가루는 자기 클래스를 포함하는 블록 위 | `proj_dust_support` | `Support.dust`, 위 가루가 블록에 약전원 |
| `dust` | 가루 원천(병합: 경우마다, 기본: 첫 경우) | `proj_dust` | `WireRanked.dust`, `dust_driven`(구동되면 15), `DustUniform` |
| `rep`, `rep_support` | 리피터 원천과 받침 | `proj_rep`, `proj_rep_support` | `rep_on`(리피터 = 뒤 칸), `feeds_rep_src`(뒤 칸은 하나) |
| `outputs` | 출력 노드 | `proj_outputs` | `OutCell` |
| 비용 | 노드 + 토치·리피터 다중도 | `proj_count`, `wit_ok` | 토치 위 칸, 리피터 출력 칸이 노드를 정하므로 대상마다 다른 칸. 노드끼리 칸이 겹치지 않음(`nodup_flatMap_fiber`) |

## 4. Lean 술어와 Rust 인코딩의 차이 (Aeneas·차분 시험이 닫을 곳)

`ClassNet`은 `encode_network`의 절을 필드 하나씩으로 옮겼다(`GeoNetwork.lean` 머리말의 대응표). 남은 차이는 아래와 같다.
"영향"은 Rust 하한의 건전성에 대한 영향이다.

| # | 차이 | 영향 |
|---|---|---|
| D1 | 클래스: Lean은 마스크(`Nat`), Rust는 어휘 인덱스(`functions[j]`). Lean은 `vocab` 술어로 어휘를 표현한다 | 없음. 같은 함수의 클래스는 Rust에서도 하나다 |
| D2 | Rust의 `S(j, h)`에서 `h`는 어휘 함수 합집합(`unions`)만 가능하다. Lean에는 이 제한이 없다 | 없음. `strong` 절이 `h`를 강전원 원천 클래스의 합으로 만든다. 단 원천 클래스가 어휘 안이어야 하는데, 레버 클래스가 어휘 안이라는 필드가 Lean에 없다(D3) |
| D3 | Rust 입력 클래스는 어휘 인덱스다. Lean `Problem.inputs`는 `vocab`을 요구하지 않는다 | 없음(Lean이 더 약하게 요구). 사영 쪽은 `hvoc`로 레버 클래스도 어휘 안 |
| D4 | Rust 마스크는 `cases`보다 높은 비트가 0이다. Lean 술어는 이를 요구하지 않지만 사영은 `toMask`로 `< 2^N`를 만든다 | 없음 |
| D5 | 순위: Lean은 제한 없는 `Nat`, Rust는 `0..levels`, 원천은 `< levels`, 순서를 받는 노드는 `≥ 1` | `compress_classNet`으로 닫힘(순위 ∈ `1..비용`, 비용 ≤ 예산 = `levels`) |
| D6 | 간선이 Lean은 `Prop`, Rust는 리터럴이다. Rust는 존재 조건(`sub(f(x), h)` 등)을 만족하는 쌍에만 변수를 만든다 | 없음. `_wf` 필드가 같은 조건 |
| D7 | Rust `dust_in(x, S)`(비용 없음)와 기여자 변수 `c`를 Lean은 `contrib` 안의 존재로 접었다. `under`도 at-most-one 대신 `Option` | 없음(같은 해 집합의 사영) |
| D8 | 비용: Rust는 클래스마다 `at_least(targets).skip(1)`, Lean은 `nodeCost = 1 + (대상 수 − 1)`. 대상 수는 Lean에서 "있는 노드 중 간선이 참인 것의 수"다 | 없음. Rust 간선은 노드 리터럴을 함의하므로 없는 노드로 가는 간선은 거짓 |
| D9 | Rust `network_mode`의 적용 조건(`model_file` 없음, 상태·carry 없음, `given_signals` 없음, `allow_unpowered_wires = false` 등)은 Lean에 없다. Lean은 대신 1.3절의 가정을 쓴다. 특히 죽은 선 금지는 Lean에 필요 없다(죽은 칸은 노드가 되지 않는다) | Rust 쪽이 더 좁다. 안전 |
| D10 | Φ 해 → (S0 세계, 안정 상태, 클래스 일치)는 G1(`g1_default`, `g1_merged`)이 주지만 "Φ의 클래스 변수 = 물리 `cls`"와 `DustUniform`·`WireRanked`의 Lean 유도는 없다 | **남은 고리**(5절) |
| D11 | Lean 출력은 `(칸, 마스크)` 목록이고 마스크 ≠ 0이다. Rust `outputs`는 어휘 인덱스이고 상수 출력은 `of_netlist`가 거부한다 | 없음 |

차분 시험 제안: Rust가 `class_bound`의 증인 네트워크(노드, 순위, 간선)를 JSON으로 내보내고, `ClassNet`의 결정 가능 판
(유한 마스크·노드 목록이면 모든 필드가 유한 검사)을 `lake exe`로 돌린다. 반대 방향(물리 배치 → `proj` → Rust 절 평가)은
`DiffFixtures`의 NBT 고정 장치에서 `proj`를 계산해 `encode_network`의 절에 대입하면 된다.

## 5. Φ 해에 적용하기 (남은 고리)

N3/N4의 "층이 해를 지우지 않는다"(`ClassCnf.Implied`의 네트워크 부분)는 Φ 해에 대한 주장이다. 이번 정리로 남은 고리는 다음 하나로 줄었다.

> Φ 해(기본: `rank_levels > 0`, `stage_levels > 0`, `gate_cycle_check`; 병합: `lazy_dust_merge`)의 디코드 세계와
> G1 안정 상태가 `DustUniform`과 `WireRanked`를 만족한다(`ρ` = Φ의 `Rank`).

기본 모드: `DustUniform`은 `copy_class`, `WireRanked` (3)은 `copy_class`/`strong_copy`, 순서는 "정당화"의 Rank에서 온다.
가루 사슬의 정당화가 Rank를 따라 줄어드므로, 사슬 끝의 구동자는 출발 가루보다 Rank가 작다(**논증**).

병합 모드: Φ에 전역 Rank가 없다(`merged_rankOff`). lazy 루프 절은 경우마다 founded만 보장한다.
그래서 `WireRanked`의 전역 `ρ`는 병합 모드에서 **가정**으로 남는다. 이전 문서의 "병합 모드는 미검증 가정 하나를 더 진다"가
바로 이 가정이다. 이번에 그 내용이 정확히 적혔다.

한계: `WireRanked`는 필요 이상으로 강하다. 레버 a가 붙은 블록 B 옆 가루 W가 다른 레버 c로도 구동되고 B를 가리킨다고 하자.
그러면 경우 a에서는 B가 W를 구동하고, 경우 c에서는 W가 B에 약전원을 준다. `ρ`가 없으므로 정리가 적용되지 않는다.
그런데 Rust 네트워크는 W의 원천으로 레버 a를 직접 고를 수 있어서 존재한다. 블록 구동자를 그 뒤의 토치·레버로 바꾸면
가정을 "블록 뒤가 리피터인 경우"로 좁힐 수 있다(다음 단계 2).

## 6. 다음 단계

1. Φ ⇒ `DustUniform` ∧ `WireRanked`(기본 모드)를 `PhiBridge`/`GeoAgree` 위에서 Lean으로 증명한다. 그러면 기본 모드 클래스 하한이 Φ 해에 대해 가정 없이 Lean 근거를 가진다.
2. `WireRanked`의 블록 구동자 조항을 "강전원 원천이 토치·레버면 그것을 원천으로" 쓰도록 약하게 한다. 남는 경우는 리피터 → 블록 → 가루뿐이다.
3. 물리만으로 증명되는 부분을 분리한다. 켜진 가루마다 같은 선의 구동자가 존재한다는 것은 레벨 감소 귀납으로 물리에서 나온다(`ρ` 조건 없이). 그러면 가정은 순서와 정확성만 남는다.
4. 4절의 차분 시험(증인 네트워크 JSON → Lean 검사기)과 `encode_network`의 Aeneas 번역 검토. `HashMap`·`BTreeMap`을 쓰므로 바로 옮길 수는 없다. 절 목록을 만드는 순수 함수로 떼어 내야 한다.
5. G1(받침 계수)은 이 사영 위에서 노드마다 받침 칸을 세면 된다. `proj`의 대표 칸과 `wit` 목록이 그 출발점이다.

## 7. 재현

```bash
cd formal && ~/.elan/bin/lake build
```

```bash
cd formal && ~/.elan/bin/lake exe site-export
```

측정(의존 모듈 캐시 있음, `lake env lean` 단독 검사): `GeoNetwork.lean` 0.56 s, `GeoProjection.lean` 0.82 s. CPU 잠금이 필요한 측정은 없다.

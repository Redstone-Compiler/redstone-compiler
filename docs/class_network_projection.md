# 클래스 네트워크 사영 정리 (트랙 G0)

> 과거 실험의 환경변수 명령은 [설정 변환 도구](../tools/spec_search/README.md#실험-설정)로 JSON으로 옮긴 뒤 실행한다.
> 최신 프로필과 하한은 [Spec 탐색](spec_search.md)에서 확인할 수 있다.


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
| Φ 해가 `DustUniform`을 만족(두 모드) | **증명됨**(`dustUniform_of_phi`, 8절) |
| 기본 모드 Φ 해가 `WireRanked`를 만족(`ρ = Rank`) | **증명됨**(`wireRanked_of_phi_default`, 8절) |
| 기본 모드 Φ 해: 레버 + 비용 ≤ 블록, 클래스 하한 = 블록 하한 | **증명됨**(`phi_projects_to_network_default`, `phi_class_network_bound_default`) |
| 병합 모드 Φ 해가 `WireRanked`를 만족 | **거짓**. 6블록 반례(`cx_not_wireRanked`, 8.3절) |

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
| D10 | Φ 해 → (S0 세계, 안정 상태, 클래스 일치)는 G1(`g1_default`, `g1_merged`)이 준다. "Φ의 `Powered` = 물리 `cls`"(`cls_phiSel`), `DustUniform`(두 모드), `WireRanked`(기본 모드)는 8절에서 증명 | 기본 모드 **닫힘**(`phi_projects_to_network_default`). 병합 모드는 `WireRanked`가 Φ에서 거짓이라 가정으로 남음(8.3절, 반례). 9절: 병합 모드는 완화 네트워크 `ClassNetM`으로 **닫힘**(`phi_class_network_bound_merged`) |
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
그래서 `WireRanked`의 전역 `ρ`는 병합 모드에서 **가정**으로 남는다. (8.3절: 이 가정은 실제로 거짓인 Φ 해가 있다.) 이전 문서의 "병합 모드는 미검증 가정 하나를 더 진다"가
바로 이 가정이다. 이번에 그 내용이 정확히 적혔다.

한계: `WireRanked`는 필요 이상으로 강하다. 레버 a가 붙은 블록 B 옆 가루 W가 다른 레버 c로도 구동되고 B를 가리킨다고 하자.
그러면 경우 a에서는 B가 W를 구동하고, 경우 c에서는 W가 B에 약전원을 준다. `ρ`가 없으므로 정리가 적용되지 않는다.
그런데 Rust 네트워크는 W의 원천으로 레버 a를 직접 고를 수 있어서 존재한다. 블록 구동자를 그 뒤의 토치·레버로 바꾸면
가정을 "블록 뒤가 리피터인 경우"로 좁힐 수 있다(다음 단계 2).

## 6. 다음 단계

1. ~~Φ ⇒ `DustUniform` ∧ `WireRanked`(기본 모드)를 Lean으로 증명한다.~~ 완료(8절).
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

## 8. Φ 해에서 두 가정 유도 (D10 닫기)

2026-12-06 추가. Lean: `formal/RedstoneFormal/Domain/GeoPhiBridge.lean`(네임스페이스 `RedstoneFormal.Domain.PhiNet`).
공리 가드: `Audit.lean` 끝의 "Φ solutions satisfy the projection hypotheses (D10)" 절(17개, 모두 표준 공리만). `sorry`, `native_decide` 없음.
SAT은 쓰지 않았다. 반례는 커널 `decide`로 검사한다.

### 8.1 결과

| 무엇 | 모드 | 상태 | Lean |
|---|---|---|---|
| Φ 상태 `sel k = decodeState w (pw k)`에서 칸이 보이는 값 = `Powered[k, c]` | 두 모드 | **증명됨** | `onSt_phiSel`, `cls_phiSel` |
| `DustUniform` | 두 모드(`ModeOK`이면 전부) | **증명됨** | `dustUniform_of_phi` |
| `WireRanked`(`ρ = Rank`, `K = rank_levels + 1`) | 기본 | **증명됨** | `dust_driver`, `wireRanked_of_phi_default` |
| 사영 정리(가정 없이) | 기본 | **증명됨** | `phi_projects_to_network_default` |
| 클래스 하한 ⇒ 블록 하한 | 기본 | **증명됨** | `phi_class_network_bound_default` |
| 사영 정리(`DustUniform`만 제거) | 병합 | **증명됨**, `WireRanked`는 가정 | `phi_projects_to_network_merged` |
| `WireRanked` | 병합 | **거짓**(반례) | `cx_merged_phi`, `cx_not_wireRanked` |

### 8.2 기본 모드 증명

주 정리의 가정은 G1(`g1_default`)과 같고, 순위 순서가 켜져 있다는 조건 하나가 더 붙는다.

```lean
theorem phi_projects_to_network_default (hfin : FiniteWorld w cells) (hS : Support w)
    (hΦ : EagerPhi Mode.formula cfg (kindsOf w) (torchesOf w) (toElectrical w pw) J)
    (hgiven : ∀ c, ¬ J.given c) (hrank : cfg.RankOn) (h15 : Reach15 w pw)
    (hga : GateAcyclic w stage) (hll : LeverList w ls) (hln : ls.Nodup)
    (hlin : ∀ p ∈ ls, ∀ q ∈ ls, (∀ k, k < N → pw k p = pw k q) → p = q)
    (hout : ∀ o ∈ outs, OutCell w o.1 ∧ o.2 ≠ 0 ∧ toMask (fun k => pw k o.1) N = o.2)
    (hvoc : ∀ c, w c ≠ .air → vocab (toMask (fun k => pw k c) N)) :
    ClassNet (probOf w (phiSel w pw) N ls (outs.map (·.2)) false vocab)
        (proj w (phiSel w pw) N cells (key w stage J.rank (cfg.rankLevels + 1)) ls false) ∧
      ls.length + cost (proj ...) ≤ blocks w cells
```

출력 마스크와 어휘 조건은 이제 물리 `cls`가 아니라 Φ의 `Powered` 진리표로 적는다(`cls_phiSel`이 둘이 같음을 보인다).

증명의 고리:

1. **Φ 상태 = Powered.** 블록은 `solid_iff`, 가루는 `level_pos_iff`(S-a), 문은 `decodeState`의 정의, 공기는 `KindsCover`(`air_off`).
2. **`DustUniform`.** 가루→가루 관계는 대칭이다(`feeds_dust_symm`). 순방향 함의만으로 양쪽 값이 같다. 그래서 병합 모드에서도 성립한다.
3. **`WireRanked.dust`.** 기본 모드의 건전성은 가루로 들어가는 관계마다 순방향과 역방향을 둘 다 준다. 즉 "보내는 값 = 가루 값"이다(`formula_dust_eq`). 켜진 가루는 `Unpowered`가 아니므로 커버리지가 기여 관계를 준다. 정당화 규칙으로 기여자의 `Rank`가 더 작다. 기여자가 가루이면 `Rank` 귀납으로 내려간다(`dust_driver`). 처음 만나는 가루 아닌 원천이 구동자다. 같은 선(`DustConn`) 위에 있고, `Rank`가 출발 가루보다 작고, 지나온 관계가 모두 값을 복사하므로 모든 경우에 정확히 가루의 값을 보낸다. 이것이 정확성 조항 (3)이다.
4. **`WireRanked.weak`.** 켜진 블록의 커버리지 기여자는 그 경우에 켜져 있다. 토치·리피터·레버라면 블록이 강전원이 되어 가정과 모순이다. 블록→블록 관계는 없다. 남는 것은 켜진 가루이고 `Rank`가 더 작다.
5. `ρ < K`는 `Bounded`(`Rank ≤ rank_levels`)에서 온다.

필요한 Φ 규칙: 건전성(`Mode.formula`), 정당화(`OrderRules`, `RankOn`), 커버리지, `UnpoweredOff`, `KindsCover`, `Bounded`. 물리 쪽은 S-a(`settled_of_phi`)만 쓴다.

결론: **기본 모드 클래스 네트워크 하한은 이제 Φ 해에 대해 Lean 정리다**(N2·N3·N4의 기본 모드 값, 예를 들어 NAND2 9, XOR2 2x6x4의 20과 MUX 3x6x4의 18의 "사영 논증" 고리). 남은 신뢰 지점은 Φ의 Lean 옮겨 적기(`lean_rule_drift`가 감시)와 Rust `encode_network`와 `ClassNet`의 차이(4절 D1–D9, D11)다.

### 8.3 병합 모드 반례

```
z = 1:   A  B  W  C  D        A, C: 서쪽 면에 붙은 레버(A는 B에, C는 D에)
z = 0:         S              S: 가루 W의 받침
```

경우 비트 0은 레버 `A`, 비트 1은 레버 `C`다(4경우).

- 경우 `A`(k = 1): `A`가 `B`를 강전원으로 만들고, `B`가 옆 가루 `W`를 구동한다. `W`를 구동하는 다른 원천은 꺼져 있다(`cx_driver_A`).
- 경우 `C`(k = 2): `C`가 `W`를 켠다. `W`는 `C` 쪽으로 이어진 선이라 서쪽 `B`를 가리키고, `B`는 약전원만 받는다.
- 클래스(`cx_classes`): `W`와 `B`는 `A ∨ C`(0b1110), `B`의 강전원 마스크는 `A`(0b1010).

`cx_merged_phi`(`physical_merged`의 적용)는 이 배치가 병합 Φ 해임을 보인다. 즉 eager 병합 Φ, `lazy_dust_merge`의 경우별 가루 절(`DustCovered`), 모든 경우의 강전원 그래프 foundedness(그래서 모든 lazy 루프 절)를 만족한다. `GateAcyclic`(단계 0)도 성립한다.
그러나 `cx_not_wireRanked : ¬ WireRanked cxW_ cxSt 4 ρ K true`다(모든 `ρ`, `K`).
경우 `A`의 가루 조항은 `ρ B < ρ W`를, 경우 `C`의 약전원 조항은 `ρ W < ρ B`를 요구한다. 5절 "한계"에서 예상한 배치가 실제로 Φ 해다.

**사영 결론은 이 배치에서 참이다.** 네트워크 노드 `D(1110)`, `S(1110, 1010)`(B), `S(1110, 0)`(S), `S(1100, 1100)`(D)에 순위 D=1, B=2, S=2, `S(1100,1100)`=1을 주면 된다.
`D`의 원천은 경우 1에서 입력 `A`(`DustSrc`의 입력 선택지, `Sub A (A ∨ C)`, 순위 > 0), 경우 2와 3에서 입력 `C`다. `B`의 기여는 경우 2에서 `D`다.
비용은 2 + 4 = 6 ≤ 6블록이다. 깨지는 것은 결론이 아니라 `WireRanked`라는 증명 수단이다.

### 8.4 가장 약한 고치기

두 방향을 비교했다.

| 방향 | 내용 | 반례 처리 | 비용 |
|---|---|---|---|
| Φ 규칙 추가 | 병합 모드에서도 블록이 끼는 기여(블록→가루, 가루→블록)에 `Rank` 순서를 강제 | 반례를 Φ에서 지운다 | 물리적으로 정상이고 `GateAcyclic`인 배치를 잃는다(`physical_merged`의 보존 성질이 깨짐). 병합 모드의 최적값이 바뀔 수 있다 |
| 가정 약화(네트워크 쪽) | `WireRanked.dust`에서 구동자가 블록이면 대신 그 블록의 **강전원 원천**을 원천으로 쓸 수 있게 한다 | 레버면 `DustSrc`의 입력 선택지(순위 > 0만 필요), 바닥 토치면 `T x` 선택지 | Φ를 바꾸지 않는다 |

권장은 두 번째다(**논증**, Lean 미증명). 근거:

- 블록 `B`가 경우 `k`에 가루를 구동하면 `B`는 그 경우에 강전원이고, 켜진 강전원 원천(토치·리피터·레버)이 있다(`strongPowered_iff`).
- 레버: `DustSrc`의 입력 선택지는 물리 인접을 요구하지 않는다. 병합 모드 조건은 `Sub (레버 클래스) d`다. 순방향 건전성 두 번(레버→블록 강전원, 블록→가루)으로 성립한다. 순위 조건은 `0 < rank (D d)`뿐이고 가루 키는 항상 양수다(`key_pos_wire`).
- 바닥 토치: 토치→블록→가루가 모두 `FeedsStaged`라서 단계가 단조이고, 같은 단계에서는 문이 선보다 키가 작다(`key_lt_gate_wire`). 그래서 `rank T < rank D`다.
- 남는 경우는 **리피터 → 블록 → 가루**다. `DustSrc`에는 리피터를 블록 너머의 원천으로 쓰는 선택지가 없다(`repDust`는 리피터 출력 칸이 가루일 때만). 여기에는 `ρ B < ρ W`가 계속 필요하다. 이 경우까지 없애려면 `DustSrc`에 "블록 노드를 향한 리피터 클래스 `x`, `rank (R x) < rank (D d)`" 선택지를 넣어야 하고, 이것은 Rust `encode_network`의 절을 바꾸는 일이다(하한이 약해질 수 있다).

그래서 병합 모드에 남는 가정은 "리피터가 강전원으로 만든 블록이 구동하는 가루가 다른 경우에 그 블록에 약전원을 주지 않는다(전역 순서가 있다)"로 좁힐 수 있다. 이것을 증명하려면 `proj_dust`를 바꿔야 하므로 `GeoProjection.lean` 수정이 필요하다(이번 범위 밖, 다음 단계).

### 8.5 표 4의 변화

- D10: 기본 모드 닫힘. 병합 모드는 `DustUniform`만 닫힘, `WireRanked`는 반례가 있어 가정으로 남음.
- D1–D9, D11: 변화 없음. 이번 작업은 Lean 술어와 Rust 절의 차이가 아니라 Φ와 사영 가정 사이의 고리만 다룬다.

### 8.6 다음 단계

1. 8.4의 약화된 `WireRanked'`(블록 구동자를 강전원 원천으로 바꿀 수 있음)로 `proj_dust`를 다시 증명하고, 병합 모드 Φ 해에서 리피터 경우만 남기는 정리를 만든다. 남은 리피터 경우가 Φ에서 거짓인지(반례가 있는지)도 같은 방식으로 확인한다.
2. 차분 시험(4절)과 묶어서, Rust 기본 모드 해마다 `phi_class_network_bound_default`의 가정(`EagerPhi` 등)을 `PhiCheck`의 유한 검사기로 확인한다.

### 8.7 재현

```bash
cd formal && ~/.elan/bin/lake build
```

```bash
cd formal && ~/.elan/bin/lake exe site-export
```

측정: `GeoPhiBridge.lean` 단독 검사 0.9 s(의존 모듈 캐시 있음). site-export: `sorry 0, native 0, audited 501/501`. CPU 잠금이 필요한 측정은 없다.

## 9. 병합 모드: `WireRanked` 없이 닫기 (D10b)

2026-12-06 추가. Lean: `formal/RedstoneFormal/Domain/GeoMergedNet.lean`(네임스페이스 `RedstoneFormal.Domain.MergedNet`).
공리 가드: `Audit.lean` 끝의 "Merged-mode class network without `WireRanked` (D10b)" 절(21개, 모두 표준 공리만). `sorry`, `native_decide` 없음.
SAT은 쓰지 않았다(CaDiCaL 실행도, 새 SAT 인코딩도 없음). 측정은 SAT 없는 `geo_bound`만 썼다.

### 9.1 고친 방향 (8.4의 두 번째, 네트워크 쪽)

8.4절의 권장(블록 구동자를 그 블록의 강전원 원천으로 바꾼다)을 끝까지 밀었다. 남아 있던 **리피터 → 블록 → 가루** 경우는
네트워크에 선택지 하나를 더해서 닫았다.

- **`RepSrcM`**(병합 모드만): 리피터 노드 `R x`가 있고 `x ⊆ d`, `rank (R x) < rank (D d)`이면 `D d`의 경우 `k` 원천이 된다.
  `repDust`와 달리 **인접 간선이 없고 비용도 없다**(리피터는 가루가 아니라 블록을 향한다). 토치(`T x`)와 레버(입력)는
  원래 `DustSrc`에서 인접을 요구하지 않으므로 리피터만 새로 필요했다.
- `DustSrcM = DustSrc ∨ RepSrcM`, `ClassNetM`은 `ClassNet`에서 가루 절만 `DustSrcM`으로 바꾼 것이다.
  - `classNetM_of_classNet`(**증명됨**): 완화다. 그래서 `ClassNetM` 위 최소 비용 ≤ `ClassNet` 위 최소 비용이다.
  - `classNet_of_classNetM_default`(**증명됨**): 기본 모드에서는 새 선택지가 꺼져 `ClassNet`과 같다.
  - `compress_classNetM`, `contribStrong_compressM`(**증명됨**): 순위 압축(Rust 범위 `1..cost`)이 그대로 된다.
- 순위: 블록 구동자를 쓰지 않으므로 "구동 블록이 가루보다 먼저"가 필요 없다. `ρ = mρ`(가루 0, 블록 1, `K = 2`),
  즉 같은 단계에서 모든 가루가 모든 블록보다 먼저다. 약전원 조항(가루 → 블록)은 이것으로 충분하다.

Φ 규칙은 바꾸지 않았다(8.4의 첫 방향은 물리적으로 정상인 배치를 잃으므로 버렸다).

### 9.2 결과

| 무엇 | 상태 | Lean |
|---|---|---|
| 켜진 가루는 같은 선(`DustConn`)을 따라 비가루 원천이 구동하는 칸에 닿는다(유한 세계의 안정 상태, 모드 무관) | **증명됨** | `dust_reaches_driver` |
| 블록 구동자는 경우 `k`에 그 블록을 강전원으로 만든 문(토치·리피터·레버)으로 바꿀 수 있다. 문은 단계가 가루 이하이고, 켜질 때마다 가루를 켠다 | **증명됨** | `gate_driver` |
| 사영이 `ClassNetM`이고 `레버 + 비용 ≤ 블록`(가정: 유한, `Support`, `GateAcyclic`, 안정 상태, `DustUniform`, 인스턴스 모양). **`WireRanked` 없음** | **증명됨** | `phys_projects_to_merged_network` |
| 같은 것 + `ContribStrong` + 받침 계획 + 토치 계획(`+ overload + clash ≤ 블록`) | **증명됨** | `phys_projects_merged_interference` |
| 하한 형태(`ClassNetM`, 받침만, 간섭 전부) | **증명됨** | `merged_class_network_bound_sound`, `merged_support_bound_sound`, `merged_interference_bound_sound` |
| 병합 Φ 해(G1 가정 `EagerPhi Mode.mergedDust`, `given` 없음, `Reach15`, `GateAcyclic`)마다 위 사영·하한. `DustUniform`도 Φ에서 유도(`dustUniform_of_phi`) | **증명됨** | `phi_projects_to_merged_network`, `phi_class_network_bound_merged`, `phi_interference_bound_merged` |
| 8.3의 반례 `cxW_`(어떤 `ρ`로도 `WireRanked` 아님)도 `ClassNetM`으로 사영되고 `2 + cost ≤ 6` | **증명됨** | `cx_projects_merged` (`cx_leverList`, `cx_dustUniform`) |

결론: **병합 모드 클래스 네트워크 하한(`ClassNetM` 위)도 이제 Φ 해에 대해 Lean 정리다.** 남은 가정은 기본 모드와 같다:
Φ의 Lean 옮겨 적기(`lean_rule_drift`), Rust 평가기와 `ClassNetM`의 차이(4절 D1–D9, D11과 같은 종류), 열거의 완전성(논증,
`docs/geometric_network_bound.md` 3절). `phys_projects_to_merged_network`는 Φ 없이도 `DustUniform`인 모든 `GateAcyclic` S0
배치에 대해 성립한다(`physical_merged`가 다루는 배치 포함; `DustUniform`은 물리 법칙이 아니라 "선 하나에 클래스 하나" 제한이다).

증명의 고리(`proj_dust_m`): 대표 가루 `c`가 경우 `k`에 켜져 있으면 `dust_reaches_driver`로 같은 선의 `c'`와 구동자 `σ`를 얻는다.
`gate_driver`가 `σ`(문이면 그대로, 블록이면 `strongPowered_iff`의 강전원 원천)를 문 `g`로 바꾼다. `g`가 켜진 경우마다
`c'`가 켜지고(`dust_driven`), `DustUniform`으로 `c`도 켜지므로 `cls g ⊆ d`다. 단계는 `g ≤ σ ≤ c' = c`이고 문은 선보다 키가 작다
(`key_lt_gate_wire`). 토치면 `T` 선택지, 레버면 입력 선택지(`0 < rank`), 리피터면 새 `RepSrcM`이다.

### 9.3 Rust: `geo_bound.rs`의 `merged_rep_src`

`Options::merged_rep_src`(기본 꺼짐, 측정 테스트에서는 `GEO_MERGED_REP=1`): 병합 모드 `dust_source_merged`에서 리피터 원천을
고를 때 `rep_targets`에 가루를 넣지 않는다(비용 없음). 이렇게 찾는 네트워크는 `repDust` 간선이 없는 `ClassNetM`이다.

- **건전성(증명됨 + 논증).** `ClassNetM`에서 `repDust` 간선을 지워도 `ClassNetM`이다(가루 원천은 `RepSrcM`이 대신한다)
  그리고 비용·`demand`·`overload`는 늘지 않는다(**논증**). 그러므로 `ClassNetM` 위 최솟값은 `repDust` 없는 네트워크에서
  얻어지고, 평가기가 그것을 빠짐없이 본다면(완전성, **논증**) 값은 `merged_*_bound_sound` /
  `phi_*_bound_merged`로 블록 하한이다.
- `xor_tight`(G3)는 병합 모드에서 근거가 없으므로 아래 측정에서는 껐다.
- 새 단위 테스트 `merged_rep_src_is_a_relaxation_small`(**측정**): A 등급 5개에서 켠 값 ≤ 끈 값, ≤ 알려진 병합 최적,
  기본 모드에서는 값이 같음.

### 9.4 측정 (병합 모드, `geo_bound`, SAT 없음)

명령: `GEO_MERGED=1 GEO_MERGED_REP=1 GEO_MAX_VISITS=30000000 cargo test --release --no-default-features --lib geo_bound::tests::geo_bound_values -- --ignored --nocapture`
(`GEO_MERGED_REP=0`으로 비교, A 등급은 `GEO_CONFIGS=i`). 단일 스레드, CPU 잠금 안, load average 8–10(다른 세션).
"한도"는 3천만 방문에서 멈춘 것(그때까지 빈 예산 + 1).

| 인스턴스 | 받침 없음: rep_src 켬 / 끔 | 받침: 켬 / 끔 | 받침+간섭 전부: 켬 / 끔 | 알려진 병합 최적 (문서) |
|---|---|---|---|---|
| NOT / NOR2 / OR2 | 3 / 4 / 4 (같음) | 같음 | 3 / 4 / 4 (<1 ms, 같음) | 3 / 4 / 4 |
| AND2 | 9 / 9 | 9 / 9 | 9 / 9 (<1 ms) | 9 |
| NAND2 | 8 / 8 | 8 / 8 | 8 / 8 (1 ms) | 8 |
| AND3 | | | 12 / 12 (2 ms) | |
| XNOR2 | | | 15 / 15 (4.2 s / 4.1 s) | |
| XOR2 | 14 / 14 (35.9 s / 35.3 s) | 14 / 14 (36.0 s / 34.7 s) | 14 / 14 (23.7 s / 22.9 s) | [14, 17] (`fast_optimal_class_cnf.md`) |
| 반가산기 | 15 / 15 (19.7 s / 19.1 s) | ≥ 15 / ≥ 15 (한도) | ≥ 15 / ≥ 15 (한도) | 모름 |
| MUX | ≥ 16 / ≥ 16 (한도); 한도 없이 켬 **17** (168.5 s, 1.38억 방문), 끔 17 (169 s, `geometric_network_bound.md` 3절) | ≥ 16 / ≥ 16 (한도); 한도 없이 켬 **17** (167.8 s) | ≥ 16 / ≥ 16 (한도) | 모름 |

읽는 법:

- **값은 하나도 바뀌지 않았다**(**측정**). 리피터가 둘 이상의 대상을 갖는 경우(첫 대상은 비용 1에 포함)에만 차이가 날 수 있는데,
  이 인스턴스들의 최적 네트워크에는 그런 리피터가 없다. 그래서 측정한 병합 값(NOT 3, NOR2 4, OR2 4, AND2 9, NAND2 8,
  AND3 12, XNOR2 15, XOR2 14, 반가산기 15, MUX 17)은 이제 Lean이 받치는 병합 Φ 블록 하한이다(평가기 완전성은 논증).
- 알려진 병합 최적(A 등급, XOR2 ≤ 17)을 넘는 값은 없다(**측정**, 건전성 점검).
- 방문 수는 켬 쪽이 약간 많다(XOR2 2799만 vs 2698만): 리피터 원천이 비용 없이 열려 가지가 조금 는다. 시간 차이는 잡음 수준.
- 병합 XOR2는 여전히 [14, 17]이다. 이번 작업은 값이 아니라 **근거**를 바꾼다(가정 `WireRanked` 제거).

### 9.5 남은 틈

- **D10**: 두 모드 모두 닫힘(기본 8절, 병합 9절). 병합 쪽은 `ClassNet`이 아니라 완화된 `ClassNetM`에 대한 정리이고,
  `ClassNet` 자체(=`merged_rep_src` 끈 값)의 병합 건전성은 여전히 `WireRanked`(Φ에서 거짓) 아래에서만 증명돼 있다.
  측정상 두 값이 같으므로 실제 하한은 잃지 않았다.
- 평가기 쪽: `repDust` 지우기가 `overload`/`clash`를 늘리지 않는다는 것, 그리고 열거의 완전성은 **논증**이다(Lean 미증명).
- `xor_tight`(G3, `GeoTight.lean`)의 병합 모드 버전은 없다.
- **갱신(트랙 G-merged):** 병합 XOR2는 14에서 닫혔다. 14블록 병합 Φ 해가 있다(`GeoTightMerged.lean`의 `mx_merged_phi`,
  `docs/geometric_network_bound.md` 10절). 위 표의 `[14, 17]`은 이제 14다.
- **정정 (2026-12-12, 넷리스트 어휘):** 이 절의 하한은 모두 가설 `hvoc`(칸 신호가 어휘 안) 아래의 값이고, 열거는 넷리스트 어휘로
  돈다. 그래서 넷리스트 어휘 상대 하한이다. 병합 MUX 17은 Lean 자유 핀 Φ에서 거짓이다: 14칸 `mux14`가 자유 핀 병합 Φ 해다
  (`mux14_phiAdm_merged`, 커널, `docs/anytime_driver.md` 3.2). 병합 XOR2 "14에서 닫힘"도 어휘 상대이고, 어휘 없는 구간은 [12, 14]다.
- D1–D9, D11: 변화 없음.

### 9.6 재현

```bash
cd formal && ~/.elan/bin/lake build
cargo test --release --no-default-features --lib geo_bound
GEO_MERGED=1 GEO_MERGED_REP=1 GEO_MAX_VISITS=30000000 cargo test --release --no-default-features --lib geo_bound::tests::geo_bound_values -- --ignored --nocapture
```

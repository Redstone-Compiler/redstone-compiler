# 정적 블록 하한 (fast-optimal 트랙 T2)

목표: 탐색 없이 블록 수 하한을 계산해서, Exact 최적화가 하한과 같은 비용의 해를 찾는 순간
UNSAT 증명 없이 최적을 선언한다. 하한은 물리 의미론 S0에서 Lean으로 증명했고(Φ와 무관),
Rust에서 같은 값을 계산해 플래그 뒤에서 optimize 종료 조건과 `minimize` 바닥으로 쓴다.

"최적"은 항상 (상자, 핀, Φ 모드)에 상대적이다. 이 문서의 하한은 상자·핀·Φ와 무관한
**물리 하한**이므로 어느 상자, 어느 Φ의 최적보다도 작거나 같다.

> **갱신(N1, `docs/fast_optimal_a_tier.md`)**: 출력 가루의 받침 블록을 세는 `blockBoundSupp`
> (`Domain/SupportBound.lean`, `block_bound_support`, 가정 `DustOnSolid` 추가)로 NAND 하한이 7 → 8이 되어
> 물리 최적과 같아졌다. Rust `block_bound.rs`가 이 값을 쓰고, 바닥 규칙은 `static_block_floor`로 따로 끌 수 있다.

## 1. 정리

### 1.1 OR-closure (`formal/RedstoneFormal/Domain/OrClosure.lean`)

토치를 σ로 고정한 cut 의미론(`TorchBound.lean`의 `pstep`/`piter`/`plfp`)은 입력에 대해
join에 닫혀 있다. 상태 join `sjoin`은 `lit`을 `||`, 가루 세기를 `max`로 합친다.

- `pstep_join`, `piter_join`, `plfp_join`: `plfp w C (σ ⊔ σ') cells (i ⊔ j) = sjoin (plfp … σ … i) (plfp … σ' … j)`.
  모든 전원 규칙(강전원, 가루 전원, 블록 전원, 가루 목표 세기, 리피터 입력)이 OR/max에 대해
  분배되기 때문이다(`*_join` 보조정리).
- `plfp_atoms'`: 가법 관측(`Additive`: `blockPowered`, `lit`, 가루 세기 > 0)은
  원자별 최소 상태의 OR이다. 원자는 레버 하나를 켜는 것, 또는 토치 하나만 켜 둔 것이다.

결론(`BlockBound.lean`):

- `torch_nor`: `TorchOrdered` 세계에서 각 토치는 고정된 레버 집합 `RL`과 앞선 토치 집합 `RT`의 NOR이다.
- `output_or`: 관측 칸의 값은 고정된 레버·토치 집합의 OR이다.

즉 `docs/torch_lower_bound.md` 5.2에서 가설로 두었던 "회로 = OR-자유 NOR 네트워크"가
staged 세계에서 정리가 된다. 가루가 두 토치 신호를 합치는 것(merged dust)도 이 OR에 포함된다.

### 1.2 집합 탐색 (`Domain/BlockSearch.lean`)

함수는 진리표 마스크(`toMask`, 비트 x = 입력 경우 x의 값, 입력 k = x의 비트 k)로,
함수 집합은 마스크 위의 비트셋으로 표현한다.

- `lvl n k`: 서로 다른 토치 함수 k개를 차례로 추가할 때 도달 가능한 집합. 새 함수는 지금까지
  집합과 입력의 OR-closure 원소의 보수이다(`stepOk`).
- `lvlWF n k`: 각 새 함수가 레버들의 OR과 **앞선 토치 최대 하나**의 NOR인 경우(`wfStepOk`).
- `minGatesUpTo n fs 0 fuel = N`: 출력 `fs`가 전부 OR-closure에 드는 최소 k.
- `wireForced`: `lvlWF n N`의 어떤 집합도 출력 전부를 원소로 갖지 못함.

```lean
def blockBound (n : Nat) (fs : List Nat) (fuel : Nat) : Nat :=
  let N := minGatesUpTo n fs 0 fuel
  n + N + max 1 N + (if coversAt n fs N && wireForced n fs N then 1 else 0)
```

`bound_of_trace`: 실제 토치 순서의 함수 열이 `lvl`의 경로이고 출력이 그 OR-closure에
들면 N ≤ 실제 서로 다른 토치 함수 수. fuel이 부족하면 `minGatesUpTo`는 fuel을 돌려주고
`coversAt`가 거짓이라 w = 0이 되므로, fuel과 무관하게 건전하다.

### 1.3 블록 하한 (`Domain/BlockBound.lean`)

```lean
theorem block_bound_sound (hfin : FiniteWorld w cells) (htl : TorchList w ts) (htn : ts.Nodup)
    (hord : TorchOrdered w ts) (hll : LeverList w ls) (hln : ls.Nodup) (hlen : ls.length = n)
    (hn : 1 ≤ n) (hatt : Attached w) (henc : LeverBits n ls enc)
    (hex : ∀ x, ∃ s, Settled w s (enc x))
    (outs : List (Pos × (Nat → Bool)))
    (hout : ∀ of ∈ outs, OutCell w of.1 ∧ ImplementsAll w enc (obsAt w of.1) of.2)
    (fuel : Nat) :
    blockBound n (outs.map fun of => toMask of.2 (2 ^ n)) fuel ≤ blocks w cells
```

`block_bound_staged`는 `TorchOrdered` 대신 `Staged`를 받는다(단계로 `mergeSort`해 토치 순서를 만든다).

세는 방식(`blocks` = 비공기 칸 수, 레버 포함):

| 항 | 이유 |
|---|---|
| n | 입력마다 레버 하나(`LeverList`, `LeverBits`: 레버 = 세계의 스위치 전부, 서로 다른 입력 비트). |
| N | 서로 다른 토치 함수 D ≥ N 개에 토치 D개. |
| max(1, N) | 토치는 고체에 붙는다(`Attached`). 한 블록은 한 경우에 켜짐/꺼짐 값 하나만 보이므로, 서로 다른 함수의 토치는 서로 다른 지지 블록(`supp`)에 붙는다(`nodup_map_of_factor`). 레버도 블록이 필요하므로 최소 1. |
| w | D = N이면서 출력이 토치가 아니거나(가루·리피터 칸), 어떤 토치가 앞선 토치 둘 이상을 읽으면 가루나 리피터가 하나 있다. 토치 아래 칸은 하나뿐이라 둘째 토치 신호는 가루/리피터를 거친다(`wire_of_far_torch`). D > N이면 이미 1 이상 크다. |

`Audit.lean`의 "Block lower bound" 절이 13개 정리의 공리를 고정한다
(propext, Classical.choice, Quot.sound만; `blockBound_and2` 등 커널 계산은 propext만).
`sorry`와 `native_decide`는 없다. 값은 `decide +kernel`로 계산한다.

### 1.4 가정과 범위

- **Staged / TorchOrdered.** 조합 회로로서 단계가 있는 세계만 다룬다. Exact 기본 모드는
  gate-cyclic(리피터 링) 배치를 허용하므로(`docs/lean_g1_default_mode.md`) 그런 해는 정리 밖이다.
  순환 토치 네트워크가 이 하한보다 싸질 수 있는지는 미해결이다. Rust 플래그는 이 점에서
  "staged 배치에 대한 최적"을 선언한다. `gate_cycle_check`를 켜면 Exact 해가 정리 범위 안에 든다.
- **입력마다 레버 하나가 세계 안에 있다.** `absent_inputs`, 경계 입력, carry 타일은 제외.
- **출력은 함수 전체를 가루·리피터·토치 칸에서 관측**(`OutCell`, `ImplementsAll`). care 집합,
  `observations`, 고체 관측은 제외.
- Φ는 쓰지 않는다. 그래서 Φ의 표현 손실(아래 3절)이 있으면 하한과 Φ-최적 사이에 틈이 남는다.

## 2. 값

2입력은 Lean 커널 계산(`blockBound_table1`, `blockBound_table2`, 인스턴스 정리)과 Rust
`block_bound::tests::matches_lean_tables`가 같은 표를 확인한다. 3입력은 Lean 커널로 돌리면
16 GB를 넘어 중단했으므로 Rust 값만 있다.

| 함수 | N | w | 하한 |
|---|---|---|---|
| NOT | 1 | 0 | 3 |
| OR2 | 0 | 1 | 4 |
| NOR2 | 1 | 0 | 4 |
| NAND2 | 2 | 0 | 7 |
| AND2 | 3 | 1 | 9 |
| XOR2 | 3 | 1 | 9 |
| XNOR2 | 4 | 1 | 11 |
| 반가산기(합, 올림) | — | — | 11 |
| AND3, MUX, maj3 | — | — | 12 |
| XOR3, 전가산기 | 상태 상한 도달 | | ≥ 17 (불완전) |

2입력 16함수: `[4,4,6,4,6,4,9,7,9,11,4,5,4,5,4,4]` (마스크 0..15 순).

## 3. 하한과 Exact 최적의 차이

측정 환경과 표는 4절. 요약:

| 인스턴스 (상자) | 하한 | 기본 Φ 최적 | merged Φ 최적 | 틈 |
|---|---|---|---|---|
| NOT 1x3x2 | 3 | 3 | | 0 |
| NOR2 1x4x2, 2x5x3 | 4 | 4 | | 0 |
| OR2 2x4x3 | 4 | 4 | | 0 |
| AND2 2x4x3 | 9 | 9 | 9 | 0 |
| NAND2 2x4x3 (2x5x3, 3x4x3, 3x5x3도) | 7 | 9 | 8 | 2 / 1 |
| XOR2 2x6x4 | 9 | 120 s 안에 미증명(해 32–42) | 120 s 안에 미증명(해 25) | 미정 |

### 3.1 NAND: 틈의 원인

1. **Φ 표현 손실(+1).** 3x2x2에 8블록 NAND가 물리적으로 존재한다. 레버 두 개가 각자 블록 위에
   있고, 그 블록 옆에 토치를 하나씩 붙이고, 두 토치 사이 가루 하나가 둘을 OR한다.
   Rust 시뮬레이터에서 4경우 모두 맞다(`fast_opt_lower_bound_nand8_sim`). 기본 Φ는 가루가 두 토치
   신호를 합치는 것을 허용하지 않아 이 배치를 Infeasible로 거절한다(`fast_opt_lower_bound_nand8_probe`;
   `docs/representation_loss.md`의 merged-dust OR 손실과 같은 현상). `lazy_dust_merge=true`면
   Exact가 2x4x3에서 8을 최적으로 증명한다. 그러므로 **기본 Φ의 NAND 최적 9는 물리 하한으로는
   닫을 수 없다.** 닫으려면 Φ에 상대적인 하한(가루 OR 금지를 쓰는 정리)이 필요하다.
2. **지지 블록 하나(+1, 물리).** 하한 7 = 레버 2 + 토치 2 + 블록 2 + 가루 1. 실제 8블록 해는
   레버 블록 2개 위에 레버가 있고 토치 2개가 그 블록 옆면에 붙는데, 출력 가루 아래에 고체가 하나 더
   있다. 가루는 고체 위에만 놓이지만 정리는 가루의 지지 블록을 세지 않는다.

### 3.2 다음 하한 후보

- **가루 지지.** 가루는 아래 칸이 고체여야 한다. w = 1이고 강제된 가루의 지지 블록이 이미 센
  블록(토치 지지 블록, 레버 블록)과 같을 수 없으면 +1. 같은 블록이면 그 블록은 가루에서 약전원을 받지
  않지만(가루는 아래 블록에 전원을 주지 않는다) 레버·토치의 강전원은 가루로 올라가므로, "가루 지지
  블록의 값이 가루를 오염시키지 않는다"는 조건을 집합 탐색에 넣어야 한다. NAND의 8블록 해에서
  이 블록이 정확히 빠진 하나다. 리피터는 지지 블록이 필요하지만 방향이 있어 따로 다룬다.
- **여러 가루.** 토치가 앞선 토치 k개를 읽으면 가루/리피터 ≥ k−1. 지금은 0/1만 센다. AND·XOR처럼
  토치가 많을수록 효과가 크다.
- **연결성/Steiner.** 레버·토치·출력이 상자 안에서 떨어져 있으면 그 사이 칸 수. 상자·핀에 상대적이 되므로
  Exact의 고정 핀 인스턴스에 맞다.
- **Φ 상대 하한.** 기본 Φ에서 가루 OR 금지를 가정에 넣으면 NAND 9를 정적으로 닫을 수 있을 것이다.

## 4. Rust 연결과 측정

### 4.1 플래그

`ExactTuning::static_block_bound`(기본 끔). `block_bound.rs::static_floor`가 1.4절 조건(내장 모델,
상태 없음, carry 없음, `absent_inputs`·관측·care 없음, `raw_truth_bits` 아님, 1 ≤ n ≤ 6)을 확인하면:

- `max_blocks < 하한`이면 SAT 없이 Infeasible.
- 모델 param `min_blocks = 하한`을 넣는다. `exact_placer.rsdsl`의
  `rule "물리 하한: 비공기 블록 수"`가 `count(non-air) >= min_blocks`를 요구한다.
  목적식의 `at_least` 리터럴은 한 방향(함의)만 있어 단위 절 하나로는 바닥이 되지 않으므로 별도 규칙으로 둔다.
- `Incumbent`의 증명된 하한을 `block_cost × 하한`으로 시작한다. 첫 해의 비용이 하한과 같으면
  `closed()`가 즉시 최적을 보고한다(UNSAT 증명 없음).

함수 비용은 블록 수(레버 포함)이고, 리피터·토치 가중치가 0이 아닌 모델에서도 블록 항만으로 아래로 막힌다.

### 4.2 측정

재현:

```bash
NOTES=<공유 노트 폴더> OUT=target/block_bound tools/block_bound/bench.sh
```

`fast_opt_lower_bound_bench`(ignored 테스트)가 JSON 한 줄씩 낸다. 측정은 공유 CPU 잠금 안에서 했다.
다른 세션의 작업이 같은 기계에서 돌았으므로 load average를 같이 적는다.

측정: 2026-12-05 23:45–23:59 KST, CPU 잠금 안, load average 7.5–20(다른 세션 작업 포함).
`optimize`, 시간 제한 60 s(XOR 120 s), 시드 1·2·3(XOR는 1). 시간은 최적 증명까지 벽시계 초,
시드 셋의 값을 나열했다. "끔/켬"은 `static_block_bound`. 원자료: `target/block_bound/*.jsonl`.

| 인스턴스 | Φ | 최적 | 하한 | w=1 끔 | w=1 켬 | w=8 끔 | w=8 켬 |
|---|---|---|---|---|---|---|---|
| NOT 1x3x2 | 기본 | 3 | 3 | 0.00–0.01 | 0.00 | 0.00 | 0.00 |
| NOR2 1x4x2 | 기본 | 4 | 4 | 0.01 | 0.01 | 0.01 | 0.01 |
| NOR2 2x5x3 | 기본 | 4 | 4 | 0.14 | 0.46–0.67 | 0.08–0.10 | 0.04 |
| OR2 2x4x3 | 기본 | 4 | 4 | 0.11 | 0.35–0.36 | 0.07–0.08 | 0.03–0.04 |
| AND2 2x4x3 | 기본 | 9 | 9 | 3.64–3.69 | 1.67–2.14 | 2.63–2.96 | **0.31–1.11** |
| NAND2 2x4x3 | 기본 | 9 | 7 | 5.6–6.75 | 6.41–8.34 | 4.69–4.83 | 4.8–5.0 |
| AND2 2x4x3 | merged | 9 | 9 | 4.22–4.57 | 0.82–0.92 | 2.48–2.75 | **0.10–0.17** |
| NAND2 2x4x3 | merged | 8 | 7 | 2.85–2.91 | 3.77–3.83 | 2.1–2.38 | 2.14–2.41 |
| XOR2 2x6x4 | 기본 | ? | 9 | 해 없음 | 42 (미증명) | 해 없음 | 32 (미증명) |
| XOR2 2x6x4 | merged | ? | 9 | | | 29 (미증명) | 25 (미증명) |

관찰:

- **하한 = 최적인 곳(NOT, NOR, OR, AND)은 모두 첫 최적 해에서 닫힌다.** AND2는 workers=8에서
  2.6–3.0 s → 0.3–1.1 s(기본 Φ), 0.1–0.17 s(merged)로 UNSAT 증명이 사라진다. workers=1에서도 약 2–5배.
- **작은 인스턴스(NOR2 2x5x3, OR2) workers=1은 켬이 3–4배 느리다(0.11 → 0.36 s).** `min_blocks` 바닥 규칙의
  기수 제약이 첫 해를 늦춘다(OR2 첫 해 0.04 → 0.12 s). workers=8은 켬이 빠르다. 바닥 규칙과
  incumbent 하한을 따로 켜는 선택지가 다음 개선이다(하한만으로도 종료 조건은 같다).
- **틈이 있는 NAND는 이득이 없고 바닥 규칙 비용만 남는다**(workers=1 기준 0–30% 느림). 3.1절의 원인.
- **XOR2 2x6x4는 120 s 안에 최적 증명이 없다.** 끔은 기본 Φ에서 해를 못 찾았고 켬은 32/42를 찾았지만
  시드 하나라 플래그 효과인지 탐색 순서 운인지는 구분하지 못한다. 하한 9와 현재 해 25–42의 차이가 커서
  정적 하한이 XOR을 닫을 가능성은 이 상자에서는 낮다(상자 크기에 비해 하한이 약하다; 3.2절의 연결성 후보).


## 5. 실패와 막힌 것

- **3입력 커널 계산.** `decide +kernel`로 MUX의 `blockBound`를 계산하면 메모리 16 GB를 넘겨 중단했다.
  마스크 비트셋이 2^256 크기 자연수 위의 비트 연산이 되기 때문이다. 3입력 값은 Rust에서만 계산한다.
  Lean에서 필요하면 반사적 검증기(집합 탐색 결과를 증명서로 내고 커널은 확인만)가 다음 단계다.
- **NAND 기본 Φ.** 물리 하한으로는 9를 증명할 수 없다(8블록 물리 해가 있으므로 원리적으로 불가능).
- **`at_least` 리터럴로 바닥 주기.** 목적식 카운터의 리터럴은 "개수 ≥ k ⇒ 리터럴"만 있어서
  리터럴을 참으로 고정해도 개수가 강제되지 않는다. 별도 rsdsl 규칙으로 대체했다.
- **순환 배치.** 기본 모드의 gate-cyclic 해에 대해 하한이 맞는지는 증명하지 않았다.

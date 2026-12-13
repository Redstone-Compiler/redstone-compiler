# 언제 멈춰도 남는 하한: 예산 없는 탐색 트리 (anytime lower bounds)

> 현재 `anytime-check`의 L은 `Spec.checkSpecMinPar`의 값이다. 아래 `Realizes` 트리 하한에 입력 레버의 단사성을 쓰는
> `Spec.pairFloor`를 루트에서 결합한다. 개별 잎에는 이 하한을 쓰지 않는다. [실행과 최신 결과](spec_search.md)


S0–S4 탐색 증명 트리(`docs/search_proof_trees.md`, `docs/search_driver.md`)는 예산 하나 `b`에 대해
`NoLayoutWithin I b`를 증명한다. 잎은 모두 `b`에 상대적으로 닫히므로(`budget`, `quota`, `bound`, `sem`의 `detOk`),
탐색이 중간에 멈추면 아무것도 증명되지 않는다. 이 트랙은 같은 분기 구조에 **값을 가진 잎**을 붙여, 트리를 어디서
자르든 그 시점의 프런티어가 증명된 하한 `L`을 주게 한다.

- Lean: `formal/RedstoneFormal/SearchAnytime.lean`(검사기와 건전성), `formal/RedstoneFormal/SpecAnytime.lean`(`Spec` 판,
  구간, 커널 예제), `formal/AnytimeCheck.lean`(`lake exe anytime-check`).
- IR 등록: `realizes` IR의 형식 목록에 `Search.Anytime.checkMin`, `realizes.contains` 다리의 `alsoBy`에
  `IR.checkMin_spec_lower`, `Spec.spec_lower_of_checkMin`(`IR/Registry.lean`, `IR/SearchTree.lean`). `ir.json` 스키마는 그대로다.
- 형식 명세(러스트 쪽 작성자용 사본): 아래 4절. 변환기 `tools/anytime/from_s3.py`, 예제 인증서 `tools/anytime/*.json`.

## 1. 정의

**값** `LB`: 자연수 `val n` 또는 `∞`(`top`). `LB.min`은 작은 쪽, `LB.leq`는 `∞`가 가장 큰 순서,
`LB.Below v c`는 "`v`가 블록 수 `c`의 하한"이고 `Below top c = False`다(값이 `∞`인 잎에 해당하는 세계는 없다).
`LB.max`는 큰 쪽(`cap`의 값).

**트리** `AT`(S3와 같은 분기):

| 노드 | 값 | 받아들이는 조건 |
|---|---|---|
| `split p m yes no` | `min(yes, no)` | `p`가 상자 안. `yes`는 칸 ∩ `m`, `no`는 칸 ∖ `m` |
| `fix t` | 전파가 죽으면 `∞`, 아니면 `t` | 항상(`exact_core::propagate`의 Lean 쌍둥이) |
| `ref i` / `mref i` | 보조정리 `i`의 주장값 | 현재 배정(또는 x 거울상)이 보조정리 칸 마스크 안(`subL`), `i < lim` |
| `dead`, `levers`, `noOut`, `noTorch k x y`, `empty p` | `∞` | S0/S1 잎과 같은 조건(예산을 읽지 않는 잎만) |
| `sem hints` | 모든 칸이 결정되면 `∞`, 아니면 `max(F + 1, lb)` | S3 `semOk`를 예산 `F`에서: 미결정 칸은 모두 공기를 허용하고 결정된 세계가 반박됨 |
| `bound v` | `v` | `v ≤ lb` |
| `lb` | `lb` | 항상 |
| `cap v hints t` | `max(v, t)` | `v ≤ lb`, 또는 `sem hints`가 받아들여지고 그 값이 `v` 이상(`capOk`). 그리고 `t`가 받아들여짐 |

여기서 `F`는 공기를 허용하지 않는 칸 수(`forcedA` = `forcedCount`)이고, 부분 배정의 하한 `lb`(`lbA`)는

```text
lb = F                                              (n = 0)
lb = max(F, min(Q1, Q2), S)                         (n ≥ 1)
  Q1 = quotaVal(d; n, N, max 1 N, wireQuota)       Q2 = quotaVal(d; n, N + 1, N + 1, 0)
  N  = minGatesUpTo n fs 0 fuel                     S  = blockBoundSupp n fs fuel
```

이다. S0 `budget`(`F`), S2 `quota`(두 대안의 최솟값; `quotaOk`는 `b < min(Q1, Q2)`일 때 받아들인다), S0 `bound`(`S`)를
하나로 묶었다. 따라서 S3가 예산 `b`에서 이 세 잎 중 하나로 닫은 곳에서는 `lb > b`다.

**인증서** `Cert = ⟨fuel, lemmas, root⟩`, 보조정리는 `(칸 마스크 목록, 주장값, 트리)`. 보조정리 `i`는 자기 트리의 값이
주장값 이상일 때 받아들인다(`lemmaOkA`, `LB.leq`). 보조정리 `i`의 트리는 `j < i`만 인용하고, 뿌리는 아무 보조정리나 인용한다.

**검사기** `mn c L lim I par a t : Option LB`(배열 배정 `a`, 맥락 `c = mkCtx I fuel`에 `quotaPre`, `blockBoundSupp`,
상자 칸, `2^n`을 한 번 계산), `checkMinPar I cert threads par`(보조정리를 `parAll`로 병렬 검사, 뿌리 분기를 깊이 `par`까지
`Task`로), `checkMin I cert = checkMinPar I cert 0 0`. `none`은 거부(상자 밖 분기, 잎 주장 실패, 보조정리 주장값 과다).

## 2. 정리

```lean
-- SearchAnytime.lean (namespace RedstoneFormal.Search.Anytime)
theorem checkMin_sound {cert} {L : Nat} (h : checkMin I cert = some (.val L)) :
    ∀ w, Realizes I w → L ≤ blocks w I.box.cells
theorem checkMin_top_sound (h : checkMin I cert = some .top) : ∀ w, ¬ Realizes I w
theorem checkMinPar_sound (h : checkMinPar I cert threads par = some (.val L)) :
    ∀ w, Realizes I w → L ≤ blocks w I.box.cells
theorem noLayout_of_checkMin (h : checkMin I cert = some (.val L)) (hb : b < L) : NoLayoutWithin I b
theorem mn_par : mn c L lim I par a t = mn c L lim I 0 a t        -- 병렬 깊이는 값을 바꾸지 않음
theorem expand_mono (C : Hole) (a) (v) :
    mn c L lim I 0 a (C.plug s) = some v →
    (∀ a', C.reach I a = some a' → ∀ u, mn c L lim I 0 a' s = some u →
      ∃ u', mn c L lim I 0 a' s' = some u' ∧ u.leq u' = true) →
    ∃ v', mn c L lim I 0 a (C.plug s') = some v' ∧ v.leq v' = true
theorem checkMin_expand (C : Hole) (h : checkMin I ⟨fuel, lemmas, C.plug s⟩ = some v) (hs : …) :
    ∃ v', checkMin I ⟨fuel, lemmas, C.plug s'⟩ = some v' ∧ v.leq v' = true
theorem capOk_sound (hok : capOk I c v hints a = true) (hext : ExtA I.box a.toList w) … : v ≤ blocks w I.box.cells
theorem expand_cap (C : Hole) (h : mn c L lim I 0 a (C.plug s) = some v)
    (hs : ∀ a', C.reach I a = some a' →
      (∀ u, mn c L lim I 0 a' s = some u → u.leq (.val k) = true) ∧
      capOk I c k hints a' = true ∧ ∃ x, mn c L lim I 0 a' t = some x) :
    ∃ v', mn c L lim I 0 a (C.plug (.cap k hints t)) = some v' ∧ v.leq v' = true
theorem expand_lb_cap    -- 열린 잎 `lb`를 `cap (lbA …) [] t`로: 가드는 정의상 참, t만 받아들여지면 됨
theorem expand_bound_cap -- `bound k`를 `cap k [] t`로
theorem expand_sem_cap   -- 값이 k인 `sem hints`를 `cap k hints t`로

-- SpecAnytime.lean (namespace RedstoneFormal.Spec)
theorem spec_lower_of_checkMin (h : checkMin I cert = some (.val L)) :
    ∀ P w, Spec P I w → L ≤ blocks w I.box.cells
theorem spec_none_of_checkMin_top (h : checkMin I cert = some .top) : ∀ P w, ¬ Spec P I w
theorem specOpt_exists : ∀ U, (∃ w, Spec P I w ∧ blocks w I.box.cells ≤ U) → ∃ c, SpecOpt P I c ∧ c ≤ U
theorem anytime_interval (hp : Periodic I) (hw : specWitOk P I U cells σ = true)
    (hc : checkMin I cert = some (.val L)) :
    (∀ w, Spec P I w → L ≤ blocks w I.box.cells) ∧ (∃ w, Spec P I w ∧ blocks w I.box.cells = U) ∧
      ∃ c, SpecOpt P I c ∧ L ≤ c ∧ c ≤ U
theorem anytime_specOpt (hp) (hw : specWitOk P I U cells σ = true) (hc : checkMin I cert = some (.val U)) :
    SpecOpt P I U
theorem anytime_check_interval   -- exe가 읽는 인스턴스(maskFn) 그대로: ∃ c, SpecOpt P (ttInst bx n masks) c ∧ L ≤ c ≤ U

-- IR/SearchTree.lean
theorem IR.checkMin_spec_lower (h : Anytime.checkMin I cert = some (.val L)) : LowerBound P I L
```

**증명 구조.** `mn_sound`(트리 귀납, 세계 `w`를 고정하고 `ExtA a w`를 불변식으로): `split`은 `w`의 칸 종류가
`m`에 드는지로 한쪽 가지를 골라 `LB.below_min_left/right`, `fix`/`dead`는 `propagate_sound`와 `propagateA_eq`, 셈 잎은
기존 `levers_sound`·`noOut_sound`·`noTorch_sound`(배열 셈 = `allowCount`, `allowCountA_eq`), 열린 잎은 `lbA_sound`,
`sem`은 `semV_sound`, `ref`/`mref`는 보조정리 불변식 `Bounded I d v`(거울상은 `realizes_mirror`, `blocks_mirror`,
`ExtA.mirror`). 보조정리 표는 `lemmas_bounded`(색인에 대한 강한 귀납, `checkFast`의 `lemmas_refuted`와 같은 모양).

- `lbA_sound`: `F ≤ blocks`는 `budget_sound`, `S ≤ blocks`는 `bound_sound`, `min(Q1, Q2) ≤ blocks`는 귀류법으로
  `b := blocks w`에서 `quotaOk`가 참이 되어 `quota_sound`의 `b < blocks`와 모순. 새 수학은 없고 기존 건전성을 값으로 다시 읽었다.
- `semV_sound`: 모두 결정이면 어떤 `b`에서도 `detOkA`가 참이므로 `b = blocks w`에서 `semOk_sound`로 모순(값 `∞`).
  아니면 예산 `F`에서 `semOk`가 참이므로 `blocks ≤ F`이면 모순, 즉 `F + 1 ≤ blocks`.
- 기존 정리는 이름을 바꾸거나 지우지 않았다. `sorry`·`native_decide`·새 공리 없음. 새 공개 정리 61개(`IR.checkMin_spec_lower` 포함; 2026-12-12 개정의 `cap` 관련 12개 포함)는 모두
  `Audit.lean` 끝 절 "Anytime lower bounds"에 `#print axioms` 가드가 있다(표준 공리 `propext`, `Classical.choice`,
  `Quot.sound`만).

## 3. anytime 의미

- 프런티어 잎이 모두 `bound`/`lb`인 부분 트리의 값은 `L = min(잎 값)`이고 `checkMin_sound`로 증명된 하한이다.
  뿌리 하나짜리 트리 `lb`도 받아들여진다(값 = 정적 하한과 할당량 하한의 최댓값).
- **전개는 국소적이다**(`expand_mono`). 트리 안의 구멍(`Hole`: `split`의 한쪽, `fix`·`cap`을 따라가는 경로)에 있는 하위 트리
  `s`를, 그 구멍에 도달하는 배정(`Hole.reach`)에서 값이 `s` 이상인 `s'`로 바꾸면 뿌리 값은 내려가지 않는다. 열린 잎
  `bound v`를 값이 `v` 이상인 하위 트리로 바꾸는 것이 특수한 경우다(`expand_leaf`, 검사기 수준 `checkMin_expand`).
  **전제 `hs`가 없으면 단조성은 성립하지 않는다**: 잎 하나를 펼친 하위 트리의 값이 원래 잎 값보다 작을 수 있다(예: `bound 8`을
  `lb`가 7인 두 잎으로 쪼갬). 그래서 "아무 순서로 펼쳐도 `L`이 오르기만 한다"는 펼친 하위 트리가 `hs`를 만족할 때만 맞다.
- **`cap`으로 단조성을 구성으로 얻는다**(`expand_cap`). 잎 `s`(값 `k`)를 펼칠 때 하위 트리를 `cap k hints t`로 감싸면
  검사기는 그 노드 값을 `max(k, t)`로 계산하므로 `t`가 무엇이든 `hs`가 성립한다. 남는 조건은 가드 `capOk`(`k ≤ lb`, 또는 `sem`
  잎의 값 이상)와 `t`의 수용뿐이다. 잎 종류별로 가드가 저절로 참인 판: `lb` → `cap (lbA …) [] t`(`expand_lb_cap`),
  `bound k` → `cap k [] t`(`expand_bound_cap`), 값 `k`인 `sem hints` → `cap k hints t`(`expand_sem_cap`). 러스트 작성기는
  펼친 노드마다 그 노드의 Lean 하한으로 `cap`을 씌운다(`docs/anytime_driver.md` 4절). 그러면 펼침 순서와 무관하게
  `L`은 내려가지 않는다.
- `∞` 값은 "상자 안에 실현 배치가 없다"(`checkMin_top_sound`)이며, 증인과 함께면 모순이다(`anytime_top_witness_absurd`).

## 4. 형식 `anytime-search-tree/1`

`s3-search-tree/1` JSON(`docs/search_driver.md` 2·7절)과 같고 세 가지가 다르다. `"budget"`이 없고, 잎이 값을 가지며,
보조정리가 주장값을 가진다. 러스트 쪽 사본: 사이드 세션 노트 `anytime-format.md`.

```json
{"format": "anytime-search-tree/1",
 "box": [sx, sy, sz], "inputs": n, "outputs": [mask, ...], "fuel": 6,
 "nodes": [ ... 자식 먼저 ... ],
 "lemmas": [ {"dom": [칸 마스크 box.size개], "value": 8, "root": k}, ... ],
 "root": r,
 "witness": {"cells": [[x, y, z, kindIdx], ...], "sigma": [비트, ...], "blocks": U, "pins": "phi"}}
```

- 노드: `{"split": [x,y,z], "mask": m, "yes": i, "no": j}`, `{"fix": i}`, `{"ref": i}`, `{"mref": i}`,
  `{"cap": v, "child": i}`(선택 `"states": [...]`: `sem` 가드용 상태 힌트; = `cap v hints t`), 잎
  `{"leaf": "dead"|"levers"|"noOut"}`, `{"leaf": "noTorch", "out": k, "x": x, "y": y}`, `{"leaf": "empty", "cell": [x,y,z]}`,
  `{"leaf": "sem", "states": [...]}`(힌트 선택), `{"leaf": "open", "value": v}`(= `bound v`), `{"leaf": "open"}`(= `lb`).
  S3의 `budget`, `bound`, `quota` 잎은 예산 상대적이므로 거부한다(대신 `open`).
- `value`: 정수 또는 `null`(= `∞`). 주장값은 계산값 이하이면 된다(낮춰 주장해도 됨).
- `fuel`: 생략 시 6(S3 `quotaFuel`과 같음).
- `outputs`가 비면 거부한다(출력이 없으면 레버 `n`개짜리 아무 배치나 인스턴스를 실현한다).
- `witness`(선택): `specWitOk P I U cells σ`로 검사. `sigma`는 상자 순서(`x`, `y`, `z`)의 스위치마다 읽는 입력 비트,
  `pins`는 `"phi"`(기본, `phiPins`), `"face"`, `"any"`.

```bash
cd formal && ~/.elan/bin/lake exe anytime-check [-t THREADS] [-p PAR] FILE.json ...
# 출력: L=<n|inf>, (증인이 있으면) U=<n> 또는 U=rejected, 요약 줄
#   "ACCEPTED, instance box SXxSYxSZ, n=N, outputs=[...], fuel F, ..." (L·U가 말하는 인스턴스). 거부 시 REJECTED, 종료 코드 1
```

## 5. 신뢰 기반

- 커널 예제(`decide +kernel`)는 Lean 커널과 표준 공리만 믿는다.
- `lake exe anytime-check`의 결과는 추가로 (a) Lean 컴파일러가 `checkMinPar`/`specWitOk`를 정의대로 실행한다는 것
  (`A-compiled-checker`, 다른 `*-check` 실행 파일과 같음), (b) JSON → `AT`/`Cert` 변환(`AnytimeCheck.lean`)을 믿는다.
  인스턴스는 `⟨box, n, masks.map maskFn⟩`이고 이것이 `ttInst box n masks`와 같다는 것은 증명했다(`maskInst_eq`,
  `maskFn_eq_ttFn`). 그래서 `L`/`U` 줄은 `anytime_check_interval`의 결론으로 읽힌다.
- `Task.spawn`은 증명에서 `rfl`로 순차 함수와 같다(`parPair_eq`, `parAll_sound`). 보조정리마다 인스턴스와 맥락을 복사하는
  `cpI`/`cpC`는 같은 값임을 증명했다(`cpI_eq`, `cpC_ok`).
- 하한이 말하는 집합은 `Realizes`(S0 탐색 명세)이고 `Spec ⊆ Realizes`(`Spec.realizes`)로 모든 핀 규칙의 `Spec` 하한이 된다.
  Φ 하한이 아니라 `Spec`/물리 하한이다(Φ에 대해서는 `phi_lower_of_spec`으로 넘어간다).

## 6. 증명된 것과 측정된 것

**증명됨(Lean, 커널):**

| 정리 | 내용 |
|---|---|
| `nand_anytime_root` | NAND2 2x4x3, 뿌리 `lb` 하나: `L = 8` |
| `nand_anytime_split` | 분기 하나(`(0,0,0)` 가루 → `dead` = `∞`, 나머지 `open 8`): `L = 8` |
| `nand_anytime_ref` | 보조정리(뿌리 배정, 값 8)를 `ref`/`mref`로 인용: `L = 8` |
| `nand_anytime_reject` | `open 9`는 거부(`none`) |
| `nand_anytime_cap`, `nand_anytime_cap_reject` | `cap 8`로 감싼 분기는 `L = 8`; 연료 0(`lb = 5`)에서 `cap 6`은 거부 |
| `nand_anytime_fuel0` | 연료 0이면 뿌리 `lb = 5`(할당량·정적 하한이 약함) |
| `nand_anytime_interval`, `nand_anytime_specOpt` | 8블록 NAND 증인과 함께 `Spec phiPins` 최적값 ∈ [8, 8], 즉 `SpecOpt = 8` |
| `inverter_anytime_sem` | 인버터 1x3x2, 완전 결정된 토치 없는 배정 `copy132`가 `sem` 보조정리로 `∞`, 뿌리 `L = 3` |

**측정(컴파일된 검사기, 이 기계):**

- `tools/anytime/nand2_2x4x3_shallow.json`: `L=8`, `U=8`(검사 2 ms). `nand2_2x4x3_reject.json`: REJECTED.
  `nand2_2x4x3_fuel0.json`: `L=5`, `U=8`. `nand2_2x4x3_fuel0_cap.json`(뿌리를 `cap 5`로 감쌈): `L=5`;
  `nand2_2x4x3_fuel0_cap_reject.json`(`cap 6`): REJECTED. 출력 목록을 비운 인증서: 파싱 단계에서 REJECTED.
- 러스트 작성기가 `cap`을 씌운 NAND2 단위 시험 인증서(300,884 노드, 이 중 `cap` 32,571개): `L=8`, `U=8`, 파싱 210 ms + 검사 945 ms.
  `cap` 하나를 8 → 9로 올리면 REJECTED.
- S3 인증서와의 일관성: NAND2 2x4x3 예산 7 S3 트리(`s2-nand2-2x4x3-quota-sem-b7.json`, 노드 2,014,982, 보조정리 73,029)를
  `tools/anytime/from_s3.py`로 변환(예산 잎 → `open`, 보조정리 값 8)하면 `L=8`(= 예산 + 1). 검사 시간은
  12 스레드·`par 6`에서 571 ms(같은 트리의 `search-check-fast` 549 ms), 1 스레드에서 3,741 ms(같은 조건 3,885 ms).
  보조정리 주장값 하나를 99로 올리면 REJECTED. 처음 구현(차용 표시 `@&`와 보조정리별 복사 없음)은 11.8 s였다:
  공유 객체의 원자적 참조 계수 경합이며, `checkFast`와 같은 처방으로 해결했다.
- 이 NAND 사례는 뿌리 `lb`가 이미 최적값 8이라 전개로 `L`이 오르는 모습은 보이지 않는다(정적 하한 = 최적값).
  `L`이 실제로 오르는 측정은 러스트 드라이버 트랙(XOR2 등)의 몫이다.

## 7. 남은 일

- 러스트 작성기(트랙 `track-anytime-driver`): 프런티어를 `{"leaf": "open"}`으로 내보내고 보조정리 값을 채우는 일.
  러스트의 `lb` 계산이 Lean과 같지 않으면 `value`를 생략해야 한다(Lean이 계산).
- `sem` 잎은 결정된(또는 미결정 칸이 모두 공기 허용인) 배정에서만 값을 준다. 부분 배정의 의미 하한(예: 출력 하나가
  아직 어떤 칸에도 나타날 수 없음)은 없다.
- S0의 `prop` 노드(등록 전파기)와 S4의 닫힌 성분 잎, S5 정확 배치 잎은 넣지 않았다(S5는 `Spec`이 아니라
  `ExactLayout` 하한이라 이 형식에 섞으면 안 된다).
- `lb`의 연료는 인증서 머리의 `fuel` 하나이고, 검사기는 `quotaPre`·`blockBoundSupp`를 인증서마다 한 번(`mkCtx`) 계산한다.
  3입력에서는 그 한 번이 연료에 따라 빠르게 커진다(측정, 컴파일된 `anytime-check`, MUX 3x6x4 뿌리 `open`): 연료 2 → `L=10`,
  7.9 s; 연료 3 → `L=12`(Rust 3입력 정적 값과 같음), 180 s. 연료 4 → 12, 257 s; 연료 6 → 12, 260 s. 커널 예제는 연료 2(`bound_mux` = 10)만 했다.
  예전 판의 "컴파일된 검사기에는 문제없음"은 절반만 맞다: 컴파일된 검사기는 연료 6에서도 끝나지만(260 s, 인증서당 한 번),
  작은 인증서의 검사 시간을 지배한다. 드라이버 문서(`anytime_driver.md` 3.1)의 측정과 같은 숫자다.
- 이진 형식(`s3-search-tree-bin/1` 같은)과 바이트 위에서 바로 도는 검사기는 아직 없다(JSON 파싱이 검사보다 길다: 1.2 s 대 0.57 s).

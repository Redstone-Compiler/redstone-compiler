# 토치 수 하한: 물리 의미론 위의 Markov형 정리와 `min_torches` 비교

2026-12-05. `docs/formal_layers_plan.md` 6절 3번 단계의 결과다. Domain Theory 층(B)의 정리로,
Physics S0(`Physics.lean`) 위에만 서고 Φ, SAT 인코딩, Exact 보조 변수(rank/stage, Contrib,
라벨)를 쓰지 않는다. Lean 파일: `formal/RedstoneFormal/Domain/TorchBound.lean`. Rust 측정:
`src/transform/place_and_route/local_placer/exact/tests.rs`의 `compare_torch_lower_bounds`.

용어는 계획 문서와 같다. **증명됨**: Lean 커널이 검사했고 `Audit.lean`이 공리 목록을 고정.
**측정**: 테스트·실험으로만 관찰. **미검증 가설**: 논증은 있으나 정리가 없음.

## 1. 정의

**체인과 감소.** 입력은 레버 배정이다. 체인 `x₀, x₁, …, xₘ`은 이웃끼리 `InputLE w (enc xᵢ) (enc xᵢ₊₁)`
(레버를 켜기만 함)인 목록이다(`Ascending`). 관측 출력 목록 `os`에 대해 단계 `xᵢ → xᵢ₊₁`이
**감소(drop)**이면 어떤 출력 `o ∈ os`가 1에서 0으로 바뀐다(`dropAt`). `drops os f l`은 체인 `l`의
감소 단계 수다.

- 단일 출력이면 Markov의 감소 횟수 그대로다.
- **다출력**이면 한 단계에서 여러 출력이 동시에 떨어져도 1번으로 센다(Markov의 다출력 정의).
  출력별 감소 횟수의 합이 아니다.

함수의 감소 횟수 `decreases f`는 모든 체인에 대한 최댓값이다. 체인을 세분해도(사이에 입력을
끼워 넣어도) 1→0 단계는 사라지지 않으므로 한 비트씩 켜는 체인만 보면 된다. Lean의
`decreases`/`decreasesM`(비트 마스크, 커널 계산)과 Rust의 `markov_decreases`가 이 DP다. 하한
정리가 실제로 쓰는 것은 **증인 체인 하나**의 `drops`이고, DP 값은 그 증인을 찾는 계산이다.

**토치 목록과 순서.** `TorchList w ts`: `ts`가 `w`의 모든 토치를 담고 토치만 담는다(중복 허용; 중복이
없으면 `ts.length` = 토치 수). `TorchOrdered w ts`: 모든 토치를 state cut(`StateCut.lean`의
`CutSettled`, 게이트 값을 저장값 σ로 고정)으로 끊었을 때, `ts = pre ++ t :: post`의 토치 `t`의 목표값이
입력과 `pre`의 저장값에만 의존한다.

## 2. 정리

| 정리 | 진술 | 가정 |
|---|---|---|
| `plfp_cutSettled`, `plfp_le` | 토치를 모두 σ로 고정하면 나머지 규칙은 단조라 Kleene 반복 `plfp`(16·\|cells\|회)가 cut-settled 상태이고, `j ≥ i`인 입력의 같은 σ의 모든 cut-settled 상태 아래에 있다 | `FiniteWorld`, 토치가 모두 `C`에 있음, `C`는 게이트 |
| `torch_descends` | `i ≤ j`의 두 정착 상태가 `pre`의 토치 값에서 같으면 `t`는 켜짐→꺼짐으로만 바뀐다 | 위 + `TorchOrdered` |
| `settled_le_of_same_torches` | `i ≤ j`의 두 정착 상태가 모든 토치 값이 같으면, `i`의 어떤 정착 상태가 `j`의 정착 상태 아래(`SLE`)에 있다 | 같음 |
| `code_anti`, `code_lt` | 토치 값을 첫 토치가 최상위 비트인 이진수 `code`로 읽으면 위 두 사실에서 `code`는 체인을 따라 증가하지 않고, 토치 값이 바뀌면 감소하며, `< 2^k` | 순수 조합 |
| **`drops_lt_pow`**, `drops_lt_pow_all` | 모든 체인에서 `drops os f l < 2 ^ ts.length` | `FiniteWorld`, `TorchList`, `TorchOrdered`, 모든 출력이 `MonoObs`, `ImplementsAll`(정착 상태 존재 + 모든 정착 상태가 `f`) |
| `torches_ge_log2` | 단일 출력, `d = drops ≥ 1`이면 `log₂ d < k`, 즉 `k ≥ log₂ d + 1 = ⌈log₂(d+1)⌉` | 같음 |
| `torchOrdered_of_staged` | `Staged w i₀ stage`이고 `ts`에서 stage가 더 낮은 토치가 앞에 있으면 `TorchOrdered` | `Staged`(G1의 조합 가설) |
| `stage_sorted`, **`torch_lower_bound_staged`** | stage로 `mergeSort`한 목록은 위 조건을 만족하므로, 유한 staged 세계는 순서 가설 없이 `drops < 2^k` | `FiniteWorld`, `Staged`, `TorchList`, `MonoObs`, `ImplementsAll` |
| `parity4_needs_two_torches`, `parity8_needs_three_torches` | 레버 마스크에 단조인 인코딩으로 4비트/8비트 패리티를 구현하면 토치 ≥ 2 / ≥ 3 | `FiniteWorld`, `TorchList`, `TorchOrdered`, `MonoObs`, `ImplementsAll` |

모두 **증명됨**(`Audit.lean` "Markov-type torch bound" 절; 공리는 `propext`, `Quot.sound`,
`Classical.choice`뿐, `sorry`·`native_decide` 없음).

**증명 구조.** 체인의 각 입력에서 정착 상태 하나를 고른다(`ImplementsAll`의 존재). 토치 값 벡터를
`code`로 읽는다.

1. `torch_descends`: 첫 번째로 값이 다른 토치 `t`를 보자. 앞 토치가 같으므로 `TorchOrdered`에 의해
   `t`의 목표값은 "앞 토치를 같게 고정한 cut의 최소 상태"에서 읽어도 같다. 그 최소 상태는 뒤
   입력의 정착 상태 아래에 있고, 토치 입력(받침의 `blockPowered`)은 단조라 `t`는 1→0만 가능하다.
   따라서 `code`는 증가하지 않는다.
2. `settled_le_of_same_torches`: 토치 값이 모두 같으면 같은 σ로 고정한 최소 cut 상태 `L`은
   `TorchOrdered`(σ = σ' 경우: 토치 목표값이 cut-settled 상태마다 같음) 때문에 `CutFixed`이고,
   `settled_iff_cut`으로 진짜 정착 상태다. `L`은 뒤 입력의 정착 상태 아래에 있으므로 단조 관측에서
   어떤 출력도 1→0이 될 수 없다. 따라서 감소 단계에서는 토치 값이 바뀌고 `code`가 엄격히 줄어든다.
3. `code < 2^k`라 감소 단계는 `2^k − 1`번 이하다.

`TorchOrdered`만 있으면 cut 쪽의 유일성(`CutUnique`류)은 필요 없다. 처음 설계에서는 고정된 cut의
정착 상태 유일성을 따로 가정하려 했으나 2번에서 `L`이 정착 상태가 된다는 사실로 대체된다.

## 3. 가정과 그 의미, 반례

- **부품 집합·관측·유한성**: `Monotone.lean`과 같다(S0 부품만, 리피터 잠금·비교기 없음, 단조 관측,
  `FiniteWorld`). 비교기 뺄셈 모드처럼 다른 반전 부품을 넣으면 그것도 끊어야 하고 k는 "반전 부품
  수"가 된다.
- **`ImplementsAll`(모든 정착 상태)**: 필요하다. "어떤 정착 상태 하나가 출력을 보인다"로 약하게
  읽으면 토치 0개로도 깨진다: 출력을 관측하는 쌍안정 리피터 링은 모든 입력에서 켜진/꺼진 정착
  상태를 다 가져 NOT을 "구현"한다(`Monotone.lean` 문서의 반례; 여기서 d = 1 > 2⁰ − 1).
- **`ImplementsLeast`**: 토치가 있는 세계에는 의미가 없다. `Monotone.lean`의 `lfp`는 토치 없는
  세계에서만 최소 정착 상태이고, 토치가 있으면 `bot`에서의 동시 갱신 반복이 진동해 정착 상태가
  아닐 수 있다(예: 토치 출력이 가루로 자기 받침에 돌아오는 클록은 정착 상태가 없고 반복이 진동한다). 그래서 이 정리는 최소
  상태 읽기 판을 두지 않는다. 대신 증명 안에서 **토치를 고정한 cut**의 최소 상태(`plfp`)를 쓰며,
  그것은 토치 없는 경우의 `lfp`를 일반화한 것이다(토치가 없으면 `C = []`이고 `plfp = lfp`와 같은
  반복).
- **`TorchOrdered`**: staged(조합) 세계에서는 증명된 귀결이다(`torch_lower_bound_staged`). 이
  가설이 빠지면 `torch_descends`가 깨진다: 교차 결합된 두 토치(SR 래치의 NOR 쌍)는 어느 순서로도
  "앞 토치만 읽음"을 만족하지 않는다. 그러나 래치는 같은 입력에서 출력이 다른 정착 상태를 가지므로
  출력을 래치에서 읽으면 `ImplementsAll`이 먼저 깨진다. **순환 토치 네트워크가 `ImplementsAll`을
  만족하면서 `2^k − 1`보다 많이 감소하는 반례는 찾지 못했고, 가설 없이도 정리가 성립하는지는
  미해결**이다(미검증; 순환 논리 회로의 반전 복잡도 문제와 같은 꼴).
- **다중 정착 상태**: `ImplementsAll` 아래서는 허용된다. 증명은 각 입력에서 정착 상태 하나를 임의로
  고르며, 출력이 모든 정착 상태에서 같다는 사실만 쓴다.
- **인코딩**: 체인은 `InputLE`(레버 자리의 점별 순서)로만 정의된다. 여러 레버가 같은 비트를 받는
  인코딩도 허용된다. 커널 예제의 마스크 체인을 쓰려면 인코딩이 마스크 포함 관계에 단조여야 한다
  (`henc`, 레버 하나당 비트 하나면 성립).

## 4. 작은 함수의 감소 횟수(커널 계산)

`TorchBound.lean` 끝의 `example`들이 `decide`로 커널 평가한다. 입력 비트 = 레버.

| 함수 | 입력 | 감소 d | 하한 ⌈log₂(d+1)⌉ |
|---|---|---|---|
| NOT | 1 | 1 | 1 |
| AND2, OR2, 다수결 3 | 2, 2, 3 | 0 | 0 |
| XOR2, XNOR2 | 2 | 1 | 1 |
| MUX(s ? b : a) | 3 | 1 | 1 |
| XOR3 | 3 | 1 | 1 |
| 패리티 4 | 4 | 2 | 2 (`parity4_needs_two_torches`) |
| 패리티 5 | 5 | 2 | 2 |
| 패리티 8 | 8 | 4 | 3 (`parity8_needs_three_torches`, 증인 체인 `parity8_chain`) |
| 전가산기 (합, 자리올림), 다출력 | 3 | 1 | 1 |
| 2비트 가산기 (s0, s1, c) | 4 | 2 | 2 |

패리티 n의 감소는 ⌊n/2⌋이다.

## 5. Rust `min_torches`와의 비교

### 5.1 `min_torches`는 무엇을 계산하나

`src/transform/place_and_route/local_placer/exact/dsl.rs`의 `min_torches(classes, inputs, targets,
max_states)`. 호출 위치는 같은 파일의 `Prepared::params`: `config.optimize`이고 cut(순차 상태)이 없고
raw truth bit 모드가 아닐 때만 계산하고, 그 외에는 0이다. 값은 rsdsl 모델 `exact_placer.rsdsl`의
`param min_torches`로 들어가 규칙 "구조적 하한"에서
`count(Kind is Torch) >= min_torches`와 `count(Kind is Solid) >= min_torches`를 요구한다.

알고리즘: **어휘(vocabulary) 위의 BFS.** 어휘는 `encode::vocabulary`가 만드는 신호 class 목록으로,
NOR 넷리스트의 각 넷 함수와 그 보수(그리고 0)다. 상태 = 사용 가능한 class 집합. 받침(solid)은 사용
가능한 class들의 OR가 **그 자체로 어휘의 class일 때만** 그 OR를 나른다(`passive_closure`), 토치는
사용 가능한 class의 보수를 추가한다. 목표 class를 모두 얻을 때까지의 최소 토치 수를 BFS로 찾는다.
상태 수가 `torch_bound_max_states`를 넘으면 그때까지의 깊이를 돌려준다(여전히 하한).

정당성의 근거는 **Φ의 표현 가정**이다: Exact 모델에서 모든 셀은 어휘 class 하나를 나르므로
토치는 어휘 함수들의 NOR다. Lean 근거는 없다(`docs/exact_proven_pruning_speed.md`의 "범위 밖").

### 5.2 세 하한의 관계

1. **Markov 하한 M = ⌈log₂(d+1)⌉** (이 문서, 증명됨, 물리 S0 + staged + `ImplementsAll`).
2. **OR-closure NOR 최소 N**: 모든 신호가 레버와 토치 출력의 **임의의** OR이고 토치는 그런 OR의 보수,
   관측도 그런 OR일 때의 최소 토치 수(측정 코드 `or_closure_min_torches`). 이것은 staged S0 세계의
   추상화다: 가루 레벨 > 0은 기하가 정한 원천 집합의 OR, 블록 전원은 OR, 리피터는 OR의 복사,
   토치는 받침 OR의 부정이다. **이 추상화 정리는 Lean에 없다(미검증 가설)**. 특히 가루 레벨이
   "원천과의 가루 경로 길이 ≤ 15"로 정해진다는 사실과 staged 유일성을 묶어야 한다.
3. **어휘 BFS V = `min_torches`**: N의 탐색을 어휘 class로 제한한 것. 제한이 탐색 공간을 줄이므로
   V ≥ N이고, V > N이면 그 차이는 **어휘 표현의 손실**(물리적으로는 더 적은 토치가 가능할 수
   있는데 Φ가 그 배치를 표현하지 못함)이다.

AND/OR만 있는 Boolean 회로에서는 Markov 하한이 거의 맞지만(Fischer), 레드스톤 S0에는 AND가
공짜로 없다(토치 없는 S0는 OR만 만든다). 그래서 M ≤ N이 일반적으로 크게 벌어진다. 예: AND는
단조라 M = 0이지만 N = 3(¬a, ¬b, 그 NOR).

### 5.3 측정 표

측정 2026-12-05 20:46–20:52 KST, 16코어 / 64 GB Mac, `TORCH_STATES=8000000 TORCH_EXACT=1 SECONDS=120
WORKERS=8`. **부하**: 다른 세션들이 돌고 있어 load average가 70→97이었다. 하한 계산(마이크로초~초)은
영향이 작지만 Exact 시간과 "최적 증명 못 함"은 부하의 영향을 받았을 수 있다. 같은 하한 값은
부하가 낮던 20:44 실행(`TORCH_STATES` 기본 2M)에서도 같았다(xor4의 N이 `≥5`, 전가산기가 `≥7`로
상한에 걸린 것만 다름). 8M 상태 실행의 최대 RSS는 약 22.8 GB였다(xor4의 BFS); 기본값 2M을 권한다.

M = Markov 하한(증명됨), N = OR-closure NOR 최소(추상화, 미검증), V = `min_torches`(어휘 BFS, 표현 상대),
E = Exact `optimize`(`torch_cost=100`, `min_torches=0`)가 찾은 배치의 토치 수(상자·Φ 안의 최적값이거나,
최적 증명이 없으면 상한). "NOR 게이트"는 넷리스트의 NOR 게이트 수, "class"는 어휘 크기.

| 넷리스트 | 입력 | 출력 | NOR 게이트 | class | d | M | N | V | E (상자) |
|---|---|---|---|---|---|---|---|---|---|
| NOT `~a` | 1 | 1 | 1 | 3 | 1 | 1 | 1 | 1 | 1 (2x3x2, 최적, 0.2 s) |
| OR2 `a\|b` | 2 | 1 | 2 | 7 | 0 | 0 | 0 | 0 | 0 (1x4x2, 최적, 0.1 s) |
| NOR2 | 2 | 1 | 1 | 7 | 1 | 1 | 1 | 1 | 1 (1x5x2, 최적, 0.1 s) |
| AND2 | 2 | 1 | 3 | 7 | 0 | 0 | 3 | 3 | 3 (2x4x3, 120 s 안에 최적 증명 못 함) |
| NAND2 | 2 | 1 | 4 | 7 | 1 | 1 | 2 | 2 | 2 (2x4x3, 최적, 42 s) |
| XOR2 | 2 | 1 | 7 | 13 | 1 | 1 | 3 | 4 | 6 (2x6x4, 120 s, 최적 아님) |
| XNOR2 | 2 | 1 | 6 | 13 | 1 | 1 | 4 | 5 | — |
| AND3 | 3 | 1 | 6 | 11 | 0 | 0 | 4 | 4 | — |
| MUX | 3 | 1 | 7 | 13 | 1 | 1 | 4 | 5 | — |
| 다수결 3 | 3 | 1 | 8 | 15 | 0 | 0 | 4 | 6 | — |
| XOR3 | 3 | 1 | 12 | 23 | 1 | 1 | 6 | 8 | — |
| 반가산기 (s, c) | 2 | 2 | 7 | 13 | 1 | 1 | 4 | 5 | — |
| XOR4 | 4 | 1 | 17 | 33 | 2 | 2 | ≥6 (상태 상한) | 12 | — |
| 전가산기 nor9 (s, cout) | 3 | 2 | 9 | 25 | 1 | 1 | 7 | 9 | — |

모든 행에서 **M ≤ N ≤ V**이고 E ≥ V다(E가 V보다 작은 행 없음). V 계산은 1 ms 이하, N은 XOR4에서
12 s(8M 상태), 나머지는 0.2 s 이하(전가산기 4.1 s).

### 5.4 분류

**`min_torches`가 Lean 하한보다 강한가.** 단조 함수(OR 제외)와 저감소 함수에서 항상 그렇다.
M은 AND2·AND3·다수결에서 0, XOR·MUX·가산기에서 1인데 V는 3–12다. Markov 하한은 AND/OR 회로의
반전 수 하한이라, AND를 공짜로 주지 않는 S0에서는 약하다. 반대로 **V < M인 행은 없다**(4.3절의
교차 assert 1번이 이 표본에서 위반되지 않음).

**V > M이 물리적으로 정당한가.** 둘로 나뉜다.

1. **V = N (NOT, OR2, NOR2, AND2, NAND2, AND3)**: V가 OR-closure 추상화의 최소와 같다. 어휘 제한이
   하한을 부풀리지 않았다. 이 값은 "staged S0 세계의 신호는 모두 레버·토치 출력의 OR"이라는
   추상화(5.2의 2번)가 참이면 물리적 하한이다. 추상화가 아직 증명되지 않았으므로 지금 증명된
   물리 하한은 M뿐이다. 예: AND2의 3은 "가능한 신호가 OR뿐이면 AND에는 ¬a, ¬b, 그 NOR가 필요"라는
   논증에 기대고, Exact도 2x4x3에서 3보다 적은 배치를 찾지 못했다.
2. **V > N (XOR2, XNOR2, MUX, 다수결, XOR3, 반가산기, 전가산기, XOR4)**: V는 **표현 상대적**이다.
   OR-closure 추상화에서는 더 적은 토치로 같은 함수를 만드는 NOR+OR 네트워크가 있는데, 그 중간
   신호가 넷리스트의 넷이나 그 보수가 아니라 어휘에 없다. 예: XOR2는 t₁ = ¬(a∨b),
   t₂ = ¬(a∨t₁) = ¬a∧b, t₃ = ¬(b∨t₁) = a∧¬b, 출력 = t₂∨t₃(가루 OR)로 토치 3개지만, 이
   넷리스트(7 NOR)의 어휘에는 ¬a∧b가 없어 V = 4다. 차이 V − N은 어휘 선택에서 오는 손실의
   지표이고(XOR4는 최소 6 vs 12), 이 차이만큼 `min_torches` 제약은 Φ 밖의 물리 해를 잘라낸다.
   그 물리 해(예: 토치 3개 XOR)가 실제 S0 기하에 배치되는지는 여기서 보이지 않았다(라우팅·교차
   제약이 더 붙을 수 있음). Φ 안에서는 어휘가 같으므로 V는 Φ의 해를 자르지 않는다(Exact 결과
   E ≥ V와 일치).

**Exact와의 나란한 비교.** 상자가 작은 NOT·OR·NOR·NAND는 Exact의 최적 토치 수가 V(= N)와 같다.
AND2는 3개 배치를 찾았지만 120 s 안에 최적을 증명하지 못했다(이 시간대 부하가 높음). XOR2(2x6x4)는
토치 6개 배치가 최선이었고 V = 4에도 못 미쳐, 상자·라우팅이 하한보다 큰 비용을 만든다.
`min_torches` 기본 동작(optimize일 때 켬)은 바꾸지 않았다.

## 6. 합성에서의 사용과 단순 합산이 안 되는 이유

이 하한은 **한 세계 전체**에 대한 것이다. 회로를 부분으로 나누어 하한을 더하려면 부분 사이의
인터페이스 가정이 필요하다.

- **분리된 영역에서는 합산이 성립(미검증 가설, 근거는 증명된 정리).** `Locality.lean`의
  `settled_split`: 영역 A, B가 `Separated`(모든 셀 쌍의 거리 ≥ 5)이고 세계가 A ∪ B 밖에서 공기면,
  전체의 정착 상태 = 각 영역만 남긴 세계(`restrict w A`, `restrict w B`)에서 동시에 정착한 상태다.
  출력 `o_A`가 A의 셀에서 읽히고 A의 레버만 바뀌는 체인을 쓰면 `restrict w A`가 `o_A`를
  `ImplementsAll`로 구현하므로(이 연결 lemma가 아직 없음) A 안의 토치 ≥ M(g_A), B 안의 토치 ≥
  M(g_B), 전체 ≥ M(g_A) + M(g_B). 토치 목록이 A와 B로 나뉘는 것은 `TorchList`의 정의에서 바로 온다.
- **분리가 없으면 합산은 틀린다.** 두 부분이 토치를 공유할 수 있기 때문이다.
  - 같은 입력의 두 출력 (¬a, ¬a): 각각 하한 1, 합 2, 실제로는 토치 1개(같은 토치 출력을 두 곳에서
    관측).
  - 다출력 Markov 하한 자체가 비가산이다: (¬a, ¬b, ¬c)의 감소는 체인 a, b, c를 따라 3이라
    M = 2 < 1 + 1 + 1. 일반 AND/OR 회로에서는 실제로 2개의 NOT으로 3개의 보수를 만들 수 있다(Fischer
    인버터). 레드스톤 OR-closure 추상화에서는 3개가 필요하지만(N = 3), 그것은 증명된 하한이
    아니라 2번 추상화(미검증)에 기댄 값이다.
- **안전한 사용법.** (1) 전체 다출력 함수에 `drops_lt_pow_all`을 한 번 적용한 값은 언제나 유효한
  전역 하한이다. (2) window/region 단위 하한은 Separated 영역끼리만 더한다. (3) 인터페이스를 넘는
  신호(halo 안의 블록과 그 상태)가 있으면 그 영역은 "입력으로 주어진 신호"를 레버처럼 받는 열린
  세계로 다뤄야 하고, 그때 하한은 경계 신호를 입력으로 본 함수의 감소 횟수로 계산해야 한다(경계에
  보수 신호가 이미 들어오면 하한이 내려간다). 이 assume-guarantee 형태의 정리는 4절 단계 6의 일이다.

## 7. 재현

```bash
cd formal && ~/.elan/bin/lake build
```

```bash
cargo test --release --lib compare_torch_lower_bounds -- --ignored --nocapture
```

```bash
TORCH_STATES=8000000 TORCH_EXACT=1 SECONDS=120 WORKERS=8 cargo test --release --lib compare_torch_lower_bounds -- --ignored --nocapture
```

`TORCH_EXACT=1`은 상자가 지정된 사례에서 Exact `optimize`를 `torch_cost=100`, `min_torches=0`으로
돌린다(상자 안의 최소 토치 수를 먼저, 그다음 블록 수를 최소화; `min_torches` 제약을 꺼서 결과가
어휘 BFS 하한에 묶이지 않게 함).

## 8. 다음 단계

1. OR-closure 추상화(5.2의 2번)를 staged S0 위에서 증명하면 N이 증명된 하한이 되고, AND·XOR 같은
   단조/저감소 함수에서 Markov보다 훨씬 강하다.
2. `TorchOrdered` 없이(순환 토치) 정리가 성립하는지, 또는 반례.
3. 분리된 영역 합산 lemma(6절)와 경계 신호를 입력으로 보는 열린 세계 판.
4. Rust 쪽 사용(`formal_layers_plan.md` 4.3): `min_torches < M`이면 BFS 버그라는 교차 assert,
   `max_blocks`/토치 예산이 M보다 작으면 SAT 없이 infeasible.

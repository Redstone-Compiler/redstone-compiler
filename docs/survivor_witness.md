# 트랙 W: 생존 네트워크에서 상한 증인 만들기 (SAT 없음)

> 과거 실험의 환경변수 명령은 [설정 변환 도구](../tools/spec_search/README.md#실험-설정)로 JSON으로 옮긴 뒤 실행한다.
> 최신 프로필과 하한은 [Spec 탐색](spec_search.md)에서 확인할 수 있다.


2026-12-06. 하한 열거기(`spec_search/geo_bound.rs`)가 예산 `B`에서 남긴 노드 집합(생존 네트워크)마다, 그 노드만으로
상자 안에 `B`칸 이하 배치를 찾는다. 찾으면 상한이 하한과 같아져 최적이 닫힌다. SAT은 쓰지 않았다(CaDiCaL 실행도,
SAT 인코딩도 없음). 표기: **증명됨**(Lean 정리, `Audit.lean` 공리 가드), **측정**(실행 결과), **논증**(이 문서의 손 논증),
**가정**(검증 안 한 전제).

코드: Rust `src/transform/place_and_route/local_placer/spec_search/survivor_embed.rs`, Lean
`formal/RedstoneFormal/Domain/SurvivorWitness.lean`. `geo_bound.rs`는 고치지 않았다(공개 API `node_sets_within`,
`of_class_problem`만 부른다).

## 1. 결과

| 인스턴스 | 모드 | 하한 (근거) | 생존 집합 | 증인 | 상자 | 열거 시간 | 매장 시간 (전체 / 첫 증인) |
|---|---|---|---|---|---|---|---|
| XOR2 | 병합 | 14 (`geometric_network_bound.md` 10절) | 23 | **14** (1개 집합) | 2x6x4 | 132.7 s | 0.028 s / 0.001 s (440 방문) |
| XNOR2 | 병합 | 15 (`class_network_projection.md` 9.4) | 31 | **15** (1개, 스위치 옆 금지 위반: Φ 상한 아님) | 2x6x4 | 28.5 s | 0.079 s / 0.001 s (436 방문) |
| AND3 | 병합 | 12 (9.4) | 4 | **12** (4개 모두, `and3_12`는 스위치 옆 금지 위반: Φ 상한 아님) | 3x6x4 | < 0.1 s | 0.002 s |
| 반가산기 | 병합 | 15 (9.4, 받침 없는 값) | 27 | 없음 | 3x6x4 | 110.2 s | 0.75 s |
| 반가산기 | 병합 | 예산 16 (하한보다 1 큼) | 1946 | 없음 (1개 집합 한도 중단) | 3x6x4 | 1781.9 s | 25.0 s |
| MUX | 병합 | 17 (9.4, 받침 없이 한도 없음) | 129 | **17** (13개, 안쪽 레버: Φ 상한 아님) | 3x6x4 | 1017.6 s | 2.0 s / 0.002 s |
| XOR2 | 기본 | 16 (`geometric_network_bound.md` 9절) | 32 | 없음 (예상대로, 최적 20) | 2x6x4 | 21.2 s | 0.12 s |
| MUX | 기본 | 18 (N2 클래스 하한) | 12 | **18** (3개) | 3x6x4 | 7.8 s | 0.63 s |
| 반가산기 | 기본 | 18 (`geometric_network_bound.md` 8절) | 38 | 없음 | 3x6x4 | 350.1 s | 12.1 s |

모두 **측정**. 열거는 단일 스레드, 매장은 rayon으로 생존 집합마다 병렬(벽시계), CPU 잠금 안, 다른 세션 부하 있음.
"없음"은 매장기가 모든 생존 집합을 한도(2천만 방문) 안에 끝까지 탐색하고 배치를 못 찾았다는 뜻이다(중단 0). 매장기가
완전하지 않으므로(3절) 이것은 그 예산에 배치가 없다는 증명이 아니다.

열거 옵션: 병합은 `support + interference + torch_support + merged_rep_src`, 반가산기·MUX 병합은 받침 계수를 끈 값
(`SW_NO_SUPPORT=1`, 받침 켠 열거가 9.4절에서 한도에 걸렸으므로), 기본은 `support + interference`(+ XOR2는 `xor_tight`).

### 새로 닫힌 최적 (SAT 없음)

| 인스턴스 | 모드 | 이전 | 지금 | 상한 근거 |
|---|---|---|---|---|
| MUX | 기본 | 18 (SAT 층 + 예산 18, `fast_optimal_class_cnf.md`) | **18**, SAT 없이 다시 | `muxD18_certified` (+ 기본 Φ 논증, 2절) |
| XOR2 | 병합 | 14 (손 증인) | 14 (상한은 손 증인 `xor14`) | `xor14_phiAdm_merged`(자유 핀 병합 Φ 해, 증명). 자동 증인 `xorAuto14_certified`는 스위치 옆 금지 위반이라 Φ 상한이 아니다 |

**정정 (2026-12-11).** 처음 판에는 이 표에 "MUX 병합 17 닫힘(`mux17_certified`)"이 있었다. 틀렸다. `mux17`은 레버
`(1, 3, 1)`, `(2, 1, 2)`가 상자 안쪽이라 자유 핀 Φ 해가 아니다(`interior_lever_not_phi`가 그런 배치 전부를 배제한다,
**증명됨**). 그래서 `mux17`은 "S0 배치 + eager 병합 Φ 해, 안쪽 레버"이고, 3x6x4 병합 Φ 최적의 상한이 아니다.
병합 MUX의 Φ 구간은 [17, 18]이다: 하한 17(geo, 논증), 상한은 기본 Φ 증인 `muxD18b`가 자유 핀 병합 Φ 해이기도 해서
18이다(`muxD18b_phiAdm_merged`, `spec_relations.md` 4절, **증명됨**; 전사 안 된 rsdsl 제한은 논증). 같은 이유로 6.4절의
`haM18`도 병합 반가산기의 Φ 상한이 아니다(그 Φ 상한은 `fast_optimal_a_tier.md` 3.3의 40, 측정).

**정정 (2026-12-11, Spec 감사).** 처음 판의 이 표에는 "병합 XNOR2 15, 병합 AND3 12 닫힘"도 있었다. 틀렸다. 생존 증인은
S0 배치이면서 eager 병합 Φ를 만족한다는 것까지만 증명되어 있었다(`Wit.Certified.mergedPhi`). 자유 핀 Φ 인스턴스(`PhiAdm`)는
rsdsl 금지 규칙도 요구하는데, `xnor15`, `and3_12`(그리고 `xorAuto14`)는 스위치 옆 금지를 어긴다
(`survivor_switchSide_fails`, **증명됨**). 그래서 병합 XNOR2와 병합 AND3는 Φ 상한이 없다(하한 15, 12만 있다). 세 배치는
`Spec` 원소다(`spec_relations.md` 3절). 병합 XOR2 14는 손 증인 `xor14`가 자유 핀 병합 Φ 해라서(`xor14_phiAdm_merged`) 그대로 닫혀 있다.

**정정 (2026-12-12, 넷리스트 어휘).** 이 표의 하한(geo, 클래스 SAT)은 모두 넷리스트 어휘 상대다(가설 `hvoc`). 병합 MUX의 하한 17은
자유 핀 병합 Φ에서 거짓이다: 애니타임 드라이버의 LNS가 찾은 14칸 `mux14`가 자유 핀 병합 Φ 해다(`mux14_phiAdm_merged`, 커널;
병합 가루 신호 0xfa, 0xcf, 0x05, 0x30이 넷리스트 어휘 밖이라 매장기 열거에 보이지 않는다). 그래서 병합 MUX의 Φ 상한은 14이고
[17, 18]은 넷리스트 어휘로 제한한 Φ의 구간이다. 기본 MUX 18, 병합 XOR2 14의 닫힘도 넷리스트 어휘 상대다(`spec_relations.md` 4절).

"최적 = 하한"의 하한 쪽은 기존 문서의 상태 그대로다: Lean 정리(`phi_interference_bound_merged`,
`phi_class_network_bound_default` 등) + 평가기 열거의 완전성 **논증**. 하한은 상자를 쓰지 않으므로 상자 안 증인이 그
상자의 최적을 닫는다(벤치마크 상자 2x6x4 / 3x6x4에 들어간다).

## 2. 증인의 근거

| 확인 | 상태 | 근거 |
|---|---|---|
| S0 받침 규칙, 모든 경우의 정착 상태(클래스에서 읽은 상태), 출력·레버가 제 마스크, `GateAcyclic`, 블록 수 | **증명됨** | `SurvivorWitness.<이름>_certified` (커널 `decide` 한 번) |
| 병합 Φ 해(eager 병합 Φ, `lazy_dust_merge`의 경우별 가루 절, 모든 경우 founded) | **증명됨** | 같은 정리의 `mergedPhi` 필드 (`Geo.physical_merged`) |
| Rust 시뮬레이터: 모든 칸이 제 클래스, 모든 전이 뒤 출력, 토치 번아웃 없음 | **측정** | `survivor_embed::tests::survivor_witnesses_simulate`, `embeds_merged_xor14_survivor` |
| Lean이 옮기지 않은 Φ 제한(신호 어휘, 늘 꺼진 선·토치 금지, 대칭 규칙) | **논증** | 칸 클래스는 생존 노드의 클래스이고 `geo_bound`의 어휘에서 왔다. 클래스 0이나 전체인 칸이 없다. 입출력 위치는 자유 |
| 자유 핀 Φ 해(`PhiAdm`: rsdsl 금지 규칙, 상자·핀 규칙) | `xorAuto14`, `xnor15`, `and3_12`: **거짓** (2026-12-11 정정) | 스위치 옆 금지를 어긴다(`Spec.survivor_switchSide_fails`, **증명됨**). 그래서 이 셋은 Φ 상한이 아니고 `Spec` 원소일 뿐이다. 병합 XOR2 14는 손 증인 `xor14`(`xor14_phiAdm_merged`)가 받친다 |
| 기본 Φ 해 (`muxD18`) | **논증** → W2에서 정정 | `muxD18` 자체는 레버 둘이 상자 안쪽이라 자유 핀 Φ 해가 아니다(`muxD18_phiWit_fails`, **증명됨**). 같은 생존 집합의 새 증인 `muxD18b`가 기본 Φ 해다(`muxD18b_phiAdm`, **증명됨**, 6.3절) |

Lean 쪽은 `Wit`(칸, 블록, 클래스, 단계) 하나와 Boolean 검사 `Wit.check` 하나다. `Wit.certified_of_check`가 검사 통과를
`Wit.Certified`(위 표의 증명됨 줄 전부)로 바꾼다. 증인 하나는 `def` 하나와 한 줄 정리 하나다. 손 증인
`TightM.Witness`(GeoTightMerged.lean)도 같은 검사기로 다시 확인했다(`xor14_certified`, 회귀). 빌드 시간: 파일 전체 2.8 s.

증인 그림(`x`별로 `y = 0..` 왼쪽부터, 위가 큰 `z`; `S/D/T/R/L` + 방향(e w n s, f = 바닥) + 16진 클래스):

XNOR2 병합 15 (출력 토치 `T9`, XOR 증인에 토치 하나):
```
z=3:     Db   Lfa     .  |   Tn3    Sc   Lsc
z=2:     Sb    Sa   Ts5  |   Tw4     .    Dd
z=1:      .     .     .  |    D6   Tn2    Sd
z=0:    Te9     .     .  |    S6     .     .
```

AND3 병합 12 (`D7f = Tn33 | Tf55 | Tf0f`, 출력 `T80 = ~S7f`):
```
z=1:   Tn33   Scc  Lscc  |   D7f  Tf55     .  |   Tff     .
z=0:   Te80  Leaa     .  |   S7f   Saa     .  |   Sf0  Lsf0
```

MUX 병합 17, MUX 기본 18(리피터 3개): `survivor_embed.rs`의 `witnesses()`와 Lean `mux17`, `muxD18` 참고.

## 3. 매장기 (`survivor_embed.rs`)

- 입력: 생존 노드 집합(종류, 클래스, 강전원 마스크), 레버 클래스, 출력 클래스, 상자, 예산 `B`.
- 칸마다 클래스가 고정이다. 상태는 클래스에서 읽는다(토치·리피터·레버는 클래스 비트, 가루는 15/0).
- 첫 출력을 x, y 거울 사분면의 모든 칸에 놓고 시작한다(S0은 x/y 거울에 불변: `Mirror.settled_mirror_iff`,
  `MirrorY` — **증명됨**, 매장기가 그 대칭을 쓰는 것은 **논증**).
- 반복: 놓인 칸마다 첫 열린 요구(받침 없음, 가루의 빠진 경우 비트, 블록의 빠진 강/약 비트, 리피터 입력 없음, 아직 없는 출력)를
  구하고, 후보가 가장 적은 요구를 고른다. 후보는 그 요구를 채울 수 있는 이웃 칸 + 생존 노드(+방향)다. 후보 0이면 가지치기.
- 놓을 때마다 반경 2 안의 칸에 대해, 사라지지 않는 관계만 검사한다: 토치·레버·리피터·강전원 블록이 옆 가루에 주는 클래스는 가루 클래스
  안(병합) 또는 같음(기본), 블록의 강전원 원천 ⊆ `h`, 토치의 받침 = 보수, 레버가 붙은 블록의 `h` ⊇ 레버, 리피터 입력 클래스 같음,
  가루끼리 평면으로 붙지 않음.
- 예산: 놓인 칸 + 아직 안 쓴 노드 수 + 안 놓은 레버 수 ≤ `B`. 모든 노드를 한 번 이상 써야 완성.
- 완성 후보: 클래스 수준 S0 검사(`settled_by_classes`, Lean `cellSettled`와 같은 규칙, 블록은 클래스와 `h`도 확인),
  `GateAcyclic` 단계(최장 경로, 리피터로 들어가는 관계와 받침→토치가 1), 그다음 `verify::verify`.

불완전한 점(**논증**, 실패를 "배치 없음"으로 읽으면 안 되는 이유): 가루가 다른 가루에 붙는 배치(가루 선, 계단)를 버린다, 약전원 블록의
옆 가루가 지금 가리키는지는 현재 모양으로만 본다, 요구가 없는 칸(아무도 읽지 않는 여분)은 놓지 않는다, 첫 출력은 가루·토치·리피터다.
(W2에서 가루 선·계단과 수준을 다룬다: 6.1절.)

## 4. 반가산기 (W1; W2 결과는 6.4절)

병합 15와 기본 18의 생존 집합은 모두 탐색이 끝났고 증인이 없다(완성 후보 0). 생존 노드 집합 대부분이 출력 `T8`(`~S7`)과 가루
셋 또는 리피터 하나를 쓰는데, 국소 검사에서 곧 막힌다. 병합 예산 16(받침 없는 열거)에서는 생존 집합이 1946개(노드 13개 109, 14개 1837)로 늘고, 매장기는 1945개를 끝까지 탐색해
완성 후보 0, 1개(set 1875)는 2천만 방문 한도에서 멈췄다(**측정**). 그래서 병합 반가산기는 여전히 하한 15에서 열려 있다.
매장기의 불완전성(3절, 특히 가루 선 금지) 때문에 16칸 배치가 없다고 말할 수는 없다. 다음 후보: 가루–가루 연결(감쇠 수준까지)을
허용하는 매장, 받침 켠 열거로 집합 수 줄이기.

## 5. 재현

```bash
cargo test --release --lib survivor_                     # 회귀: XOR2 14 재발견, 증인 시뮬레이션
SW_ONLY=mux SW_MERGED=1 SW_BUDGET=17 SW_BOX=3x6x4 SW_NO_SUPPORT=1 \
  cargo test --release --lib survivor_witness_search -- --ignored --nocapture
cd formal && ~/.elan/bin/lake build
```

생존 집합은 `target/sw/<이름>-<모드>-<예산>[-nosupp].txt`에 캐시된다(다시 열거하지 않음).

## 6. 트랙 W2: 가루 선, 여러 출력, 기본 Φ (2026-12-08)

SAT 없이 반가산기를 닫으려고 매장기를 넓혔다. 결과부터: **반가산기는 닫히지 않았다.** 병합 모드 18칸 증인을 찾아 상한을
40 → 18로 내렸고(틈 [15, 18]), 기본 모드는 증인이 없다(틈 [18, 37] 그대로). 기본 MUX 18은 기본 Φ까지 **증명됨**으로
올렸다(새 증인 `muxD18b`, 아래 6.3).

### 6.1 매장기 변경 (`survivor_embed.rs`)

| 변경 | 내용 |
|---|---|
| 가루–가루 | 평면으로 붙은 가루는 같은 클래스여야 한다(관계가 양방향이고 켜진 가루가 0으로 감쇠하지 않으므로, 두 모드 모두 — **논증**). 계단은 완성 검사에서 본다. 가루의 원천 요구는 연결된 가루 전체(현재 모양의 Lean `dustNeighbors`)의 원천을 합쳐 계산하고, 후보에 "같은 노드의 가루를 하나 더 놓아 선을 늘리기"(평면, 놓인 블록 위로 올라가는 계단, 빈 칸 아래로 내려가는 계단)를 더했다 |
| 수준 | `settled_by_classes`가 가루를 15/0으로 읽지 않는다. 경우마다 Lean `dustTarget`의 최소 고정점(구동되면 15, 아니면 이웃 − 1)을 계산하고, 수준 > 0이 클래스 비트와 같은지 본다(`dust_levels`). 가루끼리 먹이는 관계는 같은 클래스(`wires_one_class`, Lean `noDecayCheck`) |
| 여러 출력 | 두 번째 출력의 후보 칸을 놓인 칸과의 맨해튼 거리 순으로 둔다. `SW_FIRST=k`로 먼저 놓을 출력을 고른다(반가산기의 `NorNetlist` 출력 순서는 `c`, `s`) |
| 기본 Φ 상자 규칙 | `with_phi(true)` / `SW_PHI=1`: 레버는 수평 경계에(놓을 때 가지치기), 완성 때 `noSwitchSideCheck`, `repeaterBoxCheck`, `noLockCheck`와 같은 규칙(`phi_rules_ok`) |
| 예산 | `SW_EXTRA=k`: 예산 `B`의 생존 집합을 `B + k`칸 안에 매장(노드 복사, 가루 선). `SW_SURV`/`SW_ADD`: 다른 인스턴스의 생존 집합에 노드를 더한 휴리스틱 집합(하한 의미 없음, 상한 탐색용) |
| 출력 | 증인마다 Lean `WitL.lv` 수준 표(`LEVELS`), `TreeLibraryPhi` 칸 목록과 레버 비트 사상(`PHICELLS`, `PHISIGMA`) |

모든 완성 후보는 예전처럼 클래스 수준 S0 검사, `GateAcyclic` 단계, `verify::verify`(모든 경우, 모든 전이, 토치 번아웃)를 지난다.

남은 불완전성(**논증**): 요구가 없는 칸(아무도 읽지 않는 여분, 계단을 끊는 블록)은 놓지 않는다, 생존 집합 밖의 노드는 쓰지 않는다
(`SW_ADD`로만), 약전원 블록 옆 가루가 가리키는지는 완성 때만 정확히 본다.

### 6.2 회귀 (같은 상자, 같은 생존 집합, **측정**)

| 인스턴스 | 모드 | 예산 | 생존 집합 | 증인 (W1) | 증인 (W2) | 매장 시간 |
|---|---|---|---|---|---|---|
| XOR2 | 병합 | 14 | 23 | 1 | 1 | 0.056 s |
| XNOR2 | 병합 | 15 | 31 | 1 | 1 | 0.145 s |
| AND3 | 병합 | 12 | 4 | 4 | 4 | 0.002 s |
| MUX | 병합 | 17 | 129 | 13 | 13 | 2.97 s |
| MUX | 기본 | 18 | 12 | 3 | 3 | 0.65 s |
| MUX | 기본, Φ 상자 규칙 | 18 | 12 | — | 3 | 0.30 s |
| XOR2 | 기본 | 16 | 32 | 0 | 0 | 0.12 s |

`cargo test --release --lib survivor_`: 기존 3개는 W2 코드로 통과(**측정**). 마지막에 더한 `wire_inverter_levels`(수준 14 가루 선,
Lean `wireInv`와 같은 표)와 `survivor_witnesses_simulate`의 새 행 둘(`muxD18b`, `haM18`)은 CPU 잠금 때문에 다시 돌리지 못했다.
새 행 둘은 매장기가 찾을 때 같은 `settled_by_classes`·단계·`verify::verify`를 통과한 격자 그대로이고(**측정**), `wireInv`는 Lean에서
**증명됨**이다. Rust 테스트 실행은 남은 일이다.

### 6.3 기본 MUX 18: 기본 Φ 증명

`TreeLibraryPhi.phiWitOkσ`(PR #126, `phiWitOkσ_sound`)는 저장된 배치 + 레버 비트 사상이 자유 핀 진리표 인스턴스의 Φ 해인지
보는 유한 검사다. 기본 모드(`Mode.formula`, `cfgDefault`)에도 쓴다.

- `muxD18`(PR #130)은 기본 Φ 해가 **아니다**: `muxD18_phiWit_fails`(**증명됨**, 3x6x4, 모든 비트 사상). 레버 `(1, 2, 1)`,
  `(1, 3, 1)`이 수평 경계 밖이다(규칙 "입력 핀"). 그 밖의 `phiWitOkσ` 조건은 모두 통과한다(평가로 **측정**).
- `muxD18b`: Φ 상자 규칙을 켠 매장기가 같은 생존 집합 0에서 찾은 18칸 배치. `muxD18b_certified`(S0, 병합 Φ),
  `muxD18b_phiWit`(커널 `decide`, 약 15 s), `muxD18b_phiAdm`: `PhiAdm Mode.formula cfgDefault fl ⟨3,6,4⟩ 3 [202] κ ∧ 블록 18`
  (모든 플래그 설정, **증명됨**). `muxD18b_same`: 두 표기(행 목록, 종류 코드)가 상자 안에서 같은 세계(**증명됨**).
- 그래서 기본 MUX 18의 상한 쪽은 이제 기본 Φ까지 Lean 정리다. 하한 쪽(18)은 1절 그대로(Lean 정리 + 열거 완전성 **논증**).

### 6.4 반가산기

생존 집합 매장(3x6x4, 모두 **측정**; "중단"은 방문 한도, "완성"은 S0·단계·시뮬레이터 직전까지 간 후보 수):

| 모드 | 생존 예산 | 매장 예산 | 시작 출력 | 집합 | 증인 | 중단 | 완성 후보 | 한도 | 시간 |
|---|---|---|---|---|---|---|---|---|---|
| 병합 | 15 | 15 | c | 27 | 0 | 0 | 0 | 2천만 | 0.9 s |
| 병합 | 15 | 16 | c | 27 | 0 | 0 | 0 | 5백만 | 2.6 s |
| 병합 | 15 | 17 | c | 27 | 0 | 1 | 0 | 2천만 | 17.0 s |
| 병합 | 15 | 17 | s | 27 | 0 | 0 | 0 | 2천만 | 0.02 s |
| 병합 | 15 | 18 | s | 27 | 0 | 0 | 0 | 2천만 | 0.02 s |
| 병합 | 16 | 16 | c | 1946 | 0 | 66 | 0 | 2백만 | 22.0 s |
| 병합 | 16 | 17 | c | 1946 | 0 | 138 | 0 | 2백만 | 52.8 s |
| 병합 | 16 | 17 | s | 1946 | 0 | 6 | 113 | 5백만 | 36.4 s |
| 병합 | 16 | 18 | s | 1946 | 0 | 26 | 3201 | 5백만 | 56.8 s |
| 기본 | 18 | 18 | c | 38 | 0 | 0 | 0 | 2천만 | 12.1 s |
| 기본 | 18 | 19 | c | 38 | 0 | 20 | 0 | 5백만 | 13.0 s |
| 기본 | 18 | 20 | c | 38 | 0 | 20 | 0 | 2천만 | 64.1 s |
| 기본 | 18 | 20 | s | 38 | 0 | 6 | 0 | 2천만 | 37.3 s |
| 기본 | 18 | 21 | s | 38 | 0 | 14 | 0 | 2천만 | 52.8 s |

병합 15 생존 집합은 예산 18까지 끝까지 탐색했고 배치가 없다(매장기 범위 안에서; 불완전하므로 배치 없음의 증명은 아니다).
합(`s`)부터 놓으면 같은 결론에 훨씬 빨리 닿는다.

휴리스틱 노드 집합(병합 XOR2 예산 14 생존 23개 + 올림 노드, `SW_SURV=xor2 SW_ADD=…`, 합부터):

| 더한 노드 | 매장 예산 | 증인 | 중단 | 시간 |
|---|---|---|---|---|
| `T(0x8) S(0x7,0x0) D(0x7)` | 17 | 0 | 0 | 2.7 s |
| `T(0x8) S(0x7,0x3) D(0x5)` | 17 | 0 | 0 | 2.3 s |
| `T(0x8) S(0x7,0x5) D(0x3)` | 17 | 0 | 0 | 2.4 s |
| `T(0x8) S(0x7,0x0) D(0x7)` | 19 | **1 (18칸)** | 10 | 104 s |
| `T(0x8) S(0x7,0x3) D(0x5)` | 19 | 0 | 1 | 45 s |
| `T(0x8) S(0x7,0x5) D(0x3)` | 19 | 0 | 2 | 44 s |

기본 모드(기본 XOR2 예산 16 생존 32개 + 올림 노드):

| 더한 노드 | 매장 예산 | 증인 | 중단 | 시간 |
|---|---|---|---|---|
| `T(0x8) S(0x7,0x3) D(0x5)` | 19 | 0 | 0 | 1.4 s |
| `T(0x8) S(0x7,0x5) D(0x3)` | 19 | 실행 못 함 (공유 CPU 잠금이 2시간 넘게 다른 세션에 잡힘) | | |

기본 XOR2 자체가 2x6x4에서 20칸이므로(`fast_optimal_xor_closed.md`) 예산 16 XOR 생존 집합에 올림을 더한 집합으로는 기대가 낮다.
기본 반가산기 증인은 기본 XOR2 예산 20 생존 집합(열거 안 함)에서 찾는 것이 다음 후보다.

**병합 반가산기 18칸 증인** `haM18`(XOR2 생존 집합 0 + `T8 S7 D7`, 토치 `T5` 두 개; 출력 합 `(1,0,1)`, 올림 `(1,2,2)`;
레버 `a` `(1,0,3)`, `b` `(1,1,2)`; 3x3x4 안):

```
z=3:     Db   Tf3    D7  |   Lna    Sa   Ts5  |     .   Tw5     .
z=2:     Sb    Sc    S7  |   Tw4   Lwc   Tw8  |     .    Dd     .
z=1:      .     .     .  |    D6     .     .  |   Tn2    Sd     .
z=0:      .     .     .  |    S6     .     .  |     .     .     .
```

`haM18_certified`(**증명됨**): S0, 모든 경우 정착, 출력·레버 마스크, `GateAcyclic`, 18칸, 병합 Φ(eager, 경우별 가루 절, founded).
레버 `b`가 상자 안쪽(`x = 1, y = 1`)이라 자유 핀 Φ 해는 아니다(`interior_lever_not_phi`). Φ 상자 규칙을 켠 같은 집합 매장(예산 19, `SW_PHI=1`)은 같은 이유로 실행하지 못했다(다음 할 일).

반가산기 틈(3x6x4):

| 모드 | 하한 | 이전 상한 | 지금 상한 | 상한 근거 |
|---|---|---|---|---|
| 병합 | 15 (`phi_interference_bound_merged`, 받침 끈 열거) | 40 (`apply_fast_optimal` 60 s) | **18** | `haM18_certified` (+ 시뮬레이터) |
| 기본 | 18 (`phi_interference_bound_default`) | 37 (N2) | 37 | 증인 없음 |

### 6.5 Lean

- `SurvivorWitness.WitL`: `Wit` + 가루 수준 표 `lv`. `WitL.check` = `Wit.check`의 조건 + `lvCheck`(모든 표 값 1..15),
  `WitL.certified_of_check`(**증명됨**)가 같은 결론(S0, 정착, `GateAcyclic`, 마스크, 블록 수, 병합 Φ)을 준다.
  `wireInv_certified`: 수준 14 가루 선 인버터. `wireInv_needs_levels`: 같은 행을 `Wit`(가루 15)로 읽으면 검사가 실패한다.
- `SurvivorWitness.haM18_certified`: 병합 반가산기 18칸.
- `SurvivorWitnessPhi`(새 파일): `muxD18_same`, `muxD18_phiWit_fails`, `muxD18b_certified`, `muxD18b_same`, `muxD18b_phiWit`,
  `muxD18b_phiAdm`. 파일 빌드 약 24 s(커널 `decide +kernel` 두 번).
- 모두 `Audit.lean` 공리 가드(`propext`, `Classical.choice`, `Quot.sound` 이하). `sorry`·`native_decide` 없음.

### 6.6 재현

```bash
cargo test --release --lib survivor_
SW_ONLY=mux SW_MERGED=0 SW_BUDGET=18 SW_BOX=3x6x4 SW_PHI=1 \
  cargo test --release --lib survivor_witness_search -- --ignored --nocapture          # muxD18b
SW_ONLY=half_adder SW_MERGED=1 SW_BUDGET=14 SW_BOX=3x6x4 SW_SURV=xor2 \
  SW_ADD="T(0x8) S(0x7,0x0) D(0x7)" SW_EXTRA=5 SW_FIRST=1 SW_SETS=0 \
  cargo test --release --lib survivor_witness_search -- --ignored --nocapture          # haM18 (12.7 s)
SW_ONLY=half_adder SW_MERGED=1 SW_BUDGET=15 SW_BOX=3x6x4 SW_NO_SUPPORT=1 SW_EXTRA=3 SW_FIRST=1 \
  cargo test --release --lib survivor_witness_search -- --ignored --nocapture          # 병합 15 → 18 없음
```

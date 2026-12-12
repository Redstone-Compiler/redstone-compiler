# 실제 회로 위의 SAT 없는 애니타임 LNS

2026-12-12. 이미 검증된 실제 배치(가산기, BCD 디코더, 전가산기)에서 출발해, 언제 멈춰도 더 작은 검증된 배치를 내놓는 국소 탐색이다.
SAT은 어디에도 쓰지 않는다(CaDiCaL도, Exact 배치기의 SAT 경로도, SAT을 쓰는 창 압축 runner도 없음). 이동은 모두 저장된 세계의 직접 편집이고,
판정은 시뮬레이터 하나다.

- 코드: `src/transform/place_and_route/local_placer/exact/real_lns.rs` (시험 전용 모듈, `#[cfg(test)]`).
- 산출물: `target/real-lns/<회로>/<태그>/` (`curve.jsonl`, 개선마다 `step-<블록>.nbt`, `best.nbt`, `best.interface.json`, `best.outputs.json`, `summary*.json`).
- 개선된 최선 배치(회로별 하나)와 검증 JSON: `test/real_lns/`.
- 블록 역할 조사(트랙 1)는 `docs/real_circuit_census.md`다. 이 문서의 분석 절은 그 요약 수치를 인용한다.

## 1. 대상 회로와 원래 검증

시작점은 저장소의 검증된 NBT 그대로다. 각 회로의 검증은 그 NBT를 만든 실행기의 검증 절차를 그대로 옮겼다(아래 "원래 절차" 열).

| 키 | 원본 | 블록 | 점유 상자 | 원래 절차 (옮긴 곳) |
|---|---|---:|---|---|
| `fa13x9` | `test/full-adder-2x13x9.{rcell,nbt}` | 93 | 2×13×9 | RCELL: 입력 8행 각각 새 시뮬레이터, 64개 순서쌍 전이(새로 안정화 → 구동 → `MANUAL_INPUT_IDLE_CYCLES` → 구동). `PhysicalCellDocument::{verify, settled_transition_failure}` |
| `fa-baseline` | `test/full-adder-baseline.{rcell,nbt}` | 482 | 47×19×4 | 같음 |
| `adder2` | `test/alu_display/nbt/alu-display-adder2-verified-73x10x9.nbt` | 711 | 73×10×9 | `adder_nbt --verify-only 2`: 정적 16개(새 시뮬레이터) + 연속 시뮬레이터 하나에서 256개 순서쌍(각 구동 앞 61 idle), 정수 오라클 `a+b` |
| `adder8` | `test/alu_display/nbt/alu-display-adder8-verified.nbt` | 3,433 | 27×188×10 | `adder_nbt --verify-only 8`: 정적 289개(경계 33 + seed `0xadd8202611080001` 무작위 256) + 같은 289개의 연속 walk |
| `dec-native` | `alu-display-decoder-native-exact.nbt` | 499 | 13×13×9 | `examples/support/decoder_verify.rs`: 정적 16개 + 256개 순서쌍(512회 구동, 61 idle) |
| `dec-matrix` | `alu-display-decoder-matrix.nbt` (`docs/decoder_recovery.md`의 2,785블록) | 2,785 | 61×62×6 | 같음 |
| `dec-whole-exact` | `alu-display-decoder-whole-exact.nbt` | 4,132 | 32×216×6 | 같음 |
| `fa-exopt` | `test/full-adder-exact-optimized-2x8x8.{rcell,nbt}` (지금까지 가장 작은 전가산기) | 63 | 2×8×8 | RCELL |
| `fa-ex13x7` | `test/full-adder-exact-2x13x7.{rcell,nbt}` | 133 | 2×13×7 | RCELL |
| `dec-voxel` | `alu-display-decoder-whole-voxel-sat.nbt` | 4,668 | 71×62×6 | 디코더 절차 |
| `<키>@pruned` | 트랙 1의 탐욕 단일 제거 결과 `target/census/pruned/<원본>-pruned.nbt` (`dec-native` 363, `dec-voxel` 3,340, `fa-exopt` 62, `fa-ex13x7` 111) | | | 원본 회로와 같은 절차·인터페이스 |

모든 절차에서 매 구동 뒤에 출력과 토치 번아웃을 본다. 시작할 때 저장 NBT를 바이트로 썼다가 다시 읽은 세계가 이 절차를 통과하는지 먼저 확인한다
(모두 통과: 전체 검사 2 ms(`fa-exopt`)–927 ms(`dec-voxel`)). 트랙 1의 가지친 시작점 4개도 같은 절차를 통과했다(재확인).

가산기 고정 파일의 `.outputs.json`에는 입력 레버 좌표가 없다. 그 NBT를 만든 실행의 `interface.json`(`target/alu-display/adder-2-large-smallbeam`,
`target/alu-display/adder-8`; 두 `adder.nbt`는 고정 파일과 바이트가 같다)에서 레버 좌표를 옮겨 코드에 적었다(`adder_inputs`). 로더는 그 자리가 레버인지 확인한다.

`alu8`의 물리 배치는 없다(`docs/alu_display_compiler_progress.md`: 전체 ALU는 물리 완료 아님). 그래서 대상에서 뺐다.

## 2. 이동

모든 이동은 "현직 세계에 대한 편집"이고 블록 수가 줄어야 후보가 된다(같은 수면 점유 상자 부피가 줄어야 한다). 보호 칸: 입력 접점(레버)과 그 받침, 출력 칸.

| 이동 | 내용 |
|---|---|
| `remove` | 블록 하나 제거(그 위·옆에 기대는 블록이 없을 때) |
| `cascade` | 고체 하나와 그것에 기대는 블록 전부(가루·리피터는 아래, 토치·레버는 붙은 면)를 함께 제거, 8개까지 |
| `run` | 직선 가루/리피터 줄 2–8칸 제거, 절반은 그 줄만 받치던 받침도 함께 |
| `reroute` | 배선 경로(가루·리피터, 계단 포함, 분기 없는 구간)의 한 구간을 걷어내고 두 끝을 가장 싼 가루 경로(같은 층 또는 계단)로 다시 잇기. 가루 1, 새 받침 1, 풀려난 받침은 재사용 |
| `window` | 3×3×3 또는 4×4×4 창 안의 제거 가능 블록에서, 맨해튼 거리 3 이하인 모든 쌍과 표본 삼중쌍을 함께 제거(각각 의존 블록 포함) |
| `window_sub` | 같은 창에서 리피터 하나를 가루로 바꾸고 다른 블록 하나를 제거 |
| `steiner` | 창(체비셰프 반경 2–4) 안의 가루 성분 하나를 뜯어내고 다시 배선: 바깥과 닿는 가루(핀)는 고정, 나머지와 그것만 받치던 받침은 제거, 핀 묶음을 탐욕 Steiner 나무(가루 경로)로 다시 연결 |
| `slice` | 압축 절단: 축 평면 `axis = k`를 지우고 한쪽을 한 칸 당긴다. 평면 전체(모든 축), 또는 수평 평면의 띠(모든 높이 × 다른 수평축 구간; 움직이는 쪽 이음매 양옆에 블록이 마주 닿지 않는 구간, 높은 쪽/낮은 쪽 둘 다). 지워지는 블록마다 축 방향으로 같은 블록(종류·방향)이 적어도 한쪽에 이어져야 후보다(직선 배선을 줄이는 절단). 입출력 좌표도 같이 옮긴다 |

창 이동은 과제가 말한 "창을 자르고 경계를 고정해 다시 푼다"의 축소판이다. 경계 신호를 직접 고정하지 않고, 대신 창 안의 어휘를 {그대로, 공기, 리피터→가루}로 줄여
쌍은 빠짐없이, 삼중쌍은 표본으로 훑고, 판정은 회로 전체 시뮬레이션에 맡긴다. `steiner`가 "경계(핀)를 고정한 창 재배선"이다.
S2/S3 탐색기나 `exact-core`를 창 재합성에 쓰지 않은 이유는 6.2절에 적었다.

탐색 순서:

- 이동 종류마다 따로 섞은 위치 목록(배선 이동은 가루·리피터만)을 훑는다. 한 번 다 훑어 새 후보가 없으면 그 종류는 다음 채택까지 "마름" 표시.
- 매 라운드 종류 하나를 고른다. 가중치는 `(지금까지 줄인 블록 + 1) / (CPU 초 + 5) + 0.02`(탐색 바닥값).
- 후보 묶음(스레드 × 4개 이상)을 rayon으로 병렬 필터한다. 필터를 통과한 것은 이득 큰 순서로 하나씩 전체 검사를 받고, 하나가 채택되면 나머지는 다음 라운드에 새 현직 위에서 다시 필터한다.
- 거절된 후보는 금기 목록(편집 집합의 키)에 들어간다. 모든 종류가 마르면 `exhausted` 줄을 곡선에 남기고, 무작위성이 있는 종류(`reroute`, `window`, `steiner`)를 다시 열고 금기를 절반 잊는다.

## 3. 검증 동등성

**채택 규칙**: 후보 세계를 NBT 바이트(`to_nbt().to_gzip_bytes()`)로 쓰고 `NBTRoot::from_nbt_bytes(..).to_world()`로 다시 읽은 세계에 대해 그 회로의 원래 절차 전체를 돌려
통과할 때만 채택한다. 저장되는 `step-*.nbt`/`best.nbt`는 바로 그 바이트다. 필터는 후보를 버리기만 하고 채택하지 않는다.

원래 절차와의 대응:

1. 사례 목록, 기대값, 구동 순서, idle 길이, 시뮬레이터 한도(사이클·이벤트), 시작 방식(`from_settled` / RCELL의 `settled_start`)이 원래 코드와 같다.
   가산기 8비트의 사례 목록은 `adder_nbt::static_cases`를 그대로 복사했다. 디코더의 정적 사례는 원래처럼 구동 전에 61 idle을 둔다.
2. 정적 사례는 서로 독립인 새 시뮬레이터라 병렬로 돌리고 첫 실패에서 멈춰도 결과가 같다. 연속 전이(`PairsContinuous`, `Walk`)는 하나의 시뮬레이터에서 원래 순서대로 돈다.
   RCELL 전이는 쌍마다 새 시뮬레이터라 병렬이다.
3. 번아웃 검사는 원래 "모든 블록"에 `is_torch_burned_out`을 물었다. 시뮬레이터의 번아웃 집합에는 토치 위치만 들어가므로(`burned_out_torches.insert`는 토치 이벤트에서만) 토치 위치만 묻는 것과 같다.
4. 더 엄격한 점: RCELL 정적 검사와 전이의 첫 구동 뒤에도 번아웃을 본다(원래는 전이 뒤에만). 받침 규칙(아래)을 추가로 요구한다.
5. 더 약한 점: RCELL의 `probe`(내부 관측점)는 뺐다. 회로의 인터페이스는 입력과 출력이고, probe를 남기면 내부 배선 변경이 모두 막힌다. 출력은 모두 검사한다.
6. NBT 재읽기는 크기를 한 칸씩 키운다(`nbt_to_world`의 `size + 1`). 검사는 재읽은 세계 그대로(커진 크기) 하고, 현직은 같은 블록을 원래 크기에 담는다. 좌표는 바뀌지 않는다.
7. `slice`는 입출력 좌표도 옮긴다. 옮긴 인터페이스를 `best.interface.json`(모든 접점)과 `best.outputs.json`(뷰어 형식)에 함께 저장하고, 재검증은 그 인터페이스로 한다.

**게이트 비순환 유지**: 시작 배치가 `GateAcyclic`(`survivor_embed::Grid::stages`, Lean `FeedsStaged ∧ TorchStaged`의 Rust 판정)이면
채택 후보도 그래야 한다. 시뮬레이터는 관측되지 않는 고리(잠금)를 놓칠 수 있어서다. 이 검사는 두 번째 15분 묶음부터 켰다(첫 묶음은 없이 돌았고,
최종 배치는 모두 따로 검사해 비순환이다; 7절).

**받침 규칙**(시뮬레이터가 보지 않는 물리 조건): 가루·리피터는 바로 아래 고체, 토치·레버는 붙은 면의 고체가 있어야 한다. 편집 뒤 세계에 원본에 없던
받침 없는 블록이 생기면 후보를 버린다(가산기 원본에는 레버 받침 예외가 각각 4개, 16개 있다; 그 이상 늘지 않는다). `slice`는 옮긴 예외 집합의 부분집합인지 본다.

**독립 재검증**: `real_lns_verify`(`RL_VERIFY=회로:경로`)가 저장 파일만 읽어 같은 절차를 다시 돌리고 `<이름>.verification.json`을 쓴다
(지문, 블록, 상자, 사례·전이 수, 받침 없는 블록 수, 통과 여부, 시간).

## 4. 필터

- 정적 사례를 "최근 실패 순"으로 돈다(실패한 사례를 맨 앞으로). 대부분의 나쁜 후보는 첫 사례에서 1–13 ms 만에 떨어진다.
- 전체 검사에서 전이로 실패한 쌍은 "킬러 전이"(최대 12개)로 기억하고, 필터가 그 쌍만 새 시뮬레이터에서 따로 돌린다.
- 필터 통과 = 정적 사례 전부 통과. 전체 검사가 실패한 후보 수(`full_fail`)가 필터의 누락률이다. 60분 실행 전체에서 `adder8`의 `window_sub` 1건뿐이었다(나머지는 0).
- 알려진 낭비: 필터를 통과했지만 블록도 상자도 줄이지 않는 후보(세계 크기 안이지만 점유 상자 밖의 빈 평면을 지우는 `slice`)는 금기에 넣지 않아
  훑을 때마다 다시 필터된다(예: `dec-voxel` 마지막 두 묶음의 `slice` 144개 중 132개). 결과에는 영향이 없고 시간만 쓴다.
- 증분 시뮬레이션(바뀐 칸 주변만 다시 안정화)은 쓰지 않았다. 필터 비용이 이미 작고(첫 사례), 비싼 것은 통과 후보의 전체 사례이기 때문이다.

## 5. 결과

실행: 회로마다 60분(15분 묶음 4개를 `RL_RESUME=1`로 이어 붙임; 묶음 사이에는 저장된 `best.nbt`를 다시 읽어 전체 절차를 통과하는지 확인한 뒤 계속).
CPU 잠금 아래에서 한 프로세스가 여러 회로를 동시에 돌렸고, 회로마다 rayon 스레드 1–4개(`adder8` 3–4, `dec-whole-exact`·`dec-voxel` 2, 나머지 1–2)를 썼다.
`fa13x9`는 첫 묶음 4초 만에 모든 이동이 마르고 15분 동안 0이라 뒤 묶음에서 뺐다. 시간은 벽시계, 괄호 안은 점유 상자, `U/L`은 최선 블록 수를
트랙 1의 전역 하한 L(전가산기 17, `adder2` 14, `adder8` 21, 디코더 14)로 나눈 값이다.

| 회로 | 시작 | 1분 | 10분 | 60분 | 마지막 개선(분) | 시작 대비 | U/L |
|---|---|---|---|---|---:|---:|---:|
| `fa13x9` | 93 (2×13×9) | 93 (2×13×9) | 93 (2×13×9) | (15분에 마름) | 0.0 | −0.0% | 5 |
| `fa-baseline` | 482 (47×19×4) | 264 (26×15×4) | 264 (26×15×4) | 264 (26×15×4) | 0.0 | −45.2% | 16 |
| `fa-exopt` | 63 (2×8×8) | 62 (2×8×8) | 62 (2×8×8) | 62 (2×8×8) | 0.0 | −1.6% | 4 |
| `fa-exopt@pruned` | 62 (2×8×8) | 62 (2×8×8) | 62 (2×8×8) | 62 (2×8×8) | 0.0 | −0.0% | 4 |
| `fa-ex13x7` | 133 (2×13×7) | 109 (2×13×7) | 109 (2×13×7) | 109 (2×13×7) | 0.0 | −18.0% | 6 |
| `fa-ex13x7@pruned` | 111 (2×13×7) | 109 (2×13×7) | 109 (2×13×7) | 109 (2×13×7) | 0.0 | −1.8% | 6 |
| `adder2` | 711 (73×10×9) | 583 (60×10×9) | 583 (60×10×9) | 583 (60×10×9) | 0.6 | −18.0% | 42 |
| `adder8` | 3433 (27×188×10) | 3392 (27×188×10) | 3173 (27×181×10) | 2791 (25×154×10) | 59.2 | −18.7% | 133 |
| `dec-native` | 499 (13×13×9) | 350 (13×13×9) | 350 (13×13×9) | 350 (13×13×9) | 0.5 | −29.9% | 25 |
| `dec-native@pruned` | 363 (13×13×9) | 350 (13×13×9) | 350 (13×13×9) | 350 (13×13×9) | 0.2 | −3.6% | 25 |
| `dec-matrix` | 2785 (61×62×6) | 2413 (60×47×6) | 2413 (60×47×6) | 2413 (60×47×6) | 0.6 | −13.4% | 172 |
| `dec-whole-exact` | 4132 (32×216×6) | 3556 (27×189×6) | 3090 (24×154×6) | 3090 (24×154×6) | 4.4 | −25.2% | 221 |
| `dec-voxel` | 4668 (71×62×6) | 4495 (71×62×6) | 3404 (70×49×6) | 2053 (56×48×6) | 30.0 | −56.0% | 147 |
| `dec-voxel@pruned` | 3340 (71×62×6) | 3108 (70×58×6) | 2122 (57×47×6) | 2003 (54×47×6) | 13.9 | −40.0% | 143 |

이동별로 줄인 블록 수(곡선의 채택 기록 합계):

| 회로 | `slice` | `remove` | `cascade` | `run` | `reroute` | `steiner` | `window` | `window_sub` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fa13x9` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `fa-baseline` | 218 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `fa-exopt` | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| `fa-exopt@pruned` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `fa-ex13x7` | 0 | 20 | 0 | 0 | 0 | 0 | 4 | 0 |
| `fa-ex13x7@pruned` | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| `adder2` | 52 | 19 | 2 | 0 | 37 | 14 | 0 | 4 |
| `adder8` | 220 | 66 | 20 | 8 | 220 | 65 | 3 | 40 |
| `dec-native` | 3 | 78 | 67 | 0 | 0 | 0 | 0 | 1 |
| `dec-native@pruned` | 0 | 10 | 0 | 0 | 0 | 0 | 0 | 3 |
| `dec-matrix` | 372 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `dec-whole-exact` | 1039 | 1 | 2 | 0 | 0 | 0 | 0 | 0 |
| `dec-voxel` | 855 | 408 | 428 | 650 | 0 | 14 | 173 | 87 |
| `dec-voxel@pruned` | 791 | 140 | 100 | 237 | 4 | 6 | 36 | 23 |

큰 배치에서 이동의 효율(60분 합계; `필터 통과`에는 같은 라운드에서 다른 후보가 먼저 채택돼 버려진 후보도 들어간다):

| 회로 | 이동 | 시도 | 필터 통과 | 전체 검사 실패 | 채택 | CPU 초 |
|---|---|---:|---:|---:|---:|---:|
| `adder8` | `slice` | 2162 | 1874 | 0 | 50 | 6705 |
| `adder8` | `remove` | 4717 | 86 | 0 | 66 | 468 |
| `adder8` | `cascade` | 4892 | 10 | 0 | 10 | 170 |
| `adder8` | `run` | 5350 | 2 | 0 | 2 | 133 |
| `adder8` | `reroute` | 1553 | 54 | 0 | 34 | 274 |
| `adder8` | `steiner` | 52 | 29 | 0 | 17 | 119 |
| `adder8` | `window` | 4368 | 1 | 0 | 1 | 107 |
| `adder8` | `window_sub` | 5716 | 60 | 1 | 37 | 369 |
| `dec-voxel` | `slice` | 5151 | 3791 | 0 | 135 | 680 |
| `dec-voxel` | `remove` | 4657 | 864 | 0 | 408 | 606 |
| `dec-voxel` | `cascade` | 4588 | 363 | 0 | 214 | 404 |
| `dec-voxel` | `run` | 23283 | 180 | 0 | 117 | 581 |
| `dec-voxel` | `steiner` | 16 | 15 | 0 | 11 | 14 |
| `dec-voxel` | `window` | 194362 | 213 | 0 | 57 | 2395 |
| `dec-voxel` | `window_sub` | 12582 | 156 | 0 | 63 | 303 |
| `dec-whole-exact` | `slice` | 3282 | 3256 | 0 | 79 | 578 |
| `dec-whole-exact` | `remove` | 6424 | 1 | 0 | 1 | 275 |
| `dec-whole-exact` | `cascade` | 5579 | 1 | 0 | 1 | 229 |
| `dec-whole-exact` | `run` | 29208 | 0 | 0 | 0 | 979 |
| `dec-whole-exact` | `reroute` | 12 | 0 | 0 | 0 | 2 |
| `dec-whole-exact` | `window` | 62264 | 0 | 0 | 0 | 2091 |
| `dec-whole-exact` | `window_sub` | 58925 | 0 | 0 | 0 | 2242 |
| `dec-matrix` | `slice` | 1600 | 662 | 0 | 25 | 106 |
| `dec-matrix` | `remove` | 4807 | 0 | 0 | 0 | 117 |
| `dec-matrix` | `cascade` | 4466 | 0 | 0 | 0 | 111 |
| `dec-matrix` | `run` | 47577 | 0 | 0 | 0 | 904 |
| `dec-matrix` | `window` | 195002 | 0 | 0 | 0 | 2773 |
| `dec-matrix` | `window_sub` | 25324 | 0 | 0 | 0 | 542 |
| `dec-native` | `slice` | 300 | 234 | 0 | 2 | 8 |
| `dec-native` | `remove` | 973 | 236 | 0 | 78 | 25 |
| `dec-native` | `cascade` | 626 | 47 | 0 | 32 | 11 |
| `dec-native` | `run` | 376 | 0 | 0 | 0 | 2 |
| `dec-native` | `window` | 160288 | 0 | 0 | 0 | 538 |
| `dec-native` | `window_sub` | 14782 | 1 | 0 | 1 | 112 |

블록 종류 변화(시작 → 최선):

| 회로 | 고체 | 가루 | 리피터 | 토치 | 레버 |
|---|---:|---:|---:|---:|---:|
| `fa13x9` | 46 → 46 | 12 → 12 | 17 → 17 | 15 → 15 | 3 → 3 |
| `fa-baseline` | 241 → 132 | 203 → 94 | 26 → 26 | 9 → 9 | 3 → 3 |
| `fa-exopt` | 29 → 28 | 9 → 9 | 8 → 8 | 14 → 14 | 3 → 3 |
| `fa-exopt@pruned` | 28 → 28 | 9 → 9 | 8 → 8 | 14 → 14 | 3 → 3 |
| `fa-ex13x7` | 71 → 55 | 11 → 10 | 21 → 19 | 27 → 22 | 3 → 3 |
| `fa-ex13x7@pruned` | 57 → 55 | 10 → 10 | 19 → 19 | 22 → 22 | 3 → 3 |
| `adder2` | 361 → 288 | 275 → 229 | 47 → 38 | 24 → 24 | 4 → 4 |
| `adder8` | 1746 → 1382 | 1303 → 1088 | 248 → 185 | 120 → 120 | 16 → 16 |
| `dec-native` | 265 → 174 | 98 → 79 | 56 → 47 | 76 → 46 | 4 → 4 |
| `dec-native@pruned` | 187 → 174 | 78 → 81 | 48 → 45 | 46 → 46 | 4 → 4 |
| `dec-matrix` | 1387 → 1201 | 1148 → 962 | 172 → 172 | 74 → 74 | 4 → 4 |
| `dec-whole-exact` | 2101 → 1576 | 317 → 255 | 1585 → 1130 | 125 → 125 | 4 → 4 |
| `dec-voxel` | 2385 → 1022 | 1739 → 825 | 402 → 135 | 138 → 67 | 4 → 4 |
| `dec-voxel@pruned` | 1696 → 997 | 1337 → 780 | 228 → 153 | 75 → 69 | 4 → 4 |

원본과 가지친 시작점 비교:

- `dec-native`: 원본 499와 탐욕 363 모두 **350**에 닿는다(같은 블록 수, 같은 상자). 탐욕 결과에서 출발하면 10초 만이다.
- `fa-ex13x7`: 133과 111 모두 **109**. 탐욕 단일 제거(111)에서 남은 2블록은 `remove`가 찾는다(트랙 1의 탐욕은 한 번 훑고 멈추고, 여기서는 채택마다 다시 훑는다).
  원본 출발은 `window`(쌍 제거)로 4블록을 함께 뺀다.
- `fa-exopt`: 63 → 62, 탐욕 결과(62)에서는 더 줄지 않는다.
- `dec-voxel`: 원본 4,668 → 2,053, 탐욕 3,340 → 2,003. 탐욕에서 출발한 쪽이 50블록 더 낮다. 원본 출발은 30분, 탐욕 출발은 14분 뒤로 개선이 없다(시작점이 국소 최소를 가른다).

## 6. 분석

### 6.1 이득을 준 이동

- **`slice`(압축 절단)가 큰 배치에서 압도적이다.** 전역 배선기나 행렬 배선이 만든 배치는 같은 블록이 축을 따라 길게 이어지는 직선 배선(가루+받침, 리피터+받침)이
  대부분이다(트랙 1 조사: 2,000블록 넘는 배치에서 받침 44%, 배선 가루 32%, 수송 리피터 17%, 논리 4%). 평면 하나를 지우면 그 평면을 지나는 모든 직선 배선이
  한 칸씩 짧아진다. `dec-matrix`는 줄어든 372블록이 전부, `dec-whole-exact`는 1,042블록 중 1,039블록, `fa-baseline`은 218블록 전부가 `slice`다.
  띠 절단(평면 일부)은 평면 전체가 직선이 아닐 때 그 일부만 당긴다.
- **`remove`/`cascade`는 쓰레기를 치운다.** Exact SAT 해(`dec-native`, `fa-ex13x7`, `dec-voxel`)는 블록 수 최소화 없이 찾은 해라 기능 없는 블록이 많다(조사의 `junk`,
  `solid_unused`, `torch_const`). `dec-native`의 499 → 350은 거의 전부 단일·연쇄 제거다(토치 76 → 46: 상수·중복 토치). 트랙 1의 탐욕 단일 제거(363)보다
  13블록 더 내려간 것은 `cascade`(고체와 그에 기대는 블록을 한 번에)와 `window_sub`, 그리고 채택 뒤 다시 훑기 덕이다.
- **`run`**(직선 줄 2–8칸 + 받침)은 `dec-voxel`에서 크게 통했다(죽은 가루 줄과 쓸모없는 곁가지; 조사의 `dust_dead`).
- **`reroute`/`steiner`는 가산기에서 의미가 있다.** Global PnR 가산기 배선은 계단(층 이동)과 우회가 많아 3차원 가루 경로를 다시 찾으면 짧아진다
  (`adder8`에서 두 이동이 줄인 블록이 `slice`보다 많다). 디코더 행렬처럼 이미 직선인 배선이나 손으로 다듬은 전가산기에서는 더 싼 경로가 없다(후보 0).
- **`window`(쌍·삼중쌍 제거)는 비싸고 드물다.** 시도 수는 가장 많지만 채택은 적다. 단일 제거가 막힌 뒤 "둘을 함께 빼야만 되는" 경우를 잡는다
  (`fa-ex13x7` 4블록, `dec-voxel` 173블록). `window_sub`(리피터→가루 + 이웃 제거)는 가산기와 `dec-voxel`에서 수십 블록.
- 적응 가중치 덕에 마른 이동은 금방 덜 뽑힌다. 그래도 `dec-matrix`·`dec-whole-exact`처럼 모든 이동이 막힌 뒤에는 `window`가 시간을 다 쓴다(위 효율 표).

### 6.2 멈추는 곳과 이유

- **손으로 압축한 전가산기(`fa13x9` 93, `fa-exopt` 62)**: 몇 초 만에 모든 이웃이 마른다. 남은 블록은 전부 논리이거나 그 논리를 잇는 최소 배선이고, 2칸 두께라
  직선 평면이 없다. 더 줄이려면 게이트를 합치거나 옮기는 재합성이 필요하다(이 LNS의 어휘 밖). U/L은 4–6.
- **`dec-native` 350**: 30초 안에 정체. 13×13×9 상자가 빽빽해 평면 절단이 거의 다 실패하고(평면마다 게이트·꺾임이 있음), 남은 블록은 기능을 가진다.
- **`fa-baseline` 264**: 3초 안에 절단이 다 끝난다. 원래 482블록 중 218블록이 긴 직선 배선의 길이였다. 남은 배치는 26×15지만 게이트들이 여전히 흩어져 있어
  모든 평면에 꺾임이 있다. 컴팩트한 전가산기(62–93블록)와의 차이 170블록은 게이트를 옮겨야 줄어든다.
- **`dec-matrix` 2,413**: 1분 안에 절단이 끝나고 이후 59분 동안 0. 행렬의 교차 격자는 모든 평면에 교차점이 있고, 남은 배선은 서로 한 칸 간격으로 붙어 있어
  `reroute`/`steiner`가 쓸 빈 칸이 없으며(후보 0) 단일 제거는 전부 기능을 깬다(필터 통과 0).
- **`dec-whole-exact` 3,090**: 절단으로 25% 줄고 5분 안에 정체. 리피터 1,130개가 남는다(조사: 수송 리피터 1,585개 하나하나는 가루로 바꿔도 동작). 리피터→가루는
  블록 수가 같아 그 자체로는 이득이 없고, 리피터 줄은 받침 위 직선이라 빼면 끊긴다. 가루로 바꾼 뒤 15칸 세기 한도 안에서 줄을 짧게 접는 이동이 없다.
  게다가 이 배치의 리피터는 대부분 서로 붙어 평행하게 달려서, 가루로 바꾸면 이웃 줄과 합쳐진다(조사가 "혼자서는" 바꿀 수 있다고 한 이유).
- **가산기는 처리량이 한계다.** `adder8`은 3,433블록, 정적 289개라 필터를 통과한 후보 하나의 전체 검사가 CPU 약 2초다. 60분 끝까지 계속 내려가고 있었다(정체 아님;
  마지막 15분에도 약 30블록). `adder2`는 반대로 1분 안에 583에서 멈췄다. 첫 묶음 3분 만에 모든 이동이 마르고(`exhausted`), 이후 다시 연 무작위 이동(`reroute`, `steiner`, `window`)도
  통과 후보를 내지 못했다. 원인은 확인하지 않았다(추정: 두 비트 사이 수송 배선이 층을 바꿔 지나가서 평면마다 다른 배선의 꺾임을 만남).
- **경계를 고정한 창 재합성을 S2/S3로 하지 않은 이유**: S2/S3와 `anytime.rs`의 LNS는 "상자 경계의 레버가 입력, 진리표가 출력"인 작은 `Spec` 인스턴스를 푼다.
  실제 회로의 창 경계는 레버가 아니라 가루 세기(0–15), 강·약 전원, 리피터 방향과 지연, 전이 중 타이밍이다. 이것을 레버 입력으로 바꾸면 창 밖과의 상호작용
  (옆 칸 가루가 창 안 블록을 약하게 켜는 일, 리피터 잠금)이 모델에서 빠지고, 결과는 전체 시뮬레이션에서 대부분 떨어질 것이다. 그래서 창 이동은 어휘를 줄인
  완전 열거(쌍)와 핀 고정 Steiner 재배선으로 대신했다.

### 6.3 다음에 해볼 것

1. 게이트 이동: 토치+받침+입력 가루 묶음을 한 칸 옮기고 연결된 배선을 `steiner`로 다시 잇기(흩어진 `fa-baseline`, 행렬 디코더의 정체를 직접 겨냥).
2. 리피터 줄 접기: 평행 수송 리피터 줄을 가루로 바꾸면서 줄 사이에 한 칸 띄우고, 그 뒤 `slice`로 빈 평면을 지우기(`dec-whole-exact`의 1,130개).
3. 증분 필터: 바뀐 칸에서 영향이 닿는 블록만 다시 안정화(가산기 처리량).
4. 창 재합성: 창 경계 칸들의 사례별 상태(가루 세기, 블록 전원 종류)를 실측해 "경계 구동기"로 고정하는 작은 인스턴스 형식. S2/S3가 그 형식을 받도록 확장해야 한다.

## 7. `Spec` 소속

`Spec`(`docs/spec_relations.md`)의 조건 중 저장 배치에서 바로 볼 수 있는 것: 받침(가루·리피터 아래 고체, 토치가 붙은 고체), **레버가 고체에 붙어 있음**,
`GateAcyclic`. `real_lns_spec`(`RL_SPEC`)이 이것을 세고(`spec_facts`), 레버가 고체가 아닌 칸에 붙어 있으면 `mount_levers`가 레버를 옆 고체에 다시 붙이거나
(추가 0) 옆 공기 칸에 고체 하나를 놓고 붙인 뒤(추가 1) 회로의 전체 절차를 다시 돌린다. 결과는 `target/real-lns/spec.jsonl`, 고친 배치는 `<이름>-mounted.nbt`.

| 배치 | 블록 | 받침 없는 신호 블록 | 고체에 안 붙은 레버 | `GateAcyclic` | 레버 부착 수리 |
|---|---:|---:|---:|---|---|
| `test/full-adder-2x13x9.nbt` | 93 | 0 | 0 | 참 | - |
| `test/full-adder-baseline.nbt` | 482 | 0 | 0 | 참 | - |
| `test/full-adder-exact-optimized-2x8x8.nbt` | 63 | 0 | 0 | 참 | - |
| `test/full-adder-exact-2x13x7.nbt` | 133 | 0 | 0 | 참 | - |
| `test/alu_display/nbt/alu-display-adder2-verified-73x10x9.nbt` | 711 | 0 | 4 | 참 | +4 → 715블록, 레버 0, 비순환 참, 전체 절차 통과(수리 중 검사) |
| `test/alu_display/nbt/alu-display-adder8-verified.nbt` | 3433 | 0 | 16 | 참 | +16 → 3449블록, 레버 0, 비순환 참, 전체 절차 통과(수리 중 검사) |
| `test/alu_display/nbt/alu-display-decoder-native-exact.nbt` | 499 | 0 | 0 | 참 | - |
| `test/alu_display/nbt/alu-display-decoder-matrix.nbt` | 2785 | 0 | 0 | 참 | - |
| `test/alu_display/nbt/alu-display-decoder-whole-exact.nbt` | 4132 | 0 | 0 | 참 | - |
| `test/alu_display/nbt/alu-display-decoder-whole-voxel-sat.nbt` | 4668 | 0 | 0 | 참 | - |
| `target/census/pruned/full-adder-exact-optimized-2x8x8-pruned.nbt` | 62 | 0 | 0 | 참 | - |
| `target/census/pruned/full-adder-exact-2x13x7-pruned.nbt` | 111 | 0 | 0 | 참 | - |
| `target/census/pruned/alu-display-decoder-native-exact-pruned.nbt` | 363 | 0 | 0 | 참 | - |
| `target/census/pruned/alu-display-decoder-whole-voxel-sat-pruned.nbt` | 3340 | 0 | 0 | 참 | - |
| `target/real-lns/fa-baseline/main/best.nbt` | 264 | 0 | 0 | 참 | - |
| `target/real-lns/fa-exopt/main/best.nbt` | 62 | 0 | 0 | 참 | - |
| `target/real-lns/fa-ex13x7/main/best.nbt` | 109 | 0 | 0 | 참 | - |
| `target/real-lns/adder2/main/best.nbt` | 583 | 0 | 4 | 참 | +4 → 587블록, 레버 0, 비순환 참, 전체 절차 통과 |
| `target/real-lns/adder8/main/best.nbt` | 2791 | 0 | 16 | 참 | +16 → 2807블록, 레버 0, 비순환 참, 전체 절차 통과 |
| `target/real-lns/dec-native/main/best.nbt` | 350 | 0 | 0 | 참 | - |
| `target/real-lns/dec-matrix/main/best.nbt` | 2413 | 0 | 0 | 참 | - |
| `target/real-lns/dec-whole-exact/main/best.nbt` | 3090 | 0 | 0 | 참 | - |
| `target/real-lns/dec-voxel/main/best.nbt` | 2053 | 0 | 0 | 참 | - |
| `target/real-lns/fa-ex13x7@pruned/main/best.nbt` | 109 | 0 | 0 | 참 | - |
| `target/real-lns/dec-native@pruned/main/best.nbt` | 350 | 0 | 0 | 참 | - |
| `target/real-lns/dec-voxel@pruned/main/best.nbt` | 2003 | 0 | 0 | 참 | - |

- 모든 시작·최선 배치에서 받침 없는 신호 블록 0, `GateAcyclic` 참.
- Global PnR 가산기는 레버가 가루 위에 서 있다(시작에서 이미 그렇다). 레버마다 새 고체 하나를 옆에 두고 붙이면 위 세 조건(받침, 레버 부착, `GateAcyclic`)을 만족하고 전체 절차도 통과한다:
  `adder2` 시작 711 + 4, 최선 583 + 4 = **587**; `adder8` 시작 3,433 + 16, 최선 2,791 + 16 = **2,807**. 이 수가 위 조건을 갖춘 배치의 블록 수다. 핀 규칙(`phiPins`/`facePins`) 같은 나머지 `Spec` 매개변수는 여기서 보지 않았다.
- 디코더(native/matrix/whole-exact/voxel)와 전가산기는 레버가 고체에 붙어 있어 고칠 것이 없다. 트랙 1이 레버가 가루 위에 있다고 한 디코더 exact/layered/digit 변종은
  이 LNS의 대상이 아니다.
- 이 LNS는 레버와 그 받침을 보호 칸으로 두므로 레버 부착 상태를 바꾸지 않는다. `GateAcyclic`은 두 번째 묶음부터 채택 조건이었다(3절).

## 8. 고정 파일과 재현

회로마다 가장 낮은 최선 배치 하나를 `test/real_lns/`에 두었다(원본 출발과 가지친 출발 중 낮은 쪽):
`<키>-<블록>.nbt`, 같은 이름의 `.interface.json`(입력 접점·출력 좌표, `slice`로 옮겨진 좌표 포함), `.outputs.json`(뷰어 형식),
`.verification.json`(`real_lns_verify`가 고정 파일만 다시 읽어 돌린 결과: 지문, 블록, 상자, 사례·전이 수, 받침 없는 블록 수, `spec_facts`, 통과).

| 고정 파일 | 출발 | 블록 | 상자 | 원본 대비 | 재검증 |
|---|---|---:|---|---|---|
| `test/real_lns/adder2-583.nbt` | `adder2` | 583 | 60×10×9 | 711 → 583 | 통과 (`64af4f30505dfbb2`) |
| `test/real_lns/adder8-2791.nbt` | `adder8` | 2791 | 25×154×10 | 3433 → 2791 | 통과 (`11396ad2230f2ce1`) |
| `test/real_lns/dec-matrix-2413.nbt` | `dec-matrix` | 2413 | 60×47×6 | 2785 → 2413 | 통과 (`69ef6234f6042693`) |
| `test/real_lns/dec-native-350.nbt` | `dec-native` | 350 | 13×13×9 | 499 → 350 | 통과 (`71658641bbcd2d43`) |
| `test/real_lns/dec-voxel-2003.nbt` | `dec-voxel@pruned` | 2003 | 54×47×6 | 4668 → 2003 | 통과 (`55d4e23180e7e1e0`) |
| `test/real_lns/dec-whole-exact-3090.nbt` | `dec-whole-exact` | 3090 | 24×154×6 | 4132 → 3090 | 통과 (`b7521c129e87a7ea`) |
| `test/real_lns/fa-baseline-264.nbt` | `fa-baseline` | 264 | 26×15×4 | 482 → 264 | 통과 (`388ebac3c75d41ca`) |
| `test/real_lns/fa-ex13x7-109.nbt` | `fa-ex13x7` | 109 | 2×13×7 | 133 → 109 | 통과 (`f5a412db55167838`) |
| `test/real_lns/fa-exopt-62.nbt` | `fa-exopt` | 62 | 2×8×8 | 63 → 62 | 통과 (`e3f6444d9c3af70a`) |

`fa13x9`, `fa-exopt@pruned`처럼 줄지 않은 회로는 고정 파일이 없다. 가산기의 레버 부착 판(`-mounted`)은 `target/real-lns/`에만 있다.

```sh
# 실행(60분 = 900초 묶음 4개). RL_CIRCUITS 항목은 `키` 또는 `키:스레드`, `키@pruned`는 트랙 1의 가지친 시작점.
RL_SECS=900 RL_TAG=main RL_CIRCUITS=adder8:4,dec-native:2 \
  cargo test --release --lib real_lns_run -- --ignored --nocapture
RL_SECS=900 RL_TAG=main RL_RESUME=1 RL_CIRCUITS=adder8:4,dec-native:2 \
  cargo test --release --lib real_lns_run -- --ignored --nocapture   # 이어서
# 저장 파일 독립 재검증
RL_VERIFY=dec-native:test/real_lns/dec-native-350.nbt \
  cargo test --release --lib real_lns_verify -- --ignored --nocapture
# Spec 조건과 레버 부착 수리
RL_SPEC=adder2,adder2:target/real-lns/adder2/main/best.nbt \
  cargo test --release --lib real_lns_spec -- --ignored --nocapture
# 절차 자체의 빠른 시험(무시 아님)
cargo test --release --lib real_lns_protocol_smoke
```

`real_lns_protocol_smoke`는 `fa13x9`가 절차를 통과하고, 출력 하나를 깨면 실패하고, 절단 후보의 블록 수 계산이 실제 절단과 맞고, 래치의 고리를
`GateAcyclic` 검사가 잡는지 본다.

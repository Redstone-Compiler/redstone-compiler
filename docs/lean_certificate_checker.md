# Lean 인증서 검사기 (로드맵 M3, 연결 방식 A)

저장소에 있는 검증된 결과 세계를 Lean에서 다시 판정한다. Rust가 결과 NBT와 검증 메타데이터를
JSON 인증서로 내보낸다. Lean 실행 파일 `cert-check`가 행마다 두 가지를 확인한다.

- 주장된 상태가 `settledOn`을 만족하는가
- 출력 칸의 읽기가 기대값과 같은가

검사 함수의 soundness는 Lean에서 증명했다. 설계 배경은
[lean_exact_placer_verification.md](lean_exact_placer_verification.md)의 3절(trusted base),
4.4절(G1 분해), 5절(방식 A)에 있다.

## 요약

| 항목 | 값 |
|---|---|
| 인증서 | 39개(조합 셀 27, 순차 셀 6, BCD 7-seg 디코더 6) |
| 행 | 6,998개 |
| 결과 | 통과 38, 조각 밖 1, 실패 0 |
| 조각 밖 | `wall-nor-lane-step-primitive`. 천장 레버(`Switch` 방향 `Top`)가 있다 |
| 판정한 행 | 6,994개. 전부 통과했다 |
| 건너뛴 NBT | 28개. 진리표나 입력 핀 메타데이터가 없다(아래 표) |
| 검사 시간 | 39개 전체 `lake exe cert-check`가 wall 1.9 s(파싱 포함) |
| 큰 디코더 | 96×231×7 상자(155,232칸), 16행 검사 147 ms. 112비트 native Exact 디코더(18×19×11)는 6 ms |
| 음성 대조 | 첫 행 변이 14,575개를 모두 거부했다(`--mutants`, 42 s) |

실패가 0이어서 실패 원인 분류(Lean v0 한계, 메타데이터 문제, 실제 오류)에 해당하는 행은 없다.
분류가 필요한 경우는 조각 밖 1개와 건너뛴 NBT 28개뿐이다.

## 증명한 것

`formal/RedstoneFormal/Certificate.lean`:

```lean
theorem Certificate.check_sound (c : Certificate) (h : c.check = true) :
    ∀ r ∈ c.rows, Settled c.world (c.state r) (c.input r) ∧
      ∀ o ∈ c.outputs, r.expect.lookup o.name = some (readOut c.world (c.state r) o.pos)

theorem Certificate.check_inputs_levers (c : Certificate) (h : c.check = true) :
    ∀ q ∈ c.inputs, ∃ a, c.world q.pos = .switch a
```

- `Settled`는 `Physics.lean`의 정착 상태 술어다. `∀ p : Pos`, 즉 ℤ³ 전체에 대해
  성립한다. 검사기는 상자 안 칸만 `settledOn`으로 본다. 상자 밖은 정의상 공기이고,
  `settled_of_settledOn`과 `Box.mem_cells`가 그 간극을 메운다.
- 세계, 레버 값, lit, level은 상자 위의 조밀 배열이다. 상자 밖에서는 각각 air, false,
  false, 0이다. 그래서 검사는 상자 크기에 선형이고 증명에 해시 맵 lemma가 필요 없다.
- `readOut`은 Rust 검증기의 `is_powered`를 조각의 블록에 맞춘 것이다.
  - 토치·리피터·레버: lit
  - 가루: 레벨 > 0
  - 고체: `blockPowered`
  - 공기: false
- `check`는 모든 입력 포트가 레버인지도 본다. 그렇지 않으면 행의 입력 값이 세계에
  닿지 않아 인증서가 입력에 대해 공허해진다.
- 커널 평가 예:
  - `inverter_check`: 인버터 인증서를 통과시킨다.
  - `inverter_wrong_rejected`: 레버가 켜졌는데 토치가 켜졌다는 주장을 거부한다.
- `Audit.lean`에 네 정리의 공리 가드를 추가했다. 표준 공리(`propext`, `Classical.choice`,
  `Quot.sound`)만 쓴다. `sorry`와 `native_decide`는 쓰지 않았다.

### G1에서의 위치

이 정리는 G1 분해(설계 문서 4.4절) 가운데 **인스턴스별 S-a와 출력 일치**에 해당한다.
"이 세계에는 각 입력 행에서 진리표와 같은 출력을 내는 정착 상태가 **존재한다**"까지다.

다음은 보이지 않는다.

- **S-b 유일성**: 같은 입력에서 다른 정착 상태가 없다는 것. 다른 정착 상태가 있으면 회로가
  그쪽에 머물 수 있다. 래치의 유지 행은 일부러 두 정착 상태를 가지므로, 순차 셀에서
  S-b는 "상태 변수를 고정하면 유일" 꼴로 다시 진술해야 한다.
- **S-c 수렴**: 어떤 시작 상태와 갱신 순서에서도 그 상태에 도달한다는 것. 진동,
  burnout, 리피터 지연이 여기에 속한다.
- 순차 셀의 전이: 각 단계 상태가 정착 상태임은 보였다. 이전 단계에서 그 상태로
  넘어간다는 것은 보이지 않았다.

S-b와 S-c는 M4 몫이다. 그 전까지 "회로가 실제로 그 상태로 간다"는 근거는 여전히
Rust 시뮬레이터(인증서 상태를 만든 쪽)다.

Rust 시뮬레이터가 빠지는 범위는 이렇다. 인증서 상태가 Rust에서 왔어도 Lean이 독립적으로
`Settled`를 확인한다. 그래서 정착 상태의 존재와 출력 값은 Rust 시뮬레이터의 정확성에
기대지 않는다. 차등 테스트 P1에서 찾은 Rust fresh-start 토치 버그 같은 오류가 있었다면
여기서 실패로 드러났을 것이다.

## Trusted base

| 구성 요소 | 신뢰 여부 |
|---|---|
| Lean 커널 + 표준 공리 | 신뢰. `Audit.lean`이 고정 |
| `Physics.lean` v0 ↔ Minecraft | 신뢰(명세). tick·리피터 지연·잠금·burnout·QC·가루 "점" 모양은 모델에 없다 |
| `CertCheck.lean`의 JSON → `Certificate` 변환 | 신뢰. 블록 종류·방향 이름, 좌표, 조밀 배열 채우기. 상자 밖 좌표는 거부한다 |
| `tests/lean_certificates.rs`의 NBT → JSON 변환 | 신뢰. `NBTRoot::to_world`, Rust `Direction` → `Attach`/`Dir4` 대응(P1과 같은 대응) |
| 진리표 출처 | 신뢰. 아래 "출처" 참조 |
| Rust 시뮬레이터 | 존재·출력 값에는 불필요. 수렴(S-c)에는 아직 근거 |
| Exact 배치기·rsdsl·SAT solver | 불필요. 결과 세계만 본다 |

방향 대응:

- 토치·레버: `Direction::Bottom`은 `floor`이고, 동서남북은 그 방향의 벽에 붙은 것이다.
  `Top`(천장)은 조각 밖이다.
- 리피터: `Direction` d는 `Repeater(d)`이고, d쪽에서 읽어 반대쪽을 구동한다.
- 고체(`Cobble`)는 `solid`, 가루(`Redstone`)는 `dust`다.
- `RedstoneBlock`, `Piston`, 그 밖의 방향은 `unsupported`로 기록한다. 검사기는 그런
  인증서를 판정하지 않고 `outside-fragment`로 보고한다.

## 인증서 형식

파일 하나가 세계 하나다. `target/lean-cert/<id>.json`, format
`redstone-compiler.lean-cert.v1`.

```json
{
  "format": "redstone-compiler.lean-cert.v1",
  "id": "full-adder-2x13x9",
  "source": {"nbt": "test/full-adder-2x13x9.nbt", "rcell": "test/full-adder-2x13x9.rcell", "truth": "rcell-expect"},
  "dim": [3, 14, 10],
  "blocks": [{"pos": [x, y, z], "kind": "solid"|"dust"|"torch"|"repeater"|"switch", "attach"|"dir": "..."}],
  "unsupported": [{"pos": [...], "kind": "Switch", "direction": "Top"}],
  "inputs": [{"name": "a", "pos": [0, 0, 1], "role": "input"}],
  "outputs": [{"name": "sum", "pos": [1, 10, 8], "role": "output"|"probe"}],
  "rows": [{
    "label": "row 5",
    "inputs": {"a": true, "b": false, "cin": true},
    "expect": {"sum": false, "cout": true, "n1": false},
    "lit": [[x, y, z]],
    "level": [[x, y, z, 15]],
    "rust": {"burned_out": 0, "locked": 0, "slow_repeaters": 0}
  }]
}
```

- `dim`은 NBT 상자 크기다. 좌표는 `src/world/position.rs`를 따른다(z가 높이, 북쪽이 +y).
- `lit`은 켜진 토치·리피터·레버 목록이다. `level`은 레벨이 0보다 큰 가루 목록이다.
  나머지는 꺼짐·0이다.
- 포트 이름이 같으면 접점이 여럿이다. 행의 입력 값이 그 접점 모두에 적용된다.
  `inputs`에 없는 레버는 꺼짐이다.
- `rust`는 진단용이다. Lean은 읽기만 하고 판정에 쓰지 않는다. 모든 행에서 잠긴
  리피터와 burnout은 0이었다. 지연이 2 이상인 리피터는 `full-adder-2x20x20`에 하나 있다.
  정착 상태는 지연과 무관하므로 v0 판정에 영향이 없다.
- `target/lean-cert/manifest.json`에는 인증서별 요약(행 수, Rust가 맞춘 행 수)과
  건너뛴 NBT 목록이 있다.

블록 JSON은 `tests/lean_differential.rs`의 `blocks_json`과 같은 꼴이다. 그 파일은 다른
작업이 수정 중이라 코드를 공유하지 않고 새 파일에 다시 썼다.

### 출처(진리표와 상태)

| family | 대상 | 진리표 | 상태를 만든 방법 |
|---|---|---|---|
| `combinational-rcell` | `test/*.rcell` 중 `expect`가 있는 것. 세계는 같은 이름의 `.nbt`. 없으면 RCELL 빌드(`inverter`만 해당) | `expect` 식의 진리표. probe도 출력으로 검사 | `PhysicalCellDocument::simulate_case`. 모든 입력 행 |
| `sequential-rcell` | 래치·플립플롭 6개 | Exact 테스트(`run_latch_fixture`)의 단계 목록. `dff-global-*`는 2,048단계 무작위 스트레스(`check_global_dff_stress`와 같은 시드) | NBT의 저장 상태에서 단계마다 idle 후 레버 변경. 행 = 저장 상태 + 각 단계 |
| `bcd-decoder` | `test/alu_display/nbt/*`에서 인터페이스 파일이 `digit_0..3` 입력을 나열한 디코더 | `whole_decoder_exact`의 `MASKS` | `audit_world`와 같은 절차: 모두 끈 정착, idle 61, 숫자 구동 |

RCELL로 만든 세계와 저장된 NBT는 모든 조합 셀에서 블록 종류와 방향이 같았다. 상자
크기는 NBT 쪽이 축마다 1 크다.

## 측정

`cargo test --release --test lean_certificates`의 테스트 본문은 10.0 s였다(빌드 제외,
39개 인증서, 4.3 MB). 두 번 실행한 인증서 바이트의 SHA-256이 같았다. 판정은
`lake exe cert-check ../target/lean-cert`로 했다.

| 인증서 | family | 상자 | 블록 | 행 | Lean | 검사 ms |
|---|---|---|---|---|---|---|
| adder-carry-chain4-13x16x10 | comb | 14×17×11 | 671 | 512 | pass | 154 |
| adder-carry-tile-2x16x10 | comb | 5×17×11 | 168 | 8 | pass | 1 |
| adder2-exact-2x14x10 | comb | 3×15×11 | 141 | 16 | pass | 1 |
| adder2-synth-exact-2x16x8 | comb | 3×17×9 | 126 | 16 | pass | 1 |
| boundary-dust-compare | comb | 5×5×3 | 10 | 4 | pass | 0 |
| boundary-equivalent-a | comb | 2×4×3 | 3 | 2 | pass | 0 |
| boundary-equivalent-b | comb | 2×4×3 | 3 | 2 | pass | 0 |
| boundary-equivalent-compare | comb | 5×4×3 | 6 | 4 | pass | 0 |
| boundary-torch-compare | comb | 5×4×3 | 6 | 4 | pass | 0 |
| dust-step-up-primitive | comb | 3×5×4 | 6 | 2 | pass | 0 |
| full-adder-2x13x9 | comb | 3×14×10 | 93 | 8 | pass | 1 |
| full-adder-2x17x10 | comb | 3×18×11 | 128 | 8 | pass | 0 |
| full-adder-2x20x20 | comb | 3×21×21 | 259 | 8 | pass | 1 |
| full-adder-baseline | comb | 49×23×5 | 482 | 8 | pass | 4 |
| full-adder-exact-2x13x7 | comb | 3×14×8 | 133 | 8 | pass | 1 |
| full-adder-exact-optimized-2x8x8 | comb | 3×9×9 | 63 | 8 | pass | 0 |
| full-adder-right-inputs-2x14x10 | comb | 3×15×11 | 129 | 8 | pass | 1 |
| full-adder-right-inputs-compacted-2x10x10 | comb | 3×11×11 | 102 | 8 | pass | 0 |
| hard-fanout-primitive | comb | 3×8×4 | 12 | 2 | pass | 0 |
| inverter (RCELL 빌드, NBT 없음) | comb | 2×3×2 | 3 | 2 | pass | 0 |
| mux4-synth-exact-2x16x10 | comb | 3×17×11 | 148 | 64 | pass | 5 |
| nor-cascade-primitive | comb | 3×7×3 | 8 | 4 | pass | 0 |
| nor-lane-step-primitive | comb | 3×6×5 | 16 | 4 | pass | 0 |
| nor-lane-swap-primitive | comb | 3×6×3 | 10 | 4 | pass | 0 |
| nor-primitive | comb | 3×4×3 | 4 | 4 | pass | 0 |
| nor-top-output-primitive | comb | 3×6×4 | 10 | 4 | pass | 0 |
| wall-nor-lane-step-primitive | comb | 3×7×5 | 10 | 4 | 조각 밖(천장 레버) | — |
| rs-latch-exact-2x3x3 | seq | 3×4×4 | 10 | 9 | pass | 0 |
| d-latch-exact-2x3x4 | seq | 3×4×5 | 18 | 10 | pass | 1 |
| dff-exact-2x6x4 | seq | 3×7×5 | 31 | 10 | pass | 0 |
| dff-global-2x7x4 | seq | 3×8×5 | 47 | 2,049 | pass | 37 |
| dff-global-fast-2x7x4 | seq | 3×8×5 | 44 | 2,049 | pass | 40 |
| dff-global-optimized | seq | 3×8×5 | 35 | 2,049 | pass | 36 |
| alu-display-decoder-native-exact (112비트) | dec | 18×19×11 | 499 | 16 | pass | 6 |
| alu-display-decoder-whole-exact | dec | 34×221×8 | 4,132 | 16 | pass | 60 |
| alu-display-decoder-whole-voxel-sat | dec | 72×63×7 | 4,668 | 16 | pass | 52 |
| alu-display-decoder-matrix | dec | 62×63×7 | 2,785 | 16 | pass | 40 |
| alu-display-decoder-coordinates-4537 | dec | 64×161×7 | 4,537 | 16 | pass | 74 |
| alu-display-decoder-coordinates-24x24-seed4 | dec | 96×231×7 | 6,071 | 16 | pass | 147 |

- 블록 수에는 입력 레버와 지지 블록이 들어 있다.
- 시간은 한 번 실행한 측정이다(arm64 macOS).
- 출력 칸 종류는 토치가 대부분이다. 리피터 출력 디코더 3개, 가루 출력, 고체 probe가 있는
  셀 4개도 포함된다. 고체 읽기(`blockPowered`)도 모든 행에서 기대값과 같았다.

이름에 `exact`나 `sat`가 들어간 것만 Exact/SAT 배치기 결과다. 나머지는 손으로 쓴 RCELL
셀과 다른 배치 방식(matrix, coordinates)의 결과다. 검사기는 세계만 보므로 출처와 무관하게
같은 판정을 한다.

### 음성 대조

`cert-check --mutants`는 인증서마다 첫 행을 변이한다. 기대 출력 하나 뒤집기, 토치·리피터·
레버 하나의 lit 뒤집기, 가루 하나의 레벨 ±1이다. 모든 변이는 그 칸 자신의 규칙이나 출력
비교와 모순되므로 올바른 검사기는 전부 거부해야 한다. 결과는 14,575/14,575 거부였다.
검사기가 공허하게 통과시키지 않는다는 확인일 뿐이다. 변이가 고른 것보다 어려운 오류
(다른 정착 상태로 바꾸기)를 잡는다는 뜻은 아니다. 그런 오류는 정의상 `Settled`를
만족하므로, 그것을 배제하는 것이 S-b다.

### 건너뛴 NBT (28)

| 파일 | 이유 |
|---|---|
| `test/alu_display/nbt/alu-display-decoder-{digit,exact,layered}-verified.nbt` (3) | 메타데이터: 인터페이스 파일에 입력 레버 위치가 없다. 출력 7개만 있다 |
| `test/alu_display/nbt/alu-display-adder2-verified-73x10x9.nbt`, `alu-display-adder8-verified.nbt` (2) | 메타데이터: 입력 위치와 진리표가 저장되어 있지 않다 |
| `test/counter-global-smoke.nbt`, `d-flip-flop-global-smoke.nbt`, `half-adder-generated-from-verilog.nbt` (3) | 출력 위치만 있고 입력·진리표가 없다 |
| 나머지 20개(`alu.nbt`, `xor*.nbt`, `d-latch.nbt`, `rs-latch.nbt`, `test*.nbt`, `level.nbt`, …) | 인터페이스와 진리표가 없는 수작업·실험 세계 |

입력 위치를 인터페이스 파일에 추가하면 디코더 3개와 가산기 2개도 같은 경로로 검사할 수 있다.
adder8은 입력 16비트 이상이라 65,536행 이상이다. 측정하지 않았다.

## 재현

```sh
cargo test --release --test lean_certificates
cd formal && ~/.elan/bin/lake build && ~/.elan/bin/lake exe cert-check ../target/lean-cert
cd formal && ~/.elan/bin/lake exe cert-check ../target/lean-cert --mutants
```

- `cert-check [DIR | FILE.json ...] [--examples N] [--mutants]`
- 실패한 행이 있으면 첫 N행(기본 3)에 대해 `cellSettled`가 거짓인 칸(주장 값과 목표 값)과
  다른 출력을 출력한다.
- 종료 코드: 파싱 오류나 `fail` 인증서가 있으면 1, 인증서가 없으면 2, 그 밖에는 0이다.
  `outside-fragment`는 실패로 치지 않고 요약에 따로 센다.

## 파일

| 파일 | 내용 |
|---|---|
| `formal/RedstoneFormal/Certificate.lean` | `Box`, `Certificate`, `readOut`, `checkRow`/`check`, `check_sound`, `check_inputs_levers`, 인버터 예 |
| `formal/CertCheck.lean` | `lake exe cert-check`: JSON 파싱(trusted), 판정, 실패 설명, 변이 대조 |
| `tests/lean_certificates.rs` | NBT + RCELL/테스트 단계/디코더 마스크 → 인증서, `manifest.json` |

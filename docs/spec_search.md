# 작은 회로를 빈 상자에서 합성하기

`spec_search`는 조합 Verilog를 읽어 고정 크기 상자에서 레버를 포함한 비공기 블록 수를 최소화한다.
입력 1~3비트, 서로 다른 출력 함수, 1~128칸 상자를 지원한다. 저장된 배치나 SAT 호출은 없다.
저장소 루트에서 `cargo spec-search`를 쓰면 `--release --no-default-features --example spec_search`로 실행되어 CaDiCaL과 rsdsl이 의존성에서도 빠진다.
기존 API `exact::native::search`는 `spec_search::search`로 옮겼다. 기존 NBT 뷰어 링크의 `native-*` 파일명은 유지한다.

4비트 덧셈 전체를 배치하려면 [4비트 가산기 탐색](joint_adder4.md)을 사용한다.
`cargo spec-adder4`는 8개 입력을 함께 배치하고 고정 핀 S0 검사를 수행한다.

```sh
(cd formal && lake build anytime-check)
cargo spec-search half_adder --profile prove --time 60s
cargo spec-search my.v target/custom --box 3x4x4 --ms 2500 --check
```

출력 경로를 생략하면 `target/spec-search/` 아래 새 디렉터리를 만들고 경로를 출력한다.
직접 지정한 결과 디렉터리는 비어 있어야 한다. 파일 입력은 프로젝트 Verilog 파서의 문법을 따른다.
예를 들어 `module g(a,b,y); input a,b; output y; assign y=a & ~b; endmodule`을 쓸 수 있다.
입력 이름을 정렬한 순서대로 첫 번째가 경우 번호의 최하위 비트다. 출력 마스크의 q번째 비트가 경우 q의 값이다.

## 실행 프로필

| `--profile` | 탐색 시간 | 저장 노드 | Lean 검사 | 용도 |
|---|---:|---:|---|---|
| `default` | 2.5초 | 50,000 | `--check`로 선택 | 일반 합성 |
| `fast` | 1초 | 1,000 | `--check`로 선택 | 빠른 후보 확인, 3입력 검사 연료 2 |
| `prove` | 60초 | 250,000 | 항상 | 큰 탐색과 하한 확인 |
| `benchmark` | 10초 | 1,000 | 항상 | 단일 탐색 스레드, 비동기 후보 탐색과 LNS 비활성화 |

`--nodes`와 `--time`으로 한도를 바꿀 수 있다. 시간은 정수에 `s` 또는 `ms`를 붙인다. 기존 `--ms`도 쓸 수 있다.
시간은 탐색용이며 Lean 재검사와 NBT 기록은 별도다. `prove`에서도 상한과 하한이 다르면 최적성은 미해결이다.
`result.json`의 `settings`가 실행에 사용한 한도, 스레드, 난수 시드, 증명 깊이와 연료를 기록한다.
`fast` 외에는 3입력 연료가 3이다. MUX의 연료 3 하한 12는 컴파일한 Lean 검사기 결과이며, 커널의 직접 계산은 연료 2에서 10이다.

[27개 회귀 검사와 실험 설정](../tools/spec_search/README.md)에서 입력·출력 마스크와 NBT를 비교할 수 있다.
[대형 회로](spec_large.md)는 `cargo spec-large adder8 target/adder8` 등으로 만든다.
8비트 가산기는 소형 예제와 같은 반가산기 두 개와 OR 한 개를 한 비트 단위로 조합한다.
RTL을 평탄화한 뒤 새로운 매트릭스에 배치하므로 소형 셀의 비용과 최적성은 전파되지 않는다.

## 엔진과 검증 범위

| 모듈 | 역할 |
|---|---|
| `spec_search` | 진리표에서 후보를 만들고 `Spec` 탐색 트리를 생성한다. `cargo test-spec`으로 검사한다. |
| `shared` | 넷리스트, 배치, 블록 종류, 시뮬레이션과 비용 계산을 공유한다. |
| `exact` | 기존 Φ SAT 배치기다. 기존 호출자 호환을 위해 기본 Cargo 기능에 `sat`가 포함된다. |

`tools/spec_search/check.sh`는 의존성 분리와 두 빌드를 확인하고 SAT 없이 테스트한다.
`result.json`은 CLI의 엔진(`spec_search`), 모델(`Spec`), 저장 배치 사용 여부(`seeded: false`)를 기록한다.
연구용 LNS의 초기 배치나 매트릭스 디코더의 고정 배치는 이 CLI의 결과와 구분한다.

[Aeneas](aeneas_evaluation.md)는 [exact-core](exact_core_aeneas.md)의 전파와 1~2입력 정적 하한, `stage-relax`의 단계 계산을 Lean에 연결한다.
배치 후보에서 의존 간선을 만드는 코드와 3입력 하한, 탐색기 전체는 이 증명 범위에 포함되지 않는다.
각 실행의 하한은 별도로 `--check`로 검증하고 NBT는 시뮬레이터에서 재생한다.

## 알고리즘

1. 출력 진리표와 그 보수 각각을 입력 리터럴의 곱항으로 덮는다. 아직 덮지 않은 행을 가장 많이 포함하는 항부터 택한다.
   레버, 반전 토치, 받침, 가루의 신호를 계산하고 여러 출력이 공유하는 신호를 합친다.
   가루 아래 받침에 레버를 붙여 일부 경우에는 강전원, 나머지 경우에는 약전원을 공급하는 후보도 만든다.
2. 신호 종류가 적은 후보부터 실제 좌표와 방향을 탐색한다. 출력 시작점과 물리적 복제 여유를 바꾸며
   다중 출력은 짧은 후보 탐색과 수평 두 축을 바꾼 탐색을 먼저 시도한다. 좌표와 부착 방향을 원래 상자로 돌린 후 검증한다.
   단일 출력은 1,024회, 다중 출력은 256회부터 시도하고 필요하면 100,000회로 늘린다. 사용하지 않는 입력에도 레버와 받침을 배치한다.
   이 단계의 후보 필터는 하한 증명에 영향을 주지 않는다.
3. 3입력 다중 출력에서 짧은 탐색으로 후보를 못 찾으면 [공동 탐색기](../src/transform/place_and_route/local_placer/spec_search/joint.rs)가
   레버 세 개와 받침부터 시작한다. 시간 여유가 있고 해가 없으면 깊은 곱항 배치도 시도한다.
4. [분기 한정 탐색](anytime_driver.md)은 독립적으로 모든 블록 종류에서 시작한다. 기본 한도는 저장 노드 50,000개,
   탐색 시간 2,500ms다. 시간 한도는 후보 탐색과 트리 탐색에 적용하며 진행 중인 작업, 준비, 내보내기와 Lean 검사는 더 걸릴 수 있다.
   트리의 일부만 출력할 때는 잘린 부분을 열린 잎으로 남긴다. 3입력은 검사 비용 때문에 루트만, 1~2입력에서 50,000노드를 넘으면 깊이 8까지만 출력한다.
5. 해가 있으면 RCELL을 만들고 추가 받침이 없는지 확인한다. 안정화한 NBT를 다시 읽어서 핀, 블록 수, 모든 입력 조합과 순서 있는 전이, 토치 번아웃을 검사한다.
   전이는 출발 상태를 안정화하고 대기한 뒤 하나씩 독립적으로 검사한다.

항상 `result.json`과 `certificate.json`을 생성한다. 해가 있으면 `layout.rcell`, `layout.nbt`, `layout.outputs.json`도 생성한다.
`--check`는 Lean의 컴파일된 `anytime-check`를 실행하고 `checker.log`를 남긴다.
`optimal`은 검사기가 인정한 하한과 검증된 배치 비용이 같을 때만, `infeasible`은 하한이 무한일 때만 쓴다.
그 외에는 배치가 있으면 `feasible`, 없으면 `unknown`이다. 개별 인증서의 핀 규칙은 `witness.pins`에서 확인한다.

## 하한의 출처

- 두 입력에서 XOR(마스크 6)이 출력이면 `xorFloor_sound`가 10을 보장하고, AND(8)도 함께 출력이면 12를 보장한다.
- 두 입력의 01과 10을 구별하는 출력이 있으면 `Spec.pairFloor_sound`가 5를 보장한다. 서로 다른 레버 입력이 필요하다는
  가정 때문에 `checkSpecMinPar`에서만 이 하한을 적용한다. 개별 `Realizes` 잎을 산정할 때는 사용할 수 없다.
- `tree_lower`는 `anytime-check`의 최종 Spec 판정이고 `geo_lower`는 아래 별도 증명의 판정이다.
  둘을 모두 검사한 경우 `checked_lower`는 더 강한 값이다. 두 파일을 함께 보관해야 재현할 수 있다.

### 선택적 XOR2 전체 어휘 증명

[기하 증명](spec_relations.md)의 큰 파일을 한 번 생성한다. 직접 생성한 파일이나 이전 파일 하나를 지정한다.
`--geo-certificate`는 검사 시간이 길어 기본 프로필에서 자동으로 찾지 않는다.

```sh
(cd formal && lake build anytime-check geo-cert2-check)
SPEC_EXPERIMENT=tools/spec_search/xor2.json cargo test --release --no-default-features --lib geo_cert2_emit -- --ignored --nocapture
cargo spec-search xor2 target/geo-run --profile benchmark --geo-certificate target/geo-cert-spec/xor2-merged-full-b12.txt
```

이 옵션은 입력 두 개, 출력 마스크 6 하나, 상자 2×6×4에만 쓴다. `geo-cert2-check`가 전체 어휘와 정리의 전제까지 확인한
`xor2_spec_certIvFast_bound` 판정을 내야 탐색에 반영한다. Φ 전용 인증서와 숫자만 주어진 하한은 받지 않는다.
검사 기록은 `geo-checker.log`와 `checker.log`로 구분된다. 12 하한 파일은 약 449 MB로, 기본 회귀 검사에서는 제외한다.

## 전가산기

[입력 Verilog](../examples/support/rtl/full_adder.v)에서 두 출력의 진리표를 구한다.
`a + 2b + 4cin` 순서로 합은 150, 올림은 232다. 실행마다 빈 디렉터리를 사용한다.

```sh
(cd formal && lake build anytime-check)
cargo spec-search full_adder target/fa --profile prove --time 60s
cargo spec-search full_adder target/fa36 --box 6x4x5 --profile prove --time 60s
cargo spec-search full_adder target/fa45 --box 4x5x6 --profile prove --time 60s
formal/.lake/build/bin/anytime-check target/fa/certificate.json
cargo spec-search examples/support/rtl/full_adder.v target/fa-serial --box 5x5x5 --profile benchmark --time 180s
```

- 공동 탐색은 입력 하나를 0으로 고정해 얻은 부분 함수, 덮지 못한 행과 보수를 보조 점수로 사용한다.
  스위치와 부품의 위치·종류·부착 방향을 바꾸며 두 출력의 해밍 거리와 블록 수를 함께 줄인다.
  매번 8개 입력을 한 바이트로 계산하고, 답이 맞으면 신호를 보존하며 부품과 받침을 덜어낸다.
  가루의 신호 감쇠를 생략한 근사 평가는 후보 순위에만 쓴다. 실제 채택에는 지지 조건, 모든 안정 상태,
  단계 제약, Rust 시뮬레이션을 확인한다. NBT를 다시 읽어 64가지 순서쌍도 검사한다.
- `settings.joint`에 탐색 횟수와 채택 수를 별도로 남긴다. 256회 재시작에서 축소 전 유효 평가 15,969,254회,
  물리 검증 통과 3회였다. 같은 5×5×5, 60초, 250,000 노드 조건에서 이전 버전 `9c64ccd`는 해를 찾지 못했다.
  현재 병렬 실행과 단일 스레드 재현에서 같은 38블록 NBT를 얻었다. 시간 한도에 먼저 도달하면 결과가 달라질 수 있다.
- [Lean 하한 증명](../formal/RedstoneFormal/FullAdderBound.lean)은 입력 신호만으로 시작해 OR을 무료로 허용하고
  서로 다른 토치 함수 여섯 개까지 열거한다. 토치 일곱 개와 서로 다른 받침 일곱 개가 필요하고 배선 없이
  패리티를 만들 수 없어 레버 세 개를 포함한 하한은 18이다. 컴파일된 Lean이 열거를 실행하고,
  커널은 그 판정으로부터 하한이 따라오는 정리를 검사한다. 이 하한은 트리가 통과한 후에만 적용한다.
  [배치 검사 캐시](../formal/RedstoneFormal/SpecWitnessCache.lean)는 기존 판정과의 동치 증명을 포함한다.
- [뷰어](https://redstone-compiler.github.io/redstone-compiler/?example=native-full-adder.nbt)의 배치는
  받침 15개, 토치 11개, 가루 7개, 리피터 2개, 레버 3개다. 점유 범위는 5×4×4이고 `cin`이 내부에 있어
  `anyPins`로 확인했다. 18~38 사이의 최적값과 다음 비트로의 물리 연결은 미해결이다.

상자 모양이 달라지면 지지 조건과 배선 경로가 바뀐다. 동일한 Verilog에서 세 상자를 각각 처음부터 탐색하고
단일 스레드로 다시 합성해 NBT와 핀을 비교한다. 모두 레버 세 개를 포함하며 개별 블록 수의 최소값은 열려 있다.

| 뷰어 | 탐색 상자 | 실제 점유 범위 | 핀과 부품 |
|---|---|---|---|
| [36블록](https://redstone-compiler.github.io/redstone-compiler/?example=native-full-adder-6x4x5.nbt) | 6×4×5 | 5×4×5 | 내부 입력 포함, 리피터 0개 |
| [38블록](https://redstone-compiler.github.io/redstone-compiler/?example=native-full-adder.nbt) | 5×5×5 | 5×4×4 | 내부 입력 포함, 리피터 2개 |
| [45블록](https://redstone-compiler.github.io/redstone-compiler/?example=native-full-adder-4x5x6.nbt) | 4×5×6 | 4×5×6 | 입력 세 개 모두 x=3, 올림 출력 x=0 |

45블록의 `phi`는 레버의 수평 경계 조건을 뜻한다. 세 경우 모두 같은 `spec_search`로 탐색한다.
각 출력은 관찰 지점이다. 다음 비트에 연결하려면 입력 레버를 대체하고 인접 배선의 간섭을 다시 검사해야 한다.

## 재현 결과

`--profile benchmark`로 실행했다. 아래 하한은 이번 인증서의 값이며 [다른 증명](spec_relations.md)의 하한과 다를 수 있다.
전가산기 세 개는 `--time 180s`로 재현했다. 나머지 여덟 배치는 레버가 모두 수평 경계에 있다. NBT 뷰어에서 `native-`로 검색하면 된다.

| 예제 | 상자 | Lean 하한 | 블록 수 | NBT 전이 |
|---|---|---:|---:|---:|
| inverter | 1×3×2 | 3 | 3 | 4 |
| nor2 | 2×4×3 | 4 | 4 | 16 |
| or2 | 2×4×3 | 4 | 4 | 16 |
| and2 | 2×4×3 | 9 | 9 | 16 |
| nand2 | 2×4×3 | 8 | 8 | 16 |
| xor2 | 2×6×4 | 10 | 14 | 16 |
| half_adder | 3×6×4 | 12 | 15 | 16 |
| mux | 3×6×4 | 12 | 14 | 64 |
| full_adder | 5×5×5 | 18 | 38 | 64 |
| full_adder | 6×4×5 | 18 | 36 | 64 |
| full_adder | 4×5×6 | 18 | 45 | 64 |

반가산기는 추가로 Lean 커널에서 `ha15_specWit`을 검사했다.
`SpecIntervals.lean`의 `ha_spec_interval15`와 `ha_spec_any_interval15`는 각각 경계 핀과 자유 핀에 대해 [12, 15]를 증명한다.
CLI는 출력 이름순으로 carry, sum을 기록한다. 정리에서는 같은 배치에 벤치마크 순서인 sum, carry를 적용한다.
이 결과는 해당 상자의 `Spec`에만 적용된다. 더 큰 가산기의 최적성은 별도로 검증해야 한다.

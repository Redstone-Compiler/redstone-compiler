# Decoder 탐색 정체 진단과 두 단계 배선 구성

## 결과와 정확한 범위

2026-11-15, **새 전체 decoder NBT 생성과 독립 simulator 검증은 성공했다. 자유로운 전체 Exact 배치 탐색은 여전히 성공하지 못했다.** 성공한 새 경로는 RTL에서 공유 논리항을 추출해 두 단계 배선 행렬로 구성하는 결정적 알고리즘이다. SAT가 블록 위치를 찾은 결과, 전체 공간 최적해, full-adder 설정의 성공으로 표현하면 안 된다.

실행기: `examples/whole_decoder_matrix.rs`. 입력은 기존 `bcd_to_7seg_minimized.v`와 `bcd_digit_to_7seg.v`이며 `blank=0`, 잘못된 BCD10~15는 모든 segment OFF다. 수동으로 NBT 블록을 지우지 않는다. Verilog 파싱 → 논리 그래프 → NOR 표현 → 공유 항 추출 → 물리 배선 → NBT 저장/재입력 → 검증을 한 실행으로 수행한다.

| 측정 | 이전 NOR 템플릿 구성 | 새 두 단계 행렬 |
| --- | ---: | ---: |
| 비공기 블록 | 4,132 | 2,785 |
| 리피터 | 1,585 | 172 |
| compiler 크기(x,y,z) | 33×220×7 | 61×62×6 |
| Minecraft 크기 | 220×7×33 | 62×6×61 |
| 가장 긴 정적 경로 | 224 redstone ticks | 15 redstone ticks |

새 실행의 생성·NBT 검증은0.647초(빌드 시간 제외), 첫 실행은0.658초였다. 기존185.937초는 다른 구성 알고리즘의 측정이므로 SAT 자체의 속도 향상이나 통제된 A/B 벤치마크로 해석하지 않는다. 정적 지연은 동일한 `ExactLayout::timing()` 분석기로 구했다. 실제 Minecraft 서버의 FPS/실시간 지연 측정은 아니다. 이전 수치는 `target/alu-display/whole-decoder-exact-cold/checkpoint.json`의4,132블록 완성 배치에서 계산했다.

산출물:

- `test/alu_display/nbt/alu-display-decoder-matrix.nbt`
- `test/alu_display/nbt/alu-display-decoder-matrix.outputs.json`: 입력4개·출력7개의 실제 좌표.
- `test/alu_display/decoder_matrix.rcell`: 동일 배치의 텍스트 표현.
- `test/alu_display/decoder_matrix_verification.json`: 검증, 크기, 리피터 수, 출력별 지연, 해시, 논리항.
- 뷰어에는 `alu-display-decoder-matrix.nbt`라는 별도 이름으로 등록했다. 기존 `alu-display-decoder-whole-exact.nbt`는 교체하지 않았다.

## 무엇이 막혔는가

단순히 회로의 게이트 수만이 문제는 아니었다. 기존 construct는 앞부분 대부분을 고정하고, 다음 창에서 **새 게이트뿐 아니라 앞으로 쓸 신호들을 마지막 단면으로 다시 운반**한다. 신호 합류, 운반, 물리적 간섭 회피를 동시에 해결해야 한다.

확인한 사실과 아직 가설인 부분을 구분한다.

1. 기존 full-adder 설정8회는 모두7/28단계의 `seg_4`에서 시간 제한 내 미발견이었다. 실패 창에서 새 `seg_4` 관측 요구만 제거한 진단은5.234초에 SAT였다. 경계 운반만 가능한 배치가 있어도 새 NOR 합류까지 가능한지는 별개다. 이는 전체 문제의 UNSAT 증명이 아니다.
2. 독립 출력 cone을 다시 합성할 때, 이후 cone에서도 필요한 주 입력4개가 live 개수에서 빠지는 문제가 있었다. `SynthesisOptions::preserve_inputs`를 추가했다. 기본값은false이며, true이면 입력을 모든 경계의 live 계산에 포함한다. `synthesized_cones_reserve_space_for_carried_inputs`는 이 차이가 실제 SAT/UNSAT와 진리값에 반영됨을 검증한다.
3. 공유 박스에서도 내부 신호값의 관측과 외부 연결 가능성은 달랐다. 예를 들어23블록 prefix의 `digit_1` 값은 존재했지만 주변 토치·다른 신호 배선 때문에 꺼내 쓰기 어려운 모양이었다. 해당 배치의 확장 불가능을 증명한 것은 아니다.
4. `signal_functions`는 기존 클래스 집합을 필터링한다. 부분 OR 함수를 실제로 추가하려면 `extra_signal_functions`에도 넣어야 한다. 실험 runner의 잘못된 설정을 수정했지만, 이것만으로 전체 decoder가 풀리지는 않았다.
5. 시간·블록 예산을 넉넉히 준 공유 박스에서4입력 NOR `g59`는 실제로 SAT가 나왔다. 따라서 넓은 NOR가 항상 표현 불가능한 것은 아니다. 그 실행도 다음 `g99`에서 멈췄다.

실패 결과는 모두 결과 JSON과 로그의 `unknown`/`construction-failed`로 남겼다. 시간 제한 내 미발견을 해 부재로 해석하지 않는다.

## 자유 배치 경로의 실험

`examples/whole_decoder_shared_box.rs`는 moving frontier 대신 하나의3D 박스 안에 기존 신호를 남긴다. 새 게이트 주변의 빈 공간을 SAT가 배치·배선하고, 실패하면 영역/블록 예산을 넓힌다. 각 성공 단계는 독립 물리 검증 뒤 checkpoint로 저장한다. 이것도 순차 고정 휴리스틱이며 전체를 동시에 자유롭게 푸는 단일 모델은 아니다.

옵션으로 주 입력 배선만 고정한 spine, 단계당 새 토치 하나, 현재 단계의 신호 vocabulary,2입력 분해, 기존 국소 배치 재작성 등을 시도했다. 이 옵션들은 합성 공간을 제한하며 모든 해를 보존하는 가지치기로 주장하지 않는다.

`SHARED_PORTS=1`은 앞으로 사용할 중간 출력에 리피터 하나를 붙일 빈 자리·받침·측면 여유를 요구한다. 탐색 영역도 내부의 같은 값 셀 대신 관측된 포트 위치를 기준으로 잡는다. `continuation_port_accepts_a_repeater_without_changing_existing_cells`는 작은 NOT fixture에서 두 입력값 모두에 대해 리피터 추가 후 기존 모든 블록 상태가 유지됨을 검사하며, 받침을 없앤 경우를 거절한다. 이 회귀 하나가 모든 배치의 완성 가능성이나 일반적인 인터페이스 정리를 증명하지는 않는다.

대표 실행(`target/alu-display/decoder-recovery-20261115/`):

| 실행 | 결과 |
| --- | --- |
| `carried-inputs-cold` | 재합성60단계 중7단계. 이전 정체 출력seg4를 통과했지만 다음 cone에서 실패 |
| `carried-resume-wide` | 폭6/overlap1~3으로 재시도, 새 단계 없음 |
| `shared-box-local` | 24단계 중3단계,23블록 부분 배치 |
| `shared-spines-relaxed` | 24단계 중5단계,123블록. g59 성공, g99 실패 |
| `shared-continuation` | 포트 여유 조건 포함,3단계107블록. g59 실패 |
| `shared-ports-resume` | 실제 포트 중심 영역으로 수정 후에도 g59 실패 |
| `shared-fanin2` | 2입력 분해,2단계109블록에서 실패 |

위 블록 수는 부분 배치이며 완성 회로 크기가 아니다. 완성 NBT나 전이 검증 결과로 배포하지 않았다. `SHARED_RESUME`으로 남은 실험을 재개할 수 있다. 환경 설정은 코드와 각 report를 참고한다. 실패 로그·전체 신호 checkpoint처럼 큰 중간 JSON은 `target/`에만 두었다.

## 성공한 구조가 다른 점

이 decoder는 최종 출력이 공통 논리항들의 조합인 두 단계 표현으로 내려갈 수 있다. 실행기는 최종 NOR의 각 입력 함수를 primary literal의 conjunction인 **cube**로 표현 가능한지 검사한다.14개 고유 함수를 공유하며, cube의 보수인 OR clause를 첫 번째 배선 행렬로 만든다. 두 번째 행렬은 필요한 clause들만 모아 출력7개를 만든다.

- 물리 입력은4개다. 각 입력의 정방향/반전 배선8개를 공유한다.
- 첫 번째 층에서 입력 배선과 항 배선이 직교한다. 연결이 필요한 교차점에만 리피터·지지 블록·토치를 만든다.
- 두 번째 층에서 항 배선과 출력 배선이 직교한다. 필요한 교차점만 연결한다.
- 리피터는 매 칸에 넣지 않는다. 긴 dust 배선의 세기 복구와 교차점의 역류 방지에 사용한다.
- 기존 방식처럼 게이트를 하나 만들 때마다 모든 live 신호를 다음 끝까지 재배선하지 않는다. 덕분에 리피터가 약89% 줄고 정적 최장 경로가224→15틱으로 줄었다.

현재는 이4입력 decoder에 대한 실험 경로다. cube 조건과16개 입력 진리값을 모두 검사하며, 다른 회로를 몰래 같은 구조로 근사하지 않는다. 일반 ALU·순차 회로에 그대로 적용되는 범용 합성법이나 최적성 증명은 없다. 출력은 실제 관측 가능한 토치이며 표준 셀의 경계 driving 계약을 별도로 보장하는 것은 아니다.

## 검증과 재현

```sh
cargo run --release --example whole_decoder_matrix -- target/alu-display/decoder-matrix-new
```

새 디렉터리를 사용한다. 비교용 이전 checkpoint가 있으면 다음처럼 함께 측정한다.

```sh
MATRIX_COMPARE_CHECKPOINT=target/alu-display/whole-decoder-exact-cold/checkpoint.json \
  cargo run --release --example whole_decoder_matrix -- target/alu-display/decoder-matrix-compare-new
```

- 원래 RTL, 추출된 행렬, 독립 segment mask의16×7 출력 일치.
- 첫 번째 행렬14개 중간 항을16입력에서 simulator로 확인.
- NBT를 디스크에 저장하고 다시 읽은 월드에서16개 fresh 정적 입력 확인.
- 모든256개 ordered transition/512회 drive 및 torch burnout 부재 확인. drive 사이61idle cycles; 임의 주파수 입력 스트레스나 glitch-free 보장은 아니다.
- `cargo check --release --workspace --all-targets` 통과.
- 위 두 targeted release 회귀 통과.

검증 코드는 `examples/support/decoder_verify.rs`로 공유하며 기존 construct runner도 같은 검사를 사용한다. 새 `ExactLayout::to_rcell()`은 실험 배치의 재현 가능한 텍스트 내보내기를 제공한다. 사용자가 수정한 기존 latch/adder/XOR NBT는 건드리지 않았다.

# 기하 네트워크 하한: 받침 계수(G1)와 국소 간섭(G2 시작)

> 과거 실험의 환경변수 명령은 [설정 변환 도구](../tools/spec_search/README.md#실험-설정)로 JSON으로 옮긴 뒤 실행한다.
> 최신 프로필과 하한은 [Spec 탐색](spec_search.md)에서 확인할 수 있다.


2026-12-06 작성. `docs/fast_optimal_roadmap.md` 1.2절의 G1과 G2의 첫 단계다.
G0(`docs/class_network_projection.md`)의 사영 정리 위에 받침 블록 계수를 얹어 Lean으로 증명했다.
그리고 하한을 SAT 없이 계산하는 열거 평가기를 만들어 알려진 최적과 비교했다.
분류 기호는 기존 문서와 같다(**증명됨**, **논증**, **측정**, **가정**, **미검증**).

- Lean: `formal/RedstoneFormal/Domain/GeoSupport.lean`(G1), `formal/RedstoneFormal/Domain/GeoLocal.lean`(G2 국소 사실)
- 공리 가드: `formal/RedstoneFormal/Audit.lean` 끝의 두 절(11개, 표준 공리만). `sorry`, `native_decide` 없음
- 평가기: `src/transform/place_and_route/local_placer/spec_search/geo_bound.rs`(테스트 전용, SAT 없음)

## 0. 요약

| 무엇 | 결과 |
|---|---|
| 받침 계수 정리 `levers + cost + overload ≤ blocks` | **증명됨**(`phys_projects_supported`, `class_support_bound_sound`). G0의 두 Φ 가정(`DustUniform`, `WireRanked`)을 그대로 진다 |
| 새 물리 사실: 가루 받침 블록은 `h ⊆ d ⊆ s` | **증명됨**(`dust_on_strong`). G0에는 `d ⊆ s`만 있었다 |
| SAT 없는 네트워크 열거 평가기 | 끝까지 돈 모든 경우(20개)에서 받침 없는 값이 SAT 클래스 하한과 같다(**측정**) |
| 받침 계수로 오른 하한 | **모든 인스턴스에서 +0**(**측정**). XOR2 15, MUX 18, 반가산기 17, A 등급 전부 그대로(maj3는 한도 안에서 미결) |
| 계산 시간 | XOR2 기본 10.4 s, MUX 기본 22.8 s, 반가산기 기본 164 s. SAT(0.3–1.0 s)보다 10–500배 느리다. 1 s 목표 미달 |
| G2 시작: 국소 간섭 사실 | **증명됨** 6개(`GeoLocal.lean`). 비용 15 XOR 증인 하나를 손으로 없앤다(5절, **논증**) |
| G2: 간섭 제약 (8절) | **증명됨**(`GeoInterfere.lean`): 기여 가루 `h ⊆ x`, 블록 밑 토치의 받침 위에 가루 없음(`clash` 항). 반가산기 기본 17 → **18**, XOR2 15 그대로(남는 네트워크 36 → 4, 이 4개는 빡빡한 배치 검색으로 없음 → ≥ 16은 **측정 + 논증**) |
| G6: 일반 목록 여유 규칙 (15절) | **증명됨**(`GeoTight6.lean`). XOR2 예산 17 집합 173 → 167, XOR2는 17 그대로, **XNOR2 기본 15 → 16** |

결론은 **부정적**이다. 받침 블록은 최소 네트워크에서 이미 남는다. 최소 네트워크는 가루마다 맞는 클래스의
블록을 하나씩 갖고, 리피터는 아무 블록에나 설 수 있다. 그래서 받침 수요가 블록 노드 수를 넘지 않는다.
XOR2의 틈(15 → 20)은 받침이 아니라 **이웃 간섭**(가루가 옆 블록을 켬, 토치가 옆 가루를 켬)에서 온다.
5절의 손 분석이 그 예다. 이것을 하한으로 쓰려면 네트워크에 칸 사이 인접 정보를 넣어야 한다. 그것이 G2의 본 작업이다.

## 1. 정리 (G1)

### 1.1 네트워크 쪽 정의

| 정의 | 뜻 |
|---|---|
| `SuppFit N x y` | 블록 노드 `y = S s h`가 노드 `x`의 단위 하나를 위에 얹을 수 있다. `x = D d`이면 `d ⊆ s`이고 `h ⊆ d` |
| `demand net` | 가루 노드마다 단위 1개, 리피터 노드마다 `nodeCost`개(그 증인 칸 수) |
| `SupportPlan N net sup` | `demand`의 단위마다 맞는 블록 노드 하나(`Fits`), 모두 `net.nodes` 안 |
| `overload sup` | `sup.length - (dedupL sup).length`. 같은 블록 노드에 얹힌 단위 중 첫째를 뺀 수 |

`h ⊆ d`는 이번에 새로 쓴 물리 사실이다. 가루는 아래 블록이 강전원이면 레벨 15가 된다
(`drivesDust`의 아래쪽 경우). 그래서 강전원 마스크가 가루 클래스 안에 들어간다.
리피터는 아래 블록과 주고받는 것이 없으므로 아무 블록 노드에나 맞는다.

### 1.2 주 정리

```lean
theorem phys_projects_supported ... (G0과 같은 가정) :
    ClassNet (probOf ...) (proj ...) ∧
      ∃ sup, SupportPlan N (proj ...) sup ∧
        ls.length + cost (proj ...) + overload sup ≤ blocks w cells

theorem class_support_bound_sound ... {L : Nat}
    (hL : ∀ net sup, ClassNet P net → (순위 ∈ 1..cost) → SupportPlan N net sup →
      L ≤ P.inputs.length + cost net + overload sup) :
    L ≤ blocks w cells
```

증명(`proj_support_count`):

1. G0의 증인 칸(`wit`)은 서로 다르다. 블록 노드의 증인은 대표 칸 하나뿐이다.
2. 가루 노드의 대표 칸과 리피터 노드의 증인 칸은 모두 블록 위에 선다(`Support`). 그 아래 칸들은 서로 다른 블록 칸이다
   (`step_down_inj`).
3. 아래 칸 `b`의 노드 `sOf b`를 계획으로 쓴다. `SuppFit`은 `block_of_dust`(가루가 아래 블록을 켬)와 `dust_on_strong`에서 나온다.
4. 아래 칸 중 자기 노드의 대표 칸인 것은 노드마다 많아야 하나다. 나머지는 증인 목록에 없는 새 비공기 칸이다.
   그 수는 `overload sup` 이상이다(`length_filter_split`, `dedupL`로 센다).
5. 레버, 증인 칸, 새 칸을 이어 붙인 목록은 중복이 없고 모두 비공기다. 그래서 길이가 `blocks` 이하다.

`supportPlan_compress`는 G0의 순위 압축이 노드와 비용을 바꾸지 않으므로 계획도 그대로 남음을 보인다.

### 1.3 가정

G0과 같다. 물리 밖의 가정은 `DustUniform`과 `WireRanked` 두 개다(`docs/class_network_projection.md` 1.3절).
받침 계수 자체는 물리(`Support`, `Settled`)만 쓴다. 바닥 토치의 받침은 세지 않았다.
네트워크는 토치가 바닥에 붙었는지 벽에 붙었는지 모르기 때문이다(4절).

## 2. 평가기 (SAT 없음)

`geo_bound.rs`의 `geo_bound(p, Options { support, max_visits }, limit)`.

**탐색.** 목표 주도 분기 한정이다. 큐에 출력 의무를 넣고, 노드를 더할 때마다 그 노드의 의무를 큐 뒤에 넣는다.

| 노드 | 의무 (`ClassNet` 필드) | 분기 |
|---|---|---|
| 출력 `o` | `outputs` | `T o`, `D o`, `R o` 중 하나(있는 것 또는 새것) |
| `T t` | `torch` | 받침 `S (~t) h`, `h`는 `~t` 안의 어휘 합집합 |
| `S s h` | `under_wf`, `attach`, `strong`, `contrib` | 아래 토치(없음 또는 `t ⊆ h`) → 아직 안 붙은 레버마다 여기 붙일지 → `h`의 남은 경우를 가장 낮은 비트부터 리피터(`repIn`)로 덮기 → `s \ h`를 가장 낮은 비트부터 가루로 덮기 |
| `D d` | `dust` | 기본: 첫 켜진 경우의 원천 하나(레버, `T d`, `R d`(`repDust`), `S s d`). 병합: 켜진 경우마다 `d` 안의 원천 |
| `R r` | `rep` | 원천(레버, `S r h`, `D r`, `T r`) |

큐가 비면 닫는 단계로 간다. 아직 안 붙은 레버는 새 블록 노드에 붙인다(있는 블록은 이미 거절했다).
맞는 받침이 없는 가루에는 새 블록 노드를 더한다. 순위 조건은 "앞선다" 간선의 그래프로 두고, 간선을 더할 때 순환을 검사한다.
잎의 값은 `levers + cost + overload`이고, 최소 overload는 가루→블록 최대 매칭으로 구한다.
리피터 단위는 모든 블록에 맞으므로 `units - min(가루 매칭 + 리피터 단위, 블록 수)`이다.

**가지치기.** 반복 심화(예산 k를 올려 처음 잎이 나오는 k가 최소)와 두 하한을 쓴다.

- 대기 중인 토치들이 아직 없는 받침 클래스를 필요로 하면, 서로 다른 클래스마다 새 블록 노드 하나가 든다.
- 토치 클래스 최소 개수(`min_torch_classes`): 순서대로 각 토치의 보수가 레버와 앞선 토치의 OR이고 출력이 그 OR인
  가장 작은 어휘 토치 집합이다. 네트워크의 모든 클래스는 이런 OR이므로 토치 노드는 그만큼 있어야 하고, 토치마다 받침 클래스가
  다르므로 블록 노드도 그만큼 있어야 한다. 후보가 20개를 넘으면 0을 쓴다(잘라서 생기는 거짓 하한을 피함).

**완전성(논증).** 잎마다 값이 같거나 작은 "필요한 노드만 남은" 네트워크가 있다.

- 의무가 고르지 않은 노드는 지워도 값이 늘지 않는다. 토치·가루·리피터를 지우면 비용과 수요만 준다.
- 블록 노드를 지우면 비용이 1 줄고 overload는 많아야 1 는다. 그 위의 리피터 단위는 다른 블록으로 옮긴다.
  가루 받침은 의무가 고른 노드라서 지워지지 않는다.
- 탐색은 의무마다 가능한 모든 충족 노드(있는 것과 새것)를 고른다. 레버 부착은 블록을 처리할 때마다 "붙임/안 붙임"으로 나눈다.
  가장 낮은 비트부터 덮는 방식은 실제 네트워크의 원천 집합의 부분집합을 고른다. 그래서 값이 커지지 않는다.

이 논증은 Lean 정리가 아니다. 대신 받침 없는 값을 SAT 클래스 하한(`class_bound.rs`)과 맞춰 본다(3절, 단위 테스트
`enumeration_matches_sat_class_bound_small`). `ClassNet`이 Rust 인코딩보다 넓은 곳(D2: `h`가 합집합이 아니어도 됨)은
평가기가 합집합만 쓰므로 Rust 쪽과 같다. `strong` 절이 `h`의 경우마다 `h` 안의 원천을 요구하므로 `h`는 원천 클래스의
합집합이어야 한다. 그래서 손실이 없다.

**Aeneas 대비.** `Vec`과 비트마스크만 쓰고 `HashMap`은 없다. 다만 `&mut dyn FnMut` 연속과 재귀, `std::env` 추적이 있어서
지금 모양으로는 옮길 수 없다. 옮기려면 연속을 열거형으로 바꾸고 추적을 떼어 내야 한다(S1과 조율).

## 3. 측정

명령: `cargo test --release --no-default-features --lib geo_bound::tests::geo_bound_values -- --ignored --nocapture`
(SAT 비교는 별도 `exact::geo_compare::geo_bound_values_with_sat`에서만 실행한다. `GEO_MAX_VISITS`로 방문 한도). 단일 스레드. 반가산기 기본과 MUX 병합은 한도 없이 다시 돌렸다(`GEO_ONLY`, `GEO_MERGED`). 측정 중 load average는 9–21이었다
(다른 세션의 L0 작업). "한도"는 3천만 방문에서 멈춘 것이고, 그때까지 빈 것으로 확인한 예산 + 1이 하한이다.

| 인스턴스 | 모드 | SAT 클래스 하한 (시간) | 열거, 받침 없음 (시간) | 열거, 받침 계수 (시간) | 알려진 최적 |
|---|---|---|---|---|---|
| NOT | 기본/병합 | 3 / 3 | 3 / 3 (<1 ms) | 3 / 3 | 3 |
| NOR2 | 기본/병합 | 4 / 4 | 4 / 4 (<1 ms) | 4 / 4 | 4 |
| OR2 | 기본/병합 | 4 / 4 | 4 / 4 (<1 ms) | 4 / 4 | 4 |
| AND2 | 기본/병합 | 9 / 9 | 9 / 9 (<1 ms) | 9 / 9 | 9 / 9 |
| NAND2 | 기본/병합 | 9 / 8 | 9 / 8 (2 ms) | 9 / 8 | 9 / 8 |
| XOR2 | 기본 | 15 (0.79 s) | 15 (10.4 s) | **15** (10.4 s) | **20** (2x6x4) |
| XOR2 | 병합 | 14 (0.65 s) | 14 (35.2 s) | **14** (34.9 s) | ≤ 17 |
| XNOR2 | 기본 | 15 (0.78 s) | 15 (1.2 s) | 15 (2.7 s) | |
| XNOR2 | 병합 | 15 (1.01 s) | 15 (6.7 s) | 15 (6.8 s) | |
| 반가산기 | 기본 | 17 (0.62 s) | 17 (163 s) | **17** (164 s) | [18, 37] (3x6x4) |
| 반가산기 | 병합 | 15 (0.33 s) | 15 (19.0 s) | ≥ 15 (한도) | |
| MUX | 기본 | 18 (0.64 s) | 18 (22.8 s) | **18** (22.8 s) | **18** (3x6x4) |
| MUX | 병합 | 17 (0.49 s) | 17 (169 s) | 17 (172 s) | |
| AND3 | 기본/병합 | 13 / 12 | 13 / 12 (11 ms / 2 ms) | 13 / 12 | |
| maj3 | 기본 | 22 (0.81 s) | ≥ 20 (한도, 46 s) | ≥ 20 (한도) | |

읽는 법:

- **평가기 검증.** 끝까지 돈 20개 (인스턴스, 모드)에서 받침 없는 열거값이 SAT 값과 같다. 열거가 빠뜨린 네트워크가 있었다면
  열거값이 더 컸을 것이다. 평가기의 완전성 논증에 대한 측정 근거다(증명은 아니다).
- **받침 계수는 +0.** 받침 계수를 켠 값이 끝난 모든 경우에서 받침 없는 값과 같다.
- **시간.** 열거는 SAT보다 10–500배 느리다(3입력은 8경우라 어휘와 강전원 후보가 많다). 예산마다 방문 수가 약 4배씩 는다(XOR 기본: 예산 13 0.36 M, 14 2.2 M, 15 5.6 M,
  토치 하한을 쓴 뒤). 1 s 목표에는 못 미친다.

## 4. 왜 받침이 하한을 올리지 못하나 (논증 + 측정)

XOR2 기본 Φ의 비용 15 증인(평가기 출력, 클래스는 경우 비트 마스크: `a = 0xa`, `b = 0xc`):

```
레버 a, b
T(0x5)=~a   T(0x3)=~b   T(0x2)=a&~b   T(0x4)=~a&b
S(0xa,0xa) 레버 a 블록 = ~a의 받침     S(0xc,0xc) 레버 b 블록 = ~b의 받침
S(0xd,0x5) = b|~a, 아래 토치 ~a, a&~b의 받침
S(0xb,0x3) = a|~b, 아래 토치 ~b, ~a&b의 받침
S(0x6,0x6) XOR 블록(아래 토치 a&~b, 리피터 ~a&b가 마주 봄)
D(0xa), D(0xc), D(0x6) 출력 가루, R(0x4)
```

받침 수요는 가루 3개와 리피터 1개다. 블록 노드는 5개다. 가루 a는 `S(a,a)` 위, 가루 b는 `S(b,b)` 위, 출력 가루는 XOR 블록 위에
설 수 있다(`h ⊆ d ⊆ s` 성립). 리피터는 남은 두 블록 중 아무 데나 선다. 그래서 overload는 0이다.

다른 인스턴스도 같은 모양이다. 최소 네트워크는 블록 노드(토치마다 받침, 레버마다 블록, 합치는 블록)가 가루·리피터 수 이상이다.
가루는 대개 자기 원천 블록(같은 클래스) 위에 선다. 받침이 모자라려면 가루·리피터가 블록 노드보다 많아야 하는데, 최소 비용 네트워크는
그런 모양을 피한다. 바닥 토치의 받침을 세면 달라질 수 있지만, 네트워크는 벽 토치를 고를 수 있으므로 강제되지 않는다.

## 5. G2 시작: 국소 간섭

### 5.1 증명한 국소 사실 (`GeoLocal.lean`, Φ 가정 없음)

| 정리 | 내용 | 클래스로 옮기면 |
|---|---|---|
| `dust_lit_of_strong_adj` | 여섯 방향 어디든 강전원 블록 옆 가루는 켜진다 | 이웃 블록의 `h ⊆ d` |
| `dust_lit_of_switch_adj` | 켜진 레버 옆 가루는 켜진다 | 이웃 레버 `i ⊆ d` |
| `dust_lit_of_torch_adj` | 켜진 토치 옆 가루는 켜진다(토치가 그 가루 쪽에 붙은 경우 제외) | 이웃 토치 `t ⊆ d` |
| `cross_points` | 연결이 없는 가루는 네 방향을 모두 가리킨다(십자) | |
| `cross_dust_powers` | 켜진 십자 가루는 옆의 모든 블록을 켠다 | 옆 블록마다 `d ⊆ s` |
| `wall_torch_dust_window` | 벽 토치가 블록 `z`에 붙고 블록 `y` 밑에 있으며 가루가 `z` 위에 있으면, 가루는 `y` 옆이다. 가루가 십자면 켜질 때마다 `y`를 켠다 | `d ⊆ s_y` |

### 5.2 비용 15 XOR 증인을 없애는 창 (논증)

4절 증인에서 가루 a(`0xa`)에 맞는 받침은 `S(a,a)`뿐이다(`S(b,3)`은 `h=~b ⊄ a`, 나머지는 `a ⊄ s`).
토치 `~a`도 받침이 `S(a,a)`뿐이다. 예산 15에서는 노드마다 칸이 하나뿐이다(overload 0, 여분 칸 없음).
그래서 같은 칸 `z`가 가루 a를 위에, 토치 `~a`를 옆에 둔다(위는 가루가 차지하므로 벽 토치).
토치 `~a`는 `S(d,5)` 밑에 있어야 한다(`h ⊇ ~a`인 블록이 그것뿐). `wall_torch_dust_window`에 따라 가루 a는 `S(d,5)`의 칸 `y` 옆이다.

- 가루 a가 십자면 `a ⊆ 0xd`여야 한다. 그러나 경우 1(`a & ~b`)이 `0xd`에 없다. 모순.
- 십자가 아니면 가루 a 옆에 붙는 칸(가루, 토치, 레버, 축이 맞는 리피터, 계단 가루)이 있다. 세어진 칸 중에는 후보가 없다.
  - 다른 클래스의 가루는 `DustUniform`에 걸린다.
  - 토치 `~a`, `~b`, `~a&b`는 `t ⊄ a`라서 `dust_lit_of_torch_adj`에 걸린다.
  - `a&~b` 토치는 XOR 블록 밑에 있고 `S(d,5)`에 붙어야 하는데, 그 위치는 가루 a와 이웃할 수 없다(좌표 계산).
  - 레버 a는 `z`에 붙어 있어 가루(`z` 위)와 이웃하지 않는다. 레버 b는 `b ⊄ a`다.
  - 리피터 `~a&b`는 가루 쪽을 보면 가루를 켜고(`⊄ a`), 등을 대면 가루를 읽어 클래스가 a가 된다.

그러므로 이 네트워크는 칸이 하나 더 필요하다(≥ 16). 단, 비용 15 네트워크는 이것 하나가 아니다(5.3절).
하한을 16으로 올리려면 같은 종류의 논증이 모두를 없애야 한다.

### 5.3 없애야 할 네트워크 수 (측정)

`geo_node_sets`(받침 계획 포함)는 XOR2 기본 Φ 예산 15에서 서로 다른 노드 집합 **36개**를 낸다(16.8 s, 1,372만 방문).
간선 선택까지 다르게 치면 네트워크는 더 많다.

| 공통 | 모두 토치 4개(`~a`, `~b`, `a&~b`, `~a&b`), 블록 노드 5개, 선 4개 |
|---|---|
| 선 구성 (가루, 리피터) | (0, 4) 2개, (1, 3) 10개, (2, 2) 16개, (3, 1) 8개 |
| 가루 a(`0xa`)가 있는 것 | 24개 |

추상 구조는 하나이고, 네 선을 가루로 하느냐 리피터로 하느냐와 강전원 마스크만 다르다. N3·N4 문서가 "이 큐브들은 추상 구조가 거의 같고
기하에서만 어렵다"고 한 것과 맞는다. 5.2절의 창은 가루 a가 `S(a,a)` 위에 서는 경우를 없앤다. 리피터로 a를 옮기는 경우에는
리피터의 앞·뒤 칸과 토치 위치의 다른 창 논증이 필요하다. 36개 모두를 칸 수준 규칙으로 없애면 XOR2 기본 하한이 16이 된다.

### 5.4 다음 단계 (G2 본 작업)

1. **칸 수준 추상.** 노드마다 칸이 하나인 경우(예산이 빠듯할 때 대부분)는 "노드 = 칸"으로 보고, 받침·부착·아래 토치를
   칸 사이 인접 관계로 둔다. 그러면 5.2절의 논증이 유한 검사가 된다. 각 검사 규칙은 `GeoLocal.lean`의 사실로 정당화한다.
2. **창 정리의 `decide`.** "십자가 아니려면 붙는 이웃이 있어야 한다" 같은 사실을 3x3x2 창에서 커널 `decide`로 전수 확인한다.
3. **평가기 속도.** 반복 심화의 예산별 방문이 4배씩 는다. 네트워크 하한(토치·받침 외에 "레버당 블록", "출력 원천")을
   더 넣고, 같은 노드 집합을 두 번 펼치지 않도록 정규 순서를 둔다.
4. **상자 사실.** 폭 2 상자(2x6x4)에서는 블록 하나의 옆면이 많아야 셋이다. 5.2절의 "옆 칸" 논증과 합치면 더 많은 네트워크가 걸릴 수 있다(**미검증**).

## 6. 신뢰 기반

| 고리 | 상태 |
|---|---|
| S0 물리 → 받침 계획이 있는 네트워크, `levers + cost + overload ≤ blocks` | **증명됨**, Φ 가정 두 개(G0과 같음) |
| "모든 네트워크와 계획에서 값 ≥ L" | 평가기 열거(**논증** + SAT 대조 **측정**). Lean 검사기 없음 |
| 국소 간섭 사실 | **증명됨**, 하한 계산에는 아직 안 씀 |
| 5.2절 창 논증 | **논증**(Lean 미연결) |

## 7. 재현

```bash
cd formal && ~/.elan/bin/lake build
```

```bash
cd formal && ~/.elan/bin/lake exe site-export
```

```bash
cargo test --release --features sat --lib exact::geo_compare::enumeration_matches_sat_class_bound_small
```

```bash
GEO_MAX_VISITS=30000000 cargo test --release --features sat --lib exact::geo_compare::geo_bound_values_with_sat -- --ignored --nocapture
```

```bash
GEO_ONLY=xor2 GEO_BUDGET=15 cargo test --release --no-default-features --lib geo_bound::tests::geo_node_sets -- --ignored --nocapture
```

`GEO_ONLY=이름,이름`, `GEO_MERGED=0|1`, `GEO_TRACE=1`(예산별 방문 수)도 받는다. CPU 잠금이 필요한 측정은 없다(단일 스레드).

## 8. G2: 간섭을 네트워크 제약으로 (`GeoInterfere.lean`)

2026-12-06 추가. 5절의 국소 사실 중 **노드 사이 인접이 네트워크 간선만으로 확정되는 것**만 골라
네트워크 수준 제약으로 올렸다. 칸 좌표를 몰라도 성립하므로 Lean 정리로 끝까지 합쳐진다.
분류 기호는 앞 절과 같다.

### 8.1 두 제약

| 이름 | 물리 사실 (S0, Φ 가정 없음) | 네트워크 제약 | 효과 |
|---|---|---|---|
| 기여 가루 간섭 `ContribStrong` | 블록을 약전원으로 켜는 가루는 그 블록 위에 있거나 그 블록을 가리킨다. 둘 다 이웃이다(`feeds_dust_solid_adj`). 강전원 블록 옆 가루는 켜진다(`dust_lit_of_strong_adj`) | `ClassNet.contrib`의 가루 `D x`(블록 `S s h`의 약한 경우를 덮음)에 `x ⊆ s`뿐 아니라 **`h ⊆ x`** | 다른 가루 노드가 강제된다. 예산 안에 없으면 네트워크가 죽는다 |
| 토치 받침 간섭 `clash` | 블록 밑에 선 토치(켜짐)는 그 블록을 강전원으로 켠다. 토치가 블록 `z` 벽에 붙고 `z` 위에 가루가 있으면, 가루는 그 블록 옆이라 켜지고, 그러면 `z`가 켜져 토치가 꺼진다. 바닥 토치는 `z`의 윗면을 차지한다(`torch_under_not_dust_top`) | 블록 밑에 선 토치 노드마다 보수 클래스의 받침 블록 노드를 고른다(`TorchPlan`). 받침 계획에서 **가루 단위만** 받는 블록 노드가 그런 받침이기도 하면 칸이 하나 더 든다 | 비용 항 `clash`가 더해진다 |

**정리.**

```lean
theorem class_interference_bound_sound ... (G0과 같은 가정, DustUniform·WireRanked 포함) {L}
    (hL : ∀ net sup ts, ClassNet P net → ContribStrong P net → (순위 ∈ 1..cost) →
      SupportPlan N net sup → TorchPlan N net ts →
      L ≤ P.inputs.length + cost net + overload sup + clash net sup ts) :
    L ≤ blocks w cells

theorem phi_interference_bound_default ... (기본 Φ, 추가 가정 없음) : L ≤ blocks w cells
```

`phys_projects_interference`가 핵심이다. 사영 네트워크는 `ContribStrong`을 만족하고(`proj_contribStrong`),
G1의 표준 받침 계획 `supOf`와 물리 토치 계획 `tsOf`(블록 밑 토치 칸 하나의 받침 노드)로
`levers + cost + overload + clash ≤ blocks`이다.

**`clash` 계수의 증명(`proj_support_extra`, `clashCell_spec`).** G1의 계수를 "추가 칸 목록 `Z`"로 일반화했다.
`Z`의 칸이 고체이고, 표준 받침 칸(가루·리피터 증인 아래 칸)이 아니며, 노드가 서로 다르고 계획에 쓰인 노드이면
`levers + cost + overload + |Z| ≤ blocks`이다. `Z`에서 대표 칸이 아닌 것은 새 칸이고, 대표 칸인 것은 그 노드의
받침 칸이 모두 대표가 아니라는 뜻이라 G1의 `E`가 그만큼 크다. `clash` 노드마다 고른 토치의 받침 칸이 이 조건을
만족한다. 받침 칸이 리피터 증인 아래면 계획에 그 노드의 리피터 단위가 있어 `clash`의 조건에 어긋나고,
가루 증인 아래면 `torch_under_not_dust_top`에 어긋난다.

공리 가드 12개(`Audit.lean` 끝 절), 표준 공리만. `sorry`, `native_decide` 없음.
`decide`는 쓰지 않았다. 두 사실 모두 좌표 계산 한 줄(`wall_up_back`)과 정착 조건으로 끝난다.

### 8.2 평가기

`geo_bound.rs`의 `Options`에 두 플래그를 더했다(순수 함수, `Vec`과 비트마스크만).

- `interference`: `block_contrib`의 가루 후보를 `h ⊆ d`로 거른다.
- `torch_support`: 잎의 값을 `overload_torch`로 센다. 가루 단위와 (블록 밑) 토치 받침을 블록 노드에 놓는 모든 경우를
  다 본다. 노드 `Y`의 칸 수는 가루 `dU`, 리피터 `rU`, 토치 받침이 있으면 `dU + max(rU, 1)`, 없으면 `max(1, dU + rU)`이다.
  리피터 단위는 빈 윗면부터 채운다. 이 최소는 Lean의 `overload sup + clash net sup ts`의 최소와 같다(**논증**:
  노드별로 두 식이 같고 평가기는 모든 배정을 본다).

새 단위 테스트 `interference_bound_within_known_optima_small`은 A 등급 5개 인스턴스(기본·병합)에서
모든 항을 켠 값이 알려진 최적을 넘지 않음을 확인한다(건전성 점검).

### 8.3 측정

명령: `GEO_CONFIGS=parts GEO_MAX_VISITS=30000000 cargo test --release --no-default-features --lib geo_bound::tests::geo_bound_values -- --ignored --nocapture`
(단일 스레드, CPU 잠금 안). "기여"는 `interference`만, "토치"는 `torch_support`만, "둘 다"는 모두 켠 것이다(셋 다 받침 계수 포함).

| 인스턴스 | 모드 | G1 (받침만, 3절) | 기여만 | 토치만 | 둘 다 (시간) | 알려진 최적 |
|---|---|---|---|---|---|---|
| NOT / NOR2 / OR2 | 기본·병합 | 3 / 4 / 4 | 같음 | 같음 | 3 / 4 / 4 (<1 ms) | 3 / 4 / 4 |
| AND2 | 기본 / 병합 | 9 / 9 | 9 / 9 | 9 / 9 | 9 / 9 (<1 ms) | 9 / 9 |
| NAND2 | 기본 / 병합 | 9 / 8 | 9 / 8 | 9 / 8 | 9 / 8 (2 ms) | 9 / 8 |
| AND3 | 기본 / 병합 | 13 / 12 | 13 / 12 | 13 / 12 | 13 / 12 (16 ms / 2 ms) | |
| XOR2 2x6x4 | 기본 | 15 (10.4 s) | 15 (3.6 s) | 15 (10.8 s) | **15 (3.6 s)** | 20 |
| XOR2 | 병합 | 14 (34.9 s) | 14 (22.3 s) | 14 (34.1 s) | 14 (22.3 s) | ≤ 17 |
| XNOR2 | 기본 / 병합 | 15 / 15 (2.7 s / 6.8 s) | 15 / 15 | 15 / 15 | 15 / 15 (0.69 s / 3.9 s) | |
| MUX 3x6x4 | 기본 | 18 (22.8 s) | 18 (6.2 s) | 18 (22.2 s) | **18 (6.2 s)** | **18** |
| MUX | 병합 | 17 (172 s) | ≥ 16 (한도) | ≥ 16 (한도) | ≥ 16 (한도, 35 s) | |
| 반가산기 3x6x4 | 기본 | 17 (164 s) | ≥ 17 (한도) | ≥ 16 (한도) | **18 (207 s, 한도 없이)** | [18, 37] |
| 반가산기 | 병합 | ≥ 15 (한도) | ≥ 15 (한도) | ≥ 15 (한도) | ≥ 15 (한도) | |
| maj3 | 기본 | ≥ 20 (한도) | ≥ 21 (한도) | ≥ 20 (한도) | ≥ 21 (한도, 52 s) | |

"한도"는 3천만 방문에서 멈춘 값이다(그때까지 빈 예산 + 1). 반가산기 기본 "둘 다"만 한도 없이 다시 돌렸다
(1억 6천만 방문). 측정 중 다른 세션이 CPU를 썼다.

읽는 법:

- **건전성.** A 등급(NOT, NOR2, OR2, AND2, NAND2 기본·병합)에서 값이 알려진 최적과 같고 넘지 않는다.
- **반가산기 기본 17 → 18.** 알려진 구간 [18, 37]의 하한과 같아졌다. 이 하한은 이제 Lean 정리
  (`phi_interference_bound_default`) + 평가기 열거(**논증**)로 선다. 상한 37과의 틈은 그대로다.
- **나머지는 값이 그대로, 시간은 줄었다.** 기여 제약이 가지를 잘라 XOR2 기본 10.4 s → 3.6 s, MUX 기본 22.8 s → 6.2 s,
  XNOR2 기본 2.7 s → 0.69 s가 됐다. 1 s 목표에는 XNOR만 들어온다. MUX는 하한 18 = 최적 18을 6.2 s에 낸다.
- **XOR2에서 남는 네트워크.** `geo_node_sets`(예산 15): G1 36개, 기여만 16개(5.6 s), 토치만 4개(16.9 s), 둘 다 4개(9.4 s).

### 8.4 XOR2 기본 Φ: 남는 4개와 이유

```
공통: T(0x2) T(0x3) T(0x4) T(0x5) S(0x6,0x6) S(0xa,0xa) S(0xb,0xb) S(0xc,0xc) S(0xd,0xd) R(0xa) R(0xc)
+ {R(0x4) 또는 R(0x2)} + {D(0x6) 또는 R(0x6)}
```

- 죽은 32개: 가루 a(`0xa`) 또는 가루 b(`0xc`)가 있는 네트워크다. 그 가루가 설 수 있는 블록(`h ⊆ d ⊆ s`)은
  클래스 a(또는 b)의 블록뿐이고, 그 블록 노드는 블록 밑 토치 ~a(~b)의 유일한 받침이기도 하다. 그래서 `clash`가 1 붙는다
  (5.2절의 창 논증이 이것의 일반형이다). 토치 제약만으로 32개가 모두 죽는다. 기여 제약은 따로 20개
  (`S(0xd,0x5)`·`S(0xb,0x3)`이 있는 것: 약한 경우 3을 `h ⊆ x ⊆ s`인 가루로 덮으려면 `D(0xd)`/`D(0xb)`가 필요)를 죽인다.
- 남은 4개는 **선이 모두 리피터**(출력 가루 `D(0x6)`만 예외, 그 받침 `S(6,6)`은 어떤 토치의 받침도 아니다)라서
  두 제약 모두 걸리지 않는다. 기여 가루가 없고, 토치 받침 위에 가루가 없다. 강전원 블록은 모두 강전원만으로 켜진다.
- 이 4개는 **국소 간섭이 아니라 전역 거리**로 죽는다(**측정**). 예산 15의 배치는 빡빡하다
  (`blocks = levers + cost + overload`이면 모든 비공기 칸이 레버이거나 노드마다 하나뿐인 증인 칸이다).
  `tools/geo_bound/xor_tight.py`가 노드마다 칸 하나를 두고 강제 간선(토치 ~a는 `S(a,a)`에 붙고 `S(d,d)` 밑,
  ~b는 `S(c,c)`에 붙고 `S(b,b)` 밑, a&~b는 `S(d,d)`에, ~a&b는 `S(b,b)`에, XOR 블록은 토치 하나 밑 + 리피터 하나,
  `R(a)`·`R(c)`는 레버 또는 레버 블록을 읽음)을 16가지 간선 변형 모두에서 놓아 본다. **어떤 변형도 인접 조건을
  만족하는 배치가 하나도 없다**(물리 검사까지 가지 않음). `R(a)` 또는 `R(c)`가 읽어야 할 레버가 사슬
  `S(a,a) → ~a → S(d,d) → a&~b → XOR 블록 → ~a&b → S(b,b)`의 반대쪽 끝에서 너무 멀다.
  이 사실과 평가기 완전성 논증을 합치면 **XOR2 기본 Φ ≥ 16**이다(**측정 + 논증**, Lean 아님).
  검색 엔진 점검: 레버 인접 조건만 풀면 배치 75만 개가 나오고 S0 검사에서 모두 떨어진다.
- 그 이상(16 → 20)은 여유 칸이 생겨 "노드 = 칸"이 깨진다. 여유 칸 하나를 아무 종류로 허용하는 빡빡함 논증,
  또는 상자(2x6x4, 높이 4) 사실이 필요하다. 이번에는 하지 않았다.

### 8.5 신뢰 기반 (갱신)

| 고리 | 상태 |
|---|---|
| S0 물리 → `ContribStrong`, 받침·토치 계획, `levers + cost + overload + clash ≤ blocks` | **증명됨** (Φ 가정 두 개, 기본 Φ 판은 가정 없음) |
| "모든 네트워크와 계획에서 값 ≥ L" | 평가기 열거(**논증** + A 등급 점검 **측정**) |
| XOR2 남은 4개의 빡빡한 배치 없음 | `xor_tight.py` (**측정**, 손으로 짠 간선 변형 목록은 **논증**) |

### 8.6 재현

```bash
GEO_CONFIGS=parts GEO_MAX_VISITS=30000000 cargo test --release --no-default-features --lib geo_bound::tests::geo_bound_values -- --ignored --nocapture
```

```bash
GEO_INTERFERE=1 GEO_ONLY=xor2 GEO_BUDGET=15 cargo test --release --no-default-features --lib geo_bound::tests::geo_node_sets -- --ignored --nocapture
```

```bash
python3 tools/geo_bound/xor_tight.py
```

## 9. G3: 빡빡한 배치와 XOR2 생존 네트워크 (`GeoTight.lean`)

2026-12-06 추가. 8.4절의 "남은 4개는 노드마다 칸 하나인 배치가 없다"(측정)를 Lean 정리로 바꿨다.
그 위에 평가기 플래그를 얹어 **XOR2 기본 Φ 2x6x4 ≥ 16**을 얻었다(Lean 정리 + 평가기 열거 **논증**, 앞 절들과 같은 신뢰 기반).
여유 칸(slack) 쪽은 측정과 부분 결과만 있다. 분류 기호는 앞 절과 같다.

### 9.1 정리

| 정리 | 내용 | 상태 |
|---|---|---|
| `extra_cells` | 레버, 노드마다 고른 칸 하나, 그 밖의 비공기 칸 목록 `E`(죽은 칸, 노드의 둘째 칸, 여분 받침)는 서로 다르다: `levers + nodes + |E| ≤ blocks`. `extra_cell`은 `|E| = 1`, `nodes_count`는 `E = []` | **증명됨**(Φ 가정 없음) |
| `tight_unique` | `blocks ≤ levers + nodes`이면 노드마다 칸이 정확히 하나이고, 비공기 칸은 레버 아니면 노드 칸이다 | **증명됨** |
| `strong_src`, `rep_back` | 강전원 블록에는 그 경우에 켜진 원천(아래 토치, 마주 보는 리피터, 붙은 레버)이 있고 그 클래스는 강전원 마스크 안이다. 살아 있는 리피터의 뒷칸은 공기가 아니고, 리피터면 같은 방향이며, 클래스가 같다 | **증명됨**(S0) |
| `xor_forced`, `xor_final` | 정수 좌표 위의 순수 산술 보조정리(아래 9.2) | **증명됨**(`omega`) |
| `xor_tight_false` | 레버 a(`0xa`), b(`0xc`), 노드가 `xorNodes`(네 생존 네트워크 노드의 합집합 15개) 안, `S(0xd,0xd)`와 `S(0xb,0xb)`가 있고 노드마다 칸이 하나인 S0 배치는 없다 | **증명됨** |
| `xor2_survivor_bound` / `phi_xor2_survivor_bound` | 위 조건(칸 하나 조건 대신 사영 노드 조건)이면 `levers + nodes + 1 ≤ blocks`. 생존 네트워크(노드 13개)는 16칸 이상. Φ 판은 기본 Φ 해에 바로 적용 | **증명됨** |

공리 가드 11개(`Audit.lean` 끝 절), 표준 공리만. `sorry`, `native_decide`, `decide`로 큰 검사를 한 곳 없음
(`decide`는 4비트 마스크 비교에만 쓴다).

### 9.2 왜 4개가 죽나 (증명의 줄거리)

모든 생존 네트워크에서 다음이 S0과 노드 클래스 비트만으로 나온다(`xor_tight_false`).

1. `S(d,d)`는 경우 0에 강전원이다. 경우 0에 켜진 원천은 토치뿐이고(리피터·레버 클래스에 비트 0이 없다), `T(3)`이면 경우 1도 켜서
   마스크 `0xd`를 깬다. 그래서 `S(d,d)` 밑은 `T(5)=~a`이고, 그 토치가 붙은 블록은 클래스 `0xa`, 곧 `S(a,a)`다. 같은 이유로
   `S(b,b)` 밑은 `T(3)=~b`, 그 받침은 `S(c,c)`다.
2. 경우 3(`a=b=1`)에서 `S(a,a)`와 `S(b,b)`의 원천은 레버 a 또는 `R(a)`뿐이고, `S(c,c)`와 `S(d,d)`는 레버 b 또는 `R(c)`뿐이다.
   레버는 한 블록에만 붙고 `R(a)` 칸은 하나라서(빡빡함) 레버 a가 둘 중 하나를, `R(a)`가 다른 하나를 맡는다(`pair`).
3. `R(a)`의 뒷칸은 클래스 a의 칸, 곧 레버 a 또는 `S(a,a)`다(`back`).
4. **높이.** 토치 밑 블록은 토치 받침보다 1–2칸 위, 리피터의 앞·뒤는 같은 높이, 레버는 블록과 같은 높이이거나 1칸 위다.
   네 경우(레버 a가 `S(a,a)`/`S(b,b)`, 레버 b가 `S(c,c)`/`S(d,d)`) 중 셋은 높이 부등식만으로 모순이다. 남는 경우는
   레버가 `S(a,a)`, `S(c,c)` **위**에 서고, 리피터가 그 레버를 읽어 `S(b,b)`, `S(d,d)`를 밀고, 두 토치가 벽 토치인 배치뿐이다
   (`xor_forced`).
5. **리피터 받침.** 두 리피터 밑 칸은 블록이어야 하고(`Support`), 빡빡하면 그것은 다섯 블록 노드의 칸이다. `S(b,b)`, `S(d,d)`는 높이가,
   `S(a,a)`는 방향이 안 맞는다. `S(c,c)`(또는 대칭으로 `S(a,a)`)이면 다른 리피터가 레버 칸에 놓이고, 둘 다 `S(6,6)`이면 두 수평 단위
   벡터의 합이 단위 벡터여야 한다. 모두 모순이다(`xor_final`, 하나의 `omega`).

손으로 짠 간선 변형 목록(8.4절)은 필요 없다. 간선은 모두 물리에서 유도된다. 정리는 상자 크기를 쓰지 않는다(모든 상자에서 성립).

### 9.3 평가기 플래그 `xor_tight`

`Options.xor_tight`: XOR2 인스턴스(레버 `{0xa, 0xc}`)에서 잎의 노드가 `XOR_NODES` 안이고 `S(0xd,0xd)`, `S(0xb,0xb)`를 가지면
값을 `max(값, levers + nodes + 1)`로 올린다. 순수 함수 하나(`xor_survivor`)이고 `Vec` 비교만 쓴다.

건전성(**논증**): 평가기 완전성 논증은 실제 사영 네트워크 `R`마다 노드가 `R`의 부분집합인 방문 잎 `L`이 있다고 한다.
`R = L`이면 `xor2_survivor_bound`가, `R ⊋ L`이면 `nodes_count`(`blocks ≥ levers + |R| ≥ levers + |L| + 1`)가 같은 값을 준다.

| 인스턴스 (기본 Φ) | G2 (8.3절) | G2 + `xor_tight` (시간) | 알려진 최적 |
|---|---|---|---|
| NOT / NOR2 / OR2 / AND2 / NAND2 | 3 / 4 / 4 / 9 / 9 | 같음 (<2 ms) | 같음 |
| **XOR2 2x6x4** | 15 | **16** (16.6 s, 1,307만 방문) | 20 |
| XOR2 병합 | 14 | 14 (22.5 s) | ≤ 17 |
| XNOR2 | 15 | 15 (0.69 s) | |
| MUX 3x6x4 | 18 | 18 (6.2 s) | 18 |
| 반가산기 3x6x4 | 18 | 18 (항이 걸리지 않음: 출력 `0x8`이 `XOR_NODES` 밖) | [18, 37] |

명령: `GEO_CONFIGS=t GEO_MERGED=0 GEO_MAX_VISITS=30000000 cargo test --release --no-default-features --lib geo_bound::tests::geo_bound_values -- --ignored --nocapture`
(단일 스레드, CPU 잠금 안). A 등급은 알려진 최적을 넘지 않는다(`interference_bound_within_known_optima_small`이 새 플래그를 켜고 돈다).
XNOR2·MUX·반가산기는 출력 클래스가 `XOR_NODES` 밖이라 항이 원리상 0이다. 반가산기는 그래서 다시 돌리지 않았다(8.3절 값 그대로).

### 9.4 16 너머: 어디서 막히나 (측정, 부정적)

`GEO_INTERFERE=1 GEO_XOR_TIGHT=1 GEO_ONLY=xor2 GEO_BUDGET=16 cargo test --release --no-default-features --lib geo_bound::tests::geo_node_sets -- --ignored --nocapture`
(21.2 s): 예산 16에서 값 16인 노드 집합이 **32개** 남는다.

| 무리 | 수 | 모양 | 칸 사정 | 필요한 다음 논증 |
|---|---|---|---|---|
| A. 옛 생존 4개 | 4 | 9.2절 | 노드 13개, 여유 칸 1개 | 여유 칸 하나가 무엇이든(죽은 칸, 노드의 둘째 칸, 받침) 살릴 수 없음 |
| B. 레버 블록 위 가루 | 8 | `D(0xa)`+`S(0xa,0x0)` 또는 `D(0xc)`+`S(0xc,0x0)`, 나머지는 A와 같음 | 노드 13개 + `clash`/overload 1 | G2-빡빡함(`E`에 받침 칸 포함)과 가루 십자·창 논증(5.2절) |
| C. 노드 14개 | 20 | A + `S(2,2)`/`S(4,4)` 블록 하나, 또는 `R(3)`/`R(5)` 리피터 하나 | **빡빡함**(levers + nodes = 16) | `tight_unique`가 그대로 적용된다. `xor_tight_false`의 노드 목록을 넓히면 같은 방식으로 다룰 수 있을 것(**미검증**) |

- 무리 C가 가장 가깝다. 9.2절 1–3단계는 추가 노드가 클래스 비트를 깨지 않는 한 그대로 선다. 바뀌는 것은 4–5단계의 받침 후보와
  리피터 뒷칸 후보(`R(3)`, `R(5)`가 리피터 사슬을 만들 수 있다)다.
- 무리 A의 여유 칸: `tools/geo_bound/xor_slack.py`는 노드마다 칸 하나를 두되 **받침이 없는 리피터·가루 밑에 블록을 마음대로 더하는**
  제한 모형을 본다. 16가지 간선 변형 모두에서 **받침을 공짜로 줘도 배치가 하나도 없다**(0.5 s). 곧 9.2절의 10칸 핵심만이 아니라
  `T(2)`, `T(4)`, XOR 블록까지 넣은 15칸 골격은 받침과 무관하게 인접 조건에서 죽는다. 그러므로 여유 칸 하나가 받침으로만 쓰이면
  여전히 불가능하다(**측정**, 제한 모형). 남는 것은 여유 칸이 노드의 둘째 칸(리피터 사슬, 블록 둘, 가루 줄)이 되는 경우이고,
  그러면 사영의 간선이 다른 칸에 걸려 "노드 = 칸"이 깨진다. `extra_cells`가 이 경우의 계수 도구지만 기하 논증은 아직 없다.
- 상자(2x6x4) 사실은 쓰지 않았다. 9.2절 증명은 무한 격자에서 성립한다. 폭 2를 쓰는 계수("리피터 사슬마다 받침 k칸")는 이번에
  만들지 못했다(**미검증**). 20까지의 거리는 그대로 4이다.

### 9.5 신뢰 기반 (갱신)

| 고리 | 상태 |
|---|---|
| S0 → G2 네트워크·계획, `levers + cost + overload + clash ≤ blocks` | **증명됨** (8절) |
| 생존 노드 집합이면 `levers + nodes + 1 ≤ blocks` | **증명됨** (`xor2_survivor_bound`, Φ 판 포함) |
| 예산 15 이하 네트워크는 생존 4개뿐, 잎 노드 ⊆ 실제 노드 | 평가기 열거 (**논증** + A 등급 점검 **측정**) |
| XOR2 기본 Φ ≥ 16 | 위 셋의 합 (Lean 두 정리 + 열거 논증). 8.4절의 `xor_tight.py` 측정은 더 필요 없다 |
| 예산 16의 32개 | 미해결 (9.4절) |

### 9.6 재현

```bash
cd formal && ~/.elan/bin/lake build
```

```bash
GEO_CONFIGS=t GEO_ONLY=xor2 GEO_MERGED=0 cargo test --release --no-default-features --lib geo_bound::tests::geo_bound_values -- --ignored --nocapture
```

```bash
GEO_INTERFERE=1 GEO_XOR_TIGHT=1 GEO_ONLY=xor2 GEO_BUDGET=16 cargo test --release --no-default-features --lib geo_bound::tests::geo_node_sets -- --ignored --nocapture
```

```bash
python3 tools/geo_bound/xor_slack.py
```

## 10. 병합 모드 XOR2: 하한 14가 정확하다 (`GeoTightMerged.lean`)

2026-12-06 추가(트랙 G-merged). 목표는 병합 Φ XOR2의 틈 [14, 17](`class_network_projection.md` 9.4절)을 9절처럼
빡빡한 배치 논증으로 좁히는 것이었다. 결과는 반대 방향으로 닫혔다. **블록 14개짜리 병합 XOR2 배치가 있다.**
그래서 병합 XOR2 2x6x4의 최적은 14이고(9.4절의 하한 14와 같다), 어떤 건전한 하한도 14를 넘을 수 없다.
(정정 2026-12-12: 하한 14는 넷리스트 어휘 상대다(`hvoc`). 어휘 없는 병합 Φ의 하한은 `Spec` 12(`spec_relations.md` 8절)이므로
어휘 없는 병합 Φ XOR2는 [12, 14]다. 같은 종류의 geo 하한이 병합 MUX에서는 실제로 틀린다: geo 17 > `mux14_phiAdm_merged` 14.)
SAT은 쓰지 않았다(CaDiCaL 실행도, 새 SAT 인코딩도 없음). Lean `formal/RedstoneFormal/Domain/GeoTightMerged.lean`
(네임스페이스 `RedstoneFormal.Domain.TightM`), 공리 가드 10개(`Audit.lean` 끝 절, 표준 공리만), `sorry`·`native_decide` 없음.

### 10.1 예산 14의 생존 네트워크 (측정)

`GEO_MERGED=1 GEO_MERGED_REP=1 GEO_INTERFERE=1 GEO_ONLY=xor2 GEO_BUDGET=14 cargo test --release --no-default-features --lib geo_bound::tests::geo_node_sets -- --ignored --nocapture`
(CPU 잠금 안, 142.8 s, 1억 359만 방문): 값 14인 노드 집합 **23개**. 모두 노드 12개라서 14블록 배치는 빡빡하다
(`tight_unique`). 클래스는 16진 마스크다(레버 a = `0xa`, 레버 b = `0xc`). 공통 노드는
`T(2) T(3) T(4) T(5) S(6,·) S(0xa,·) S(0xb,·) S(0xc,·) S(0xd,·) D(6)`(출력 `D(6) = T(2) | T(4)`)이고,
a 쪽 운반자 하나(`D(0xa)`, `D(0xb)`, `R(0xa)` 중)와 b 쪽 운반자 하나(`D(0xc)`, `D(0xd)`, `R(0xc)` 중)가 붙는다.

| 운반자 (a 쪽, b 쪽) | 집합 수 |
|---|---|
| `D(0xb)`, `D(0xd)` | 4 |
| `D(0xa)`, `D(0xd)` / `D(0xb)`, `D(0xc)` | 3 / 3 |
| `R(0xa)`, `D(0xd)` / `D(0xb)`, `R(0xc)` | 5 / 5 |
| `R(0xa)`, `R(0xc)` | 3 |

### 10.2 14블록 증인

```
x = 0                        x = 1
z = 3:  lb   S12  T3         D13  T5   .
z = 2:  T2   .    D11        S13  S10  la
z = 1:  D6   T4   S11        .    .    .
z = 0:  S6   .    .          .    .    .
        y=0  y=1  y=2        y=0  y=1  y=2
```

- `T2`(0,0,2)는 동쪽 `S13`에 붙은 벽 토치, `T4`(0,1,1)는 북쪽 `S11`, `T3`(0,2,3)은 남쪽 `S12`, `T5`(1,1,3)는 `S10` 위.
  레버 a(1,2,2)는 남쪽 `S10`, 레버 b(0,0,3)는 북쪽 `S12`에 붙는다.
- 가루 셋이 모두 병합 OR이다: `D6 = T2 | T4`(XOR, 아래 `S6`), `D13 = lb | T5`(`~a | b`, 아래 `S13`을 약전원으로),
  `D11 = la | T3`(`a | ~b`, 아래 `S11`). 토치는 받침의 보수다: `T2 = ~S13 = a&~b`, `T4 = ~S11 = ~a&b`, `T5 = ~a`, `T3 = ~b`.
- 그림의 이름은 클래스다(`S13` = 클래스 `0xd`의 블록, `D11` = 클래스 `0xb`의 가루). 사영 노드 집합은 10.1의 첫 집합
  `T(2) T(3) T(4) T(5) S(6,0) S(0xa,0xa) S(0xb,0) S(0xc,0xc) S(0xd,0) D(6) D(0xb) D(0xd)`이다.
  `S13`, `S11`은 강전원이 없고(마스크 0) 위의 가루로만 켜진다. 9절 G3의 생존 네트워크와 달리 리피터가 없다.
- 상자 2x3x4(벤치마크 상자 2x6x4에 그대로 들어간다).

| 확인 | 상태 | 근거 |
|---|---|---|
| S0 물리: 받침 규칙, 경우마다 정착 상태, 출력 = XOR, 레버 = 입력 | **증명됨** | `mx_support`, `mx_settled`, `mx_xor`, `mx_levers` (커널 `decide`) |
| `GateAcyclic`(단계: 레버·`S10`·`S12` 0, `T5 T3 D13 D11 S13 S11` 1, `T2 T4 D6 S6` 2) | **증명됨** | `mx_gateAcyclic` |
| 병합 Φ 해: eager 병합 Φ, `lazy_dust_merge`의 경우별 가루 절, 모든 경우 founded(모든 lazy 루프 절) | **증명됨** | `mx_merged_phi` (`Geo.physical_merged`의 적용) |
| 비공기 칸 14개 | **증명됨** | `mx_blocks` |
| Rust 시뮬레이터: 모든 칸이 제 클래스, 모든 전이(4x4) 뒤 출력, 토치 번아웃 없음, 2x3x4와 2x6x4 | **측정** | `spec_search::merged_xor14::merged_xor2_14_blocks_simulates` (`verify::verify`) |
| Lean이 옮기지 않은 Φ 제한(신호 클래스 어휘, 늘 꺼진 선 금지, 늘 꺼진 토치 금지, 대칭 규칙) | **논증** | 클래스 9개(`2 3 4 5 6 a b c d`)는 XOR NOR 넷리스트의 어휘 `{a, b, ~a, ~b, g7, g11, XOR, ~g7, ~g11}` 안이다. 죽은 칸이 없다. 입출력 위치는 자유(`input_sites` 비어 있음). Rust 모델에 고정 kind로 넣어 보는 확인은 SAT 실행이라 하지 않았다 |

결론: **병합 Φ XOR2 2x6x4 = 14**(하한 14: `phi_interference_bound_merged` + 평가기 열거 **논증**, 상한 14: 위 증인).
`fast_optimal_xor.md`의 SAT 최선해 17과 `fast_optimal_class_cnf.md`의 "예산 14 120 s 미결"은 탐색이 어려웠을 뿐이다.
상자를 쓰지 않는 기하 논증으로는 14를 넘을 수 없다(증인이 `phys_projects_merged_interference`의 가정을 모두
만족하는 물리 배치이므로).

### 10.3 G3 논증의 병합판 (증명됨, 부분)

리피터 운반자 집합 3개(`R(0xa)`, `R(0xc)`)는 노드가 G3의 `xorNodes`에서 출력 블록만 `S(6,h6)`(h6 = 0, 2, 4)으로 바뀐 것이다.
9.2절 증명은 그 강전원 마스크를 읽지 않으므로 `S 6 h6`로 바꿔 그대로 선다: `xor_tight_false_h`, `xor2_survivor_bound_h`,
병합 Φ 판 `phi_xor2_survivor_bound_merged`. 이 세 집합에는 14블록 배치가 없다. 나머지 20개(가루 운반자)에 대한
논증은 만들지 않았다. 첫 집합이 실제로 배치되므로(10.2) 예산 14를 넘는 하한은 어차피 없다.

### 10.4 시도했다가 버린 것 (측정, 부정적)

노드 클래스만 고정하고 요구 조건(받침, 경우별 원천)을 따라 칸을 하나씩 놓는 Python 탐색(무한 격자, D6 원점 고정)을
먼저 돌렸다. 140만 탐색 노드(리피터 운반자 집합)에서 잎이 하나도 나오지 않아 멈췄다(가지가 너무 많음). 위 증인은 손으로 찾았다:
a 쪽 묶음(`S11 D11 la S10`)과 b 쪽 묶음(`S13 D13 lb S12`)이 서로의 토치(`T5`는 `S10`에 붙어 `D13`을, `T3`는 `S12`에 붙어
`D11`을 켠다)로 엇갈려야 하므로 두 묶음을 `D6` 위쪽 2x3 기둥에 겹쳐 쌓았다. 스크립트는 남기지 않았다.

### 10.5 재현

```bash
cd formal && ~/.elan/bin/lake build
cargo test --release --no-default-features --lib merged_xor14
GEO_MERGED=1 GEO_MERGED_REP=1 GEO_INTERFERE=1 GEO_ONLY=xor2 GEO_BUDGET=14 cargo test --release --no-default-features --lib geo_bound::tests::geo_node_sets -- --ignored --nocapture
```

## 11. G4: 노드 14개 집합 (`GeoTight4.lean`)

2026-12-06 추가. 9.4절 표의 "노드 14개" 20개 중 12개를 Lean 정리로 없앴다. **XOR2 기본 Φ 2x6x4 하한은 16 그대로다**:
남은 집합에 값 16짜리가 있다. SAT(CaDiCaL)는 한 번도 돌리지 않았다.

### 11.1 정리

| 정리 | 내용 | 상태 |
|---|---|---|
| `xorC_tight_false` | 레버 a(`0xa`), b(`0xc`), 노드가 `xorNodesC`(생존 노드 15개 + `S(2,2)`, `S(4,4)`) 안, `S(13,13)`, `S(11,11)`이 있고 빡빡한 S0 배치는 없다 | **증명됨** |
| `xorDa_tight_false` | 노드가 `xorNodesDa`(레버 a 블록이 `S(10,0)`이고 그 위 가루 `D(10)`, `~a`가 `R(5)`로 `S(13,13)`에 감) 안이고 `D(10)`이 있는 빡빡한 배치는 없다 | **증명됨** |
| `xorDc_tight_false` | `xorNodesDc`(`D(12)`, `S(12,0)`). 경우 1↔2 교환(`sw`, `nodeOf_sw`)으로 `Da`에 옮긴다 | **증명됨** |
| `bound_of_tight_false` | 빡빡한 배치가 없으면 `levers + nodes + 1 ≤ blocks` | **증명됨** |
| `xorC_bound`, `xorDa_bound`, `xorDc_bound` 및 `phi_*` 판 | 위 셋의 블록 하한, 기본 Φ 해에 바로 적용 | **증명됨** |

공리 가드 14개(`Audit.lean` 끝 절), 표준 공리만. `sorry`, `native_decide` 없음. 파일 단독 검사 15.5 s
(가장 무거운 `da_geom`이 약 15 s).

### 11.2 증명 줄거리

- **`S(2,2)`, `S(4,4)`(4개 집합).** 9.2절 1–3단계는 그대로 선다(`torch_link`, `src3`, `pair`, `back`). 새 블록 노드는 경우 0에 켜진
  토치가 필요한데, 그 토치의 클래스 보수가 `S(13,13)`/`S(11,11)`이라 토치는 그 블록에 붙는다(`extra_link`). 그래서 새 블록은
  `sd` 또는 `sb`보다 낮지 않다(`xb_z`). `xor_forced`가 정한 높이에서 레버 리피터의 받침은 `sd`, `sb`보다 한 칸 낮으므로 새 블록일
  수 없고, 나머지는 G3의 `xor_final`이 끝낸다(`c_geom_TT`, `omega` 몇 번).
- **`R(3)`/`R(5)`는 목록에서 뺐다.** 목록에 없으니 토치 `~a`, `~b`는 밑에서 블록을 켠다(G3과 같다).
- **레버 블록 위 가루(8개 집합).** `S(10,0)`은 강전원이 없으므로 `~a`는 그 옆에 벽 토치로 붙는다. 토치가 `S(13,13)` 밑에 바로
  있으면 경우 0에 켜진 토치가 `S(10,0)` 위의 가루를 켠다(`Local.dust_lit_of_strong_adj`)는 사실과 클래스 `10`이 모순이다.
  `R(5)`를 거치면 높이·받침 산술(`da_geom`, 하나의 큰 `omega` 분할)로 모순이다. `D(12)` 쪽은 경우 교환으로 같은 정리를 쓴다.

### 11.3 평가기 플래그 `xor_tight4`

`Options.xor_tight4`: XOR2 인스턴스에서 잎 노드가 `S(0xd,0xd)`, `S(0xb,0xb)`를 갖고 `XOR_NODES_C` 안이거나, `XOR_NODES_DA` 안이며
`D(0xa)`를 갖거나, `XOR_NODES_DC` 안이며 `D(0xc)`를 가지면 값을 `levers + nodes + 1`로 올린다(`xor_tight`를 포함). 건전성 논증은
9.3절과 같다(`R = L`이면 위 정리, `R ⊋ L`이면 `nodes_count`).

| 인스턴스 (기본 Φ) | G3 (9.3절) | G4 `t4` (시간) | 알려진 최적 |
|---|---|---|---|
| NOT / NOR2 / OR2 / AND2 / NAND2 | 3 / 4 / 4 / 9 / 9 | 같음 (≤ 2 ms) | 같음 |
| XOR2 2x6x4 | 16 | **16** (16.3 s, 1,307만 방문) | 20 |
| XNOR2 | 15 | 15 (0.68 s) | |
| MUX 3x6x4 | 18 | 18 (6.1 s) | 18 |
| AND3 | | 13 (15 ms) | |

(반가산기·maj3는 방문 한도 3,000만에서 멈춰 부분 하한 17, 21만 나왔다. 항이 걸리지 않는 인스턴스라 값이 바뀔 이유가 없다.)
`interference_bound_within_known_optima_small`은 새 플래그를 켠 채 통과한다(측정).

명령: `GEO_CONFIGS=t4 GEO_MERGED=0 GEO_MAX_VISITS=30000000 cargo test --release --no-default-features --lib geo_bound::tests::geo_bound_values -- --ignored --nocapture`.

### 11.4 남은 20개와 막힌 곳 (측정 + 논증)

`GEO_INTERFERE=1 GEO_XOR_TIGHT4=1 GEO_ONLY=xor2 GEO_BUDGET=16 cargo test --release --no-default-features --lib geo_bound::tests::geo_node_sets -- --ignored --nocapture`
(20.5 s): 32개 → **20개**.

| 무리 | 수 | 모양 | 막힌 곳 |
|---|---|---|---|
| A. 옛 생존 | 4 | 노드 13개, 여유 칸 1 | 여유 칸이 임의의 노드 `x`의 둘째 칸일 수 있다. 추상 모형에서 `S(6,6)` 둘, `R(10)` 둘은 배치가 없지만(**측정**, `tools/geo_bound/abs_xor_g4.py`), 매달린 `T(9)`(`S(13,13)` 밑 `S(6,6)`에 붙은 토치)를 더하면 배치가 생긴다(**측정**). 남는 칸 하나를 "무엇이든"으로 두는 +2 잎 규칙은 지금 사실들로 안 된다 |
| B. 레버 블록 위 가루, 노드 13개 | 8 | `S(a,0)`+`D(a)` 또는 `S(c,0)`+`D(c)`, 여유 1 | `S(10,0)` 두 칸 경우는 `D(10)`이 레버 a 옆에 있어야 죽는데, 그것은 Φ의 `WireRanked`/`DustUniform` 쪽 사실이 필요하다(**논증**) |
| C'. `R(3)`/`R(5)` 하나 | 8 | 노드 14개, 빡빡함 | `~b`(`~a`)가 리피터를 거치면 인접 사실만으로는 배치가 있다: 높이로 거른 164 갈래 중 6갈래(모든 칸 서로 다름을 가정해도)가 산다(**측정**). 리피터 받침(`pa`, `pc`)까지 넣으면 없다(**측정**, `group_c`). 같은 모양을 한 번에 `omega`로 푸는 증명은 4M heartbeat에서 시간 초과(분할 36갈래 각 140 s 초과)였다. 6갈래만 받침과 함께 따로 증명하는 생성 증명이 다음 단계다 |

XOR2를 17로 올리려면 셋 모두가 필요하다. C'는 증명 공학 문제(**미검증**이지만 측정상 참), A와 B는 새 물리 사실이 필요하다.

### 11.5 재현

```bash
cd formal && ~/.elan/bin/lake build
python3 tools/geo_bound/abs_xor_g4.py
```

## 12. G5a: `R(5)`/`R(3)`가 있는 노드 14개 집합 (`GeoTight5R.lean`)

2026-12-06 추가. 11.4절 표의 무리 C'(노드 14개, 토치 리피터 `R(5)` 또는 `R(3)` 하나) 8개를 Lean 정리로 없앴다.
**XOR2 기본 Φ 2x6x4 하한은 16 그대로다**: 무리 A(4개)와 B(8개)에 값 16짜리가 남는다. SAT는 한 번도 돌리지 않았다.

### 12.1 정리

| 정리 | 내용 | 상태 |
|---|---|---|
| `rt_geom` | `~a`(`t5`)가 `sa`에 붙고 `R(5)`(`r5`)가 `t5`를 읽어 `sd`를 켜며, `~b`(`t3`)가 `sb` 바로 밑에서 `sc`에 붙고, 레버·`R(10)`·`R(12)`가 G3과 같은 꼴이면, 칸 다름 사실 7개와 모순 | **증명됨** |
| `rt_geom_1`, `rt_geom_2`, `rt_v1`…`rt_v8` | `rt_geom`의 생성된 경우 분할(레버 a가 `sa`/`sb` 위) | **증명됨** |
| `xorC5_tight_false` | 노드가 `xorNodesC5 = xorNodesC ++ [R(5)]` 안이고 `S(13,13)`, `S(11,11)`이 있는 빡빡한 S0 배치는 없다 | **증명됨** |
| `xorC3_tight_false` | 거울 `xorNodesC3 = xorNodesC ++ [R(3)]`. 경우 1↔2 교환(`Tight4.nodeOf_sw`)으로 C5에 옮긴다 | **증명됨** |
| `xorC5_bound`, `xorC3_bound`, `phi_xorC5_bound`, `phi_xorC3_bound` | `levers + nodes + 1 ≤ blocks`, 기본 Φ 해에 바로 적용 | **증명됨** |

공리 가드 10개(`Audit.lean` 끝 절), 표준 공리만. `sorry`, `native_decide` 없음.
파일 단독 검사 약 6 s(`lake build` 7.4 s), 가장 무거운 `omega` 호출 0.8 s.

### 12.2 증명 줄거리

- **구조.** `XorTightC5`는 G4의 `XorTightC`에 `R(5)`만 더한 것이다. `R(3)`이 없으므로 `~b`는 `S(11,11)` 바로 밑에 있다
  (`torch_link`). `~a`가 `S(13,13)` 밑에 있으면 G4의 `c_geom_TT`(리피터 받침 사용)가 그대로 끝낸다.
  `R(5)`를 거치면 `rt_geom`을 쓴다.
- **받침이 필요 없다 (측정 후 증명).** 11.4절은 "인접 사실만으로는 6갈래가 산다"고 적었다. 그 측정은 `R(3)`과 `R(5)`를
  **함께** 허용한 모형(`group_c`)이었다. 둘을 함께 두면 인접 사실만으로 배치가 있다(**측정**, 5개 선택 조합).
  남은 8개 집합은 둘 중 하나만 가지므로, `R(5)` 하나만 둔 모형을 따로 재면 인접 사실과 모든 칸 다름만으로 배치가 없다
  (**측정**, `abs_geo.py`). 탐욕 최소화로 필요한 칸 다름은 7쌍(`sa≠r5`, `sb≠rc`, `t5≠la`, `t3≠lb`, `t3≠rc`, `lb≠ra`,
  `rc≠r5`)이다. 모두 블록 종류나 클래스가 달라 바로 나온다. 그래서 `rt_geom`은 받침 가정 없이 증명했다.
- **G4의 시간 초과를 피한 방법.** 한 번에 `omega`(가정의 선언 분리 전부를 `omega`가 나눔)는 지수적이다. 생성기
  `tools/geo_bound/g5a_rt_geom.py`가 증명을 둘로 나눈다.
  1. 높이·붙는 쪽 선택(2갈래짜리 분리)을 먼저 나누고, 위치 등식의 차이 제약 union-find로 모순이 보이면 `omega`로 닫는다.
     열린 분리 가정은 `clear`해서 `omega`가 나누지 않게 한다.
  2. 높이를 통과한 갈래(8개)는 수평 단위 걸음 `HU`만 남는다. 이 갈래는 단위 걸음 `(a_i, b_i)`만의 보조정리 `rt_vN`으로
     넘긴다. 모든 칸이 `sa + Σ c_i·(a_i, b_i)`이고, 제약 그래프의 순환이 선형 등식, 칸 다름이 `x ≠ 0 ∨ y ≠ 0`이 된다.
     `rfl` 패턴으로 걸음을 하나씩 대입하면 잎은 닫힌 산술(`decide`)이다. 경계와 홀짝(`HU.odd`: `(a + b) % 2 = 1`)으로
     미리 닫히면 `omega` 한 번이다. 8개 중 4개는 홀짝만으로 잎 1개다(순환 두 식의 합이 홀수).
  같은 분할을 위치 형태로 끝까지 하면 잎 7,743개, 90 s였다(**측정**). 지금은 높이 단계 잎 478개 + 단위 걸음 잎 668개, 파일 전체 6 s다.
- 생성기의 탐색 규칙은 증명 크기에만 영향을 준다. 출력은 Lean이 검사한다.

### 12.3 평가기 플래그 `xor_tight5r`

`Options.xor_tight5r`: XOR2 인스턴스에서 잎 노드가 `S(0xd,0xd)`, `S(0xb,0xb)`를 갖고 `XOR_NODES_C`에 `R(5)` 또는 `R(3)` 하나를
더한 목록 안이면 값을 `levers + nodes + 1`로 올린다(`xor_tight4`의 C 경우를 포함). 건전성 논증은 9.3절과 같다
(`R = L`이면 위 정리, `R ⊋ L`이면 `nodes_count`). `GEO_CONFIGS=t5r`은 `xor_tight4`와 `xor_tight5r`를 함께 켠다.
`interference_bound_within_known_optima_small`은 새 플래그를 켠 채 통과한다(**측정**).

| 인스턴스 (기본 Φ) | G4 `t4` (11.3절) | G5a `t5r` (시간, 방문) | 알려진 최적 |
|---|---|---|---|
| NOT / NOR2 / OR2 / AND2 / NAND2 | 3 / 4 / 4 / 9 / 9 | 같음 (≤ 1 ms) | 같음 |
| XOR2 2x6x4 | 16 | **16** (16.6 s, 1,327만 방문) | 20 |
| XNOR2 | 15 | 15 (0.70 s) | |
| MUX 3x6x4 | 18 | 18 (6.3 s) | 18 |

명령: `GEO_CONFIGS=t5r GEO_MERGED=0 GEO_ONLY=not,nor2,or2,and2,nand2,xor2,xnor2,mux cargo test --release --no-default-features --lib geo_bound::tests::geo_bound_values -- --ignored --nocapture`.

### 12.4 남은 12개 (측정)

`GEO_INTERFERE=1 GEO_XOR_TIGHT4=1 GEO_XOR_TIGHT5R=1 GEO_ONLY=xor2 GEO_BUDGET=16 cargo test --release --no-default-features --lib geo_bound::tests::geo_node_sets -- --ignored --nocapture`
(20.7 s): 20개 → **12개**. 노드 14개 집합은 하나도 남지 않는다. 남은 것은 모두 노드 13개(여유 칸 1)다.

| 무리 | 수 | 막힌 곳 |
|---|---|---|
| A. 옛 생존 | 4 | 11.4절과 같다(여유 칸이 임의 노드의 둘째 칸) |
| B. 레버 블록 위 가루, 노드 13개 | 8 | 11.4절과 같다(`D(10)`이 레버 옆이라는 Φ 쪽 사실 필요) |

XOR2를 17로 올리려면 A와 B가 남는다. 13절(G5b)에서 둘 다 없앴다.

### 12.5 재현

```bash
cd formal && ~/.elan/bin/lake build
python3 tools/geo_bound/g5a_rt_geom.py > /tmp/rt.lean   # 6 s, GeoTight5R.lean의 생성 부분과 같은 내용
python3 tools/geo_bound/abs_xor_g4.py
cargo test --release --no-default-features --lib merged_xor14
GEO_MERGED=1 GEO_MERGED_REP=1 GEO_INTERFERE=1 GEO_ONLY=xor2 GEO_BUDGET=14 cargo test --release --no-default-features --lib geo_bound::tests::geo_node_sets -- --ignored --nocapture
```

## 13. G5b: 여유 칸 하나 (`GeoTight5AB.lean`)

2026-12-06 추가. 12.4절에 남은 12개(무리 A 4개, 무리 B 8개, 모두 노드 13개)를 Lean 정리로 없앴다.
**XOR2 기본 Φ 2x6x4 하한은 16 → 17이다**(G5a와 합쳐, 평가기 값 **측정**, 집합별 근거 **증명됨**). SAT는 한 번도 돌리지 않았다.

### 13.1 정리

| 정리 | 내용 | 상태 |
|---|---|---|
| `slack_cell` | 레버 2개, 노드 집합 `L`(서로 다름)의 노드가 모두 칸을 갖고 `blocks ≤ 2 + |L| + 1`이면, 레버와 `L`의 칸 하나씩 말고 남는 칸은 많아야 하나(`e`) | **증명됨** |
| 구조 `Slack` | 위 결과의 기록: `e`가 아닌 칸은 `L`의 노드를 지고 노드마다 칸은 하나 | 정의 |
| `Slack.t9_false` | `e`가 `S(13,13)`이나 `S(11,11)` 밑에 매달린 토치 `T(9)`이면 모순(`S(6,6)`의 두 강한 경우를 켜는 토치가 한 층 위까지만 있다, 높이) | **증명됨** |
| `Slack.src3_list` | `e`가 블록일 때 경우 3에서 강하게 켜진 블록의 후보 목록(≤ 4, 여분 `R(10)`이 없으면 ≤ 3) | **증명됨** |
| `half`, `half1` | 한 입력의 강한 클래스 블록 둘(`s1` 아래, `s2`)이 레버나 같은 방향 리피터(많아야 둘/하나)로만 켜지면 G3의 `xor_forced` 꼴 밖은 높이나 사슬 기하(`rep_chain3`)로 모순 | **증명됨** |
| `xorB_slack_false` | 무리 B: `L ⊆ xorBAll`, `S(13,13)`, `S(11,11)`, `S(12,12)`, `D(10)`, `S(6,6)` ∈ `L`인 `Slack`은 없다. **S0만 사용** | **증명됨** |
| `xorA_slack_false` | 무리 A: `L ⊆ xorNodes`, `S(13,13)`, `S(11,11)`, `S(12,12)`, `S(10,10)`, `S(6,6)` ∈ `L`. G5a의 빡빡한 집합 둘을 가정 `TightFreeC (R 5)`, `TightFreeC (R 3)`로 받는다 | **증명됨**(가정 아래) |
| `tightFree_R5`, `tightFree_R3` | 그 가정은 G5a의 `xorC5_tight_false`, `xorC3_tight_false` 그대로다 | **증명됨** |
| `xorB_bound`, `xorA_bound` | `slack_of_layout`으로 위를 묶어 `levers + |L| + 2 ≤ blocks` | **증명됨** |
| `xorB_set_bound`, `xorBc_set_bound`, `xorA_set_bound'` | 집합 `xorB r o`, 그 입력 거울(`swNode`, 레버 교환), `xorA r o`(`r ∈ {2, 4}`, `o ∈ {D(6), R(6)}`)를 투영 노드가 **포함**하면 `17 ≤ blocks` | **증명됨**(무조건) |
| `phi_xorB_set_bound`, `phi_xorBc_set_bound`, `phi_xorA_set_bound'` | 기본 Φ 해에 바로 적용(G2와 같은 Φ 가정만) | **증명됨** |

`xorA_set_bound`, `phi_xorA_set_bound`(가정 `TightFreeC`를 받는 꼴)도 남겨 두었다. 공리 가드 19개(`Audit.lean` "Track G5b"), 표준 공리만.
`sorry`, `native_decide` 없음. 파일 단독 빌드 약 5 s.

### 13.2 증명 줄거리

- **여유 칸 하나.** 예산 16에서 남은 집합은 `levers + 13 + 1 = 16`이다. 17을 보이려면 16블록 배치를 없애야 하고,
  그런 배치는 `slack_cell`로 정확히 한 칸 `e`가 남는다. `e`는 죽은 칸, 어떤 노드의 둘째 칸, 집합 밖 노드 하나의 칸일 수 있다.
  12.4절의 "막힌 곳"은 이 `e`를 "무엇이든"으로 둬야 한다는 점이었다. 증명은 `e`의 블록 종류별로 갈라 각 역할을 죽인다.
- **무리 B (S0만).** `S(13,13)` 밑의 토치 `~a`는 클래스 `10` 블록에 붙는다. 그 블록 위에 `D(10)`이 있으면 G4처럼 가루가 경우 0에
  켜진다. 아니면 `D(10)`은 블록 옆에 있고, 경우 3에서 그것을 켤 수 있는 것은 레버 `a`뿐이며(`B_driver`), 높이로 `~b` 토치가 가루 옆에 와서
  모순이다. 11.4절은 이 경우에 Φ의 `WireRanked`/`DustUniform`이 필요하다고 **논증**했으나, 여유 칸을 따로 다루면 S0 사실만으로 된다.
- **무리 A (G3 논증에 `e`를 넣기).** `e`가 `T(9)`(G4가 측정한 장애물)이면 `t9_false`. `e`가 둘째 `R(10)`/`R(12)`이면
  `half`/`half1`(높이 또는 리피터 사슬 기하). 클래스 `a`/`c` 가루면 G4의 창 논증, 여분 블록이면 받침 칸(`src3_list`) 비둘기집.
  `e`가 `R(5)`나 `R(3)`이면 배치는 G5a의 빡빡한 집합이 되어 `TightFreeC`(= G5a 정리)로 죽는다.
- **거울.** B의 거울 넷은 경우 1↔2 교환(`sw`, `nodeOf_sw`)과 레버 교환으로 B에 옮긴다(`xorBc_set_bound`).

### 13.3 평가기 플래그 `xor_slack_b`, `xor_slack_a`

`Options.xor_slack_b`: XOR2 인스턴스에서 잎 노드가 `xorB r o` 또는 그 거울(마스크 `a`↔`b` 교환 `swap_ab`)을 포함하면 값을
`levers + 13 + 2 = 17`로 올린다. `Options.xor_slack_a`: `xorA r o`에 대해 같다. 정리가 "포함"(`hmem : ∀ x ∈ set, x ∈ nodesOf …`)을
가정하므로 잎의 노드 집합 `R`이 집합의 상위 집합이면 어떤 투영에도 맞다(**논증**: `R ⊇ set`이면 정리의 가정이 선다).
`GEO_XOR_SLACK_B=1`, `GEO_XOR_SLACK_A=1`로 켠다(`geo_node_sets`, `geo_bound_values`). `fast_opt_status.rs`의 `lean_backed`는
기본 모드에서 `xor_tight4`, `xor_tight5r`, `xor_slack_b`, `xor_slack_a`를 모두 켠다.
`interference_bound_within_known_optima_small`(`xor_slack_b` 켬)과 `enumeration_matches_sat_class_bound_small`이 통과한다(**측정**).

| 인스턴스 (기본 Φ) | G5a `t5r` (12.3절) | G5b `t5r` + slack A/B (시간, 방문) | 알려진 최적 |
|---|---|---|---|
| NOT / NOR2 / OR2 / AND2 / NAND2 | 3 / 4 / 4 / 9 / 9 | 같음 (≤ 2 ms) | 같음 |
| XOR2 2x6x4 | 16 | **17** (58.2 s, 4,530만 방문) | 20 |
| XNOR2 | 15 | 15 (0.72 s) | |
| MUX 3x6x4 | 18 | 18 (6.3 s) | 18 |

명령: `GEO_CONFIGS=t5r GEO_MERGED=0 GEO_XOR_SLACK_B=1 GEO_XOR_SLACK_A=1 GEO_ONLY=not,nor2,or2,and2,nand2,xor2,xnor2,mux cargo test --release --no-default-features --lib geo_bound::tests::geo_bound_values -- --ignored --nocapture`.

### 13.4 남은 집합 (측정)

| 켠 플래그 (예산 16, `GEO_INTERFERE=1 GEO_XOR_TIGHT4=1 GEO_XOR_TIGHT5R=1`에 더해) | 남는 집합 | 시간 |
|---|---|---|
| 없음 (12.4절) | 12 | 20.7 s |
| `GEO_XOR_SLACK_B=1` | 4 (무리 A) | 20.2 s |
| `GEO_XOR_SLACK_A=1` | 8 (무리 B) | 21.1 s |
| 둘 다 | **0** | 20.7 s, 1,663만 방문 |

예산 16에서 남는 집합이 없으므로 평가기 값은 17이다. 이 값이 Lean으로 뒷받침되는 범위는 9절 이후와 같다:
집합별 정리는 **증명됨**, 열거가 모든 투영을 덮는다는 것과 Rust 평가기 = Lean `ClassNet`은 **논증**(D1–D9, D11),
Φ의 Lean 옮겨 적기는 **가정**(`lean_rule_drift`). 최적 20과의 틈은 3이다.

### 13.5 재현

```bash
cd formal && ~/.elan/bin/lake build
GEO_INTERFERE=1 GEO_XOR_TIGHT4=1 GEO_XOR_TIGHT5R=1 GEO_XOR_SLACK_B=1 GEO_XOR_SLACK_A=1 GEO_ONLY=xor2 GEO_BUDGET=16 cargo test --release --no-default-features --lib geo_bound::tests::geo_node_sets -- --ignored --nocapture
## 14. G-cert: 열거기 완전성을 확인 가능한 증명서로 (`GeoCert.lean`)

2026-12-06 추가(트랙 G-cert). 지금까지 `geo_bound.rs` 열거기의 값("레버 + 비용이 `b`보다 작은 클래스 네트워크는 없다")은
열거가 빠짐없다는 **논증**이었다. 이 절은 그 부분을 Lean 검사기와 건전성 정리로 바꾼다. SAT은 쓰지 않는다.
Lean `formal/RedstoneFormal/Domain/{GeoCert,GeoCertBound,GeoCertExamples}.lean`(네임스페이스
`RedstoneFormal.Domain.GeoCert`), 실행 파일 `lake exe geo-cert-check`(`formal/GeoCertCheck.lean`), Rust 방출기
`spec_search/geo_cert.rs`(`#[cfg(test)]`), 변환기 `tools/geo_cert/to_lean.py`. `sorry`·`native_decide` 없음, 공리 가드는
`Audit.lean` 끝 "Track G-cert" 절(표준 공리 `propext`, `Classical.choice`, `Quot.sound`만).

### 14.1 설계 선택: (a) 증명서 트리 (논증)

두 길을 비교했다.

- (a) Rust가 분기 트리를 내고 Lean 검사기가 확인한다. 검사기는 인스턴스에서 의무를 스스로 계산하므로 Rust를 믿지 않는다.
- (b) Lean 안에서 열거기를 다시 짜고 `decide`로 돌린다.

(a)를 골랐다. 이유: 열거기는 노드 집합을 넓게 훑지만(XOR2에서 수억 방문) 증명서는 의무 절이 정한 가지만 따라가면 되고,
A 등급에서 트리가 수십 분기로 작았다(11.4). 그 크기면 커널 `decide`로 확인되므로 신뢰 실행 파일도 필요 없다.
(b)는 열거기의 가지치기(지지 과부하, 간섭, `xor_tight`)를 모두 Lean으로 옮기고 증명해야 하고, 커널 평가가 수억 방문을 견디지 못한다.
대가로 (a)의 완화는 열거기보다 약할 수 있다. 실제로 기본 플래그(지지·간섭 없음) 열거기 값과는 A 등급 10개와 XOR2에서 같다(11.4).

### 14.2 형식과 검사기

**추상 노드와 원자.** `ClassNet`의 블록 노드 `S s h`는 `N`비트 위의 강전원 비트를 가질 수 있지만 모든 절은 아래 `N`비트만 읽는다.
그래서 증명서는 `norm N x`(강전원 마스크를 `N`비트로 자름)로 말한다(유한 우주). 원자(`Atom`)는 둘이다.
`node a`는 "노름이 `a`인 노드가 있다"이고, `att i y`는 "레버 `i`가 노름 `y`인 블록에 붙는다"이다(`PresA`).
레버는 블록 하나에만 붙으므로(`attach_one`) 경로에서 `att i y`가 참이면 다른 `att i y'`는 거짓으로 친다(`effNeg`, `effNeg_sound`).

**의무.** 검사기가 인스턴스(`Inst`: `N`, 입력 마스크, 출력, 모드, 어휘)만으로 계산한다.

- 순위 의무 `rkA`(`rawRk`에서): 원자가 있으면 멤버 하나가 더 낮은 순위로 있다(`rkA_sound`). 출처는 `torch`, `strong`, `contrib`,
  `dust`, `rep`과 단일 토치 의무 `blockObl`이다. `blockObl`은 블록 아래 토치가 하나뿐이라서 레버가 없는 경우들이 원천 하나를
  공유해야 한다는 뜻이다(`caseSets`, `blockObl_sound`). 레버가 맡을 수 있는 경우는 뺀다.
- 무순위 의무 `urA`: `dust_support`, `rep_support`, 그리고 블록마다 `blockA`(강전원 경우마다 레버 부착 또는 원천 노드).
- 전역 절 `glA`: 출력, 레버마다 `att` 절 하나(`m ⊆ s`인 블록만).

**트리.** `Tree`는 원자 하나로 갈라지는 이진 트리이고 잎은 절 목록이다. 잎의 각 절은 경로에 대해 *유효*해야 한다(`valid`).
(i) 참으로 정한 원자의 전역·무순위·순위 의무인데 참 원자가 아무도 만족시키지 않고, 멤버가 `effNeg`이거나 절에 나열된 것.
(ii) 접지 절: `G = ground`(참 집합 안에서 접지되는 노드)이고 참 집합 \ `G`의 노드마다 `G` 밖 의무의 멤버가 정해졌거나 나열된 것.
(ii)의 건전성은 `exists_min`으로 참 집합 \ `G`의 가장 낮은 순위 노드를 잡는다. 따라서 `ground`가 어떤 목록이어도 건전하다.
유효한 절은 참 집합 밖의 있는 원자를 하나 포함한다(`valid_sound`). 잎이 닫히는 조건: 빈 유효 절이 있거나,
절이 모두 노드 원자이고 서로소이며 `입력 수 + |참 노드| + |절 수| ≥ b`(서로 다른 증인, `witnesses`).

**버리는 정보.** 토치·리피터 다중도(`below`, `repIn` 단사)는 쓰지 않는다. 지지 과부하, 간섭, `xor_tight`도 쓰지 않는다.
그래서 증명서가 닿는 값은 기본 플래그 열거기 값이다.

**형식 `geo-cert/1`(JSON).** `{format, name, N, inputs, outputs, merged, vocab, bound, table, tree}`.
`table`은 원자 목록(`["T",c,h]`/`["S",c,h]`/... 또는 `["A",lever,s,h]`)이고 `tree`는 자식 먼저 나열한 노드
(`{"leaf":[[원자 번호..]..]}` 또는 `{"split":i,"yes":j,"no":k}`)다. `vocab`과 인스턴스는 증명서가 아니라 정리의 가정 쪽에서
맞춰진다(`Matches`).

**빠른 검사기.** `checkCertFast I b U t`는 `U`의 원자마다 `rkA`/`urA`를 미리 계산해 표로 두고(`tblOf`, Lean이 계산, 증명서에서 읽지 않음)
잎마다 접지 계산을 나눠 쓴다. `checkCertFast_eq : checkCertFast I b U t = checkCert I b t`(**증명됨**), 따라서
`checkFast_sound`(**증명됨**). 실행 파일은 이것을 돌린다.

### 14.3 정리 사슬 (물리 → 사영 → 증명서 → 하한)

| 고리 | 정리 | 상태 |
|---|---|---|
| 증명서 → 모든 네트워크 | `check_sound : Matches I P → ClassNet P net → checkCert I b t = true → b ≤ P.inputs.length + cost net` | **증명됨** |
| 빠른 검사기 | `checkCertFast_eq`, `checkFast_sound` | **증명됨** |
| 물리 배치 → 네트워크(G0) | `phys_projects_to_network` (가정 `GateAcyclic`, `DustUniform`, `WireRanked`) | **증명됨**(`class_network_projection.md`) |
| 물리 → 블록 하한 | `phys_cert_bound : ... → checkCert I b t = true → b ≤ blocks w cells` | **증명됨** |
| 기본 모드 Φ 해 → 블록 하한 | `phi_cert_bound_default` (`phi_class_network_bound_default` 경유, `DustUniform`·`WireRanked`를 Φ에서 유도) | **증명됨** |
| A 등급 증명서 10개 | `<이름>_check : checkCert … = true := by decide`(커널), `<이름>_bound` | **증명됨**(커널 평가) |
| XOR2 증명서 | `lake exe geo-cert-check`가 `checkCertFast`를 컴파일 평가 | **측정**(실행 파일 신뢰) |
| 인스턴스가 실제 회로 문제와 맞음(`hin`, `hout'`, `hvoc`) | 정리의 가정 | **가정**(A 등급은 Rust가 넷리스트에서 만든 값을 손으로 확인하지 않음) |

즉 기본 모드에서 "Φ 해 ⇒ 블록 수 ≥ b"가 Lean 정리이고, 남은 신뢰는 (A 등급) 인스턴스 값이 회로와 맞는다는 것,
(XOR2) 그에 더해 컴파일된 검사기와 JSON 파서다. 병합 모드는 `phys_cert_bound`까지만 있고(`WireRanked` 가정),
Φ 판은 `class_network_projection.md` 8절의 병합 모드 반례 때문에 만들지 않았다.

### 14.4 측정

| 인스턴스 | 모드 | `b` | 분기 | JSON | 커널 `decide` | 열거기 값 |
|---|---|---|---|---|---|---|
| not | 기본/병합 | 3/3 | 0 | 286 B | 파일 전체 3.3 s | 3/3 |
| nor2, or2 | 기본/병합 | 4/4 | 0 | 759 B | 〃 | 4/4 |
| and2 | 기본/병합 | 9/9 | 53/57 | 3.2/3.6 KB | 〃 | 9/9 |
| nand2 | 기본/병합 | 9/8 | 75/32 | 4.3/2.3 KB | 〃 | 9/8 |

(`GeoCertExamples.lean` 10개 정리를 `lake env lean`으로 한 번에 3.3 s, **측정**.) 값이 열거기와 같음은
`geo_cert_a_tier_matches_enumerator`(**측정**, 단위 테스트)로 확인한다.

XOR2 2x6x4(입력 `0xa`, `0xc`), 트리 크기(분기 ≈ 잎, **측정**):

| `b` | 기본 | 병합 |
|---|---|---|
| 12 | 141,807 | 268,511 |
| 13 | 612,194 (JSON 40 MB) | 1,214,954 |
| 14 | 2,547,157 | 5,332,837 |
| 15 | 10,451,110 (탐색 29.6 s) | 닫히지 않음(최대 14) |

`b`가 1 늘 때 약 4배다. 완화 값은 기본 15, 병합 14로 기본 플래그 열거기 값과 같다.
검사 시간(`lake exe geo-cert-check`, 빠른 검사기, CPU 잠금 안, **측정**):

| 증명서 | 노드(분기+잎) | JSON | 파싱 | 검사 | 최대 RSS | 결과 |
|---|---|---|---|---|---|---|
| A 등급 10개 | 1–151 | 0.3–4.3 KB | 0 ms | 0–1 ms | – | VERIFIED |
| `xor2-default-b13` | 1,224,389 | 39.8 MB | 0.56 s | 16.7 s | 0.76 GB | VERIFIED |
| `xor2-default-b15` | 20,902,221 | 702 MB | 9.3 s | 390.1 s | 12.1 GB | **VERIFIED** |

`xor2-default-b15`의 방출(Rust 탐색 + JSON)은 28.6 s, 최대 RSS 2.2 GB. SHA-256
`dbac9fe2192e00db095d88ee2270cfde897be02375af516e48b0cc5166ec665a`(b13은 `5e10bffd…b8`). 증명서는 크기 때문에 커밋하지 않는다
(`target/` 아래, 재현 명령으로 다시 만든다). 느린 검사기 `checkCert`(표 없음)로는 b13이 251 s였다(빠른 검사기의 약 15배).

결론: **기본 Φ XOR2(이 인스턴스)의 모든 클래스 네트워크는 레버 + 비용 ≥ 15**가 실행 파일 신뢰 아래 Lean 검사기로 확인됐고,
`phi_cert_bound_default`로 기본 Φ 해의 블록 수 ≥ 15가 된다(인스턴스 일치는 **가정**). 이것은 8.3절의 열거기 값 15를
**논증**에서 **측정+증명됨(실행 파일 신뢰)**으로 올린다. G3/G4의 16은 이 사슬 밖이다(11.5).

### 14.5 남은 틈

- XOR2 16(G3 `xor2_survivor_bound`, G4)은 증명서에 없다. 그 값은 `ClassNet`만으로 나오지 않고 물리 수준 생존 정리가 필요하다.
  증명서 잎에 "이 노드 집합은 `GeoTight`의 목록 안"을 닫는 종류를 더하면 이어 붙일 수 있다(**논증**, 하지 않음).
- 지지 과부하·간섭(`GeoSupport`, `GeoInterfere`)과 토치·리피터 다중도는 쓰지 않는다. 쓰면 트리가 줄 가능성이 있다(**논증**).
- XOR2 15 트리는 천만 분기 규모(702 MB, 검사 6.5분)다. 압축 형식(잎의 절을 검사기가 규칙으로 재생성)은 하지 않았다. 병합 XOR2 14 증명서(약 530만 분기)는 방출·검사하지 않았다.
- 병합 모드의 Φ 판 사슬이 없다(위).

### 14.6 재현

```bash
cargo test --release --no-default-features --lib geo_cert::tests::geo_cert_a_tier_matches_enumerator
GEO_CERT_OUT=target/geo-cert GEO_CERT_ONLY=not,nor2,or2,and2,nand2 cargo test --release --no-default-features --lib geo_cert::tests::geo_cert_emit -- --ignored --nocapture
GEO_CERT_OUT=target/geo-cert-xor GEO_CERT_ONLY=xor2 GEO_CERT_MERGED=0 GEO_CERT_BOUND=15 cargo test --release --no-default-features --lib geo_cert::tests::geo_cert_emit -- --ignored --nocapture
python3 tools/geo_cert/to_lean.py target/geo-cert/*.json   # GeoCertExamples.lean 본문
cd formal && ~/.elan/bin/lake build && ~/.elan/bin/lake exe geo-cert-check ../target/geo-cert ../target/geo-cert-xor
```

### 14.7 G-cert2: 생존 잎과 더 강한 의무로 XOR2 16 (`GeoCert2.lean`, `GeoCert2Tight.lean`)

2026-12-08 추가(트랙 G-cert2). 14.5의 첫 틈(XOR2 16이 증명서 사슬 밖)을 닫는다. SAT은 쓰지 않는다.
Lean `formal/RedstoneFormal/Domain/{GeoCert2,GeoCert2Tight}.lean`(네임스페이스 `…Domain.GeoCert2`, `…Domain.TightBB`),
실행 파일 `lake exe geo-cert2-check`(`formal/GeoCert2Check.lean`), Rust 방출기 `spec_search/geo_cert.rs`의 `geo_cert2_emit`
(`#[cfg(test)]`, `#[ignore]`). `sorry`·`native_decide` 없음. 공리 가드는 `Audit.lean` 끝 "Track G-cert2" 절(16개, 표준 공리만;
`classNet_widen`은 `propext`만).

#### 14.7.1 설계 (논증)

생존 정리(G3–G5b, G-cert2의 `TightBB`)는 `ClassNet`이 아니라 S0 배치/Φ 해에 대한 정리다. 그래서 증명서 검사기는 규칙을
**뜻 없이** 들고 다니고, 건전성 정리는 규칙의 뜻을 가설로 받는다.

- `Rule tight L R val`. 묶은(tight) 규칙: 모든 노드가 `L` 안이고 `R`이 있으면 `입력 + 노드 수 + 1 ≤ B`.
  상위집합 규칙: `R`이 있으면 `val ≤ B`.
- 새 잎 `Tree2.sv i cls`. 경로의 참 노드가 `R`을 포함하면 닫힌다. 묶은 규칙에는 추가 조건이 붙는다: 참 노드가 `L` 안,
  `cls`가 유효하고 서로소이며 모든 멤버가 `L` 안, `b ≤ 입력 + |참 노드| + |cls| + 1`. `cls`는 나머지 노드에 대한 서로 다른 증인이다.
  상위집합 규칙은 `b ≤ val`만 본다.
- `check2_sound` (**증명됨**). `Matches I P`, `ClassNet P net`, `입력 + |net.nodes| ≤ B`, 모든 규칙의 `RuleHolds`, 그리고
  `checkCert2 I cs b rules t = true`이면 `b ≤ B`이다. `B`는 비용이 아니라 블록 수를 둘 수 있게 열어 둔다.
- `xorRules_hold` (**증명됨**). XOR2 규칙 13개 모두에 대해 Φ 사영 `proj w (phiSel w pw) 4 cells …`과 `B = blocks w cells`로
  `RuleHolds`가 성립한다. 규칙은 G3 `phi_xor2_survivor_bound`, G4 `phi_xorC/Da/Dc_bound`, G5a `phi_xorC5/C3_bound`,
  G5b `phi_xorB_set_bound`/`phi_xorBc_set_bound`/`phi_xorA_set_bound'`(`r∈{2,4}`, `o∈{D6,R6}`), 새 `TightBB.phi_xorBB_bound`에서 온다.
  사영 노드에서 `norm 4`가 항등이라는 `norm_nodesOf`/`presA_proj`가 다리다.
- **`phi_cert_bound_default'`** (**증명됨**). `phi_cert_bound_default`와 같은 가설(N=4)에 `I.inputs = [10, 12]`, `I.merged = false`를
  더한다. 이때 `checkCert2 I cs b xorRules t = true`이면 모든 기본 모드 Φ 해에 대해 `b ≤ blocks w cells`이다.

**더 강한 의무 `rkX`** (모두 Lean이 인스턴스에서 계산한다).

- 순위 블록 절. `blockA`를 순위 의무에도 넣는다(`blockA_ranked`). 근거: 블록 경우의 원천(토치·리피터·기여 더스트)은
  `case_src_ranked`로 순위가 더 낮다.
- 기여 절 `csA`(`cs = true`일 때). 블록 `S s h`의 경우 `k`마다 원천이 셋 중 하나다: 토치·리피터 원천, `h ⊆ x ⊆ s`이고 비트 `k`인 더스트
  `D x`, 비트 `k`이고 `l ⊆ h`인 부착 레버. 건전성은 `ContribStrong`(`GeoInterfere`)에서 온다(`csA_ranked`).
  기본 모드에서는 `proj_contribStrong`와 `wireRanked_of_phi_default`로 Φ 해에서 유도된다. 병합 모드의 `phi_cert2_bound_merged`는 `cs = false`로 진술되어 있지만, 그것은 필요가 아니다: 병합 사영의 `ContribStrong`은 `WireRanked` 없이 `MergedNet.proj_contribStrong_m`로 증명되어 있고, `Spec.spec_certIv_bound`는 병합 모드에서 `cs = true`를 쓴다(`docs/spec_relations.md` 8.1절).
- `rkX_sound`, `validX_sound` (**증명됨**). 빠른 검사기는 `checkCert2Fast_eq : checkCert2Fast … = checkCert2 …`(**증명됨**)이다.

**`TightBB` (새 생존 정리, 증명됨).** `xorNodesBB = {S(6,6), S(10,0), S(11,11), S(12,0), S(13,13), T2–T5, R2, R4, R6, D6, D10, D12}` 안에서
`S(13,13)`와 `D(10)`을 가진 묶은 배치는 없다(`xorBB_tight_false`). 증명 줄거리는 이렇다.

1. 비트 0을 가진 리피터 클래스가 없고, `T3`은 13에 들어가지 않는다. 그래서 `S(13,13)`의 경우 0 원천은 바로 아래의 `T(5)`다.
2. `T(5)`는 유일한 클래스 10 블록 `S(10,0)`에 매달린다.
3. 그 블록 위에는 `D(10)`이 있다(`dust_block`). 그래서 토치는 벽 토치이고, `D(10)`은 `S(13,13)`의 옆 이웃이다(`Tight4.adj_up`).
4. 따라서 `D(10)`은 경우 0에서 켜진다(`Local.dust_lit_of_strong_adj`). 그런데 클래스 10에는 비트 0이 없다.

이것은 G4 `xorDa_tight_false`의 첫 가지다. Φ 판은 `phi_xorBB_bound`다.

**형식 `geo-cert-text/2`.** 1행은 JSON 헤더이고 키는 `format, name, N, inputs, outputs, merged, vocab, bound, rules ("xor2"|"none"), contrib, table`이다.
그다음 줄은 노드를 자식 먼저 나열한다: `l C…`(잎, 절은 쉼표로 나눈 원자 번호, 빈 절은 `-`), `v i C…`(생존 잎), `s x`(분기).
JSON보다 작고 한 줄씩 스트리밍 파싱된다. 규칙 목록은 증명서가 아니라 검사기가 이름으로 고른다(`xorRules` 또는 `[]`).

#### 14.7.2 측정

b16 기본 Φ에서 남는 13노드 집합 수다(`GEO_CERT2_FAILS=1`, **측정**).

| 의무 | 실패 집합 | 탐색 |
|---|---|---|
| G-cert 완화 + 생존 규칙 | 150 | 119 s, RSS 5.8 GB |
| + 기여 절 `csA` | 58 | 46 s |
| + 순위 블록 절 | 4 (모두 `xorNodesBB`, `S(13,13)`·`D(10)` 포함) | 90 s, RSS 2.8 GB |
| + `TightBB` 규칙 | **0** | 89 s |

증명서와 검사 결과다(CPU 잠금 안, **측정**).

| 증명서 | 분기 | 노드 | 생존 잎 | 텍스트 | 방출 | 파싱 | 검사 | 최대 RSS(검사) | 결과 |
|---|---|---|---|---|---|---|---|---|---|
| `xor2-default-b16` | 20,340,908 | 40,681,817 | 79 | 387 MB | 89 s(RSS 3.7 GB) | 15.1 s | 935.8 s | 3.5 GB | **VERIFIED** |
| `xor2-merged-b14` | 5,574,012 | 11,148,025 | 0 | 122 MB | 24 s(RSS 0.8 GB) | 4.8 s | 193.7 s | 1.1 GB | **VERIFIED** |

SHA-256은 b16 `affb30c60f133a7ff5710f26cbd2e818c1bc68380cc7bd6e93682412f31744ec`, 병합 b14 `f6967c81c430ed265cfce7075dee3632de4010b547f49337ae6bb8f05fdf574d`다. 증명서는 크기 때문에 커밋하지 않는다.

결론은 둘이다.

- **기본 Φ XOR2 2x6x4의 모든 Φ 해는 블록 ≥ 16**이다. `phi_cert_bound_default'`가 정리이고, 증명서 확인은 실행 파일을 신뢰한
  **측정**이다(인스턴스 일치는 14.3처럼 **가정**). 생존 정리는 이제 한 사슬 안에 있다.
- **병합 Φ XOR2의 블록 ≥ 14**는 `phi_cert2_bound_merged`로 얻는다. `GeoMergedNet.phi_projects_to_merged_network`(`WireRanked` 없음) →
  `classNet_widen`(`ClassNetM`의 `RepSrcM` 간선을 리피터 더스트로 넓혀 `ClassNet`으로) → `check2_sound`로 이어진다. 이것으로 14.5의
  "병합 모드의 Φ 판 사슬이 없다"가 닫힌다. 같은 파일의 `phi_cert_bound_merged`는 옛 `checkCert`(geo-cert/1) 증명서를 병합 Φ에 잇는다.

#### 14.7.3 b17 (측정 + 외삽)

b17 실패 집합은 73개다(탐색 321 s, RSS 9.5 GB, **측정**).

- 13노드 4개. 위의 BB 집합으로, `TightBB`는 +1만 주므로 16에서 멈춘다. +2(묶은 배치도, 여유 한 칸 배치도 없음)가 필요하다.
- 14노드 69개. 분류는 다음과 같다.

| 개수 | 특징 노드 |
|---|---|
| 16 | `S(11,11)`, `D(12)`, `D(5)`, `R(10)` |
| 16 | `S(13,13)`, `D(10)`, `D(3)`, `R(12)` |
| 8 | `S(13,13)`, `D(10)`, `D(12)`, `D(3)`, `S(12,0)` |
| 8 | `S(11,11)`, `D(10)`, `D(12)`, `D(5)`, `S(10,0)` |
| 13 | `S(13,13)`, `S(11,11)`, `D(10)`, `D(12)`, `S(10,0)`, `S(12,0)` (±`R10`/`R12`) |
| 4 | `S(13,13)`, `S(11,11)`, `R(10)`, `R(12)` |
| 4 | 두 하위 경우: `S(12,0)`+`D(12)`+`R(10)`, 그리고 `S(10,0)`+`D(10)`+`R(12)` |

입력 대칭(`swNode`)으로 짝을 이룬다. 새 생존 정리 묶음(더스트 `D(3)`/`D(5)` 계열, 두 더스트 +2)이 있어야 하므로 이 트랙에서 하지 않았다.

크기를 외삽하면(**논증**), 분기가 `b`마다 약 4배이므로 b17은 약 8천만 분기, 텍스트 약 1.5 GB, 검사 약 1시간, RSS 약 14 GB다
(b16 실측의 4배). 메모리가 64 GB이므로 형식을 압축하지 않아도 가능한 범위다.

#### 14.7.4 남은 틈

- b17에는 위 73개 집합의 생존 정리가 필요하다.
- 증명서 확인은 컴파일된 `checkCert2Fast`와 텍스트 파서를 믿는다(커널 `decide` 아님).
- 인스턴스 일치(`hin`, `hvoc`, `hout'`)는 정리의 가정이다.
- 병합 모드는 기여 절을 쓸 수 없다(`ContribStrong` 미증명). 그래서 병합 b14 트리는 순위 블록 절만 더해지고 줄지 않는다(G-cert 533만 → G-cert2 557만 분기, **측정**).

#### 14.7.5 재현

```bash
GEO_CERT2_BOUND=16 GEO_CERT2_FAILS=1 GEO_CERT2_OUT=target/geo-cert2 cargo test --release --no-default-features --lib geo_cert2_emit -- --ignored --nocapture  # 실패 집합만
GEO_CERT2_BOUND=16 GEO_CERT2_OUT=target/geo-cert2 cargo test --release --no-default-features --lib geo_cert2_emit -- --ignored --nocapture
GEO_CERT2_MERGED=1 GEO_CERT2_BOUND=14 GEO_CERT2_OUT=target/geo-cert2-m cargo test --release --no-default-features --lib geo_cert2_emit -- --ignored --nocapture
cd formal && ~/.elan/bin/lake build && ~/.elan/bin/lake exe geo-cert2-check ../target/geo-cert2 ../target/geo-cert2-m
```
(`GEO_CERT2_CONTRIB=0`은 기여 절을 끄고, `GEO_CERT2_RULES=0`은 규칙을 끈다.)
## 15. G6: 예산 17의 XOR2 노드 집합 (`GeoTight6.lean`)

2026-12-08 추가. 목표는 XOR2 기본 Φ 2x6x4 하한 17 → 18이었다. **목표에 닿지 못했다**: XOR2는 17 그대로다.
대신 G5b 정리를 일반 목록으로 쓰는 평가기 규칙을 더해 예산 17의 집합 173개 중 6개를 없앴고, 부수 효과로
**XNOR2 기본 Φ 하한이 15 → 16**이 됐다(정리는 출력에 의존하지 않는다). 남은 167개를 분류하고 막힌 곳을 적는다.
SAT는 한 번도 돌리지 않았다. 분류 기호는 앞 절과 같다.

### 15.1 준비: `Options::default`

`geo_bound::Options`에 `impl Default`(모든 플래그 끔, `max_visits: 0`)를 두고 저장소의 구조체 리터럴을 모두
`Options { <켠 필드>, ..Options::default() }`로 바꿨다(`geo_bound.rs`, `fast_opt_status.rs`, `survivor_embed.rs`,
`geo_cert.rs`, 값은 같다). 새 플래그가 모든 리터럴을 건드려 생기던 병합 충돌을 없애려는 것이다. 별도 커밋이다.

### 15.2 예산 17의 집합 (측정)

`GEO_INTERFERE=1 GEO_XOR_TIGHT4=1 GEO_XOR_TIGHT5R=1 GEO_XOR_SLACK_B=1 GEO_XOR_SLACK_A=1 GEO_ONLY=xor2 GEO_BUDGET=17`
(`geo_node_sets`, 88 s, 7,103만 방문): 값 17인 집합 **173개**. 모두 값이 정확히 17이다.
분류는 `tools/geo_bound/g6_classify.py`(장부 계산)로 했다. "여유"는 17블록에서 레버와 노드마다 칸 하나를 빼고 남는 칸 수다.

| 노드 수 | 여유 | 수 | 뜻 |
|---|---|---|---|
| 15 | 0 | 76 | 빡빡함(G3–G4 꼴). 노드 목록이 기존 빡빡한 정리(`xorNodes`, `xorNodesC`, `Da/Dc`, `C5/C3`)의 우주 밖 |
| 14 | 1 | 81 | 여유 칸 하나(G5b 꼴). 13노드 핵심 + 노드 하나, 또는 핵심 없음 |
| 13 | 2 | 16 | 여유 칸 둘. G5b의 A 4개, B 4개, Bc 4개(값 17은 G5b 규칙)와 BB 4개(레버 블록 둘 다 위에 가루, 값 17은 G2의 `clash` 2) |

173개 중 148개가 13노드 핵심(A = `xorA r o`, B = `xorB r o`, Bc = B의 입력 거울, BB = `S(a,0)`·`D(a)`·`S(c,0)`·`D(c)`)을 포함한다.
나머지 25개는 핵심이 없다(가루 `D(3)`, `D(5)`, `D(2)`+`D(4)`로 강한 블록을 대신하는 경로 23개, `S(9,9)`+`T(6)`+`T(9)` 2개).

### 15.3 정리 (`GeoTight6.lean`)

G5b의 `xorA_bound`, `xorB_bound`는 13노드 집합에 한정되지 않는다. 우주(`xorNodes` 또는 `xorBAll`) 안의 **아무 목록**
`L`이 결정적 노드 다섯 개를 가지면 `levers + |L| + 2 ≤ blocks`다. G5b 평가기 규칙은 `|L| = 13`에만 썼다.

| 정리 | 내용 | 상태 |
|---|---|---|
| `xorA_gen_bound` | `L ⊆ xorNodes`, `S(13,13)`, `S(11,11)`, `S(12,12)`, `S(10,10)`, `S(6,6)` ∈ `L`, `D(6)`·`R(6)` 둘 다는 아님, 투영이 `L`을 포함 ⇒ `levers + |L| + 2 ≤ blocks`. `TightFreeC` 가정은 G5a 정리로 지움 | **증명됨**(무조건) |
| `xorBc_gen_bound` | B의 입력 거울을 일반 목록으로: 투영이 `L.map swNode`를 포함하면 같은 하한. 경우 1↔2와 레버를 바꿔 `xorB_bound`에 넘김 | **증명됨**(무조건) |
| `phi_xorA_gen_bound`, `phi_xorB_gen_bound`, `phi_xorBc_gen_bound` | 기본 Φ 해에 바로 적용(G2와 같은 Φ 가정만) | **증명됨** |

B 쪽 일반 목록은 G5b의 `xorB_bound` 그대로다. 공리 가드 5개(`Audit.lean` "Track G6"), 표준 공리만.
`sorry`, `native_decide` 없음. 파일 단독 빌드 0.2 s(증명은 G5b 정리에 넘김).

### 15.4 평가기 플래그 `xor_slack_gen`

`Options.xor_slack_gen`(`GEO_XOR_SLACK_GEN=1`): XOR2 레버(`{0xa, 0xc}`)에서 잎 노드 `N`에 대해 `L = N ∩ xorNodes`(A),
`N ∩ xorBAll`(B), `swap_ab(N) ∩ xorBAll`(Bc)를 만들고, 결정적 노드 다섯 개를 가지면 값을 `levers + |L| + 2`로 올린다
(`D(6)`, `R(6)`이 둘 다 있으면 `R(6)`을 뺀 길이). 건전성(**논증**): 투영 노드 `R ⊇ N ⊇ L`이라 정리의 가정
(`L ⊆` 투영)이 선다. `xor_slack_a`/`xor_slack_b`(`|L| = 13`)를 포함한다. `fast_opt_status.rs`의 `lean_backed`가
기본 모드에서 켠다. `interference_bound_within_known_optima_small`(새 플래그 켬),
`enumeration_matches_sat_class_bound_small`, `merged_rep_src_is_a_relaxation_small`이 통과한다(**측정**).

| 인스턴스 (기본 Φ) | G5b (13.3절) | G6 `t5r` + slack A/B + gen (시간) | 알려진 최적 |
|---|---|---|---|
| NOT / NOR2 / OR2 / AND2 / NAND2 / AND3 | 3 / 4 / 4 / 9 / 9 / 13 | 같음 (≤ 15 ms) | |
| XOR2 2x6x4 | 17 | **17** (90.1 s, 4,530만 방문) | 20 |
| **XNOR2** | 15 | **16** (4.8 s, 392만 방문) | 모름 |
| MUX 3x6x4 | 18 | 18 (6.1 s) | 18 |

XNOR2가 오른 이유: 예산 15의 생존 집합 둘은 A 핵심에서 `R(r)` 하나와 출력 노드를 뺀 12노드 + 출력 토치 `T(9)`이다
(`L = N ∩ xorNodes`가 12노드이고 다섯 블록을 가진다). `xorA_gen_bound`는 출력이 무엇이든 성립하므로 값이
`2 + 12 + 2 = 16`이 된다. 예산 16에서 XNOR2는 18개 집합이 남는다(노드 13개 6, 14개 12, **측정**).

예산 17의 XOR2: 173 → **167개**(139 s). 없어진 6개는 노드 14개, `L`이 14노드인 것(A + `R(2)`·`R(4)` 둘 다 2개,
B + `R(4)` 2개, Bc + `R(2)` 2개)이다.

### 15.5 남은 167개와 막힌 곳 (측정 + 논증)

| 무리 | 수 | 막힌 곳 |
|---|---|---|
| 핵심 + 우주 밖 노드 하나(여유 1) | 75 중 66 | 추가 노드 `x`: A에 `R(3)`/`R(5)`(G5a 경로), `D(10)`/`D(12)`(우주 밖 가루), `S(2,2)`/`S(4,4)`, `D(6)`과 함께 `R(6)`; B에 `R(3)`, `R(5)`, `R(10)`, `R(6)`, `S(2,2)`/`S(4,4)`; BB + `R(3)`/`R(5)`. 각 `x`마다 `Slack` 구조의 우주(`xorAll`)와 분류 보조정리(`torch_cls`, `rep_cls`, `solid_cls`, `s6_src`, `A_back`, …)가 바뀐다. 예: `D(10)`이 있으면 `A_dust3`(경우 3에 켜진 가루 없음)와 `A_back`(`R(10)`의 뒷칸)이 깨진다. `D(10)`의 받침이 `S(10,10)`이고 `~a`가 그 블록의 벽 토치면 G4 창으로 죽지만(**논증**), 여유 칸이 받침·토치 받침·`R(5)`가 되는 갈래가 각각 새 기하를 요구한다 |
| 핵심 없음, 여유 1 | 9 | 가루 `D(3)`/`D(5)`로 `S(11,0)`/`S(13,0)`를 켜는 경로. G4 `Da`와 비슷한 새 구조 |
| 빡빡함(노드 15개) | 76 | 여유 칸은 없지만 노드 목록이 기존 우주 밖이다. G4처럼 목록마다 빡빡한 정리가 필요하다(`XorTight` 꼴 분류 보조정리를 새 우주로 다시 증명) |
| 여유 2(노드 13개) | 16 | A/B/Bc 12개는 여유 칸 둘. G5b의 비둘기집(`src3_list`: 경우 3에 강하게 켜진 블록 ≤ 4)이 여유 칸 하나가 `R(10)`이면 깨진다(블록이 다섯이 될 수 있음). BB 4개는 `clash` 칸 둘이 정해진 빡빡한 꼴 |

그래서 18에는 집합별 증명이 아니라 **여유 칸 수에 일반적인 도구**가 필요하다(**논증**). 후보:

1. `Slack`을 우주 매개변수로 일반화하고 분류 보조정리를 우주 목록에서 `decide`로 만드는 생성기(G5a의 `g5a_rt_geom.py`처럼).
   그러면 "핵심 + `x`" 66개가 `x`별 기하 정리 몇 개로 줄어든다(**미검증**).
2. 여유 칸 둘: `Slack2`(`e₁`, `e₂`)와 비둘기집의 강화(경우 3 원천을 레버 둘 + `R(10)`/`R(12)` 칸 수로 세기).
   핵심 포함 집합 148개는 모두 핵심의 "여유 2" 정리 하나씩(A, B, BB)으로 닫힌다(포함 관계, `L =` 핵심이면 17블록 = 여유 2).
3. G-cert(14절)의 증명서 잎에 물리 수준 정리를 붙이는 쪽으로 열거 자체를 Lean 검사로 바꾸기.

### 15.6 신뢰 기반 (갱신)

| 고리 | 상태 |
|---|---|
| 일반 목록 `L`이면 `levers + |L| + 2 ≤ blocks`(A, B, Bc, Φ 판) | **증명됨** |
| 잎 노드 `N ⊆` 투영이므로 `N ∩ 우주`가 정리의 `L` | **논증**(13.3절과 같은 꼴) |
| XNOR2 기본 ≥ 16 | 위 둘 + 열거 완전성(**논증**, D1–D9, D11) + Φ 옮겨 적기(**가정**, `lean_rule_drift`) |
| XOR2 기본 ≥ 17 | 13절 그대로. 18은 미해결(남은 167개) |

### 15.7 재현

```bash
cd formal && ~/.elan/bin/lake build
GEO_INTERFERE=1 GEO_XOR_TIGHT4=1 GEO_XOR_TIGHT5R=1 GEO_XOR_SLACK_B=1 GEO_XOR_SLACK_A=1 GEO_ONLY=xor2 GEO_BUDGET=17 cargo test --release --no-default-features --lib geo_bound::tests::geo_node_sets -- --ignored --nocapture > sets17.txt
python3 tools/geo_bound/g6_classify.py sets17.txt
GEO_INTERFERE=1 GEO_XOR_TIGHT4=1 GEO_XOR_TIGHT5R=1 GEO_XOR_SLACK_B=1 GEO_XOR_SLACK_A=1 GEO_XOR_SLACK_GEN=1 GEO_ONLY=xor2 GEO_BUDGET=17 cargo test --release --no-default-features --lib geo_bound::tests::geo_node_sets -- --ignored --nocapture
GEO_CONFIGS=t5r GEO_MERGED=0 GEO_XOR_SLACK_B=1 GEO_XOR_SLACK_A=1 GEO_XOR_SLACK_GEN=1 GEO_ONLY=not,nor2,or2,and2,nand2,xnor2,mux,and3 cargo test --release --no-default-features --lib geo_bound::tests::geo_bound_values -- --ignored --nocapture
```

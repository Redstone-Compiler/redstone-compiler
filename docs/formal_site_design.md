# `/formal` Lean 형식화 시각화 페이지 설계

상태: **구현함**(7절 "구현 결과"). 옆 페이지 `/status/`(증명·측정·논증·가정 상태)는 8절. 1–6절은 구현 전 설계이고, 구현은 사용자 결정에 따라
첫 화면을 "전체 정리·정의 의존 그래프"로 바꿨다(7.1절). 설계와 다른 점은 7절에 적었다.

대상 URL: <https://redstone-compiler.github.io/redstone-compiler/formal/>

목적: `formal/` Lean 프로젝트([lean_exact_placer_verification.md](lean_exact_placer_verification.md))가
**무엇을 증명했고, 무엇에 기대며, 무엇을 아직 증명하지 않았는지**를 Lean을 설치하지
않은 사람도 브라우저에서 확인하게 한다. 문서(`docs/lean_*.md`)는 서술을, 페이지는
Lean 환경에서 기계적으로 뽑은 사실(정리 이름, 진술, 의존, 공리, 위치)을 맡는다.
페이지의 모든 숫자와 목록은 CI의 `lake build` 결과에서 나오므로 문서보다 늦게 낡지 않는다.

## 요약 (추천안)

| 항목 | 추천 |
|---|---|
| 첫 화면 | "증명 지도": 목표 G1/G2/G3 카드 + 로드맵 M0–M6 띠 + 모듈 DAG(12개 노드). 정리 전체 그래프는 첫 화면에 그리지 않는다 |
| 데이터 추출 | `formal/`에 `lean_exe site-export`를 추가하고 `Environment`를 직접 순회해 JSON 생성. doc-gen4·LeanInk·Alectryon은 쓰지 않는다 |
| 분류·로드맵·미증명 목록 | 손으로 쓰는 `formal/site/catalog.toml`. export가 이름 존재를 검사해 오타·삭제 시 빌드 실패(Audit와 같은 드리프트 방지) |
| 사이트 통합 | `tools/nbt-viewer`의 Vite **멀티 페이지 입력**으로 `formal/index.html`을 추가. SPA 라우트는 쓰지 않는다 |
| CI | 같은 워크플로에 `formal-data` job 추가(elan 설치 + `lake build` + `lake exe site-export`), 산출 JSON을 artifact로 넘김. `paths`에 `formal/**` 추가 |
| 레이아웃 | 모듈 DAG와 정리 하나의 **ego 그래프**(조상·자손 k단계)만 그린다. 이미 의존성에 있는 `@viz-js/viz`(Graphviz `dot`)로 계층 배치. 力 그래프는 쓰지 않는다 |
| v0 | export + 검색 가능한 정리 표(진술·공리·소스 링크). 그래프 없음. 반나절 |

## 1. 보여줄 것

### 1.1 대상 데이터

| 데이터 | 출처 | 비고 |
|---|---|---|
| 모듈 목록과 모듈 import 그래프 | `Environment.header.moduleNames`, 각 모듈의 import | `RedstoneFormal.*`만 |
| 정의/정리 노드: 이름, 종류(theorem/def/inductive/structure/instance), 모듈, 줄 범위 | `env.constants`, `findDeclarationRanges?` | 자동 생성 상수(`match_`, `proof_`, `casesOn`, `noConfusion` 등) 제외 |
| 진술 | `ppExpr ci.type` (notation 확장을 불러와야 `∧`, `↔`, `≠`로 보인다) | 정리는 진술 전체, def는 타입만 |
| docstring | `findDocString?` | 마크다운 그대로 |
| 의존 간선 | `ci.type.getUsedConstants`(진술이 쓰는 것)와 `ci.value?.getUsedConstants`(증명이 쓰는 것)를 **따로** | "진술 의존"과 "증명 의존"은 의미가 다르다. 정리 카드에서 둘을 나눠 보인다 |
| 사용 공리 | `Lean.collectAxioms` | `sorryAx`·`Lean.ofReduceBool`이 보이면 빨간 배지(현재 0개여야 한다) |
| 공리 감사 대상 여부 | `Audit.lean`의 `#print axioms <이름>` 줄 | 164개. 소스 텍스트를 정규식으로 읽는다. "headline 정리" 표시로 쓴다 |
| GitHub 소스 링크 | `https://github.com/Redstone-Compiler/redstone-compiler/blob/<sha>/formal/<경로>#L<시작>-L<끝>` | `<sha>`는 빌드한 커밋. master 링크는 줄이 밀리므로 쓰지 않는다 |
| 분류, 로드맵, 미증명 목록 | `formal/site/catalog.toml`(손으로 작성, 2절) | 기계로 뽑을 수 없는 해석 |

### 1.2 정리 분류

분류는 이름 규칙으로 먼저 자동 부여하고, `catalog.toml`이 덮어쓴다. 현재 이름
규칙이 대부분을 맞힌다.

| 분류 | 자동 규칙 (초안) | 예 |
|---|---|---|
| 해 보존 G2 | `*_preserving*`, `L1`, `L2_*`, `C04`, `C12_*`, `regionCut_*` | `C12_preserving`, `regionCut_preserving` |
| 반례 | `*_not_preserving*`, `*_fails`, `*_counterexample`, `*_rejects_*` | `L2_not_preserving_mergedDust`, `graphMask_L1_fails`, `eager_strong_counterexample` |
| 물리 의미론 | 모듈 `Physics`, `Examples`, `DiffFixtures`, (M4) `Tick`, `Uniqueness`, `Convergence`, `TickExamples` | `inverter_settled`, `burnoutWorld_rejects_rust` |
| G1 조각 S-a / S-b / S-c | catalog에서 지정(S-b: `Uniqueness`, S-c: `Convergence` 등). 진술만 있고 증명 없는 조각은 "진술만" 상태 | 4.4절의 분해 |
| 후보 C01–C48 판정 | 이름 `C\d\d`로 묶음. `_preserving` 있으면 증명, `_not_preserving` 있으면 반박, 둘 다 없으면 범위 밖(이유는 catalog) | 48칸 격자(1.4절) |
| 모드별 성립 표 | `Modes.lean`의 `*_implied_iff`와 named mode(`formula`, `mergedDust`, `busLabel`, `graphMask`, `graphMaskBus`) | 1.4절 |
| 인코딩·명세 | 모듈 `Encoding`, `Phi`, `Modes` 중 위에 안 걸린 것 | `rule_iff_soundnessOn` |
| 보조 lemma | 나머지 정리 | — |

### 1.3 첫 화면

사용자가 처음 보는 것은 "이 트랙이 어디까지 왔는가"여야 한다. 정리 수백 개짜리
그래프는 정보가 아니라 소음이므로 첫 화면에 두지 않는다.

```text
┌──────────────────────────────────────────────────────────────────────────┐
│ Redstone Exact placer — Lean 형식화        [검색: 정리·정의 이름/진술  ] │
│ commit 60e0997 · Lean v4.36.0 · 정리 228 · 정의 384 · sorry 0 · native 0 │
├──────────────────────────────────────────────────────────────────────────┤
│ 목표                                                                      │
│ ┌─────────────┐ ┌─────────────────────────┐ ┌─────────────┐               │
│ │ G1 soundness│ │ G2 가지치기 completeness│ │ G3 가속      │               │
│ │ 조합 회로   │ │ 증명 n · 반례 n         │ │ 측정 안 함   │               │
│ │ S-a ○ S-b ● │ │ 범위 밖 n               │ │              │               │
│ │ S-c ●       │ │                         │ │              │               │
│ └─────────────┘ └─────────────────────────┘ └─────────────┘               │
├──────────────────────────────────────────────────────────────────────────┤
│ 로드맵  M0 ■ M1 ■ M2 ◧ M3 ◧ M4 ◧ M5 ◧ M6 □       (■완료 ◧부분 □시작 전)│
├──────────────────────────────────────────────────────────────────────────┤
│ 모듈 지도 (클릭하면 모듈 안 정리 목록·그래프)                               │
│   Phi ──► Modes ──► Encoding                                              │
│    │  └─► Lemmas ──► Candidates ◄── Order ◄── RegionCut                   │
│    └─► Physics ──► Examples, DiffFixtures                                 │
├──────────────────────────────────────────────────────────────────────────┤
│ 증명하지 않은 것 (7)                          ▸ 펼치기                    │
└──────────────────────────────────────────────────────────────────────────┘
```

(숫자는 예시. 실제 값은 export가 채운다.)

첫 화면 아래 탭: **정리 목록**(표), **후보 C01–C48**(격자), **모드 표**, **미증명**.
정리 하나를 열면 정리 페이지(1.5절)로 간다.

### 1.4 표 두 개

후보 격자: 6×8 칸, 칸마다 `C01`…`C48`, 색은 증명/반박/범위 밖, 모드 조건이 있으면
작은 표식. 칸을 누르면 `Cxx`, `Cxx_sig`, `Cxx.clause`, `Cxx_preserving*`,
`Cxx_not_preserving*`를 한 카드에 모아 보인다. 판정 근거 설명은
[exact_placer_derived_lemmas.md](exact_placer_derived_lemmas.md)의 "Lean 판정" 표로 링크.

모드 표: 행은 L1·L2·C04·C12(이후 늘어남), 열은 named mode 5개, 칸은 성립/불성립과
그것을 증명한 정리(`graphMask_L1_fails` 등). 칸 값은 손으로 쓰지 않는다. export가
RedstoneFormal을 링크하므로 `Mode.forward`/`Mode.reverse` 같은 Bool 함수를 **직접 호출**할 수
있다. `*_implied_iff`의 우변을 Bool 함수로 둔 `impliedB : Mode → Bool`을 Lean에 추가하고
`impliedB m = true ↔ Implied m`을 증명해 두면, 표의 칸은 증명된 판정 함수를 실행한 값이 된다.
v0에서는 catalog에 칸과 근거 정리 이름만 적고, export는 그 정리가 존재하는지만 검사한다.

### 1.5 정리 페이지

```text
RedstoneFormal.eager_founded                     theorem · Order.lean L120–L171 ↗
분류: G2 / 순서·Founded       공리: propext, Classical.choice, Quot.sound   [Audit ✓]
────────────────────────────────────────────────────────────────────────────
docstring (마크다운)
────────────────────────────────────────────────────────────────────────────
진술 (pp, 접기 가능, 이름에 hover하면 정의 미리보기)
  ∀ {Cell Case} {m} {cfg} {K} {T} {E} {J}, EagerPhi m cfg K T E J →
    cfg.RankOn → cfg.StageOn → (…) → ∀ q, Founded (…) (E.powered q)
────────────────────────────────────────────────────────────────────────────
진술이 쓰는 정의 (12)        증명이 쓰는 정리 (9)        이것을 쓰는 정리 (3)
────────────────────────────────────────────────────────────────────────────
의존 그래프 (ego, 위로 2단계·아래로 1단계)  [단계 ±] [정의 숨김] [모듈로 묶기]
```

### 1.6 증명하지 않은 것

이 페이지의 가장 중요한 정직성 장치다. 세 출처를 합친다.

1. catalog의 `[[unproved]]` 항목: 요약 절의 "증명하지 않은 것" 목록(G1 정리 전체, rsdsl↔Lean Φ
   일치, 인코딩 가설의 Rust 성립, native 절, 물리 의미론과 Minecraft·Rust의 일치, 범위 밖 후보,
   일부 모드의 순서 결과). 각 항목에 "대신 무엇으로 확인했는가"(해시 드리프트 검사, Rust 테스트,
   차등 테스트 P1 측정 등)와 문서 링크.
2. **진술만 있는 조각**: catalog가 G1 조각으로 지정한 `def ... : Prop` 중, 그것을 결론으로
   갖는 정리가 environment에 없는 것. export가 자동 판정한다.
3. 공리 경고: `sorryAx`, `Lean.ofReduceBool`, 표준 3개 밖의 공리를 쓰는 상수(현재 0, Audit이 막는다).
   0이어도 "0"으로 표시해 확인된 사실임을 보인다.

## 2. 데이터 추출

### 2.1 도구 비교

| 도구 | 주는 것 | 이 프로젝트에서의 문제 |
|---|---|---|
| **doc-gen4** | 모듈별 API HTML, 선언·docstring·소스 링크, 검색 | 의존 간선·공리를 주지 않는다. 의존 프로젝트로 추가해야 하고 Lean core(Init/Std/Lean) 문서까지 함께 생성해 수천 모듈·수십 분 규모가 된다. 산출물이 HTML이라 우리 그래프 UI와 합치기 어렵다. 외부 링크 대상으로는 쓸 수 있다 |
| **LeanInk / Alectryon** | 파일 단위로 증명 중간 상태(goal)를 주석한 HTML | 질문이 다르다(증명 한 줄씩 읽기). 의존 그래프 없음. LeanInk는 유지보수가 끊긴 상태라 Lean 버전 추적이 부담. v3 이후 "증명 읽기" 기능 후보 |
| **leanblueprint** (plasTeX) | LaTeX blueprint에서 정리 의존 그래프와 증명 상태 색칠 | 진술을 LaTeX로 다시 써야 하고 Python+LaTeX 툴체인. 의존 그래프를 손으로 `\uses`로 적는다. 시각화 아이디어(상태 색, 그래프)는 차용한다 |
| `importGraph`(`lake exe graph`) | 모듈 import 그래프(dot) | 모듈 단위뿐. Batteries 의존 |
| **자체 `lean_exe site-export`** | 위 1.1의 모든 것을 우리 스키마의 JSON으로 | 메타프로그램 약 150–250줄을 우리가 유지. Lean 버전 업 때 API 이름 변화 가능 |

**추천: 자체 export.** 이유:

* Mathlib 없는 15개 안팎 모듈 프로젝트라 environment 전체 순회가 1초 안에 끝난다(측정, 2.3절).
  doc-gen4가 해결하는 규모 문제(수만 선언의 검색·HTML 분할)가 여기엔 없다.
* 필요한 데이터 중 의존 간선(진술/증명 분리), 공리, Audit 여부, 분류 검증은 어떤 기성 도구도 주지 않는다.
* 이미 `formal/`에 `diff-check`라는 `lean_exe`가 있어 같은 패턴이다. 외부 의존을 늘리지 않는다
  (`lake-manifest.json`이 비어 있는 상태 유지).
* export가 RedstoneFormal을 링크하므로 모드 표 같은 계산 가능한 값을 Lean 함수 호출로 얻는다.

### 2.2 export 설계

`formal/lakefile.toml`:

```toml
[[lean_exe]]
name = "site-export"
root = "SiteExport"
supportInterpreter = true   # importModules/ppExpr 용
```

`defaultTargets`에는 넣지 않는다(일반 `lake build` 시간을 늘리지 않게). CI는
`lake build && lake exe site-export --out ../site-data/formal.json --sha $GITHUB_SHA`.

동작:

1. `enableInitializersExecution` 후 `importModules #[RedstoneFormal] (loadExts := true)`.
   `loadExts := false`면 notation 확장이 없어 진술이 `And (Eq ..)` 꼴로 나온다(프로토타입에서 확인).
   `main`은 `unsafe def`여야 한다.
2. `RedstoneFormal.*` 모듈에 속한 상수만, 내부 이름(`isInternalDetail`)과 자동 생성 접미사 제외.
   구조체 projection·생성자는 부모 노드에 접어 넣는다.
3. 노드별 진술(`ppExpr`, 폭 100), 진술 의존, 증명 의존, docstring, 선언 범위, `collectAxioms`.
4. `Audit.lean` 텍스트에서 `#print axioms (\S+)`를 모아 headline 플래그.
5. `formal/site/catalog.toml`을 읽어 이름 존재를 검사하고(없으면 exit 1), 분류·로드맵·미증명 목록을 합친다.
6. 출력: 하나의 `formal.json`(아래 스키마). 크기는 진술 포함 약 0.5–1 MB, gzip 후 100–200 KB 예상.

```jsonc
{
  "meta": { "sha": "…", "lean": "v4.36.0", "generated": "…" },
  "modules": [{ "name": "RedstoneFormal.Order", "file": "formal/RedstoneFormal/Order.lean",
                "imports": ["RedstoneFormal.Phi"], "doc": "…" }],
  "decls": [{ "id": 17, "name": "RedstoneFormal.eager_founded", "kind": "theorem",
              "module": 7, "range": [120, 171], "statement": "…", "doc": "…",
              "typeDeps": [3, 9], "proofDeps": [12, 40], "axioms": ["propext", "…"],
              "audited": true, "category": "G2", "auto": false }],
  "candidates": [{ "id": "C12", "verdict": "proved", "decls": [..], "note": "…" }],
  "modeTable": { "modes": ["formula", …], "rows": [{ "lemma": "L1", "cells": [{ "holds": true, "by": 88 }] }] },
  "roadmap": [{ "id": "M3", "status": "partial", "prs": [75], "summary": "…" }],
  "unproved": [{ "title": "…", "checkedBy": "…", "doc": "docs/…md#…" }]
}
```

간선은 id 배열로 저장해 이름 반복을 피한다.

### 2.3 프로토타입 측정 (master `60e0997`, M3·M4 머지 전)

부록 A의 `lean --run` 스크립트로 측정했다.

| 항목 | 값 |
|---|---|
| `RedstoneFormal.*` 상수(내부 이름 제외, ctor/rec 제외) | 1037 (theorem 383, def 615, inductive 39) |
| 그중 선언 범위가 있고 자동 생성 접미사가 아닌 "사용자 선언" | **651** (theorem 228, def/instance 384, inductive 39). instance 30 포함 |
| 사용자 선언 사이 의존 간선(진술+증명 합집합) | **3018** (평균 출차수 4.6) |
| 모듈 사이 간선 | 1664개, 모듈 쌍으로는 14개 |
| docstring 있는 정리 | 125 / 228 |
| 의존 최장 경로 | 12 |
| 정리 하나의 최대 전이 조상 수 | 56 (`DiffFixtures`의 물리 정리) |
| 진입차수 상위(허브) | `Electrical` 191, `Feed` 115, `Source` 96, `Mode` 94, `Torches` 94, `Sink` 88 |
| Audit 가드 | 164개. 공리 분포: `[propext]` 60, `[propext, Quot.sound]` 38, `[propext, Classical.choice, Quot.sound]` 27, `[Quot.sound]` 8, 나머지는 여러 줄 메시지 |
| 순회 시간 | 1.1 s (import 포함), 진술 pp 3개 0.9 s |
| `lake build` (clean, 로컬 macOS) | 5.8 s |
| JSON(진술 없음, 1037 노드) | 317 KB |

모듈별 사용자 선언:

| 모듈 | theorem | def | inductive |
|---|---|---|---|
| Candidates | 91 | 84 | 8 |
| Order | 33 | 68 | 9 |
| Physics | 3 | 73 | 6 |
| Modes | 36 | 48 | 3 |
| Encoding | 28 | 27 | 3 |
| Phi | 0 | 36 | 6 |
| DiffFixtures | 8 | 24 | 0 |
| Lemmas | 16 | 7 | 1 |
| RegionCut | 6 | 9 | 2 |
| Examples | 5 | 9 | 0 |
| Preservation | 2 | 0 | 0 |

시사점: 노드 650, 간선 3000은 한 화면에 그리면 읽을 수 없다(허브 몇 개가 간선의 1/3을
먹는다). M3·M4·M2 머지 후 1000 노드 안팎이 될 것이다. 그래서 4절의 "모듈 DAG + ego 그래프"
방식을 택한다. 허브(진입차수 상위 정의)는 ego 그래프에서 기본으로 숨기고 칩으로만 보인다.

## 3. 사이트 통합

### 3.1 선택지

| 방식 | 장점 | 단점 |
|---|---|---|
| A. nbt-viewer SPA 안의 라우트 (`main.ts`에 `/formal` 분기) | 한 번들 | `main.ts`가 이미 4391줄의 단일 앱이고 라우터가 없다. GitHub Pages는 `/formal` 직접 접근 시 404라 `404.html` 리다이렉트 꼼수가 필요. 3D·wasm 번들을 formal 페이지가 함께 받는다 |
| B. 빌드 후 `dist/formal/`에 별도 정적 페이지 복사 | 완전 분리 | Vite의 `base`, 해시 파일명, TS 빌드, 공유 CSS를 따로 처리. 두 번째 빌드 체계 |
| **C. 같은 Vite 프로젝트의 멀티 페이지 입력** (`tools/nbt-viewer/formal/index.html`) | `dist/formal/index.html`로 나와 `/redstone-compiler/formal/`이 그대로 열린다(404 없음). `VITE_BASE_PATH`·TS·배포 artifact 공유. 번들은 엔트리별로 분리되어 3D·wasm을 받지 않는다. `@viz-js/viz`를 이미 의존성으로 가짐 | nbt-viewer 디렉터리 이름이 내용과 어긋난다(나중에 `tools/site`로 개명 가능) |

**추천: C.** `vite.config.ts`에 다음만 추가한다.

```ts
build: { rollupOptions: { input: {
  main: resolve(__dirname, 'index.html'),
  formal: resolve(__dirname, 'formal/index.html'),
} } }
```

`formal.json`은 `public/formal/formal.json`(gitignore)로 두어 해시 없이 복사되게 하고, 페이지는
`import.meta.env.BASE_URL + 'formal/formal.json'`을 fetch한다. 로컬 개발은
`cd formal && lake exe site-export --out ../tools/nbt-viewer/public/formal/formal.json` 후 `npm run dev`.
JSON이 없으면 페이지는 "데이터 없음: 위 명령을 실행하라"를 보인다.

프레임워크는 추가하지 않는다(nbt-viewer와 같이 plain TS + DOM). 표·검색·필터 정도라 충분하다.

### 3.2 CI

현재 `deploy-nbt-viewer.yml`의 `build` job은 Rust nightly + wasm-bindgen + npm을 돌린다. Lean을 같은
job에 넣으면 Lean 실패가 wasm 빌드 로그와 섞이고 캐시도 얽히므로 job을 나눈다.

```yaml
jobs:
  formal-data:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Install elan
        run: |
          curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh \
            | sh -s -- -y --default-toolchain none
          echo "$HOME/.elan/bin" >> "$GITHUB_PATH"
      - uses: actions/cache@v4
        with:
          path: ~/.elan/toolchains
          key: elan-${{ hashFiles('formal/lean-toolchain') }}
      - run: lake build && lake exe site-export --out site-data/formal.json --sha ${{ github.sha }}
        working-directory: formal
      - uses: actions/upload-artifact@v4
        with: { name: formal-data, path: formal/site-data/formal.json }
  build:
    needs: formal-data
    steps:
      # 기존 단계 + download-artifact → tools/nbt-viewer/public/formal/
```

(`leanprover/lean-action@v1`도 elan 설치·캐시·`lake build`를 해 주지만, 우리가 필요한 것은 위 몇 줄뿐이고
버전 고정이 명확하므로 직접 설치를 추천한다.)

시간 예상(측정 아님, 근거: 의존 없음·로컬 clean 빌드 5.8 s): 툴체인 다운로드·압축 해제가 지배적이다.
Lean 리눅스 툴체인은 압축 수백 MB라 캐시 미스 시 1–2분, 히트 시 수십 초. `lake build` 10–20 s,
export 수 초. `.lake/build`는 캐시하지 않는다(재빌드가 캐시 복원보다 싸다). 기존 Rust/wasm 빌드와
병렬이 아니라 직렬(`needs`)이지만 전체에 1–2분 더해지는 정도. 필요하면 `build`가 `formal-data`를
기다리지 않고 병렬로 돌다가 마지막 단계에서만 artifact를 받는 구조로 바꿀 수 있다(job 레벨
`needs`는 artifact 다운로드 때문에 필요하므로, 병렬화는 nbt 빌드와 formal 페이지 빌드를 별도 job으로
나누고 세 번째 job이 합치는 형태).

`paths` 트리거: **`formal/**` 추가 필요.** 지금은 `src/**`, `tools/nbt-viewer/**` 등만 있어서 Lean
정리만 바뀐 PR·push는 Pages를 갱신하지 않는다. 함께 넣을 것: `formal/**`(catalog 포함). `docs/lean_*.md`는
페이지가 링크만 하므로 넣지 않는다.

실패 정책: `formal-data`가 실패하면(빌드 실패, catalog에 없는 이름) 배포하지 않는다. Audit 드리프트와
같은 수준의 신호로 본다. 대신 PR에서도 `formal-data`가 돌기 때문에 머지 전에 드러난다. Lean 빌드가
`lean.yml` 같은 별도 CI에 이미 있다면 그쪽과 중복되지만, 지금 저장소에는 Lean CI가 없으므로 이 job이
첫 Lean CI가 된다는 부수 효과가 있다(별도 `formal.yml`로 `lake build`만 돌리는 것도 고려할 만하다).

## 4. 시각화

### 4.1 레이아웃 선택

| 방식 | 판단 |
|---|---|
| 力 그래프 (d3-force 등) 전체 | 650 노드·3000 간선에서 허브 중심 털뭉치가 된다. 위치가 실행마다 달라 기억할 수 없다. 쓰지 않는다 |
| 계층(dot) 전체 | 최장 경로 12라 층은 적지만 층당 폭이 수백이 된다. 쓰지 않는다 |
| **모듈 DAG (dot)** | 노드 12–20, 간선은 모듈 쌍(14쌍). 첫 화면과 길찾기 용 |
| **모듈 펼치기** | 모듈 하나를 펼치면 그 안 선언만 dot으로, 다른 모듈로 가는 간선은 모듈 박스로 접는다. Candidates(183 선언)는 여전히 크므로 `Cxx` 묶음 단위로 한 번 더 접는다 |
| **ego 그래프 (dot, 위→아래)** | 정리 하나 기준 조상 k단계(기본 2)·자손 1단계. 최대 전이 조상 56이라 k=전체여도 그릴 만하다. 정리 페이지의 기본 |

배치는 `@viz-js/viz`(Graphviz wasm, nbt-viewer가 이미 의존)로 `dot`을 돌려 SVG를 받는다. 결정적
배치라 같은 데이터면 같은 그림이다. 간선 스타일: 진술 의존은 실선, 증명 의존은 점선. 노드 색은
분류(G2 녹색, 반례 빨강, 물리 파랑, 정의 회색), 테두리 굵기는 Audit 여부.

### 4.2 수백 노드 탐색

* **검색**: 이름·docstring·진술 텍스트 전문 검색(클라이언트에서 소문자 부분 문자열; 1000개면 색인 불필요).
  `/` 키로 포커스. 결과 클릭 → 정리 페이지.
* **필터 칩**: 종류(theorem/def), 분류, 모듈, 공리(`Classical.choice` 쓰는 것만 등), Audit 여부.
* **허브 숨김**: 진입차수 상위 N개 정의(`Electrical`, `Feed`, …)는 그래프에서 기본 숨김, "공통 정의" 칩으로 표시.
* **접기**: 모듈·`Cxx` 묶음·구조체 필드.
* **URL 상태**: `formal/#/decl/RedstoneFormal.eager_founded`, `#/candidates`, `#/modes`. 해시 라우팅이라
  Pages 404 문제가 없다. 문서에서 정리로 바로 링크할 수 있다.

### 4.3 모바일

그래프는 작은 화면에서 쓸모가 적다. 폭 768px 미만에서는:

* 첫 화면 카드·로드맵은 세로로 쌓는다.
* 모듈 DAG는 그리지 않고 모듈 목록(선언 수 포함)으로 바꾼다.
* 정리 페이지의 그래프는 "진술이 쓰는 것 / 증명이 쓰는 것 / 이것을 쓰는 것" 세 목록으로 대체하고,
  그래프는 버튼으로 전체 화면 열기(핀치 줌).
* 진술은 가로 스크롤 `pre`.

### 4.4 와이어프레임: 모듈 펼치기

```text
┌ Order (101 선언) ───────────────────────────── [정의 숨김 ✓] [모듈로 접기 ✓] ┐
│  ┌────────┐      ┌──────────────┐                                          │
│  │ Phi ▣  │────► │ OrderConfig  │──┐                                       │
│  └────────┘      └──────────────┘  ▼                                       │
│                  ┌──────────────┐  ┌───────────────┐                       │
│                  │ EagerPhi     │─►│ eager_founded │ ◄─ 진술 의존(실선)    │
│                  └──────────────┘  └───────────────┘                       │
│                          ┊ 증명 의존(점선)                                  │
│                  ┌───────────────────────────┐                             │
│                  │ eager_strong_counterexample│ (빨강: 반례)                │
│                  └───────────────────────────┘                             │
│  ┌──────────────┐                                                          │
│  │ RegionCut ▣  │  (접힌 모듈: 간선 n개)                                     │
│  └──────────────┘                                                          │
└────────────────────────────────────────────────────────────────────────────┘
```

## 5. 단계 계획

| 단계 | 산출물 | 작업량 |
|---|---|---|
| **v0** | `SiteExport.lean`(노드·진술·의존·공리·범위·Audit 플래그), `formal/site/catalog.toml` 골격(로드맵·미증명만), Vite 멀티 페이지 엔트리, 페이지: 헤더 숫자 + 검색 가능한 정리 표(이름, 분류(자동), 진술 접기, 공리, 소스 링크) + 로드맵 띠 + 미증명 목록. 워크플로에 `formal-data` job과 `formal/**` 트리거 | 반나절–1일 (세션 1개) |
| **v1** | 모듈 DAG(첫 화면), 모듈 펼치기, 정리 페이지와 ego 그래프(viz-js), 필터 칩, 해시 URL, 모바일 목록 대체 | 1–2일 |
| **v2** | 후보 C01–C48 격자, 모드 표(catalog 기반 → Lean `impliedB` 실행값으로 교체), G1 조각 S-a/S-b/S-c 상태(진술만/증명 자동 판정), catalog 분류 덮어쓰기와 자동 분류 차이 경고 | 1–2일 (Lean 쪽 `impliedB` 정리 추가 포함) |
| **v3** | 선택: 커밋 간 비교(정리 추가/삭제/공리 변화, 이전 `formal.json`을 Pages에서 받아 diff), `DiffFixtures`·`TickExamples` 세계를 nbt-viewer 3D로 열기 링크, LeanInk류 증명 상태 보기, 문서(`docs/lean_*.md`)에서 정리 이름 자동 링크 | 각 1일 안팎, 필요할 때 |

v0의 완료 기준: Pages의 `/redstone-compiler/formal/`에서 228개 정리를 검색해 진술·공리·GitHub
링크를 확인할 수 있고, catalog에 존재하지 않는 이름을 적으면 PR CI가 실패한다.

## 6. 열린 질문

* catalog를 TOML로 둘지, Lean 속성(`@[site_category G2]`)으로 둘지. 속성은 선언 옆에 있어 낡기
  어렵지만 env extension을 정의해야 하고 여러 세션이 동시에 Lean 파일을 고치는 지금은 충돌 면적이
  커진다. v0은 TOML, 정착 후 속성으로 옮기는 것을 검토.
* `Physics`의 `def`(73개)는 대부분 실행 가능한 의미론 함수다. 정리보다 많아 그래프를 가리므로
  기본 숨김 대상에 넣을지 v1에서 실제 그림을 보고 정한다.
* M5의 rsdsl export(B)가 생기면 rsdsl 규칙 ↔ Lean 정의 대응도 노드로 보일 수 있다. 스키마에
  `"rsdsl": "…"` 필드를 예약해 둔다.

## 7. 구현 결과

### 7.1 설계에서 바꾼 것

| 항목 | 설계(1–6절) | 구현 | 이유 |
|---|---|---|---|
| 첫 화면 | 목표 카드 + 로드맵 + 모듈 DAG. 전체 그래프는 그리지 않음 | **전체 의존 그래프**가 가운데 작업면. 목표·분류·공리 분포는 오른쪽 개요 패널, 로드맵·미증명은 하단 서랍 | 사용자 결정. 모듈별 클러스터, hover 이웃 강조, 필터, ego 모드로 수백 노드를 읽게 한다 |
| 레이아웃 | 모듈 DAG·ego 그래프만 `dot` | 전체: 모듈 앵커는 `dot`, 선언은 d3-force(Web Worker). ego: `dot` | 7.3절 측정 |
| catalog | `formal/site/catalog.toml` | `formal/site/catalog.json` | Lean core에 JSON 파서가 있다(`Lean.Json`). TOML은 Lake 내부 파서를 import해야 한다 |
| 후보 격자·모드 표 | v2 | 구현 안 함 | 그래프가 우선. 분류 필터로 반례·G2를 골라 볼 수는 있다 |
| 노드 집합 | 구조체 projection·파생 인스턴스 포함(651) | 구조체 필드(projection), `deriving`이 만든 `instDecidableEq*`·`instRepr*` 등, 생성자·재귀자·`match_`/`proof_`/`eq_` 보조 상수는 노드가 아니다 | 이들의 의존은 소속 선언으로 **전이적으로** 넘긴다(`foo.match_1`이 쓰는 정의는 `foo`의 간선) |

### 7.2 데이터: `lake exe site-export`

`formal/SiteExport.lean`(약 300줄), `formal/lakefile.toml`의 `[[lean_exe]] site-export`
(`supportInterpreter = true`, default target 아님). 실행:

```sh
cd formal
~/.elan/bin/lake build && ~/.elan/bin/lake exe site-export \
  --out ../tools/nbt-viewer/public/formal/formal.json   # --sha 생략 시 git rev-parse HEAD
```

출력 필드: `meta{sha, lean, repo}`, `stats`, `modules[{name, file, imports, doc}]`,
`decls[{id, name, kind, module, range, statement, doc, typeDeps, proofDeps, axioms, sorry,
native, audited, category, categoryAuto}]`, catalog의 `goals`, `roadmap`, `unproved`.

* `statement`: `PrettyPrinter.ppSignature`, 폭 100, `RedstoneFormal` 이름공간 안에서
  `RedstoneFormal.Physics`를 연 상태로 출력(소스와 같은 짧은 이름).
* `typeDeps`: 진술(타입)이 쓰는 사용자 선언. `proofDeps`: 값(증명/본문)이 쓰고 진술은 쓰지
  않는 사용자 선언. 둘은 겹치지 않는다.
* `audited`: `Audit.lean`의 `/-- info: 'X' depends on axioms ...` 메시지에서 읽은 완전한 이름.
* `sorry`/`native`: `collectAxioms`에 `sorryAx` / `Lean.ofReduceBool`·`Lean.ofReduceNat`·
  `Lean.trustCompiler`가 있는지. 하나라도 있으면 export가 exit 1.
* catalog의 `decls`·`categories`에 없는 이름이 있으면 exit 1(확인: 존재하지 않는 이름을 넣은
  catalog로 실행하면 `names declarations that do not exist: [...]`와 함께 1로 끝난다).
* 분류(`category`)는 1.2절의 이름 규칙(`g2`, `counterexample`, `physics`, `spec`, `lemma`,
  정리가 아니면 `definition`)이고 catalog `categories`가 덮어쓴다(현재 `eager_founded` → `g2` 하나).

측정(로컬 macOS, Lean v4.36.0):

| 항목 | 이 브랜치(#77 위, `9ef74ed`) | master `81cf91b`(M3·M4 포함) |
|---|---|---|
| 모듈(`RedstoneFormal.*`) | 13 | 18 |
| 노드 | **461** (theorem 212, def 211, inductive 22, structure 16) | **609** (theorem 297, def 268, inductive 23, structure 21) |
| 진술 간선 / 증명 전용 간선 | 1694 / 1101 (합 2795) | 2274 / 1744 (합 4018) |
| Audit 가드 / 노드로 찾은 수 | 164 / 164 | 188 / 188 |
| sorry / native | 0 / 0 | 0 / 0 |
| 분류 | definition 249, lemma 91, spec 54, g2 33, counterexample 22, physics 12 | definition 312, physics 97, lemma 91, spec 54, g2 33, counterexample 22 |
| 진입차수 상위 | `Electrical` 212, `Sink` 183, `Source` 166, `Feed` 162, `Mode` 117 | `Electrical` 212, `Physics.Pos` 184, `Sink` 183, `Source` 166, `Feed` 162 |
| export 시간(import 포함) | 0.30–0.38 s (import 0.10–0.13 s) | 0.35–0.37 s |
| `formal.json` / gzip | 251 KB / 44 KB | 330 KB / 57 KB |

master 수치는 같은 `SiteExport.lean`을 master 체크아웃에 복사해 잰 것이다. 설계 2.3절의
651 노드(228 정리)와 다른 것은 노드 정의가 다르기 때문이다: 228 정리 중 16개는 구조체
필드(`EagerPhi.coverage` 등, projection)라 여기서는 구조체 노드에 접힌다(212 = 228 − 16).

### 7.3 레이아웃 선택과 측정

master 데이터(609 노드, 4018 간선)로 Node에서 `@viz-js/viz` 3.27과 d3-force 3.0.0을 잰 값:

| 방식 | 시간 | 결과 |
|---|---|---|
| `dot` 전체 | 9.2 s | bounding box 81528 × 1058 pt(가로세로비 77:1). 화면에 맞추면 노드가 점이 된다. 탈락 |
| `sfdp` 전체 | 3.1 s | 18000 × 37000 pt 털뭉치. 탈락 |
| `neato` 전체 | 2.1 s | 15000 × 15000 pt. 모듈 구조가 안 보인다. 탈락 |
| d3-force 300 tick(초기 설정) | 0.65 s | 채택 후보 |

채택: **모듈 앵커는 `dot`(모듈 import DAG, 왼쪽이 기초 모듈), 선언은 앵커로 당기는
d3-force**(`src/formal/force.ts`). 같은 모듈 안 간선은 강하게, 모듈 사이 간선은 약하게 당기고
(`0.5` 대 `0.04`, d3 기본처럼 차수로 나눔), `forceX/Y`가 앵커로 당기며 `forceCollide`가 겹침을
막는다. 초기 위치는 앵커 둘레의 황금각 나선, 난수는 고정 seed LCG라 같은 JSON이면 같은 그림이다.
힘 계산은 Web Worker에서 돈다(`layout.worker.ts`; Worker를 못 만들면 메인 스레드).

ego 모드(선택 노드의 의존 k단계·사용처 k단계, 기본 2/1, 진입차수 상위 8개 허브는 기본 제외)는
`dot`(LR, 의존이 왼쪽)으로 배치하고 스플라인 간선을 그린다. 전체 ↔ ego 전환은 위치 보간 애니메이션.

렌더러는 Canvas 2D(WebGL 불필요). 브라우저 측정(Claude 앱 내장 브라우저, 프로덕션 빌드,
`/redstone-compiler/` base, 1440×900, master 데이터):

| 항목 | 값 |
|---|---|
| 모듈 앵커 `dot` | 10–44 ms |
| force 300 tick(Worker 안) | 438–486 ms |
| `render()` 한 번(전체 그래프, fit / hover 강조 / 확대해 라벨 표시) | 0.5 / 0.6 / 0.5 ms (중앙값, 30회) |
| ego(eager_founded, 2/1): 30 노드 85 간선 `dot` | 10–15 ms, `render()` 0.6–0.9 ms |

`render()` 시간은 CPU 쪽 경로 구성·그리기 호출 시간이다. 휠 이벤트를 매 프레임 보내며 잰
`requestAnimationFrame` 간격은 창 상태에 따라 6.9 ms(앞에 보일 때)와 27.8 ms(내장 브라우저
패널이 다른 일을 할 때)로 달랐는데, 둘 다 `render()`보다 훨씬 커서 그리기가 병목이 아니다.
GPU 합성 시간은 재지 않았다. 페이지 번들: `formal-*.js` 53 KB(gzip 20 KB), worker 15 KB,
CSS 15 KB; Graphviz wasm 번들(1.27 MB, gzip 486 KB)은 데이터와 병렬로 지연 로드한다.

### 7.4 페이지 (`tools/nbt-viewer/formal/index.html`, `src/formal/*`)

* 셸: 상단 바(경로 breadcrumb, 가운데 검색 `⌘K`/`Ctrl K`/`/`, 칩 COMMIT·LEAN·THM·DEF·SORRY·NATIVE·AUDIT,
  테마 토글), 왼쪽 280px 레일(모듈 트리: 모듈 → 선언, 정리/기타 수, 모듈 표시 토글, 종류·분류
  필터), 가운데 그래프, 오른쪽 380px 상세 패널, 하단 26px 상태 바(노드·간선 수, 레이아웃·그리기
  시간, ROADMAP·NOT PROVED 서랍 토글). 어두운 테마가 기본, `data-theme`·`?theme=light`·localStorage.
* 그래프: 노드 색은 모듈(또는 분류), 원은 정리, 둥근 사각형은 정의·타입, 흰 테두리는 Audit 대상,
  크기는 √진입차수. 간선 실선=진술, 점선=증명 전용. hover/선택 시 쓰는 것(하늘색)·쓰이는 것(주황)
  강조. 줌·팬, 더블클릭/`E`로 ego, `F` fit, `Esc` 해제. URL `#decl=<이름>&ego=<위>,<아래>`.
* 모듈 트리는 import 그래프에서 **자동으로** 묶는다. 스택: 선언이 없는 모듈(`Audit`, 루트)을 빼고
  import로 이어진 덩어리(현재 master에서 `Phi · Preservation` 8개 모듈 370 선언, `Physics` 8개 모듈
  239 선언), 이름은 그 덩어리의 기초 모듈. 층: 가장 긴 import 사슬의 깊이(L0 = 프로젝트 안 import
  없음). 트리는 높은 층이 위, L0가 맨 아래. 모듈 색도 스택→층 순으로 색상환을 나눠 한 스택이 한 색 계열이 된다.
* 상세: 종류·모듈·소스 링크 `blob/<sha>/formal/<경로>#Lx-Ly`, 분류·Audit·sorry/native 배지,
  공리, 진술(pp), docstring(마크다운 일부), **SOURCE**(선언 줄 범위의 소스, docstring 다음 줄부터,
  줄 번호, 접기), 진술이 쓰는 것 / 증명이 쓰는 것 / 쓰이는 곳 목록.
* 소스는 export가 `--out` 옆에 쓰는 `formal-sources.json`(모듈 이름 → 원문; master에서 287 KB,
  gzip 66 KB)을 코드 뷰를 처음 열 때 받는다. `formal.json`에는 넣지 않아 첫 로드 크기는 그대로다.
* 하이라이트(`src/formal/lean.ts`)는 파서가 아닌 토크나이저다: 주석(중첩 블록 포함), 문자열, 숫자,
  키워드·자주 쓰는 tactic, `∀ → ↔ ∧ ⟨⟩` 등 기호, 대문자로 시작하는 이름, `sorry`/`native_decide`(빨강).
  프로젝트 선언 이름은 링크다: 짧은 이름이 정확히 같거나, 점 없는 이름이 마지막 성분으로 유일하게
  가리킬 때만. `cfg.RankOn` 같은 필드 접근은 링크하지 않는다(대상 추측을 피함). 진술 칸에도 같은 하이라이트.
* 선택이 없을 때 오른쪽은 개요: 목표 G1–G3(catalog), 분류별 수, 정리의 공리 조합 분포, 많이 쓰이는 선언.
* 레일·상세 패널 폭은 컬럼 사이 손잡이를 드래그해 바꾼다(최소 200px, 그래프 최소 320px). 폭은
  localStorage(`formal-rail-w`, `formal-detail-w`)에 남고, 손잡이 더블클릭으로 기본값(280/380px)으로 돌아간다.
  폭이 바뀌면 그래프 카메라를 같은 중심으로 옮긴다.
* 좁은 화면(< 860px): 레일은 ☰ 오버레이, 상세는 아래 시트(손잡이 없음).

스크린샷(master 데이터): [다크·전체](images/formal_site_dark.png), [라이트·ego](images/formal_site_light.png).

### 7.5 통합과 CI

* `tools/nbt-viewer/vite.config.ts`: `rollupOptions.input`에 `main`(기존 뷰어)과 `formal`.
  기존 뷰어 번들은 바뀌지 않는다(`main-*.js`가 그대로 나오고 로컬 미리보기에서 열림 확인).
* `formal.json`은 `tools/nbt-viewer/public/formal/formal.json`(gitignore). 없으면 페이지가 생성 명령을 보인다.
* 의존성: `d3-force` 3.0.0, devDependency `@types/d3-force` 3.0.10.
* `.github/workflows/deploy-nbt-viewer.yml`: `formal-data` job(elan 설치, `~/.elan` 캐시,
  `lake build`, `lake exe site-export --sha $GITHUB_SHA`, artifact 업로드), `build`가 `needs: formal-data`로
  artifact를 `public/formal/`에 받는다. PR·push 트리거 `paths`에 `formal/**` 추가. CI 실행 시간은 아직 재지 않았다.

### 7.6 남은 것

* 후보 C01–C48 격자, 모드 표(v2), 커밋 간 비교(v3).
* 큰 모듈(Candidates 142 선언) 안에서 `Cxx` 묶음 접기.
* 공리 조합·Audit 여부 필터, 허브 간선 숨김 토글(전체 그래프).

## 8. `/status` 페이지: 무엇이 증명·측정·논증·가정인가

2026-12-11 추가. 대상 URL: <https://redstone-compiler.github.io/redstone-compiler/status/>.
`/formal/` 옆의 두 번째 페이지다. 질문은 하나다: **무엇이 증명됐고, 무엇이 측정·논증·가정일 뿐이며,
인스턴스마다 어디까지 왔나.** `/formal/`이 Lean 환경에서 기계적으로 뽑은 사실(선언·의존·공리)을 보인다면,
`/status/`는 그 정리들이 fast-optimality 주장에서 어디에 쓰이고 그 사이에 무엇이 비어 있는지를 보인다.

### 8.1 세 화면

1. **신뢰 사슬 지도.** 층 다섯 개(물리 → S0 Lean 의미론 → Φ(rsdsl, Lean 전사) → 표현(정적 하한, CNF/LRAT,
   ClassNet/ClassNetM, geo_bound 열거기, geo-cert, 탐색 트리 S0–S5, 생존 증인, 인증 라이브러리) → 검사기)를
   SVG로 그린다. 간선 색은 출처 문서의 등급(proved 초록, checked 청록, measured 하늘, argued 주황, assumed 빨강,
   unclear 보라), 점선은 표현 사이의 짝 다리(bridge)다. 간선이나 노드를 누르면 옆(좁은 화면에서는 아래) 카드에
   요약, 조건("rests on" 가정 칩), Lean 정리(누르면 `/formal/`), Rust 테스트, 문서 절이 나온다. 지도 아래에
   "공통 IR 없음" 관찰(표현은 각자의 건전성 정리로 S0/Φ에 닿고, 서로는 짝 다리로만 이어진다)과
   표현 수·다리 수를 계산해 적는다. 전체 간선 카드는 접힌 목록으로 둔다.
2. **인스턴스 표.** 인스턴스 × Φ 모드(24행)마다 [하한, 상한] 막대(닫힘 초록, 틈 주황, 상한 없음은 열린 띠,
   SAT를 믿어야 하는 하한은 빨간 점선 눈금), 하한·상한 증거 줄(값, 출처 등급, 증거 종류: Lean 정리 /
   정리 + 검사기 실행 / 정리 + 논증된 열거 / SAT 답 / 측정 배치, 검사 시간·인증서 크기, 기대는 가정),
   상태(closed / gap n / no upper bound). 증거 줄의 Lean·Rust·문서 목록은 접혀 있고 해시로 들어오면 펼친다.
   `fast_optimal_status.json`의 같은 (case, mode) 행에서 SAT 없는 실행 값과 시간(정적, geo)을 붙인다.
3. **신뢰 기반 목록.** 남은 가정 15개를 약한 등급부터. 카드마다 요약, "무엇으로 확인했나", 문서, 그리고
   **역색인**: 그 가정에 기대는 간선과 인스턴스 증거, 그중 "가정을 없애면 proved가 되는 것"(그 가정 말고 남는
   의존이 없고 자신이 proved인 것, 또는 등급이 같은 간선)의 수와 표시.

등급 규칙: 페이지의 모든 등급은 catalog가 인용한 문서가 붙인 등급 그대로다. 올리지 않는다. 증거 줄의
`label`은 그 고리 자체의 등급(예: 정리는 proved, 컴파일된 검사기 실행은 문서가 measured라 하면 measured)이고,
남은 약한 고리는 `depends`의 가정으로 따로 보인다. 문서가 등급을 분명히 하지 않는 곳은 `unclear`로 둔다
(현재 둘: 3입력 정적 하한 값이 Lean `blockBoundSupp`와 같다는 것 `A-static-3input`, 병합 반가산기 18칸 증인
`haM18`이 자유 핀 Φ 최적의 상한인지 `ha-merged-up`).

깊은 링크:

* Status → Graph: Lean 이름을 누르면 `/formal/#decl=<이름>`. 이름은 catalog에 적힌 그대로(짧은 접미사)이고,
  `/formal/`의 `readHash`가 정확한 이름 → `RedstoneFormal.` 접두 → **유일한 `.<이름>` 접미사** 순서로 찾는다
  (site-export의 검사와 같은 규칙이라 catalog에 있는 이름은 항상 하나로 풀린다).
* Graph → Status: 선언 상세 패널의 `STATUS CLAIMS (n)` 칩이 그 선언을 인용하는 claim으로 간다
  (`/status/#<claim id>`). 칩 자료는 site-export가 `formal.json`의 `claims.byDecl`(전체 이름 → `[{id, title}]`)에 넣는다.
* `/status/#<id>`: 간선 id면 지도에서 선택, 노드는 `#node-<id>`, 인스턴스·증거·가정 id면 그 줄로 스크롤하고 강조.
* 두 페이지의 머리에 공유 탭 `Graph | Status`(`src/formal/nav.ts`)를 둔다.

### 8.2 자료 흐름

```text
formal/site/claims.json ──(lake exe site-export: Lean 이름 검사, claims.byDecl)──► public/formal/formal.json ─► /formal/ 칩
        │
        └──(scripts/prepare-status.mjs: Rust 테스트·문서 경로·id 검사, 복사)──► public/status/claims.json ─┐
tools/fast_opt_status/run.py ──► docs/fast_optimal_status.json ──(prepare-status.mjs 복사)──► public/status/ ─┴► /status/
```

* `tools/fast_opt_status/run.py`가 markdown 표와 함께 `docs/fast_optimal_status.json`(스키마
  `fast-opt-status/1`: `meta{when, host, commit, max_visits, s_cap}`, `rows[{case, mode, box, known, evidence, lower,
  lower_ge, method, secs, backing, note, gap, closed, geo, static}]`, `s3[...]`)을 쓴다. 이 브랜치에서 한 번
  다시 돌렸다(`22fc073`, CPU 잠금 아래 약 5분). `KNOWN`도 문서에 맞췄다: 병합 XOR2 14, 병합 XNOR2 15,
  병합 MUX 17, 병합 AND3 12(생존 증인), 병합 반가산기 상한 18(`haM18`), 기본 NAND2·MUX의 Lean 증인, 기본 XOR2의
  Lean 사슬 ≥ 16.
* 숫자 중 문서에서 오는 것(인증서 크기, 검사 시간, Lean 사슬 하한, SAT 하한, 상한 증인)은 catalog의
  `instances`에 문서 절과 함께 적는다. 실행에서 오는 것(정적·geo 값과 시간)은 JSON에서 읽는다.
* CI(`deploy-nbt-viewer.yml`): `formal-data` job의 `lake exe site-export`가 claims의 Lean 이름을 검사하고(없거나
  모호하면 exit 1), `build` job의 `npm run build`가 `prepare:status`를 먼저 돈다(Rust 테스트·문서·id가 틀리면 exit 1).
  트리거 `paths`에 `docs/fast_optimal_status.json`을 더했다. 다른 문서만 바뀌는 PR은 이 워크플로를 돌리지 않으므로
  문서 이름을 바꾸면 `npm run prepare:status`로 직접 확인한다.

### 8.3 catalog 형식 (`formal/site/claims.json`, 스키마 `formal-claims/1`)

| 키 | 내용 |
|---|---|
| `labels[]` | `{id, title, summary}`. id는 `proved`, `checked`, `measured`, `argued`, `assumed`, `unclear` |
| `layers[]` | `{id, title}`. 지도의 행 순서 |
| `nodes[]` | `{id, layer, title, summary, docs}` |
| `edges[]` | `{id, from, to, label, title, summary, evidence{lean, leanExt, rust, docs}, conditions[가정 id], bridge?}` |
| `observations[]` | `{id, title, summary, docs}` (현재 "공통 IR 없음") |
| `assumptions[]` | `{id, label, title, summary, checkedBy, docs}` |
| `instances[]` | `{id, case, mode, box, status: closed\|gap\|no-upper, lower, lowerGe?, upper\|null, satLower?, note?, evidence[]}` |
| `instances[].evidence[]` | `{id, side: lower\|upper\|both, value, ge?, kind, label, title, lean, rust, docs, depends[가정 id], statusRow?: static\|geo, check?, size?, note?}` |

* `lean`: 전체 이름 또는 `.` 뒤의 유일한 접미사(`GeoCert.check_sound`처럼 모호하면 한정한다). `leanExt`: Lean 배포판
  등 `RedstoneFormal` 밖의 이름(`Std.Tactic.BVDecide.LRAT.check_sound`), 환경에 있는지만 본다.
* `rust`: `*.rs` 경로(존재 확인) 또는 테스트 함수 이름(`src/`·`tests/`에서 `fn <이름>` 확인).
* `docs`: `"docs/x.md §n.m"`. 경로만 확인한다(절 번호는 표시용).
* site-export는 JSON을 재귀로 훑어 `lean`/`leanExt` 아래의 모든 문자열을 가장 가까운 `id`(와 `title`)를 가진 객체에
  묶는다. 그래서 새 키를 더해도 검사가 따라온다.

확인: 없는 이름·모호한 이름(`check_sound`)·없는 외부 이름을 넣은 catalog로 돌리면
`site-export: …: 3 bad Lean name(s)`와 각 이름, claim id, 후보 목록을 출력하고 exit 1이다.
현재 catalog: 간선 25, 가정 15, 인스턴스 24행, Lean 이름 142개(선언 86개), Rust 참조 35, 문서 참조 165.

### 8.4 구현과 측정

* `tools/nbt-viewer/status/index.html`(Vite 입력 `status`), `src/status/main.ts`(약 580줄, 의존성 없음: DOM과 손으로
  배치한 SVG), `src/status/style.css`(`../formal/style.css`의 테마 변수·머리·칩을 그대로 쓰고 스크롤 페이지로 바꿈).
  지도 배치는 층별 등간격 고정 배치다(노드 20개라 Graphviz가 필요 없다; 같은 층 다리는 행 위 호).
* 번들(프로덕션): `status-*.js` 16 KB(gzip 6.6 KB), `status-*.css` 7 KB, 공유 `nav` 청크 0.6 KB. 데이터: `claims.json`
  72 KB(gzip 11 KB), `fast_optimal_status.json` 24 KB. `formal.json`은 `claims.byDecl`로 17 KB 늘었다.
* `/formal/`에 바뀐 것: 머리 탭, `#decl=` 접미사 해석, 상세 패널의 `STATUS CLAIMS` 칩. 그래프·배치는 그대로다.
* 스크린샷(1440×900, 어두운 테마): [신뢰 사슬 지도, G1 간선 선택](images/formal_status_chain.jpg),
  [인스턴스 표, XOR2 기본의 Lean 사슬 증거로 깊은 링크](images/formal_status_instances.jpg).

### 8.5 남은 것

* catalog는 손으로 쓴다. 문서가 등급을 바꾸면 catalog도 고쳐야 한다(검사는 이름·경로만 본다, 등급 일치는 보지 않는다).
* `fast_optimal_status.md` 3절 "읽는 법"은 2026-12-06 첫 실행 기준 서술이라 숫자가 표와 다르다(표와 JSON이 기준).
* 간선 카드의 `docs` 절 번호는 링크가 아니라 표시다(한국어 제목 앵커가 불안정해서 파일 링크만 건다).

## 부록 A. 추출 프로토타입

`formal/`에서 `~/.elan/bin/lake env lean --run Extract.lean`으로 실행했다(저장소에는 넣지 않음).
진술 pp는 별도 스크립트에서 `enableInitializersExecution` + `loadExts := true` + `unsafe def main`으로
`ppExpr`·`collectAxioms`를 MetaM에서 돌려 확인했다.

```lean
import Lean
import RedstoneFormal
open Lean

def ownModule (env : Environment) (n : Name) : Option Name := do
  let idx ← env.getModuleIdxFor? n
  let m := env.header.moduleNames[idx.toNat]!
  if (`RedstoneFormal).isPrefixOf m then some m else none

def main : IO Unit := do
  initSearchPath (← findSysroot)
  let env ← importModules #[{module := `RedstoneFormal}] {} (loadExts := false)
  let mut nodes : Array Json := #[]
  for (n, ci) in env.constants.toList do
    let some m := ownModule env n | continue
    if n.isInternalDetail then continue
    let deps := (ci.type.getUsedConstants ++ (ci.value?.map (·.getUsedConstants) |>.getD #[]))
      |>.filter (fun d => (ownModule env d).isSome && !d.isInternalDetail && d != n)
    let doc ← findDocString? env n
    let rng ← (findDeclarationRanges? n : CoreM _).run' {fileName := "", fileMap := default} {env}
      |>.toIO (fun _ => IO.userError "ranges")
    nodes := nodes.push <| Json.mkObj [("name", toJson n.toString), ("module", toJson m.toString),
      ("deps", toJson (deps.toList.eraseDups.map (·.toString))), ("doc", toJson doc),
      ("line", toJson (rng.map (·.range.pos.line)))]
  IO.FS.writeFile "graph.json" (Json.arr nodes).compress
```

"사용자 선언" 필터는 JSON에서 Python으로 적용했다: 선언 범위가 있고 이름 끝이
`match_N`, `proof_N`, `casesOn`, `recOn`, `noConfusion*`, `below`, `brecOn`, `eq_N`, `eq_def`,
`injEq`, `inj`, `sizeOf_spec`, `ext_iff`가 아닌 것.

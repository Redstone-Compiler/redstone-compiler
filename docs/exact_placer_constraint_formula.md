```text
// 이 조건들을 모두 만족하는 부품 배치와 신호 배정이 하나라도 있는지 묻는다.
// ∃는 “하나라도 존재”, ∀는 “모두”, ∧는 “그리고”, ⇒는 “이면”, ⇔는 “정확히 같은 조건”이다.
∃κ,σ,ν,g,r,ρ,s,J,Same : Φₘ(I,κ,σ,ν,g,r,ρ,s,J,Same)

// Φ(파이)는 아래 조건들을 전부 묶은 판정식이다. 한 조건이라도 어기면 탈락한다.
// 아래첨자 m은 설정 플래그 묶음이다(아래 “설정 플래그”). 플래그에 따라 몇몇 조건의 모양이 바뀐다.
Φₘ ≔ Domain ∧ Support ∧ Labels ∧ Powerₘ ∧ Order ∧ Coverageₘ ∧ CaseOrder ∧ Covers ∧ TorchRuleₘ
   ∧ NoLock ∧ SwitchGap ∧ Fixed ∧ Inputs ∧ Outputs ∧ Bounds
   ∧ Symmetry ∧ CanonRank ∧ Mirror ∧ Useful ∧ Ghost ∧ Carry ∧ Monotone ∧ Seam ∧ Timing

// 조건을 통과한 배치 중 비용이 가장 작은 것을 찾는다.
// 기본 비용은 공기가 아닌 칸의 수이며, 리피터·토치에 추가 비용을 줄 수도 있다.
min (wB·Σc[κc≠Air] + wR·Σc[R(c)] + wT·Σc[T(c)])  subject to Φₘ

where

  // I는 주어진 문제(상자 크기, 입력 함수, 핀 위치, 옵션 등), E는 솔버가 찾을 답이다.
  E ≔ (κ,σ,ν,g,r,ρ,s,J,Same); I ≔ (C,K,Q,O,Facts,Params)
  // C는 배치할 수 있는 칸들, K는 사용을 허용한 신호 함수들이다(함수마다 이름 하나, 중복 없음).
  // Q는 검사할 입력·저장 상태 조합들, O는 만들어야 할 출력들이다.
  C ≔ [0,X) × [0,Y) × [0,Z) ⊂ ℤ³;  K ≔ Class;  Q ≔ Case;  O ≔ Output
  // E/W/N/S는 동서남북, U/D는 위아래다. D₄는 수평 네 방향, D₆는 여섯 방향이다.
  // a는 토치·스위치가 붙은 방향이다. δ(a)는 받침 쪽, d̄는 d의 반대쪽이다.
  d ∈ D₄ ≔ {E,W,N,S};  e ∈ D₆ ≔ D₄∪{U,D};  a ∈ A ≔ {Floor}∪D₄
  δ(Floor)=D; δ(a)=a (a≠Floor);  d̄ ≔ opposite(d);  c+d ≔ step(c,d)
  // ⊥(d)는 d에 직각인 수평 방향들이다. [조건]은 참이면 1이어서 개수를 셀 때 쓴다.
  ⊥(E)=⊥(W)={N,S}; ⊥(N)=⊥(S)={E,W};  [p] ≔ if p then 1 else 0
  ⋁∅=false; ⋀∅=true;  자유 첨자는 해당 영역에서 전칭 양화

  // ── 설정 플래그 ─────────────────────────────────────────────────────────
  // 전원 규칙의 모양을 정하는 플래그. 기본값은 모두 거짓이며 그때 Φₘ은 예전(3e9a4cc) 모델과 같다.
  gmp ≔ graph_mask_power;  ble ≔ bus_label_equality;  raw ≔ raw_truth_bits
  csl ≔ compact_signal_labels;  spt ≔ share_pair_tests;  gtt ≔ grouped_torch_truth
  // 가루 OR 허용(merged dust). whole-decoder Exact 등이 쓴다.
  md ≔ merged_dust() ≔ caseRankMax>0 ∨ lazyDustMerge
  // Rust(dsl.rs)가 거부하는 조합. 표의 해당 행은 rsdsl만 보면 가능하지만 실행되지 않는다.
  //   gmp ⇒ graphScope ∧ lazyDustMerge ∧ rankMax=0 ∧ stageMax=0 ∧ caseRankMax=0 ∧ ¬Given
  //   graphScope ⇒ ¬raw ∧ 조합 회로 ∧ ¬optimize;   ble ⇒ 상태·carry 없음
  //   lazyDustMerge ⇒ 상태·carry·Given 없음;   raw ⇒ 상태·carry 없음, 신호 어휘 제한 옵션 없음
  //   gtt는 model_params로 직접 켤 수 없고 refine_torch_functions가 켠다

  // ── 변수 ────────────────────────────────────────────────────────────────
  // κc는 c 칸의 부품, σc는 그 칸이 어떤 입력에서 켜지는지 나타내는 신호 이름이다(raw에서는 항상 Empty).
  // ν는 raw 표현에서 칸·경우마다 독립인 진리표 비트, g는 단계별 행 탐색의 행 스위치(보통 없음)다.
  // r은 전원이 생긴 근거를 추적하는 순서, ρ는 경우별 순서(caseRankMax>0), s는 단계다.
  // timing 옵션에서는 s를 도착 시각으로 쓴다.
  κc ∈ {Air,Solid,Dust} ⊎ {Torch(a)} ⊎ {Repeater(d)} ⊎ {Switch(a,k) : k∈K}
  σc ∈ {Empty}⊎K;  ν(q,c) ∈ 𝔹 (raw일 때만, RawValue);  gq ∈ 𝔹 (q∈WarmCase, CaseGate)
  rc∈[0,rankMax]; sc∈[0,stageMax]; ρq(c)∈[0,caseRankMax] (rankCell(c)인 칸만; binaryCaseRanks면 비트열)
  // B/D/T/R/W는 각각 고체 블록/가루/토치/리피터/스위치라는 짧은 이름이다.
  // R(c,d)의 d는 리피터가 입력을 읽는 쪽이다. 출력은 반대쪽 d̄다.
  B(c)⇔κc=Solid; D(c)⇔κc=Dust; T(c,a)⇔κc=Torch(a)
  R(c,d)⇔κc=Repeater(d); W(c,a,k)⇔κc=Switch(a,k)
  T(c)⇔∃a:T(c,a); R(c)⇔∃d:R(c,d); W(c)⇔∃a,k:W(c,a,k)
  c∉C ⇒ κc=Air ∧ σc=Empty

  // 고정·삭제·그래프 범위가 선택지를 미리 줄인다(choice의 if 조건). 실패한 증명이 이름을 댈 수 있도록
  // soft인 고정 칸은 단위 절로만 남고 접히지 않는다.
  hardFixed(c) ⇔ ¬soft(c) ∧ ∃m:fixed(c,m);  knownAir(c) ⇔ fixed(c,Air) ∧ ¬soft(c)
  knownSig(c) ⇔ Given(c) ∧ ¬soft(c);  keep(c,m) ⇔ ¬∃m':deletion(c,m') ∨ deletion(c,m)
  graphEmpty(c) ⇔ graphScope ∧ ¬∃k:graphWire(c,k);  tested(c) ⇔ ∃k:retained(c,k)
  κc=m≠Air ⇒ keep(c,m) ∧ ¬graphEmpty(c) ∧ (¬hardFixed(c) ∨ fixed(c,m))
  κc=Air ⇒ ¬hardFixed(c) ∨ fixed(c,Air);   T(c) ⇒ ¬graphScope ∨ graphTorch(c)
  σc=k ⇒ ¬raw ∧ ¬knownAir(c) ∧ (¬tested(c)∨retained(c,k)) ∧ (¬graphScope∨graphWire(c,k))
         ∧ (¬knownSig(c)∨givenSig(c,k))
  σc=Empty ⇒ raw ∨ ¬knownSig(c) ∨ knownAir(c)

  // ── 신호 표현 ───────────────────────────────────────────────────────────
  // P(q,c)는 입력·상태 조합 q에서 c가 켜진다는 뜻이다. 기본 표현에서는 σ가 이름 붙은 함수를 고르고,
  // raw 표현에서는 ν가 진리표를 직접 담는다.
  P(q,c) ≔ if raw then ν(q,c) else ¬knownAir(c) ∧ ⋁{σc=k : on(k,q)}
  // raw에서 신호 이름은 진리표에 대한 질의다. 중간 신호는 어느 이름과도 같지 않을 수 있다.
  RawClass(c,k) ⇔ raw ∧ κc≠Air ∧ ⋀q(P(q,c)⇔on(k,q))
  // Car(c,k)는 “c가 신호 k를 실음”이다. 아래의 신호 이름 조건은 모두 Car로 쓴다.
  Car(c,k) ≔ if raw then RawClass(c,k) else σc=k
  // Z(c)는 현재 꺼져 있다는 뜻이 아니라, 모든 조합에서 꺼지는 신호라는 뜻이다.
  Z(c) ⇔ ¬knownAir(c) ∧ ⋁{Car(c,k) : unpowered(k)}
  // 압축 신호 코드(compact_signal_labels). 함수 k마다 LabelBit 코드 lb(k,·)를 정한다(dsl.rs signal_labels).
  // 보수 함수는 비트 반전 코드, 모두 꺼짐은 0, 모두 켜짐은 전부 1이다. Empty도 0이다.
  λ(c,b) ⇔ ⋁{Car(c,k) : lb(k,b)}
  LM(u,v) ⇔ ⋀b(λ(u,b)⇔λ(v,b))                        // LabelsMatch
  // 검사하는 행. 단계별 행 탐색(stage_input_cases)만 gq를 가정으로 켰다 끄고 최종 탐색은 모두 켠다.
  // omitted(q)는 raw·output_care 실행에서 관측하지 않는 행이다. 그 행에 대해서는 전기 조건이 없다.
  Chk(q) ⇔ ⋀{gi : i∈WarmCase, i=q} ∧ ¬omitted(q)
  Sub(u,v) ⇔ ⋀q(Chk(q) ∧ P(q,u) ⇒ P(q,v))             // SignalSubset
  // Given은 앞선 배치에서 이미 검증해 넘겨준 신호다. 일부 전원 근거 검사를 생략한다.
  Given(c)⇔∃k:givenSig(c,k)
  // 래치의 피드백을 풀기 위해, 다음 상태를 만드는 쪽과 저장 상태를 읽는 쪽의 경계를 표시한다.
  // 실제 배선을 없애는 것이 아니라, 그 경계에서 일부 신호 일치·순서 제약을 예외 처리한다.
  Cut(u,v)⇔(D(v)∨R(v))∧⋁{Car(u,n)∧Car(v,m) : cut(n,m)}
  // 리피터가 상자 밖을 향해도 되는 위치다. 외부 출력 위치나 이미 고정된 리피터가 해당한다.
  Outward(c)⇔(∃o:outSite(o,c)∧driving(o))∨(∃d:fixed(c,Repeater(d)))

  // 부품을 놓는 데 필요한 이웃 칸이 상자 안에 있어야 한다. 스위치는 지정된 후보 위치에만 둔다.
  Domain ≔ ∀c∈C,a,d,k :
    (D(c)⇒c+D∈C) ∧ (T(c,a)⇒c+δ(a)∈C)
    ∧ (R(c,d)⇒c+D∈C ∧ c+d∈C ∧ (c+d̄∈C∨Outward(c)))
    ∧ (W(c,a,k)⇒swSite(c,a,k))

  // 가루·리피터·바닥 토치 아래에는 블록이 있어야 한다. 벽 토치·스위치도 붙일 블록이 필요하다.
  Support ≔ ∀c,a,k :
    ((D(c)∨R(c)∨T(c,Floor))⇒B(c+D))
    ∧ (T(c,a)∧a≠Floor⇒B(c+δ(a))) ∧ (W(c,a,k)⇒B(c+δ(a)))

  // 부품과 신호 이름을 일치시킨다. 공기는 신호가 없고(raw에서는 모든 행에서 꺼짐), 스위치는 자기 입력 신호를 갖는다.
  // 항상 꺼진 토치 등을 제외하는 현재 모델의 제한도 여기 포함된다.
  Labels ≔ ∀c,a,k :
    (if raw then (κc=Air ⇒ ⋀q¬P(q,c)) else (κc=Air⇔σc=Empty))
    ∧ (Z(c)⇒B(c)∨(allowUnpoweredWires∧(D(c)∨R(c))))
    ∧ (W(c,a,k)⇒Car(c,k)) ∧ (T(c)⇒(raw∨σc≠Empty)∧¬Z(c))

  // 가루 선이 어느 방향으로 이어지는지 계산한다. 평지뿐 아니라 한 칸 위·아래의 가루도 본다.
  Conn(c,d) ⇔ D(c) ∧ (D(c+d)∨T(c+d)∨W(c+d)∨R(c+d,d)∨R(c+d,d̄)
                        ∨(¬B(c+U)∧D(c+d+U))∨(¬B(c+d)∧D(c+d+D)))
  // 가루 선이 실제로 어느 쪽을 향하는지 정한다. 그 방향이 옆 블록에 전원을 줄 수 있는지 좌우한다.
  Points(c,d) ⇔ D(c) ∧ (Conn(c,d)∨⋀{¬Conn(c,p):p∈⊥(d)})
  // H는 강전원을 줄 부품이 연결돼 있는지, Hq는 그 부품이 q에서 실제로 켜져 있는지다(Strong).
  // 약전원만 받은 블록을 통해 옆 가루까지 켜지는 것으로 잘못 계산하지 않기 위해 둘을 구분한다.
  H(c) ⇔ B(c) ∧ (T(c+D)∨⋁d R(c+d,d)∨⋁a,k W(c+opposite(δ(a)),a,k))
  Hq(c) ⇔ B(c) ∧ ((T(c+D)∧P(q,c+D))∨⋁d(R(c+d,d)∧P(q,c+d))
                       ∨⋁a,k(W(c+opposite(δ(a)),a,k)∧P(q,c+opposite(δ(a)))))

  // 받는 부품 v가 어느 쪽에서 전원을 읽을 수 있는지다.
  // DS/RS/BS는 받는 쪽이 가루/리피터/블록임을 뜻한다. 리피터는 입력 쪽 하나만 읽는다.
  In(v,j) ≔ D₆       (j=DS ∧ D(v), 또는 j=BS ∧ B(v))
           ≔ {d}      (j=RS ∧ R(v,d))
           ≔ ∅        (그 외)

  // 보내는 부품 u가 “어떤 종류의 이웃에게, 어느 방향으로” 전원을 줄 수 있는지다.
  // 예: 토치는 위쪽 블록에는 전원을 주지만, 가루에는 위쪽을 제외한 방향으로 준다.
  // ∅는 전달 방향이 없음, ∖는 해당 방향을 제외한다는 뜻이다. 켜짐 여부는 뒤의 Power에서 검사한다.
  Out(u,j) ≔ 아래 표의 방향 집합

    κu              DS                  RS               BS
    ──────────────────────────────────────────────────────────────
    Dust            D₄                  D₄               {D}∪{d:Points(u,d)}
    Torch(a)        D₆∖{U}              D₄               {U}
    Repeater(d)     {d̄}                 {d̄}              {d̄}
    Solid           if H(u) then D₆     D₄               ∅
                    else ∅
    Switch(a,k)     D₆∖{δ(a)}           D₄∖{δ(a)}        {δ(a)}
    Air             ∅                   ∅                ∅

  // u와 v가 바로 이웃하고, u의 출력 방향과 v의 입력 방향이 마주 보면 연결된다.
  // 예: u 동쪽의 리피터가 서쪽을 입력으로 읽으면, u→v의 방향이 맞는다.
  Face(u,v,j) ⇔ ∃e∈D₆ : v=u+e ∧ e∈Out(u,j) ∧ opposite(e)∈In(v,j)
  // 가루끼리는 대각선으로 한 칸 올라가는 계단 연결도 된다. 낮은 가루 바로 위가 막히면 안 된다.
  // {u,v}처럼 순서 없는 쌍으로 써서 올라가는 방향과 내려가는 방향을 한 식에 담았다.
  Stair(u,v) ⇔ D(u)∧D(v) ∧
    ∃c∈C,d∈D₄ : {u,v}={c,c+d+U} ∧ ¬B(c+U)

  // src는 전원을 보내는 부품 종류를 붙이는 이름표다. 이후 블록→가루 관계를 따로 처리할 때 쓴다.
  src(Dust)=FD; src(Torch(a))=FT; src(Repeater(d))=FR
  src(Solid)=FB; src(Switch(a,k))=FW; src(Air)=∅

  // F는 최종 전원 연결 관계다. 면끼리 맞닿은 연결과 가루 계단 연결을 합친 것이다.
  // (rsdsl은 knownAir(u)인 u를 아예 grounding하지 않는다. 공기라서 Out이 ∅이므로 같다.)
  F(u,v,f,j) ⇔ u,v∈C ∧ f=src(κu) ∧
    (Face(u,v,j) ∨ (f=FD ∧ j=DS ∧ Stair(u,v)))

  // 유효한 위치·받침을 전제로 하면, 이 표와 공통식이 기존에 나열한 전원 관계를 표현한다.
  Domain∧Support ⇒ (F기존(u,v,f,j) ⇔ F(u,v,f,j))

  FD=FromDust; FT=FromTorch; FR=FromRepeater; FB=FromSolid; FW=FromSwitch
  DS=DustSink; RS=RepeaterSink; BS=SolidSink
  // ε는 연결 하나, Jε는 그 연결을 “이 칸이 켜지는 근거”로 선택했다는 뜻이다.
  // Open은 상태 루프를 끊어 계산하는 경계다.
  ε=(u,v,f,j); Fε⇔ε∈F; Jε∈{false,true}; Openε⇔j≠BS∧Cut(u,v)
  // 블록→가루에서는 블록의 전체 전원이 아니라 강전원만 읽는다. 다른 연결은 보내는 칸의 전원을 읽는다.
  strong(f,j) ⇔ f=FB∧j=DS
  V(q,ε) ≔ if strong(f,j) then Hq(u) else P(q,u)

  // ── 전원 규칙 “건전성” ─────────────────────────────────────────────────
  // 보내는 쪽이 켜지면 받는 쪽도 켜져야 한다(순방향). 받는 쪽이 원천 하나와 똑같아야 하는 경우에는
  // 역방향(받는 쪽이 켜지면 원천도 켜짐)도 건다. 블록과 merged 모드의 가루는 여러 원천을 OR로 합칠 수
  // 있으므로 역방향을 걸지 않는다. Cut 경계는 예외다.
  // In은 규칙의 where 필터다. gmp에서는 리피터 싱크(와 ble의 가루→가루)만 grounding한다.
  Inₘ(f,j) ⇔ ¬gmp ∨ j=RS ∨ (j=DS ∧ (¬md ∨ (ble ∧ f=FD)))
  Rev(j) ⇔ j=RS ∨ (j=DS ∧ ¬md)
  // 규칙 본문의 if 사슬. 위에서부터 처음 맞는 분기 하나만 쓴다.
  Brₘ(f,j) ≔ busClass  (ble∧¬raw∧f=FD∧j=DS∧¬csl)
           ≔ busLabel  (ble∧¬raw∧f=FD∧j=DS∧csl)
           ≔ label     (csl∧¬raw∧¬strong(f,j)∧Rev(j))
           ≔ subset    (spt∧¬strong(f,j)∧(j=BS∨(j=DS∧md)))
           ≔ perCase   (그 외)
  Powerₘ ≔ ∀ε∈F : Inₘ(f,j) ⇒ Pwₘ(ε)
  Pwₘ(ε) ≔ ⋀k(Fε∧¬Openε∧σu=k ⇒ σv=k)                          (busClass)
         ≔ Fε∧¬Openε ⇒ LM(u,v)                                 (busLabel, label)
         ≔ Fε∧¬Openε ⇒ Sub(u,v)                                (subset)
         ≔ ∀q : Chk(q)∧Fε∧¬Openε ⇒ (V(q,ε)⇒P(q,v)) ∧ (Rev(j)⇒(P(q,v)⇒V(q,ε)))   (perCase)
  // label 분기에서 spt가 아니면 LM을 비트마다 따로 쓴다(Label[s,b]<->Label[t,b]). 의미는 같다.

  // 모드 표. 각 분기는 아래 경우별 진술로 바꿔 쓸 수 있다(formal/RedstoneFormal/Encoding.lean
  // soundnessOn_of_rule, rule_of_soundnessOn). 전제: σ는 choice라서 one-hot, Label 코드는 함수에 대해 단사이고
  // 0·전체·보수 코드를 지킨다(dsl.rs 테스트가 2입력 어휘 전부와 3입력 표본에서 확인), 가루는 신호를 실음(Labels).
  // label·busClass 분기는 모든 행을 제약하므로 역방향(경우별 ⇒ 규칙)은 그때 모든 행이 Chk여야 성립한다.
  Fwₘ(f,j) ⇔ Inₘ(f,j)
  Rvₘ(f,j) ⇔ Inₘ(f,j) ∧ (Rev(j) ∨ (ble∧¬raw∧f=FD∧j=DS))
  Powerₘ ⇔ ∀ε,q : Chk(q)∧Fε∧¬Openε ⇒ (Fwₘ(f,j)⇒(V(q,ε)⇒P(q,v))) ∧ (Rvₘ(f,j)⇒(P(q,v)⇒V(q,ε)))
  // csl·spt는 Fw·Rv에 나오지 않는다. 인코딩만 바꾼다. 플래그별 표는 lean_exact_placer_verification.md 4.1절.

  // 선택한 전원 근거는 실제 연결이어야 하고, 정해진 순서도 따라야 한다.
  // 가루끼리 서로를 근거로 삼아 전원 없이 켜지는 식의 순환을 막는다. 리피터는 단계를 올린다.
  // merged 모드는 r을 쓰지 않는다(가루 OR의 근거는 경우마다 다를 수 있어서 Coverageₘ의 ρ 또는 lazy 루프 절이 맡는다).
  Order ≔ ∀ε : ¬Given(v) ⇒
    (Jε⇒Fε) ∧ (Jε∧j≠BS⇒¬Z(u))
    ∧ (Jε∧j=RS∧stageMax>0∧¬Cut(u,v)⇒su<sv)
    ∧ (Jε∧j≠RS∧rankMax>0∧¬md⇒ru<rv)
    ∧ (Jε∧j≠RS∧stageMax>0∧¬(j=DS∧Cut(u,v))⇒su≤sv)

  // 켜진다고 표시한 칸에는 켜질 근거가 있어야 한다.
  // 블록(merged 모드에서는 가루도)은 각 검사 행에서 실제로 켜진 원천이 하나 이상 있어야 한다.
  // gmp에서는 경우별 근거를 rsdsl이 아니라 native 마스크 절이 맡는다.
  Sup(q,ε) ⇔ Jε ∧ V(q,ε)
  Earlier(q,u,c) ⇔ if Given(u) then ρq(c)>0 else ρq(u)<ρq(c)
  Coverageₘ ≔ ∀c,q : ¬Given(c)∧¬knownAir(c) ⇒
    ((D(c)∨R(c))∧¬Z(c)⇒⋁{Jε:ε=(u,c,f,j)∈F∧j≠BS})
    ∧ (¬gmp∧Chk(q)∧P(q,c) ⇒ Covₘ(q,c))
  Covₘ(q,c) ≔ (B(c)∨D(c)) ⇒ ⋁{Sup(q,ε)∧Earlier(q,u,c) : ε=(u,c,f,j)∈F, j∈{BS,DS}}    (caseRankMax>0)
            ≔ (B(c) ⇒ ⋁{Sup(q,ε) : ε=(u,c,f,BS)∈F})
              ∧ (lazyDustMerge∧D(c) ⇒ ⋁{Sup(q,ε) : ε=(u,c,f,DS)∈F})                  (그 외)
  // caseRankMax>0에서 c가 rankCell이 아니면 Earlier 쪽 OR이 비어(⋁∅=false) 켜진 블록·가루가 될 수 없다.
  // grouped_feed_coverage는 같은 OR을 원천 칸(6이웃과 계단 대각선)별로 묶어 쓰는 변형이다.
  // 두 식이 같다는 것은 의도일 뿐 증명하지 않았다.

  // 경우별 순위는 원천(토치·리피터·스위치)과 공기에서 0으로 다시 시작한다. binaryCaseRanks는 ρ를 비트열로 쓰고
  // 원래 상한을 넘지 않게 한다.
  CaseOrder ≔ caseRankMax>0 ⇒ ∀q,c : rankCell(c) ∧ κc∈{Air,Torch,Repeater,Switch} ⇒ ρq(c)=0
            ∧ (binaryCaseRanks ⇒ ρq(c) ≤ caseRankMax)

  // 켜진 블록이 실은 함수 k를 설명할 수 있는 작은 이웃 신호 집합(≤3개)이 실제로 이웃에 있어야 한다.
  // needsCover(k,G)는 Rust(sparse_covers)가 계산한다: k가 켜지는 행마다, 그 행에서 켜지고 k에 포함되는 함수들의 극소 집합.
  // 커버리지와 건전성이 이를 함의한다는 것은 rsdsl 주석의 주장이며 증명하지 않았다.
  Covers ≔ sparseSolidCovers ⇒ ∀c,(k,G)∈needsCover : ¬knownAir(c)∧¬Given(c) ⇒
    (B(c)∧Car(c,k) ⇒ ⋁{Car(c+e,j) : e∈D₆, j∈G})

  // 토치는 붙어 있는 블록이 꺼지면 켜지고, 켜지면 꺼진다. 단계도 받침보다 뒤여야 한다.
  // csl이면 보수 코드로 쓰고(Encoding.lean labelComplement_iff), gtt이면 rsdsl은 비우고 native 절 N_gtt가 대신한다.
  TorchRuleₘ ≔ ∀c,a :
    (¬gtt∧csl∧¬raw ⇒ (T(c,a) ⇒ ⋀b(λ(c,b)⇔¬λ(c+δ(a),b))))
    ∧ (¬gtt∧¬(csl∧¬raw) ⇒ ∀q : Chk(q)∧T(c,a) ⇒ (P(q,c)⇔¬P(q,c+δ(a))))
    ∧ (T(c,a)∧stageMax>0∧¬Given(c)⇒s(c+δ(a))<sc)

  // 다른 리피터의 옆을 구동해 잠그는 배치는 현재 모델에서 금지한다. Minecraft에서 불가능하다는 뜻은 아니다.
  NoLock ≔ ∀c,d,p∈⊥(d) : ¬(R(c,d)∧R(c+d̄,p))
  // 스위치 옆 블록 주변의 토치·리피터 배치 중, 현재 모델이 안전하게 다루지 않는 조합을 금지한다.
  SwitchGap ≔ ∀c,a,k,e≠δ(a),b∈A,d : swSite(c,a,k) ⇒
    ¬(W(c,a,k)∧T(c+e+opposite(δ(b)),b))
    ∧ ¬(W(c,a,k)∧B(c+e)∧R(c+e+d,d̄))

  // 사용자나 앞선 배치 단계가 지정한 부품·신호를 그대로 유지한다.
  Fixed ≔ (∀fixed(c,m):κc=m) ∧ (∀givenSig(c,k):Car(c,k))
  // 이번 배치에 필요한 입력마다 스위치를 정확히 하나 둔다.
  Inputs ≔ ∀k : input(k)∧present(k) ⇒ Σ{[W(c,a,k)]:swSite(c,a,k)}=1
  // 출력 o를 c에서 읽을 수 있는지 판정한다. 신호가 맞고 출력 종류에 맞는 부품이어야 한다.
  // 상자 밖을 구동하는 출력은 토치 또는 바깥을 향한 리피터로 제한한다.
  // partial(o)이면 관심 행(cared)에서만 진리표가 맞으면 된다.
  Fit(o,c) ≔ if driving(o) then T(c)∨⋁{R(c,d):c+d̄∉C}
             else if solidOut(o) then B(c) else D(c)∨R(c)∨T(c)
  Obs(o,c) ⇔ ¬knownAir(c) ∧ outSite(o,c) ∧ Fit(o,c) ∧
    (if partial(o) then ⋁{⋀{P(q,c)⇔on(k,q) : cared(o,q)} : outClass(o,k)}
     else ⋁{Car(c,k):outClass(o,k)})
  // 모든 출력은 허용된 위치 중 적어도 한 곳에서 관측할 수 있어야 한다.
  // stageOutputSearch(logical_stage_budget)이면 rsdsl은 이 절을 빼고, Rust가 같은 절을 CNF 끝(필수 접미사)에 붙인다.
  // 예비 탐색만 그 접미사 없이 푼다.
  Outputs ≔ (¬stageOutputSearch ⇒ ∀o∈O : ⋁{Obs(o,c):outSite(o,c)})
          ∧ (repeaterDrivingOutputs ⇒ ∀o,c : driving(o)∧Obs(o,c) ⇒ R(c))
  // 단계 탐색이 가정·필수 절로 쓰는 정의. 그 자체로는 아무것도 강제하지 않는다.
  SearchSource(k) ⇔ (stageOutputSearch∨sourceObservations) ∧ ⋁c(T(c)∧Car(c,k))
  // 설정한 최대 블록·리피터 수를 지킨다. minTorches가 주어지면 토치와 받침 블록의 최소 수도 강제한다.
  Bounds ≔ (maxBlocks≠∅⇒Σc[κc≠Air]≤maxBlocks)
          ∧ (maxRepeaters≠∅⇒Σc[R(c)]≤maxRepeaters)
          ∧ (minTorches>0⇒Σc[T(c)]≥minTorches ∧ Σc[B(c)]≥minTorches)

  // Fed는 c로 들어오는 연결 중 전원 근거로 선택한 것이 있다는 뜻이다.
  Fed(c)⇔⋁{Jε:ε=(u,c,f,j)∈F}
  // 옵션이 켜져 있으면 중복된 근거 선택을 줄인다.
  // 가루·리피터의 근거는 최대 하나로(merged 모드에서는 리피터만), 들어오는 근거가 없는 칸의 불필요한 순위는 0으로 둔다.
  Symmetry ≔ symmetryBreaking ⇒ ∀c :
    (¬knownAir(c) ⇒ ((¬md∨R(c)) ⇒ Σ{[Jε]:ε=(u,c,f,j)∈F∧j≠BS}≤1)
                    ∧ (rankMax>0∧rc≥1⇒Fed(c)) ∧ (stageMax>0∧sc≥1⇒Fed(c)∨T(c)))
    ∧ (knownAir(c) ⇒ rc=0 ∧ sc=0)
  // 원천 종류는 들어오는 순위 부등식이 없으므로 순위를 0으로 내려도 해가 남는다(rsdsl 주석의 주장).
  CanonRank ≔ canonicalSourceRanks ⇒ ∀c :
    (κc∈{Air,Switch,Torch,Repeater}⇒rc=0) ∧ (κc∈{Air,Switch}⇒sc=0) ∧ (¬timing∧Given(c)⇒sc=0)
  // 거울 비교에서 토치 위치만 볼지, 공기가 아닌 모든 칸을 볼지 고른다.
  x(c) ≔ if mirrorTorches then T(c) else κc≠Air
  // 앞부분이 같은 동안 다음 칸을 비교해, 거울상 중 정해진 순서의 대표를 남긴다.
  // Same은 “여기까지 같음”이다. 입력·고정 조건도 대칭인 경우에만 host가 mirror를 제공해야 한다(graphScope면 제공하지 않음).
  Mirror ≔ ∀mirror(g,i,c,m) :
    (i=0⇒Same(g,i)) ∧ (Same(g,i)∧x(c)⇒x(m))
    ∧ (Same(g,i)∧(x(c)⇔x(m))⇒Same(g,i+1))
  // 옵션이 켜지면 가루·리피터·토치는 다른 칸의 전원 근거가 되거나 출력으로 쓰여야 한다.
  // 쓰이지 않는 가루도 주변 선 모양을 바꿀 수 있으므로, 이 옵션은 모든 해를 보존한다고 볼 수 없다.
  Useful ≔ ∀c : requireUseful∧¬Given(c)∧¬knownAir(c)∧(T(c)∨R(c)∨D(c)) ⇒
    ⋁{Jε:ε=(c,v,f,j)∈F} ∨ ⋁{Obs(o,c):outSite(o,c)}

  // 가산기 타일을 반복 연결할 때 앞 타일을 대신하는 가상 영역이다. 캐리 입력 스위치와 블록만 허용한다.
  Ghost ≔ ∀c : ghost(c)∧κc≠Air ⇒
    ⋁{W(l):carrySite(l,s,t,p)∧l=c} ∨ ⋁{W(l)∧B(c):carrySite(l,s,t,p)∧s=c}
  // 선택한 캐리 입력 위치에 맞춰 입력 토치와 출력 블록 위치를 맞춘다.
  Carry ≔ ∀carrySite(l,s,t,p) : W(l)⇒T(t,W)∧⋀{Obs(o,p):solidOut(o)}
  // 한 방향으로만 변해야 하는 신호는 같은 방향으로 변하는 신호에서만 받게 한다.
  // 타일을 연쇄 연결할 때 캐리에 일시적인 펄스가 생기는 것을 억제하려는 조건이다.
  Monotone ≔ ∀(u,v,f,j)∈F, M∈{inc,dec} : monotoneSignals ⇒
    (⋁{Car(v,k):M(k)}⇒⋁{Car(u,k):M(k)})
  // 옆 타일의 신호가 섞이지 않도록 경계의 불필요한 가루·토치·리피터 상호작용을 막는다.
  Seam ≔ ∀seam(c,d,n) : seamIsolation ⇒
    ¬(D(c)∧(D(n)∨T(n)∨W(n))) ∧ ¬(D(c)∧(R(n,d)∨R(n,d̄)))
    ∧ ¬(D(c)∧D(n+U)∧¬B(c+U)) ∧ ¬(Points(c,d)∧B(n))
    ∧ ¬(T(c)∧(D(n)∨R(n,d̄))) ∧ ((R(c,d)∨R(c,d̄))⇒κn=Air)
    ∧ ¬(H(c)∧D(n)) ∧ ¬(B(c)∧R(n,d̄)) ∧ (W(c)⇒κn=Air)

  // 옵션이 켜지면 모든 전원 연결에 시간 순서를 건다. 리피터는 1틱, 가루·블록은 0틱이다.
  // 토치도 1틱 이상 뒤여야 하고, 출력은 지정된 시간 안에 도달해야 한다. 이 식에는 Cut 예외가 없다.
  Timing ≔ timing ⇒
    (∀(u,v,f,j)∈F : su+[j=RS]≤sv)
    ∧ (∀c,a : Given(c)∧T(c,a)⇒s(c+δ(a))<sc)
    ∧ (∀delay(o,d),c : outSite(o,c)∧Obs(o,c)⇒sc≤d)

  // ── Rust가 덧붙이는 native 절 Nₖ (dsl.rs build_dsl_with) ─────────────────
  // 설정이 켠 모듈의 절을 Φₘ에 더한다. 각 모듈의 [분류]는 다음과 같다.
  //   [대체]      rsdsl이 비운 조건을 같은 의미로 다시 씀
  //   [함의 주장] 코드 주석·테스트는 Φₘ(과 founded 전원)의 해를 자르지 않는다고 하지만 일반 증명이 없음
  //   [탐색 제한] 일부러 해 공간을 줄임. 놓치는 해가 있을 수 있음
  //   [가정]      시간 예산 동안만 가정 리터럴로 걸고 최종 탐색에서는 뺌. CNF에는 정의 절만 남음
  // 공통 기호: 원천 칸과 실제 전원 간선.
  Drv(c) ⇔ T(c) ∨ W(c)
  // acyclic.rs power_edges(distinguish_strong): 블록→가루는 블록 대신 그 블록의 강전원 원천 x에서 시작한다.
  Arc(u,v) ⇔ ⋁{Fε : ε=(u,v,f,j)∈F, ¬strong(f,j)} ∨ ⋁{F(u,b,f,BS)∧F(b,v,FB,DS) : f∈{FT,FR,FW}}
  // 가루로 들어오는 가루 아닌 공급과, 가루끼리의 연결.
  Ext(q,c) ⇔ ⋁{F(u,c,f,DS)∧P(q,u) : f∈{FT,FR,FW}} ∨ ⋁{F(b,c,FB,DS)∧⋁{F(x,b,f,BS)∧P(q,x) : f∈{FT,FR,FW}}}
  Link(u,v) ⇔ F(u,v,FD,DS)

  // refine_torch_functions (gtt). [대체] Encoding.lean torchRule_iff_grouped: 토치가 0이 아닌 신호를 싣고
  // 받침이 신호를 실으면 TorchRule(모든 행)과 동치(증명). 보수 함수가 어휘에 없으면 ¬(T(c,a)∧σc=k).
  N_gtt ≔ ∀c,a,k : (∃q:on(k,q)) ⇒ (T(c,a) ∧ σc=k ⇒ σ(c+δ(a))=k̄)

  // gather_power (power_certificate.rs). 칸마다 “모은 값” 꼭짓점 G와 실제 값 꼭짓점 P를 두고 순위 R∈[0,2|C|)를 고른다.
  // c′는 c의 실제 값 꼭짓점이다. [함의 주장] 강연결 성분마다 모으는 in-tree와 나누는 out-tree로 모든 행의 founded
  // 전원을 공유 순위 2|C|개로 증명한다는 주석. 3꼭짓점 그래프 전수 테스트만 있다.
  N_cert ≔ ∀c,q : (G(q,c) ⇒ P(q,c))
    ∧ (G(q,c) ⇒ Drv(c) ∨ ⋁u(Arc(u,c)∧R(u)<R(c)∧G(q,u)) ∨ ⋁u(Arc(u,c)∧R(u′)<R(c)∧P(q,u)))
    ∧ (P(q,c) ⇒ Drv(c) ∨ (R(c)<R(c′)∧G(q,c)) ∨ ⋁u(Arc(u,c)∧R(u′)<R(c′)∧P(q,u)))

  // bus_power (bus_power.rs certificate). 가루마다 순위 Rb와 모은 값 Gb. 가장 높은 순위의 켜진 가루는 실제 공급을 모아야 한다.
  // [함의 주장] 연결된 가루가 한 신호를 실을 때(ble) 각 켜진 행이 외부 공급에서 온다. 4꼭짓점 고리 테스트만 있다.
  N_bus ≔ ∀c,q : D(c) ⇒ (Gb(q,c) ⇒ Ext(q,c) ∨ ⋁u(Link(u,c)∧Rb(u)<Rb(c)∧Gb(q,u)))
                      ∧ (P(q,c) ⇒ ⋁v(Link(c,v)∧Rb(c)<Rb(v)) ∨ Gb(q,c))

  // bus_power_partitions = h (signature_regions). 상자를 h단계 이등분한 영역 Ω, 0이 아닌 함수 k, k의 극소 공급 행 r마다.
  // [함의 주장, 완화] 영역 밖으로 이어지지 않는 k 가루 묶음은 영역 안에서 그 행의 공급을 받는다.
  // 같은 이름의 다른 묶음이 증인을 나눠 쓸 수 있어 정확한 조건보다 약하다.
  N_sig ≔ ∀Ω,k,r : ⋁{D(c)∧σc=k : c∈Ω} ⇒ ⋁{D(c)∧σc=k∧Link(c,v) : c∈Ω,v∉Ω} ∨ ⋁{D(c)∧σc=k∧Ext(r,c) : c∈Ω}

  // bus_strength_rows = L (signal_strength). 층 ℓ<min(L,|Q|)마다 함수 k의 ℓ번째 대표 행 rₖ(ℓ)(공급 후보가 적은 순).
  // 거리 dℓ(c)∈[0,14]. 켜진 가루마다 그 행에서 공급받는 가루까지 거리가 줄어드는 경로가 있다.
  // [탐색 제한·물리 보강] Φₘ은 15칸 감쇠를 모르므로 대표 행에서 15칸을 넘는 해(물리적으로 꺼지는 해)를 뺀다.
  // 다른 행은 보장하지 않는다(2.4절의 Reach15는 이 행들에서만).
  N_len ≔ ∀ℓ,v : want(v) ⇒ root(v) ∨ ⋁u(Link(u,v)∧want(u)∧dℓ(u)<dℓ(v))
    where want(c) ⇔ D(c)∧⋁{σc=k : rₖ(ℓ) 존재};  root(c) ⇔ ⋁{σc=k∧Ext(rₖ(ℓ),c)}

  // output_supply_partitions = h (output_supply). 영역 Ω와 출력 o(함수 Fo)마다. Tap(o,c)는 출력 위치 리터럴(Obs).
  // [함의 주장] 토치 사이의 전원 간선은 모두 양(positive)이므로 출력 상류 신호는 출력의 꺼짐 행에서도 꺼진다.
  N_out ≔ ∀Ω,o,q : Fo(q) ∧ ⋁{Tap(o,c):c∈Ω} ⇒ ⋁c(src_Ω(c) ∧ ⋀{¬P(q′,c) : ¬Fo(q′)} ∧ P(q,c))
    where src_Ω(c) ⇔ (c∈Ω∧Drv(c)) ∨ (c∉Ω∧⋁{Arc(c,v):v∈Ω}) (h=1이면 앞 항만)

  // origin_subset_limit > 0 (origin_sets.rs, OR 넷이 있으면 bus_origins.rs PassiveOrigins). 칸마다 원본 원천 집합 M(c)를
  // 고른다(같은 파형을 내는 원천 조합이 여럿이면 SAT가 하나 선택). Mem(c,j)는 “원천 j가 M(c)에 있음”이다.
  // [탐색 제한] 원본 넷리스트의 원천 구조를 강제한다: 토치는 원본 NOR 하나를 만들고, 논리 원천마다 토치 하나.
  N_orig ≔ (W(c,a,k)⇒M(c)=out(k)) ∧ (Tap(o,c)⇒M(c)=out(o)) ∧ (T(c)⇒⋁n M(c)=out(n))
         ∧ (T(c,a)∧M(c)=out(n) ⇒ M(c+δ(a))=mount(n)) ∧ (¬duplicates ⇒ 논리 원천당 토치 ≤1)
         ∧ (Arc(u,v)∧Mem(u,j) ⇒ Mem(v,j)) ∧ (j<rankLayers ⇒ (Mem(v,j) ⇒ Drv(v) ∨ ⋁u(Mem(u,j)∧Arc(u,v)∧Rj(u)<Rj(v))))

  // power_sweeps = p, power_sweep_rows = S (sweep_power.rs). 칸 순서 π=(x+y+z, z, y, x)로 오름·내림을 번갈아 p번 훑는다.
  // 한 번 훑을 때 π 순서대로 reach(c) ≔ reach(c) ∨ ⋁{Arc(u,c)∧reach(u) : u가 그 방향에서 앞}.
  // [탐색 제한] 방향을 p−1번 이하로 바꾸는 전원 경로만 인정한다.
  N_sweep ≔ ∀q∈S,c : P(q,c) ⇒ reach_p(q,c),   reach_0(q,c) ⇔ Drv(c)∧P(q,c)
  // output_cone_sweeps = p′. 출력 위치에서 Arc와 토치→받침을 거꾸로 p′번 훑어 닿는 칸 used(c). [탐색 제한]
  N_cone ≔ ∀c : T(c)∨R(c)∨D(c) ⇒ used(c)

  // graph_region_radius>0 (graph_regions.rs preference·prove_sources). 원본 원천 n마다 Memₙ(c) ⇔ ⋁{σc=k : n∈mask(k)}
  // (unique_positive_labels). graph_scope이면 guard는 단위 절(“그래프 영역 원천 증명”), 아니면 가정 리터럴이다.
  // graph_mask_power는 graph_scope를 요구하므로 gmp 실행에서는 항상 단위 절이다.
  // [함의 주장] rsdsl Powerₘ에서 빠진 블록·가루 싱크의 순방향 조건을 마스크가 대신한다(rsdsl 주석). 증명 없음.
  // Lean은 Powerₘ만으로는 L1·C12가 나오지 않음을 보였다(Modes.lean graphMask_L1_fails, graphMask_C12_fails).
  // 둘째 줄은 graph_source_tiles=1의 원천별 칸 도달 증명(rooted_cover)이다. 타일이 크면 타일 안의 끊김을 잊고
  // 최종 시뮬레이터 검사가 확인한다. graph_distance_band·graph_path_variants는 거리 띠·경로 후보 변형이다.
  N_mask ≔ guard ⇒ ∀n,u,v,c : (Arc(u,v)∧Memₙ(u) ⇒ Memₙ(v))
         ∧ (Memₙ(c) ⇒ driverₙ(c) ∨ ⋁u(Arc(u,c)∧Memₙ(u)∧Rₙ(u)<Rₙ(c)))

  // continuation_ports (checkpoint_junctions.rs require_open_ports). [탐색 제한] 다음 단계가 읽을 수 있게
  // 중간 출력 리피터 앞에 받침 있는 빈칸을 둔다.
  N_port ≔ ∀o∈ports : ⋁{Tap(o,c) ∧ R(c,d) ∧ κ(c+d̄)=Air ∧ B(c+d̄+D)}

  // checkpoint 분기(prefer_logical_order ∧ starting_cells ∧ stage_edit_radius; checkpoint_routing.rs,
  // checkpoint_junctions.rs preferences·source_limits). [가정] 편집 수 ≤ radius, 새 블록 수 상한,
  // 측정한 신호 근처의 경로·접합 선호, 이전 토치 파형 개수 상한을 한 리터럴로 묶어 시간 예산 동안만 가정한다.
  // checkpoint_optional_kinds는 해당 worker의 solver에만 κc∈{Air, 시작 종류} 단위 절을 넣는다. [탐색 제한]
  A_ckpt ≔ editCount ≤ radius ∧ newBlocks ≤ limit ∧ routeHints ∧ sourceLimits

  // 가드(@guarded). relax_soundness(진단 전용)나 physical_cut_rounds>0이면 건전성·커버리지 절마다 가드 리터럴 g를 붙여
  // g ⇒ 절로 grounding한다. relax_soundness에서는 g가 자유라 Φₘ보다 약하다(테스트가 ¬g를 가정해 어긋난 관계를 찾음).
  // physical_cut_rounds는 위반된 묶음만 먼저 싣는 warm 단계이고, 본 탐색 전에 나머지 묶음을 모두 싣는다.
  // 그 밖의 native 모듈(이 문서에서 식으로 쓰지 않음): direct_input_inverters(입력 반전 토치 위치 정규화, [탐색 제한]),
  // port_path_region_side(port_paths.rs), source_derivation·signal_forest(influence.rs), eager_feedback,
  // 단계 탐색의 필수 출력 접미사. graph_scope 자체도 Kind·Sig 선택지를 줄이는 [탐색 제한]이다(첫 해 탐색 전용).

  // 실제 탐색에서는 Φₘ과 native 절에 더해, 이미 거절한 배치를 막는 절과 발견한 순환을 막는 절을 추가한다.
  Ψₙ ≔ Φₘ ∧ ⋀{Nₖ : 설정이 켠 모듈} ∧ ⋀i≤n(⋁{κc≠m:(c,m)∈Blockedᵢ∧c∈C}) ∧ ⋀Λₙ
  Λₙ ≔ acyclic.rs의 루프 절
  // 솔버가 찾은 배치를 실제 시뮬레이터 검사까지 통과시켜야 최종 결과로 받아들인다.
  Accepted(E) ⇔ Ψₙ(I,E) ∧ Verifier(decode(E))

  // 이 파일은 현재 구현을 읽기 쉽게 적은 명세다. 실행 입력이나 Minecraft 전체의 정식 증명은 아니다.
  Φₘ : exact_placer.rsdsl · d7b0e68(마지막 변경 28d8462) · 기본값 m(모든 플래그 거짓)은 3e9a4cc의 Φ와 같음
  // tests/lean_rule_drift.rs가 건전성·토치 규칙과 그 정의(Powered, RawClass, Carries, Label, LabelsMatch,
  // SignalSubset, CheckCase, Cut, Strong, merged_dust)의 해시를 formal/RedstoneFormal/Phi.lean 기록과 대조한다.
  Φₘ ≠ Minecraft 전체 의미론;  이 파일 ≠ SMT-LIB;  timeout ⇒ unknown
  // 마지막 식은 “모든 유효한 Minecraft 배치를 이 표현으로 담을 수 있다”는 주장이다. 아직 증명되지 않았다.
  // G는 입력 그래프, L은 물리 배치, Inst는 입력 변환, Rep는 표현과 배치의 대응, Validₘ은 물리적 유효성이다.
  ∀G,I,L : Inst(G,I)∧Validₘ(G,L) ⇒ ∃E:Rep(E,L)∧Φₘ(I,E)   [미증명]
```

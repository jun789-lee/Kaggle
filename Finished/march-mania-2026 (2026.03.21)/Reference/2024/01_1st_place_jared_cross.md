# 1st Place Solution — Jared Cross

**대회**: March Machine Learning Mania 2024
**순위**: 1st Place
**Private LB Score**: 0.05313
**작성일**: Apr 15, 2024
**원문**: https://www.kaggle.com/competitions/march-machine-learning-mania-2024/writeups/jared-cross-1st-place-solution

---

## 배경

고등학교 과학·통계 교사이자 야구 선수 프로젝션 컨설턴트. 수업에서 Kaggle 대회(Titanic 등)를 활용하며 학생들도 이번 대회에 참여.

---

## 솔루션

### 핵심 아이디어

- Nate Silver(Silver Bulletin)의 Men's / Women's 팀 레이팅을 출발점으로 사용
- 두 팀 레이팅 차이를 승률로 변환하는 단순 공식 적용
- 토너먼트 5,000회 시뮬레이션 (1시간 이내)
- **갬블 요소**: South Carolina(여자부)와 UConn(남자부)을 "슈퍼팀"으로 설정 → 모든 게임 승리로 처리

### 승률 변환 공식

**남자부:**
```r
msilver_wpct = function(pwr1, pwr2){
    pred_pt_margin = (pwr1 - pwr2)
    tscore = pred_pt_margin / 11
    pnorm(tscore)
}
```

**여자부 (홈 어드밴티지 포함):**
```r
wsilver_wpct = function(pwr1, pwr2, home=0){
    # home = 1(홈), 0(중립), -1(원정)
    hfa = 2.73 * home
    tscore = (pwr1 - pwr2 + hfa) / 11.5
    pnorm(tscore)
}
```

- 여자부 1~4시드는 1·2라운드에서 홈 어드밴티지 적용

---

## 실행

- 시뮬레이션 횟수: **5,000회**
- 런타임: 1시간 이내

---

## 결론

- 단순한 모델이지만 외부 레이팅 데이터(Nate Silver) 활용이 핵심
- "슈퍼팀" 갬블 전략이 이번엔 적중 (UConn 남자부 연속 우승, SC 여자부 우승)
- 저자 본인도 "나중에 보니 갬블을 과도하게 썼을 수도 있다"고 회고
- 포맷(브라켓 제출) 자체를 즐겼으며, 점수차 MAE 방식 도입 가능성에 동의

---

## 댓글 요약

- "Nate Silver 데이터는 Silver Bulletin 유료 구독이 필요하지 않나?" 라는 지적 있음
- 고등학교에서 ML을 가르친다는 점에서 커뮤니티 호응 높음

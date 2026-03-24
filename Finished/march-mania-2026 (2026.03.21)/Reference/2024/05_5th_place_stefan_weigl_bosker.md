# 5th Place Solution — Stefan Weigl-Bosker

**대회**: March Machine Learning Mania 2024
**순위**: 5th Place
**Private LB Score**: 0.05563
**원문**: https://www.kaggle.com/competitions/march-machine-learning-mania-2024/writeups/stefan-weigl-bosker-5th-place-submission

---

## 배경

- 브루클린 출신 18세 고등학생
- ML 1년 과정 수료 + 독학 → 그러나 이 대회에서는 ML보다 통계 접근법이 유효

---

## 솔루션

### 예측 방법

- **남자부**: KenPom의 **AdjEM** (조정 효율 마진) 사용
- **여자부**: Massey의 **Power Ratings** 사용

### 승률 계산 (t-score + 정규분포)

70 포제션 기준으로 스케일 조정 후 정규분포로 승률 계산.

**남자부:**

```
t = 0.7 × (AdjEM_1 - AdjEM_2) / σ_M
```

- σ_M (표준오차) = **9**

**여자부 (홈 어드밴티지 포함):**

```
t = 0.7 × (Pwr_1 - Pwr_2 + hfa) / σ_M
```

- σ_M (표준오차) = **12**

---

## 실행 정보

| 항목 | 값 |
|------|-----|
| 시뮬레이션 횟수 | **50회** |
| 수동 오버라이드 | 없음 |
| 제출 구분 | 이 제출이 백업 제출 |

---

## 주목할 점: 브라켓 수가 적을수록 성적이 좋았던 이유

> "브라켓을 더 많이 시뮬레이션할수록 성적이 나빠졌다."

저자의 해석:
- 50개만 시뮬레이션하면 예측에 **오차**가 생김
- 그 오차 방향이 마침 **실제 게임 결과의 편차 방향과 일치**했을 가능성
- 즉, 예측 노이즈가 실제 결과 노이즈와 우연히 정렬됨
- 이 전략을 의도적으로 채택했지만 결과가 예상보다 좋았다고 인정

---

## 데이터 출처 및 감사

- **KenPom** (AdjEM) — 남자부 레이팅
- **Massey** — 여자부 파워 레이팅
- **@jaredcross** — 시뮬레이션 코드 참고
- Kaggle 호스팅에 감사

# 3rd Place Solution — Adam Bachmeier

**대회**: March Machine Learning Mania 2024
**순위**: 3rd Place
**Private LB Score**: 0.05536
**작성일**: Apr 23, 2024
**원문**: https://www.kaggle.com/competitions/march-machine-learning-mania-2024/writeups/adam-bachmeier-3rd-place-solution

---

## 배경

- St. John's University 컴퓨터 사이언스 졸업(2014), 10년 경력 소프트웨어 엔지니어
- 최근에야 데이터 사이언스 분야로 진입; 사내 AI 부트캠프(3주) 수료 후 첫 Kaggle 대회 참가

---

## 솔루션

### 핵심 아이디어

- Nate Silver의 2024 March Madness 확률 매트릭스(남자부·여자부) 사용
- **`goto_conversion`** 메서드로 **favorite-longshot bias** 보정
- 보정된 확률로 weighted coin flip → 브라켓 시뮬레이션

### goto_conversion이란?

배당률(odds)을 확률로 변환할 때 발생하는 편향(즐겨찾는 팀이 과소평가, 언더독이 과대평가되는 현상)을 보정하는 방법. 스포츠 베팅 및 Kaggle Optiver 대회 등에서도 유용하게 활용됨.

---

## 실행 정보

| 항목 | 값 |
|------|-----|
| 데이터 전처리 | 클리닝만 |
| 시뮬레이션 횟수 | **99회** |
| 제출 횟수 | 1 |
| 런타임 | 30초 미만 |

---

## 참고/감사

- **@jeffsonas** (Competition Host): 노트북 외부 환경(VS Code)에서 작업 후 제출하는 방법 안내
- **@ryanchew1**: 샘플 제출 형식을 생성하는 공개 모델 제공
- **@kaito510**: `goto_conversion`을 포함한 2023년 및 2024년 공개 노트북 — 이 솔루션의 핵심 재료

---

## 댓글 요약

- "Nate Silver 데이터는 Silver Bulletin 유료 구독 필요" 라는 지적
- 1위, 3위, 4위 모두 Nate Silver 데이터 사용 → 외부 유료 데이터 의존 논란

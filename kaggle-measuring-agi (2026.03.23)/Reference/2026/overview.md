# Measuring Progress Toward AGI - Cognitive Abilities — Overview

- **마감일**: 2026-04-16 23:59:00 (투표 마감: 2026-05-22, 결과 발표: 2026-06-01)
- **평가 지표**: 정성 루브릭 (하단 상세)
- **원본 URL**: https://www.kaggle.com/competitions/kaggle-measuring-agi/overview
- **주최**: Kaggle × Google DeepMind
- **형식**: 해커톤
- **상금**: 그랜드 프라이즈 4개 × $25,000 + 트랙상 10개 × $10,000

---

## 대회 목표

단순 암기(recall)를 넘어, frontier 모델이 실제로 **추론·행동·판단**하는 능력을 평가하는 고품질 벤치마크를 설계하는 대회.

> "Design high-quality benchmarks that go beyond recall to evaluate how frontier models truly reason, act, and judge."

---

## 대회 구조 — 일반 Kaggle과 다름

예측 모델을 제출하는 게 아니라, **벤치마크(평가 태스크) 자체를 설계하는 대회**.

| 개념 | 설명 |
|------|------|
| **Task Notebook** | `kaggle_benchmarks` SDK로 평가 로직 작성하는 Kaggle 노트북 |
| **Task** | 노트북 실행 후 생성되는 재사용 가능한 평가 단위 |
| **Benchmark** | 여러 Task를 묶은 컬렉션 → 최종 제출물 |

- 노트북 1개 = 태스크 1개 (멀티 태스크 불가)
- **제출 조건**: 최소 5개 이상의 서로 다른 AI 모델로 벤치마크 실행 필요
- 제출 마감 후 모든 태스크/벤치마크 자동 공개

---

## 5개 트랙 (각 $20,000)

| 트랙 | 핵심 질문 |
|------|-----------|
| **Learning** | 모델이 새 규칙/개념을 몇 가지 예시만으로 습득해 일반화할 수 있는가? |
| **Metacognition** | 모델이 자신의 지식 한계와 확신도를 정확히 아는가? |
| **Attention** | 관련 없는 정보에 산만해지지 않고 핵심에 집중할 수 있는가? |
| **Executive Functions** | 다단계 계획 수립, 충동 억제, 유연한 전략 전환이 가능한가? |
| **Social Cognition** | 발화 의도, 타인의 믿음, 사회적 맥락을 추론할 수 있는가? |

---

## 평가 기준

| 기준 | 비중 | 세부 내용 |
|------|------|-----------|
| **Dataset quality & task construction** | 50% | 정답 모호성 없음, 통계적으로 유의한 샘플 수, 코드 품질 |
| **Writeup quality** | 20% | 문제 정의, 구현 방법, 데이터셋 설명, 결과 및 인사이트 |
| **Discriminatory power** | 15% | 모델 간 성능 차이를 의미 있게 구별하는가 (0%도 100%도 X) |
| **Community upvotes** | 15% | 벤치마크 업보트 수 (Writeup 업보트 제외) |

### 최소 요건
- 단일 주요 도메인에 집중
- 어떤 능력을 격리하는지 명시
- 기존 평가 대비 어떤 새로운 인사이트를 제공하는지 설명

---

## 제출물 구성

1. **Kaggle Writeup** (필수) — 1,500단어 이하, 트랙 선택 필수
   - 구성: 문제 정의 → 태스크/벤치마크 구현 → 데이터셋 → 기술 상세 → 결과/인사이트 → 참고문헌
2. **Kaggle Benchmark** (필수) — Writeup에 프로젝트 링크로 첨부
3. **Media Gallery** (선택) — 커버 이미지 필수
4. **Public Notebook** (선택)

---

## 사용 가능한 AI 모델

- Anthropic (Claude)
- Google Gemini / Gemma (단, Gemma 3은 structured output 및 이미지 미지원)
- DeepSeek / Qwen / Z.ai (이미지 미지원)
- OpenAI (추가 예정)

**쿼터**: $50/일, $500/월 자동 제공 (추가 필요 시: kaggle-benchmarks-agi-hackathon@google.com)

---

## 시작 방법

1. kaggle.com/benchmarks > "+ Create" 클릭
2. `kaggle_benchmarks` SDK (`@kbench.task()` 데코레이터)로 평가 로직 작성
3. 노트북 실행 → Task 자동 생성 (`.run.json` 출력 필요)
4. 여러 Task 묶어 Benchmark 구성 → Writeup에 링크 후 제출

- 가이드: https://www.kaggle.com/docs/benchmarks
- SDK GitHub: https://github.com/Kaggle/kaggle-benchmarks

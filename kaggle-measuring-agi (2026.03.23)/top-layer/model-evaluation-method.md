# Model Evaluation Method — Measuring Progress Toward AGI

## 평가 메트릭 (루브릭)

### 1. Dataset quality & task construction (50%)
- 정답이 모호하지 않아야 함 (객관적 채점 가능)
- 통계적으로 유의한 샘플 수
- 단일 주요 도메인/능력에 집중 (격리 원칙)
- 코드 품질 및 재현성

### 2. Discriminatory power (15%)
- **목표**: 모델 간 성능 차이가 펼쳐져야 함
- 너무 쉬우면 (모두 100%) → 탈락
- 너무 어려우면 (모두 0%) → 탈락
- 이상적: 점수 분포가 20%~80% 사이에 퍼져 있음

## 좋은 벤치마크 태스크의 조건
1. **격리 (Isolation)**: 딱 하나의 인지 능력만 측정
2. **객관성**: 채점 기준이 명확해서 자동화 가능
3. **변별력**: 상위 모델 vs 하위 모델 간 점수 차이가 큼
4. **신규성**: 기존 벤치마크와 차별화된 인사이트

## kaggle_benchmarks SDK 채점 방식
```python
# Pass/Fail 방식
kbench.assertions.assert_in(expected, response)        # 키워드 포함 여부
kbench.assertions.assert_contains_regex(pattern, text) # 정규식 매칭
kbench.assertions.assert_true(condition, expectation)  # 불리언 체크

# LLM-as-Judge 방식
assessment = kbench.assertions.assess_response_with_judge(
    response_text=response,
    judge_llm=kbench.judge_llm,
    criteria=["기준 1", "기준 2"]
)
```

## 단일 숫자 점수
- 현재 SDK는 태스크당 숫자 1개만 지원
- 여러 메트릭이 필요하면 태스크를 분리해서 Benchmark로 묶기

# goto_conversion 구현 체크리스트

> **목적**: 베팅 배당률 기반 확률 변환으로 메달권 예측 생성
> **근거**: 2022 Gold, 2024 Bronze, 2025 Silver 직접 제출 검증
> **마감**: 2026-03-19 오전 (수요일 밤까지 완료 목표)
> **방식**: goto_conversion 단독 제출 + 우리 pipeline과 앙상블 비교

---

## 왜 goto_conversion인가

일반적인 모델(ELO, Massey 등)은 정규시즌 데이터 기반이라 강팀을 과소평가한다.
강팀은 정규시즌에서 garbage time이 많고, 주전을 쉬게 하기 때문.
토너먼트에서는 거의 모든 경기가 치열해서 강팀의 실력이 더 잘 드러난다.

이는 **favourite-longshot bias**(배당률에서 강팀 확률이 과소평가되는 현상)와 동일 구조.
`goto_conversion`은 이 bias를 보정하는 알고리즘으로, multiplicative 방법보다 우월하다.

**핵심 수식:**
```
P(A가 특정 라운드에서 B를 이길 조건부 확률) = rd{R}_win / rd{R-1}_win
P(B가 특정 라운드에서 A를 이길 조건부 확률) = rd{R}_win / rd{R-1}_win

→ goto_conversion([1/P_A, 1/P_B]) = [P(A beats B), P(B beats A)]   ← 합이 1이 됨
```

---

## 보충 설명 A — rd{R}_win 값은 어디서 오는가?

`rd{R}_win`은 **베팅 시장(북메이커)이 출처**다.

토너먼트 시작 전, 베팅 사이트는 팀별로 "각 라운드까지 진출할 배당률"을 공시한다:

| 베팅 종류 | 예시 (Auburn) |
|-----------|---------------|
| To win Championship | 7.0배 |
| To reach Final Four | 3.5배 |
| To reach Elite Eight | 2.2배 |
| To reach Sweet 16 | 1.6배 |

이 배당률들을 goto_conversion으로 확률 변환하면:
```
rd7_win(Auburn) = 0.14   ← 우승 확률
rd6_win(Auburn) = 0.24   ← Championship 진출 확률
rd5_win(Auburn) = 0.28   ← Final Four 진출 확률
rd4_win(Auburn) = 0.45   ← Elite Eight 진출 확률
...
```

이 값들이 테이블에 **누적 진출 확률**로 저장된다.
(즉 rd5_win은 "Final Four까지 살아남을 확률" = 3라운드 모두 통과)

조건부 확률은 이 누적값을 이용해 계산한다:
```
P(Auburn이 Elite Eight(rd4)에서 이길 확률 | 이미 Sweet 16(rd3)에 도달)
  = rd4_win / rd3_win
  = 0.45 / 0.65 = 0.692
```

---

## 보충 설명 B — Favourite-Longshot Bias 보정 방법

### 문제: 단순 역수(multiplicative) 방법의 한계

```
UConn 우승 배당 4.0배  →  1/4.0 = 0.250
Auburn 우승 배당 6.0배  →  1/6.0 = 0.167
16번 시드 배당 200배   →  1/200 = 0.005
... 나머지 65팀 ...
전체 합계 = 1.08  ← 오버라운드 8% (북메이커 마진)
```

단순 정규화(`각 값 / 1.08`)는 모든 팀에서 동일 비율로 마진을 제거한다.
그런데 실제로는 **약팀(longshot)에 마진이 더 많이 붙어 있다**:
- 강팀(UConn)에 베팅하는 사람이 많음 → 경쟁 치열 → 마진 적게
- 약팀(16번 시드)에 베팅하는 사람이 적음 → 마진 많이 붙여도 무방

따라서 단순 정규화는 강팀 확률을 과소평가, 약팀 확률을 과대평가한다.

### goto_conversion의 보정 방식 (Shin 모델 기반)

베팅 시장에 내부 정보 보유자(insider) 비율 `z`가 있다고 가정한다.
북메이커가 관측하는 raw implied prob은 다음 관계를 만족한다:

```
raw_prob_i = z/n + (1-z) * p_i

여기서:
  z   = 내부자 비율 (오버라운드 크기에서 역산, 보통 0.02~0.05)
  n   = 결과 수 (68)
  p_i = 구하려는 진짜 확률
```

이를 p_i에 대해 풀면:
```
p_i = (raw_prob_i - z/n) / (1-z)
```

**단순 정규화와의 핵심 차이:**
```
단순 정규화:  p_i = raw_prob_i / Σraw_prob_j
             → 비율로 깎음 (강팀이 절대량 더 많이 깎임)

goto_conversion: p_i = (raw_prob_i - z/n) / (1-z)
             → 동일 절대값(z/n)을 빼고 리스케일
             → 약팀(작은 raw_prob)에서 상대적으로 더 많이 깎임
```

수치 비교 예시 (`z=0.03`, `n=68` 가정, `z/n ≈ 0.00044`):

| 팀 | raw prob | 단순 정규화 | goto_conversion |
|----|----------|-------------|-----------------|
| UConn | 0.250 | 0.231 | **0.243** ← 더 높게 |
| Auburn | 0.167 | 0.155 | **0.160** |
| 16번 시드 | 0.005 | 0.0046 | **0.0034** ← 더 낮게 |

→ 강팀 확률이 올라가고, 약팀 확률이 더 낮아진다.
→ 이것이 정규시즌 garbage time 과소평가 보정과 동일한 효과.

---

## PHASE 0 — 사전 이해

- [ ] **확률 테이블 구조 파악**: 테이블의 각 행 = 팀, 열 = 라운드별 진출 확률
  - `rd1_win`: First Four 통과 확률 (또는 Round of 64 진출 확률)
  - `rd2_win`: Round of 32 진출 확률 (Round of 64 통과)
  - `rd3_win`: Sweet 16 진출 확률
  - `rd4_win`: Elite Eight 진출 확률
  - `rd5_win`: Final Four 진출 확률
  - `rd6_win`: Championship Game 진출 확률
  - `rd7_win`: Champion 확률
  - **주의**: 이 값들은 "해당 라운드까지 진출할 누적 확률"임

- [ ] **조건부 확률 계산 방법 이해**:
  ```python
  # 라운드 R에서 팀이 이길 조건부 확률 (해당 라운드에 도달했다고 가정)
  p_cond = rd{R}_win / rd{R-1}_win
  ```
  - 예: 팀 A의 rd3_win=0.40, rd2_win=0.70이면 → 조건부 확률 = 0.40/0.70 = 0.571

- [ ] **라운드 번호 체계 파악** (Kaggle 코드 기준):
  - 남성부: First Four 포함 → rd1이 First Four
  - 여성부 (2022 이전): First Four 없음 → rd2가 Round of 64

- [ ] **goto_conversion 입력 형식 이해**:
  ```python
  # 입력은 확률이 아니라 "오즈(1/확률)"
  goto_conversion([1/p_A_cond, 1/p_B_cond])
  # 반환: [P(A beats B), P(B beats A)]  ← 합 = 1
  ```

---

## PHASE 1 — 환경 준비

- [ ] **라이브러리 설치**:
  ```bash
  cd "march-mania-2026 (03.21)"
  pip install goto-conversion
  ```

- [ ] **설치 확인**:
  ```python
  import goto_conversion
  result = goto_conversion.goto_conversion([2.0, 3.0])
  print(result)  # [0.6xx, 0.3xx] 형태여야 함
  ```

- [ ] **필요 라이브러리 목록 확인**: pandas, numpy, goto_conversion

---

## PHASE 2 — goto_conversion 예측값 확보

> **상황**: kaito510 노트북의 확률 테이블은 비공개 처리됨.
> 그러나 **최종 submission CSV는 아웃풋에 공개**되어 있다.
> 확률 테이블은 중간 산출물일 뿐 — 우리에게 필요한 건 최종 매치업 예측값이다.
> 따라서 submission CSV를 직접 활용하는 것이 가장 빠르고 정확한 경로다.

---

### [1순위] kaito510 submission CSV 직접 다운로드

- [ ] **노트북 Output 탭 접속**:
  `https://www.kaggle.com/code/kaito510/goto-conversion-winning-solution/output`

- [ ] **submission CSV 다운로드**:
  - Output 탭에 있는 CSV 파일 다운로드
  - `data/raw/kaito510_goto_submission.csv` 로 저장

- [ ] **파일 구조 확인**:
  ```python
  import pandas as pd
  goto_sub = pd.read_csv('data/raw/kaito510_goto_submission.csv')
  print(goto_sub.head())
  print(goto_sub.shape)
  # 예상: ID(2026_xxxx_xxxx), Pred 컬럼, 약 132000행
  ```

- [ ] **예측값 분포 확인**:
  ```python
  print(goto_sub['Pred'].describe())
  import matplotlib.pyplot as plt
  plt.hist(goto_sub['Pred'], bins=50)
  plt.title('kaito510 goto_conversion Pred Distribution')
  plt.savefig('submissions/kaito510_dist.png')
  ```

- [ ] **우리 submission과 ID 정렬 일치 확인**:
  ```python
  our_sub = pd.read_csv('data/raw/SampleSubmissionStage2.csv')
  # ID 순서가 다를 수 있으므로 merge로 정렬
  merged = our_sub[['ID']].merge(goto_sub, on='ID', how='left')
  print(f"매핑 성공: {merged['Pred'].notna().sum()} / {len(merged)}")
  ```

  - 누락 행(NaN)이 있으면 goto_sub에 없는 매치업 → 0.5로 채움
  - 정상이라면 누락 없어야 함

---

### [2순위] 직접 배당률 수집 → 테이블 재구성

kaito510 노트북이 업데이트 전이거나 다운로드가 불가한 경우.
베팅 사이트에서 직접 배당률을 수집해 goto_conversion으로 변환한다.

#### Step A — 배당률 수집 (수동)

아래 사이트 중 하나에서 남성부/여성부 각 68팀 배당률 수집:

| 사이트 | 수집할 정보 |
|--------|-------------|
| DraftKings / FanDuel | Futures → "To reach Final Four" 등 라운드별 |
| ESPN BET | Tournament futures |
| The Action Network (actionnetwork.com) | 여러 북메이커 집계 — 가장 편리 |

수집 항목 (팀당):
```
rd2: To reach Round of 32 (= Round of 64 통과)
rd3: To reach Sweet 16
rd4: To reach Elite Eight
rd5: To reach Final Four
rd6: To reach Championship Game
rd7: To win Championship
```

배당률을 아래 형식으로 저장 (`data/raw/raw_odds_mens.csv`):
```csv
team_name,rd2_odds,rd3_odds,rd4_odds,rd5_odds,rd6_odds,rd7_odds
Connecticut,1.15,1.35,1.80,2.80,4.50,7.00
Auburn,1.20,1.45,2.00,3.50,5.50,8.00
```

- 배당률은 decimal odds (유럽식) 기준
- 미국식 머니라인(+150, -200)이면 변환:
  ```python
  def american_to_decimal(ml):
      return ml / 100 + 1 if ml > 0 else 100 / abs(ml) + 1
  ```

#### Step B — goto_conversion으로 확률 테이블 생성

```python
import goto_conversion as gc
import pandas as pd

odds_df = pd.read_csv('data/raw/raw_odds_mens.csv')
prob_table = pd.DataFrame(index=odds_df['team_name'])
prob_table.index.name = 'player'

# rd1_win: First Four — 배당률 없으면 1.0으로 설정
prob_table['rd1_win'] = 1.0

for rd_col in ['rd2_odds', 'rd3_odds', 'rd4_odds', 'rd5_odds', 'rd6_odds', 'rd7_odds']:
    rd_name = rd_col.replace('_odds', '_win')
    # goto_conversion은 한 라운드 전체 팀을 동시에 처리해야 함 (오버라운드가 전체 풀 기준)
    odds_list = odds_df[rd_col].tolist()
    probs = gc.goto_conversion(odds_list, multiplicativeIfImprudentOdds=True)
    prob_table[rd_name] = probs

prob_table.to_csv('data/raw/mensProbabilitiesTable.csv')
print(prob_table.head())
```

> **핵심 주의**: goto_conversion은 반드시 한 라운드의 **모든 팀 배당률을 한 번에** 넣어야 한다.
> 팀별로 따로 변환하면 오버라운드 보정이 올바르게 작동하지 않는다.

#### Step C — 단조성 검증

```python
prob_df = pd.read_csv('data/raw/mensProbabilitiesTable.csv', index_col='player')
for team in prob_df.index:
    row = prob_df.loc[team, ['rd1_win','rd2_win','rd3_win','rd4_win','rd5_win','rd6_win','rd7_win']]
    assert (row.diff().dropna() <= 0).all(), f"{team}: 확률 단조성 위반 (누적 확률이 증가함)"
print("단조성 검증 통과")
```

---

## PHASE 3 — 팀 이름 → TeamID 매핑

> 확률 테이블은 팀 이름(betting odds 기준) 사용, Kaggle 제출은 TeamID 기준.
> MTeamSpellings.csv / WTeamSpellings.csv로 매핑.

- [ ] **TeamSpellings 파일 로드**:
  ```python
  mens_spellings = pd.read_csv('data/raw/MTeamSpellings.csv', encoding='cp1252')
  womens_spellings = pd.read_csv('data/raw/WTeamSpellings.csv', encoding='cp1252')
  # 컬럼: TeamID, TeamNameSpelling
  ```

- [ ] **확률 테이블의 index(팀 이름) 확인**:
  ```python
  print(mens_df.index.tolist()[:10])
  # 예: ['Connecticut', 'Duke', 'Auburn', ...]
  ```

- [ ] **매핑 함수 작성**:
  ```python
  def name_to_teamid(team_name, spellings_df):
      """팀 이름을 소문자로 변환 후 TeamID 반환"""
      name_lower = team_name.lower().strip()
      match = spellings_df[spellings_df['TeamNameSpelling'].str.lower() == name_lower]
      if len(match) == 1:
          return match['TeamID'].values[0]
      elif len(match) == 0:
          return None  # 매핑 실패 → 수동 처리 필요
      else:
          return match['TeamID'].values[0]  # 중복 시 첫 번째 사용
  ```

- [ ] **전체 팀 매핑 실행 및 실패 목록 확인**:
  ```python
  mens_id_map = {}
  failed_mens = []
  for team_name in mens_df.index:
      tid = name_to_teamid(team_name, mens_spellings)
      if tid is None:
          failed_mens.append(team_name)
      else:
          mens_id_map[team_name] = tid
  print(f"매핑 성공: {len(mens_id_map)}, 실패: {len(failed_mens)}")
  print("실패 목록:", failed_mens)
  ```

- [ ] **매핑 실패 팀 수동 처리**:
  - 실패 팀이 있으면 유사 이름으로 직접 매핑 딕셔너리 추가
  - 예: `{'st. john\\'s': 'saint john\\'s', 'uconn': 'connecticut', ...}`
  - 수동 매핑 예시:
    ```python
    manual_mens = {
        # 'betting_odds_name': TeamID(정수),
        # 예: 'Saint Mary\\'s': 1326,
    }
    mens_id_map.update(manual_mens)
    ```

- [ ] **여성부도 동일하게 매핑 처리**

- [ ] **최종 확인**: 68팀 모두 매핑 완료 확인

---

## PHASE 4 — 토너먼트 시드 & 브래킷 구조 파악

> 어떤 라운드에서 두 팀이 만나는지 결정하려면 브래킷 위치가 필요.

- [ ] **2026 시드 데이터 로드**:
  ```python
  mens_seeds = pd.read_csv('data/raw/MNCAATourneySeeds.csv')
  womens_seeds = pd.read_csv('data/raw/WNCAATourneySeeds.csv')

  mens_2026 = mens_seeds[mens_seeds['Season'] == 2026][['TeamID', 'Seed']].copy()
  womens_2026 = womens_seeds[womens_seeds['Season'] == 2026][['TeamID', 'Seed']].copy()
  ```

- [ ] **시드 파싱**: Seed 컬럼 형식 = `W01`, `X11a` 등
  ```python
  def parse_seed(seed_str):
      """'W01' → region='W', seed_num=1"""
      region = seed_str[0]                  # 'W', 'X', 'Y', 'Z'
      seed_num = int(seed_str[1:3])         # 1~16
      play_in = 'a' in seed_str or 'b' in seed_str  # First Four 여부
      return region, seed_num, play_in

  mens_2026[['Region', 'SeedNum', 'PlayIn']] = mens_2026['Seed'].apply(
      lambda s: pd.Series(parse_seed(s))
  )
  ```

- [ ] **브래킷 라운드 결정 함수 작성**:
  ```python
  def get_round_teams_meet(regionA, seed_numA, regionB, seed_numB):
      """
      두 팀이 만날 수 있는 최초 라운드 반환.
      남성부 기준 (First Four 포함):
        rd1 = First Four (same seed 11 or 16, same region)
        rd2 = Round of 64
        rd3 = Round of 32
        rd4 = Sweet 16
        rd5 = Elite Eight
        rd6 = Final Four (different region, same side)
        rd7 = Championship (opposite sides)
      """
      if regionA != regionB:
          # 다른 지역 → Final Four 또는 Championship
          # 지역 페어링: (W,X), (Y,Z)가 같은 Final Four bracket side
          same_side = {frozenset(['W', 'X']), frozenset(['Y', 'Z'])}
          if frozenset([regionA, regionB]) in same_side:
              return 6  # Final Four
          else:
              return 7  # Championship

      # 같은 지역 → 시드로 라운드 결정
      # 표준 브래킷 슬롯 (시드 → 1~8번 슬롯)
      slot_map = {1:1, 16:1, 8:2, 9:2, 5:3, 12:3, 4:4, 13:4,
                  6:5, 11:5, 3:6, 14:6, 7:7, 10:7, 2:8, 15:8}
      slotA = slot_map.get(seed_numA, 0)
      slotB = slot_map.get(seed_numB, 0)

      if slotA == slotB:
          return 2  # 같은 슬롯 = Round of 64 (또는 First Four)

      # 슬롯 차이로 라운드 결정
      # 슬롯 1-2 → 만날 수 있는 최초 라운드 = 3 (Round of 32)
      # 슬롯 1-4 → 4 (Sweet 16) 등
      def round_from_slots(s1, s2):
          diff = abs(s1 - s2)
          if diff <= 1: return 3   # Round of 32
          elif diff <= 3: return 4  # Sweet 16
          elif diff <= 7: return 5  # Elite Eight
          else: return 5

      return round_from_slots(slotA, slotB)
  ```

  > **주의**: 위 함수는 근사값. 실제 브래킷은 지역별 슬롯 배정을 확인해야 함.
  > 검증 방법: 1번 시드 vs 2번 시드(같은 지역) → 반드시 rd5(Elite Eight)에서 만남.

- [ ] **브래킷 라운드 함수 검증**:
  ```python
  # 예상 결과
  assert get_round_teams_meet('W', 1, 'W', 16) == 2  # Round of 64
  assert get_round_teams_meet('W', 1, 'W', 2) == 5   # Elite Eight
  assert get_round_teams_meet('W', 1, 'X', 1) == 6   # Final Four
  assert get_round_teams_meet('W', 1, 'Y', 1) == 7   # Championship
  print("브래킷 라운드 함수 검증 통과")
  ```

---

## PHASE 5 — goto_conversion 적용: 매치업별 확률 계산

- [ ] **핵심 변환 함수 작성**:
  ```python
  import goto_conversion as gc

  def preprocessed_goto_conversion(list_of_odds, total=1):
      """
      오즈 리스트를 받아 goto_conversion으로 확률 변환.
      sum(1/odds) < 1인 엣지케이스도 처리.
      """
      list_of_probs = [1/x for x in list_of_odds]
      if sum(list_of_probs) < total:
          # 역오즈로 변환 후 처리
          reversed_odds = [1/(1-p) for p in list_of_probs]
          reversed_probs = gc.goto_conversion(reversed_odds, multiplicativeIfImprudentOdds=True)
          return [1-p for p in reversed_probs]
      else:
          return gc.goto_conversion(list_of_odds, multiplicativeIfImprudentOdds=True)

  def get_h2h_prob(teamA_id, teamB_id, round_num, prob_df, id_to_name):
      """
      두 팀의 TeamID와 라운드를 받아 head-to-head 확률 반환.
      반환: P(teamA beats teamB)
      """
      nameA = id_to_name.get(teamA_id)
      nameB = id_to_name.get(teamB_id)

      if nameA is None or nameB is None:
          return None  # 테이블에 없는 팀 (예: 여성부 팀이 남성부 테이블에 없음)

      if nameA not in prob_df.index or nameB not in prob_df.index:
          return None

      rd_col = f'rd{round_num}_win'
      rd_prev_col = f'rd{round_num - 1}_win'

      # round 2 (Round of 64)의 경우 rd1_win이 분모
      if round_num == 2:
          pA_cond = prob_df.loc[nameA, rd_col]  # 이미 Round of 64 진출 확률 자체가 조건부
          pB_cond = prob_df.loc[nameB, rd_col]
      else:
          pA_prev = prob_df.loc[nameA, rd_prev_col]
          pB_prev = prob_df.loc[nameB, rd_prev_col]
          if pA_prev == 0 or pB_prev == 0:
              return 0.5  # 한 팀의 진출 확률이 0이면 0.5 반환
          pA_cond = prob_df.loc[nameA, rd_col] / pA_prev
          pB_cond = prob_df.loc[nameB, rd_col] / pB_prev

      if pA_cond <= 0 or pB_cond <= 0:
          return 0.5

      converted = preprocessed_goto_conversion([1/pA_cond, 1/pB_cond])
      return converted[0]  # P(A beats B)
  ```

- [ ] **역방향 매핑 딕셔너리 생성** (TeamID → 팀이름, 확률 테이블 조회용):
  ```python
  # mens_id_map: {team_name: TeamID}  →  역방향 필요
  mens_rev_map = {v: k for k, v in mens_id_map.items()}  # {TeamID: team_name}
  womens_rev_map = {v: k for k, v in womens_id_map.items()}
  ```

---

## PHASE 6 — 제출 파일 생성

- [ ] **SampleSubmissionStage2.csv 로드**:
  ```python
  sub = pd.read_csv('data/raw/SampleSubmissionStage2.csv')
  # 컬럼: ID, Pred
  # ID 형식: '2026_1101_1102'  → Season_TeamIDLow_TeamIDHigh
  ```

- [ ] **ID 파싱 함수**:
  ```python
  def parse_submission_id(id_str):
      parts = id_str.split('_')
      season = int(parts[0])
      low_id = int(parts[1])
      high_id = int(parts[2])
      return season, low_id, high_id
  ```

- [ ] **각 팀의 시드 및 지역 정보 딕셔너리 생성**:
  ```python
  # 남성부
  mens_seed_info = {}
  for _, row in mens_2026.iterrows():
      mens_seed_info[row['TeamID']] = {
          'region': row['Region'],
          'seed_num': row['SeedNum'],
          'play_in': row['PlayIn']
      }

  # 여성부
  womens_seed_info = {}
  for _, row in womens_2026.iterrows():
      womens_seed_info[row['TeamID']] = {
          'region': row['Region'],
          'seed_num': row['SeedNum'],
          'play_in': row['PlayIn']
      }
  ```

- [ ] **제출 파일 예측 루프**:
  ```python
  mens_prob_df = mens_df.drop('Elo_Rating', axis=1)
  womens_prob_df = womens_df.drop('Elo_Rating', axis=1)

  predictions = []
  skipped = 0

  for _, row in sub.iterrows():
      season, low_id, high_id = parse_submission_id(row['ID'])

      # 팀 성별 판단: 남성부는 1000번대, 여성부는 3000번대
      is_mens = (low_id < 3000)

      if is_mens:
          seed_info = mens_seed_info
          prob_df = mens_prob_df
          rev_map = mens_rev_map
      else:
          seed_info = womens_seed_info
          prob_df = womens_prob_df
          rev_map = womens_rev_map

      # 두 팀 모두 토너먼트 진출팀인지 확인
      if low_id not in seed_info or high_id not in seed_info:
          predictions.append(0.5)
          skipped += 1
          continue

      infoA = seed_info[low_id]
      infoB = seed_info[high_id]

      # 만날 라운드 결정
      round_num = get_round_teams_meet(
          infoA['region'], infoA['seed_num'],
          infoB['region'], infoB['seed_num']
      )

      # goto_conversion 적용
      prob = get_h2h_prob(low_id, high_id, round_num, prob_df, rev_map)

      if prob is None:
          predictions.append(0.5)
          skipped += 1
      else:
          predictions.append(prob)

  print(f"예측 완료. 스킵(=0.5 처리): {skipped}/{len(sub)}")
  sub['Pred'] = predictions
  ```

- [ ] **예측값 분포 확인**:
  ```python
  import matplotlib.pyplot as plt
  plt.hist(sub['Pred'], bins=50)
  plt.title('goto_conversion Prediction Distribution')
  plt.xlabel('P(low_id beats high_id)')
  plt.savefig('submissions/goto_conversion_dist.png')
  print(sub['Pred'].describe())
  ```
  - 0.5 근처가 아닌 예측이 많아야 정상 (goto_conversion은 강팀에 높은 확률 부여)
  - 극단값(0 또는 1)이 없는지 확인

- [ ] **제출 파일 저장**:
  ```python
  sub.to_csv('submissions/goto_conversion_standalone.csv', index=False)
  print("저장 완료: submissions/goto_conversion_standalone.csv")
  print(sub.head())
  ```

---

## PHASE 7 — 과거 연도로 CV 검증

> 2026 LB는 경기 전까지 0.0이므로 과거 연도로 검증.
> 참고: 2025년 직접 제출 시 0.10921 (Silver 경계값)

- [ ] **2025년 데이터로 검증 실행**:
  ```python
  from sklearn.metrics import brier_score_loss

  # 2025 시드 로드
  mens_seeds_2025 = mens_seeds[mens_seeds['Season'] == 2025]
  # ... (2025 확률 테이블이 있다면 동일 프로세스 반복)

  # 2025 실제 결과 로드
  mens_results_2025 = pd.read_csv('data/raw/MNCAATourneyDetailedResults.csv')
  mens_results_2025 = mens_results_2025[mens_results_2025['Season'] == 2025]
  ```
  - 만약 2025 확률 테이블이 없으면 이 단계 생략 가능 (2024 검증으로 대체)

- [ ] **예측값 합리성 수동 검토**:
  - 1번 시드 팀들이 높은 확률을 받고 있는가?
  - 예: UConn(1번), Auburn(1번) vs 16번 시드 → P > 0.85 이상이어야 정상
  ```python
  # 확인 예시
  uconn_id = 1242  # TeamID 확인 필요
  seed16_id = ...
  print(sub[sub['ID'].str.contains(str(uconn_id))].head())
  ```

---

## PHASE 8 — pipeline 예측과 앙상블

> goto_conversion 단독 제출 vs 우리 pipeline과 앙상블 비교.
> 과거 데이터 기반 CV 점수로 앙상블 비율 결정.

- [ ] **pipeline 최신 예측 파일 로드**:
  ```python
  pipeline_sub = pd.read_csv('submissions/submission_latest.csv')
  # ID 컬럼 기준으로 merge
  merged = sub.merge(pipeline_sub, on='ID', suffixes=('_goto', '_pipeline'))
  ```

- [ ] **앙상블 비율 실험** (여러 비율 테스트):
  ```python
  for alpha in [0.3, 0.4, 0.5, 0.6, 0.7]:
      merged[f'ensemble_{alpha}'] = (
          alpha * merged['Pred_goto'] + (1 - alpha) * merged['Pred_pipeline']
      )
  # alpha = goto_conversion 가중치
  ```

- [ ] **앙상블 비율 결정 기준**:
  - 과거 연도(2023, 2025)에서 goto_conversion 단독 점수가 알려져 있음:
    - 2025: 0.10921 (Silver 경계)
    - 2024: 0.06035 (Bronze 경계)
  - 우리 pipeline CV(0.17537)와 goto_conversion 추정치 비교
  - goto_conversion이 훨씬 좋다면 alpha를 높게 (0.6~0.7)
  - 비슷하다면 alpha=0.5

- [ ] **앙상블 제출 파일 저장**:
  ```python
  best_alpha = 0.5  # 검토 후 결정
  final_sub = merged[['ID']].copy()
  final_sub['Pred'] = merged[f'ensemble_{best_alpha}']
  final_sub['Pred'] = final_sub['Pred'].clip(0.025, 0.975)  # 극단값 클리핑
  final_sub.to_csv(f'submissions/goto_ensemble_a{best_alpha}.csv', index=False)
  ```

---

## PHASE 9 — 최종 제출 결정

- [ ] **제출 후보 비교**:

  | 파일 | 설명 |
  |------|------|
  | `goto_conversion_standalone.csv` | goto_conversion만 사용 |
  | `goto_ensemble_a0.5.csv` | 50:50 앙상블 |
  | `goto_ensemble_a0.7.csv` | goto 70%, pipeline 30% |
  | pipeline 최신 제출 | 기존 pipeline |

- [ ] **과거 성적 기반 판단 기준**:
  - goto_conversion 단독 → 2025년 0.10921 (Silver). 우리 목표 동메달 기준 충분
  - 앙상블이 단독보다 나쁠 수 있음 (모델 품질 차이 클수록 앙상블 효과 감소)
  - **권장**: goto_conversion 단독 or goto 70% + pipeline 30%

- [ ] **최종 제출 업로드** (수요일 밤까지):
  ```bash
  # Kaggle CLI 사용
  kaggle competitions submit -c march-machine-learning-mania-2026 \
    -f submissions/goto_conversion_standalone.csv \
    -m "goto_conversion standalone"
  ```

- [ ] **Kaggle 웹에서 제출물 "선택(Select)"** 확인:
  - 2026년은 최종 1개만 선택 가능 (자동 선택 방지)
  - 마감 전 반드시 원하는 제출물 직접 선택

---

## 트러블슈팅 가이드

### 문제 1: 팀 이름 매핑 실패
- TeamSpellings 파일에서 유사한 철자 검색
  ```python
  mens_spellings[mens_spellings['TeamNameSpelling'].str.contains('saint', case=False)]
  ```
- 수동 딕셔너리에 추가

### 문제 2: 2026 확률 테이블이 GitHub에 아직 없음
- Selection Sunday(3/15) 이후 업데이트되어야 함
- 없다면 Kaggle 노트북 공개 데이터셋 검색: `goto-conversion 2026`
- 대안: 베팅 사이트(DraftKings, ESPN BET 등)에서 직접 tournament advancement odds 수집 후 goto_conversion으로 변환

### 문제 3: goto_conversion 입력값 오류
- `multiplicativeIfImprudentOdds=True` 반드시 설정
- 오즈 값이 1 미만이 되지 않도록 주의
- 확률이 0이거나 1인 경우 0.5로 fallback 처리

### 문제 4: 라운드 결정 오류
- 브래킷 구조가 매년 달라질 수 있음 (지역 페어링 등)
- 2026 대진표를 직접 확인해서 지역 페어링 업데이트 필요
- 참고: 남성부 지역 = East/West/South/Midwest (약자로 W/X/Y/Z 매핑)

### 문제 5: 여성부 팀이 남성부 테이블에 없음
- 남성부 테이블엔 남성부 팀만, 여성부 테이블엔 여성부 팀만 존재
- TeamID로 구분 (남성부 < 3000, 여성부 >= 3000)

---

## 완료 체크

- [ ] goto_conversion 라이브러리 설치 완료
- [ ] 2026 확률 테이블 (남/여) 다운로드 완료
- [ ] 팀 이름 → TeamID 매핑 100% 완료
- [ ] 브래킷 라운드 결정 함수 검증 완료
- [ ] goto_conversion 단독 제출 파일 생성 완료
- [ ] 예측값 분포 검토 완료 (0.5 집중 아닌지)
- [ ] pipeline과 앙상블 비교 완료
- [ ] 최종 제출 파일 Kaggle 업로드 완료
- [ ] Kaggle 웹에서 최종 제출 "선택" 완료

# 4th Place Solution for the March Machine Learning Mania 2025 Competition

**URL** : https://www.kaggle.com/competitions/march-machine-learning-mania-2025/writeups/mike-kim-4th-place-solution-for-the-march-machine-

**CODE URL** : https://www.kaggle.com/code/raddar/vilnius-ncaa

---

## 메타 정보

| 항목 | 내용 |
|------|------|
| 작성자 | mike-kim |
| 작성일 | 미확인 (Kaggle JS 렌더링으로 직접 접근 불가) |
| 추천수 | 미확인 (Kaggle JS 렌더링으로 직접 접근 불가) |
| 최종 순위 | 4th Place |

---

## 솔루션 개요

**raddar** (Marius Žilėnas, AI Lithuania 워크숍 강사)의 교육용 노트북
`vilnius-ncaa`를 기반으로 한 솔루션이다.

이 노트북은 **AI Lithuania 워크숍**에서 NCAA 예측 튜토리얼로 사용된 코드로,
1위 솔루션(modeh7)과 거의 동일한 구조를 가지고 있다.
(1위 modeh7도 이 워크숍 코드를 기반으로 하이퍼파라미터와 피처를 정제하여 우승)

### 공통 구조 (1위 솔루션과 동일)

- **모델**: XGBoost (point margin 예측 → spline 보정으로 확률 변환)
- **데이터**: 남녀 통합, 2003년 이후 시즌
- **OT 보정**: 연장전 스탯을 40분 기준으로 정규화
- **검증**: Leave-One-Season-Out CV

### 피처 구성

| 난이도 | 피처 |
|--------|------|
| Easy | `men_women`, `T1_seed`, `T2_seed`, `Seed_diff` |
| Medium | 정규시즌 박스스코어 평균 (T1/T2 × 자신 + 상대팀 기준) |
| Hard | `T1_elo`, `T2_elo`, `elo_diff` (Elo 레이팅) |
| Hardest | `T1_quality`, `T2_quality` (GLM Bradley-Terry) |

---

## 코드 전문 (raddar/vilnius-ncaa 노트북)

> 제목: "NCAA competition + AI Lithuania workshop"

### 데이터 로드

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn
import warnings

warnings.filterwarnings("ignore")
data_dir = "../input/march-machine-learning-mania-2025"

M_regular_results = pd.read_csv(f"{data_dir}/MRegularSeasonDetailedResults.csv")
M_tourney_results = pd.read_csv(f"{data_dir}/MNCAATourneyDetailedResults.csv")
M_seeds = pd.read_csv(f"{data_dir}/MNCAATourneySeeds.csv")
W_regular_results = pd.read_csv(f"{data_dir}/WRegularSeasonDetailedResults.csv")
W_tourney_results = pd.read_csv(f"{data_dir}/WNCAATourneyDetailedResults.csv")
W_seeds = pd.read_csv(f"{data_dir}/WNCAATourneySeeds.csv")

regular_results = pd.concat([M_regular_results, W_regular_results])
tourney_results = pd.concat([M_tourney_results, W_tourney_results])
seeds = pd.concat([M_seeds, W_seeds])

season = 2003
regular_results = regular_results.loc[regular_results["Season"] >= season]
tourney_results = tourney_results.loc[tourney_results["Season"] >= season]
seeds = seeds.loc[seeds["Season"] >= season]
```

### 데이터 준비 (OT 보정 + 양방향 복제)

```python
def prepare_data(df):
    df = df[["Season", "DayNum", "LTeamID", "LScore", "WTeamID", "WScore", "NumOT",
            "LFGM", "LFGA", "LFGM3", "LFGA3", "LFTM", "LFTA", "LOR", "LDR", "LAst", "LTO", "LStl", "LBlk", "LPF",
            "WFGM", "WFGA", "WFGM3", "WFGA3", "WFTM", "WFTA", "WOR", "WDR", "WAst", "WTO", "WStl", "WBlk", "WPF"]]

    # OT 보정
    adjot = (40 + 5 * df["NumOT"]) / 40
    adjcols = ["LScore", "WScore",
               "LFGM", "LFGA", "LFGM3", "LFGA3", "LFTM", "LFTA", "LOR", "LDR", "LAst", "LTO", "LStl", "LBlk", "LPF",
               "WFGM", "WFGA", "WFGM3", "WFGA3", "WFTM", "WFTA", "WOR", "WDR", "WAst", "WTO", "WStl", "WBlk", "WPF"]
    for col in adjcols:
        df[col] = df[col] / adjot

    dfswap = df.copy()
    df.columns = [x.replace("W", "T1_").replace("L", "T2_") for x in list(df.columns)]
    dfswap.columns = [x.replace("L", "T1_").replace("W", "T2_") for x in list(dfswap.columns)]
    output = pd.concat([df, dfswap]).reset_index(drop=True)
    output["PointDiff"] = output["T1_Score"] - output["T2_Score"]
    output["win"] = (output["PointDiff"] > 0) * 1
    output["men_women"] = (output["T1_TeamID"].apply(lambda t: str(t).startswith("1"))) * 1
    return output

regular_data = prepare_data(regular_results)
tourney_data = prepare_data(tourney_results)
```

### Easy 피처: 시드

```python
seeds["seed"] = seeds["Seed"].apply(lambda x: int(x[1:3]))

seeds_T1 = seeds[["Season", "TeamID", "seed"]].copy()
seeds_T2 = seeds[["Season", "TeamID", "seed"]].copy()
seeds_T1.columns = ["Season", "T1_TeamID", "T1_seed"]
seeds_T2.columns = ["Season", "T2_TeamID", "T2_seed"]

tourney_data = tourney_data[["Season", "T1_TeamID", "T2_TeamID", "PointDiff", "win", "men_women"]]
tourney_data = pd.merge(tourney_data, seeds_T1, on=["Season", "T1_TeamID"], how="left")
tourney_data = pd.merge(tourney_data, seeds_T2, on=["Season", "T2_TeamID"], how="left")
tourney_data["Seed_diff"] = tourney_data["T2_seed"] - tourney_data["T1_seed"]
```

### Medium 피처: 정규시즌 박스스코어 평균

피처 엔지니어링 아이디어:
1. T = TEAM(x), OPP = T의 상대팀
2. average[T] = T의 정규시즌 평균 성적
3. average[T_OPP] = T의 상대팀들의 평균 성적
4. 이를 T1, T2 모두에 대해 계산 → 총 4개 그룹 피처

```python
boxcols = [
    "T1_Score", "T1_FGM", "T1_FGA", "T1_FGM3", "T1_FGA3", "T1_FTM", "T1_FTA",
    "T1_OR", "T1_DR", "T1_Ast", "T1_TO", "T1_Stl", "T1_Blk", "T1_PF",
    "T2_Score", "T2_FGM", "T2_FGA", "T2_FGM3", "T2_FGA3", "T2_FTM", "T2_FTA",
    "T2_OR", "T2_DR", "T2_Ast", "T2_TO", "T2_Stl", "T2_Blk", "T2_PF",
    "PointDiff",
]

ss = regular_data.groupby(["Season", "T1_TeamID"])[boxcols].agg("mean").reset_index()

ss_T1 = ss.copy()
ss_T1.columns = ["T1_avg_" + x.replace("T1_", "").replace("T2_", "opponent_") for x in list(ss_T1.columns)]
ss_T1 = ss_T1.rename({"T1_avg_Season": "Season", "T1_avg_TeamID": "T1_TeamID"}, axis=1)
ss_T2 = ss.copy()
ss_T2.columns = ["T2_avg_" + x.replace("T1_", "").replace("T2_", "opponent_") for x in list(ss_T2.columns)]
ss_T2 = ss_T2.rename({"T2_avg_Season": "Season", "T2_avg_TeamID": "T2_TeamID"}, axis=1)

tourney_data = pd.merge(tourney_data, ss_T1, on=["Season", "T1_TeamID"], how="left")
tourney_data = pd.merge(tourney_data, ss_T2, on=["Season", "T2_TeamID"], how="left")
```

### Hard 피처: Elo 레이팅

```python
def update_elo(winner_elo, loser_elo):
    expected_win = expected_result(winner_elo, loser_elo)
    change_in_elo = k_factor * (1 - expected_win)
    winner_elo += change_in_elo
    loser_elo -= change_in_elo
    return winner_elo, loser_elo

def expected_result(elo_a, elo_b):
    return 1.0 / (1 + 10 ** ((elo_b - elo_a) / elo_width))

base_elo = 1000
elo_width = 400
k_factor = 100

elos = []
for season in sorted(set(seeds["Season"])):
    ss = regular_data.loc[regular_data["Season"] == season]
    ss = ss.loc[ss["win"] == 1].reset_index(drop=True)
    teams = set(ss["T1_TeamID"]) | set(ss["T2_TeamID"])
    elo = dict(zip(teams, [base_elo] * len(teams)))
    for i in range(ss.shape[0]):
        w_team, l_team = ss.loc[i, "T1_TeamID"], ss.loc[i, "T2_TeamID"]
        w_elo_new, l_elo_new = update_elo(elo[w_team], elo[l_team])
        elo[w_team] = w_elo_new
        elo[l_team] = l_elo_new
    elo = pd.DataFrame.from_dict(elo, orient="index").reset_index()
    elo = elo.rename({"index": "TeamID", 0: "elo"}, axis=1)
    elo["Season"] = season
    elos.append(elo)
elos = pd.concat(elos)

elos_T1 = elos.copy().rename({"TeamID": "T1_TeamID", "elo": "T1_elo"}, axis=1)
elos_T2 = elos.copy().rename({"TeamID": "T2_TeamID", "elo": "T2_elo"}, axis=1)
tourney_data = pd.merge(tourney_data, elos_T1, on=["Season", "T1_TeamID"], how="left")
tourney_data = pd.merge(tourney_data, elos_T2, on=["Season", "T2_TeamID"], how="left")
tourney_data["elo_diff"] = tourney_data["T1_elo"] - tourney_data["T2_elo"]
```

### Hardest 피처: GLM 팀 품질 (Bradley-Terry)

```python
import statsmodels.api as sm
import tqdm

regular_data["ST1"] = regular_data.apply(
    lambda t: str(int(t["Season"])) + "/" + str(int(t["T1_TeamID"])), axis=1
)
regular_data["ST2"] = regular_data.apply(
    lambda t: str(int(t["Season"])) + "/" + str(int(t["T2_TeamID"])), axis=1
)
seeds_T1["ST1"] = seeds_T1.apply(
    lambda t: str(int(t["Season"])) + "/" + str(int(t["T1_TeamID"])), axis=1
)
seeds_T2["ST2"] = seeds_T2.apply(
    lambda t: str(int(t["Season"])) + "/" + str(int(t["T2_TeamID"])), axis=1
)

# 토너먼트 팀 + 토너먼트 팀을 이긴 팀
st = set(seeds_T1["ST1"]) | set(seeds_T2["ST2"])
st = st | set(regular_data.loc[
    (regular_data["T1_Score"] > regular_data["T2_Score"]) & (regular_data["ST2"].isin(st)), "ST1"
])

def team_quality(season, men_women):
    formula = "PointDiff~-1+T1_TeamID+T2_TeamID"
    glm = sm.GLM.from_formula(
        formula=formula,
        data=dt.loc[(dt["Season"] == season) & (dt["men_women"] == men_women), :],
        family=sm.families.Gaussian(),
    ).fit()
    quality = pd.DataFrame(glm.params).reset_index()
    quality.columns = ["TeamID", "quality"]
    quality["Season"] = season
    quality = quality.loc[quality.TeamID.str.contains("T1_")].reset_index(drop=True)
    quality["TeamID"] = quality["TeamID"].apply(lambda x: x[10:14]).astype(int)
    return quality

glm_quality = []
dt = regular_data.loc[regular_data["ST1"].isin(st) | regular_data["ST2"].isin(st)]
dt["T1_TeamID"] = dt["T1_TeamID"].astype(str)
dt["T2_TeamID"] = dt["T2_TeamID"].astype(str)
dt.loc[~dt["ST1"].isin(st), "T1_TeamID"] = "0000"
dt.loc[~dt["ST2"].isin(st), "T2_TeamID"] = "0000"
for s in tqdm.tqdm(sorted(set(seeds["Season"])), unit="season"):
    if s >= 2010:
        glm_quality.append(team_quality(s, 0))
    if s >= 2003:
        glm_quality.append(team_quality(s, 1))

glm_quality = pd.concat(glm_quality).reset_index(drop=True)
glm_quality_T1 = glm_quality.copy()
glm_quality_T2 = glm_quality.copy()
glm_quality_T1.columns = ["T1_TeamID", "T1_quality", "Season"]
glm_quality_T2.columns = ["T2_TeamID", "T2_quality", "Season"]
tourney_data = pd.merge(tourney_data, glm_quality_T1, on=["Season", "T1_TeamID"], how="left")
tourney_data = pd.merge(tourney_data, glm_quality_T2, on=["Season", "T2_TeamID"], how="left")
tourney_data["diff_quality"] = tourney_data["T1_quality"] - tourney_data["T2_quality"]
```

### XGBoost 학습 (Leave-One-Season-Out)

```python
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, brier_score_loss

features = [
    "men_women", "T1_seed", "T2_seed", "Seed_diff",
    "T1_avg_Score", "T1_avg_FGA", "T1_avg_OR", "T1_avg_DR", "T1_avg_Blk", "T1_avg_PF",
    "T1_avg_opponent_FGA", "T1_avg_opponent_Blk", "T1_avg_opponent_PF", "T1_avg_PointDiff",
    "T2_avg_Score", "T2_avg_FGA", "T2_avg_OR", "T2_avg_DR", "T2_avg_Blk", "T2_avg_PF",
    "T2_avg_opponent_FGA", "T2_avg_opponent_Blk", "T2_avg_opponent_PF", "T2_avg_PointDiff",
    "T1_elo", "T2_elo", "elo_diff",
    "T1_quality", "T2_quality",
]

# (XGBoost 파라미터 및 학습은 1위 솔루션과 동일한 구조)
param = {
    "objective": "reg:squarederror",
    "eta": 0.0093,
    "subsample": 0.6,
    "colsample_bynode": 0.8,
    "num_parallel_tree": 2,
    "min_child_weight": 4,
    "max_depth": 4,
    "tree_method": "hist",
    "grow_policy": "lossguide",
    "max_bin": 38
}
num_rounds = 704

models = {}
oof_preds = []
oof_targets = []

for oof_season in set(tourney_data.Season):
    x_train = tourney_data.loc[tourney_data["Season"] != oof_season, features].values
    y_train = tourney_data.loc[tourney_data["Season"] != oof_season, "PointDiff"].values
    x_val = tourney_data.loc[tourney_data["Season"] == oof_season, features].values
    y_val = tourney_data.loc[tourney_data["Season"] == oof_season, "PointDiff"].values

    dtrain = xgb.DMatrix(x_train, label=y_train)
    models[oof_season] = xgb.train(params=param, dtrain=dtrain, num_boost_round=num_rounds)
    preds = models[oof_season].predict(xgb.DMatrix(x_val))
    oof_preds += list(preds)
    oof_targets += list(y_val)
```

### Point Margin → 확률 변환 (Spline 보정)

```python
from scipy.interpolate import UnivariateSpline

t = 25
dat = sorted(zip(oof_preds, np.array(oof_targets) > 0), key=lambda x: x[0])
pred, label = list(zip(*dat))
spline_model = UnivariateSpline(np.clip(pred, -t, t), label, k=5)
spline_fit = np.clip(spline_model(np.clip(oof_preds, -t, t)), 0.01, 0.99)
```

### 제출 생성

```python
X = pd.read_csv(f"{data_dir}/SampleSubmissionStage2.csv")
X['Season'] = X['ID'].apply(lambda t: int(t.split('_')[0]))
X['T1_TeamID'] = X['ID'].apply(lambda t: int(t.split('_')[1]))
X['T2_TeamID'] = X['ID'].apply(lambda t: int(t.split('_')[2]))
X['men_women'] = X['T1_TeamID'].apply(lambda t: 0 if str(t)[0]=='1' else 1)
# 피처 머지 후...

preds = []
for oof_season in set(tourney_data.Season):
    dtest = xgb.DMatrix(X[features].values)
    margin_preds = models[oof_season].predict(dtest)
    probs = np.clip(spline_model(np.clip(margin_preds, -t, t)), 0.01, 0.99)
    preds.append(probs)
X['Pred'] = np.array(preds).mean(axis=0)
X[['ID', 'Pred']].to_csv('predictions.csv', index=None)
```

---

## 참고

- 이 노트북은 AI Lithuania 워크숍 교육 자료로 작성된 raddar(Marius Žilėnas)의 코드이다
- 1위 솔루션(modeh7)은 이 워크숍 코드를 기반으로 XGBoost 파라미터와 피처를 정제하여 우승했다
- 두 솔루션의 핵심 구조(OT 보정, 양방향 복제, GLM Bradley-Terry, Spline 보정)는 동일하다

# Mania2026: LGBM Prediction

- **작성자**: stpete_ishii
- **작성일**: N/A
- **추천수**: 0
- **Public Score**: N/A
- **원본 URL**: https://www.kaggle.com/code/stpeteishii/mania2026-lgbm-prediction

---

# **Mania2026: LGBM Prediction**

## Pipeline Explanation

### 1. 📊 Data Loading
Two datasets are loaded and combined for both **Men's (M)** and **Women's (W)** NCAA tournaments:
- **Seeds** — tournament seeding info per team per season
- **Regular Season Results** — all regular season game outcomes
- **Tournament Results** — actual tournament game outcomes

---

### 2. 🏗️ Feature Engineering (Regular Season Stats)
From regular season results, we compute per-team per-season statistics:
- **NumWins** — total wins in the regular season
- **NumLosses** — total losses
- **WinRatio** — `NumWins / (NumWins + NumLosses)`

This gives us a simple measure of how strong each team was during the regular season.

---

### 3. 🔄 Training Data Construction
Tournament results are filtered to seasons from **2003 onward**, then enriched by joining the win ratio features for both the winning team (W) and losing team (L).

A key step called `add_loosing_matches()` **doubles the dataset** by mirroring each game — every match appears twice, once from each team's perspective. This ensures the model learns symmetrically (i.e., it sees both "Team A beat Team B" and "Team B lost to Team A").

Final features computed:
- `WinRatioA`, `WinRatioB` — each team's regular season win rate
- `WinRatioDiff` — the difference (`A - B`)
- `WinA` — **target label** (1 if Team A won, 0 if they lost)

---

### 4. 🧪 Test Data Construction
The submission file contains matchup IDs in the format `Season_TeamA_TeamB`. These are parsed and the same win ratio features are joined for both teams, mirroring the training data structure.

---

### 5. 🤖 Model Training & Prediction (Walk-Forward CV)
A **walk-forward (time-series) cross-validation** is used to respect the temporal nature of the data:

| Fold | Train Seasons | Validation Season |
|------|--------------|-------------------|
| 1 | < 2021 | 2021 |
| 2 | < 2022 | 2022 |
| 3 | < 2023 | 2023 |
| 4 | < 2024 | 2024 |
| 5 | < 2025 | 2025 |

For each fold:
1. Train a **LightGBM classifier** on past seasons
2. Evaluate with **Brier Score** on the validation season
3. Generate predictions on the test set

The 5 test predictions are **averaged** (ensemble) to produce the final submission probabilities.

---

### 6. 📈 Evaluation Metric — Brier Score
$$BS = \frac{1}{N}\sum_{i=1}^{N}(f_i - o_i)^2$$

Where `f_i` is the predicted probability and `o_i` is the actual outcome (0 or 1). **Lower is better.** The opening plot visualizes how this score penalizes confident wrong predictions more heavily.

---

### 🔑 Key Design Choices
| Choice | Reason |
|--------|--------|
| Walk-forward CV | Prevents data leakage from future seasons |
| Mirror matches | Balanced training — model learns both win/loss perspectives |
| Ensemble of 5 folds | More stable test predictions |
| WinRatio as feature | Simple but effective proxy for team strength |

```python
import matplotlib.pyplot as plt
import numpy as np 
import pandas as pd
import os
import re
import sklearn
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier       
import seaborn as sns

fig,axes =plt.subplots(1,2,figsize=(16,5))
graph_title = ["evaluation score(o_i is 0)","evaluation score(o_i is 1)"]
for i in range(0,2):
    o_i = np.tile(i,98)
    f_i = np.linspace(0.01,0.99,98)
    Brier_Score = (f_i - o_i)**2
    axes[i].set_title(graph_title[i])
    axes[i].plot(f_i,Brier_Score)

os.getcwd()
DATA_PATH = '/kaggle/input/competitions/march-machine-learning-mania-2026/'
os.listdir(DATA_PATH)

df_seeds = pd.concat(
    [pd.read_csv(DATA_PATH + "MNCAATourneySeeds.csv"),
    pd.read_csv(DATA_PATH + "WNCAATourneySeeds.csv")],
    axis=0
)

df_season_results = pd.concat(
   [pd.read_csv(DATA_PATH + "MRegularSeasonCompactResults.csv"),
    pd.read_csv(DATA_PATH + "WRegularSeasonCompactResults.csv")],
    axis=0
)
df_season_results.drop(['NumOT', 'WLoc'], axis=1, inplace=True)

num_win = df_season_results.groupby(['Season', 'WTeamID']).count()
num_win = num_win.reset_index()[['Season', 'WTeamID', 'DayNum']].rename(columns={"DayNum": "NumWins", "WTeamID": "TeamID"})

num_loss = df_season_results.groupby(['Season', 'LTeamID']).count()
num_loss = num_loss.reset_index()[['Season', 'LTeamID', 'DayNum']].rename(columns={"DayNum": "NumLosses", "LTeamID": "TeamID"})

df_features_season_w = df_season_results.groupby(['Season', 'WTeamID']).count().reset_index()[['Season', 'WTeamID']].rename(columns={"WTeamID": "TeamID"})
df_features_season_l = df_season_results.groupby(['Season', 'LTeamID']).count().reset_index()[['Season', 'LTeamID']].rename(columns={"LTeamID": "TeamID"})
df_features_season = pd.concat([df_features_season_w, df_features_season_l], 0).drop_duplicates().sort_values(['Season', 'TeamID']).reset_index(drop=True)
df_features_season = df_features_season.merge(num_win, on=['Season', 'TeamID'], how='left')
df_features_season = df_features_season.merge(num_loss, on=['Season', 'TeamID'], how='left')
df_features_season.fillna(0, inplace=True)
df_features_season['WinRatio'] = df_features_season['NumWins'] / (df_features_season['NumWins'] + df_features_season['NumLosses'])
df_features_season.isnull().sum()
```

```python
def get_round(day):
    round_dic = {134: 0, 135: 0, 136: 1, 137: 1, 138: 2, 139: 2, 143: 3, 144: 3, 145: 4, 146: 4, 152: 5, 154: 6}
    try:
        return round_dic[day]
    except:
        return 0
        
def add_loosing_matches(win_df):
    win_rename = {
        "WTeamID": "TeamIdA", 
        "WScore" : "ScoreA", 
        "LTeamID" : "TeamIdB",
        "LScore": "ScoreB",
        'WinRatioW' : 'WinRatioA',
        'WinRatioL' : 'WinRatioB',
     }
    
    lose_rename = {
        "WTeamID": "TeamIdB", 
        "WScore" : "ScoreB", 
        "LTeamID" : "TeamIdA",
        "LScore": "ScoreA",
        'WinRatioW' : 'WinRatioB',
        'WinRatioL' : 'WinRatioA',
    }
    
    win_df = win_df.copy()
    lose_df = win_df.copy()
    
    win_df = win_df.rename(columns=win_rename)
    lose_df = lose_df.rename(columns=lose_rename)
    
    return pd.concat([win_df, lose_df], 0, sort=False)
```

```python
df_tourney_results = pd.concat(
   [pd.read_csv(DATA_PATH + "MNCAATourneyCompactResults.csv"),
    pd.read_csv(DATA_PATH + "WNCAATourneyCompactResults.csv")],
    axis=0
)
df_tourney_results.drop(['NumOT', 'WLoc'], axis=1, inplace=True)
df_tourney_results['Round'] = df_tourney_results['DayNum'].apply(get_round)

df = df_tourney_results.copy()
df = df[df['Season'] >= 2003].reset_index(drop=True)

df = pd.merge(df, df_seeds, how='left', left_on=['Season', 'WTeamID'], right_on=['Season', 'TeamID']).drop('TeamID', axis=1)
df = pd.merge(df, df_seeds, how='left', left_on=['Season', 'LTeamID'], right_on=['Season', 'TeamID']).drop('TeamID', axis=1)
df = df.drop(['Seed_x','Seed_y'], axis=1)
print(df.isnull().sum())

df = pd.merge(df, df_features_season, how='left', left_on=['Season', 'WTeamID'], right_on=['Season', 'TeamID']).rename(columns={
    'NumWins': 'NumWinsW', 'NumLosses': 'NumLossesW', 'WinRatio': 'WinRatioW',
}).drop(columns='TeamID', axis=1)

df = pd.merge(df, df_features_season, how='left', left_on=['Season', 'LTeamID'], right_on=['Season', 'TeamID']).rename(columns={
    'NumWins': 'NumWinsL', 'NumLosses': 'NumLossesL', 'WinRatio': 'WinRatioL',
}).drop(columns='TeamID', axis=1)

df = add_loosing_matches(df)
df = df.drop(["NumWinsW","NumLossesW","NumWinsL","NumLossesL"],axis=1)
df['WinRatioDiff'] = df['WinRatioA'] - df['WinRatioB']
df['ScoreDiff'] = df['ScoreA'] - df['ScoreB']
df['WinA'] = (df['ScoreDiff'] > 0).astype(int)

display(df[0:3])
display(sorted(df['Season'].unique().tolist()))

df_test = pd.read_csv(DATA_PATH + "SampleSubmissionStage1.csv")
df_test['Season'] = df_test['ID'].apply(lambda x: int(x.split('_')[0]))
df_test['TeamIdA'] = df_test['ID'].apply(lambda x: int(x.split('_')[1]))
df_test['TeamIdB'] = df_test['ID'].apply(lambda x: int(x.split('_')[2]))

df_test = pd.merge(df_test, df_seeds, how='left', left_on=['Season', 'TeamIdA'], right_on=['Season', 'TeamID']).drop('TeamID', axis=1)
df_test = pd.merge(df_test, df_seeds, how='left', left_on=['Season', 'TeamIdB'], right_on=['Season', 'TeamID']).drop('TeamID', axis=1)
df_test = df_test.drop(['Seed_x','Seed_y'], axis=1)

df_test = pd.merge(df_test, df_features_season, how='left', left_on=['Season', 'TeamIdA'], right_on=['Season', 'TeamID']).rename(columns={
    'NumWins': 'NumWinsA', 'NumLosses': 'NumLossesA', 'WinRatio': 'WinRatioA',
}).drop(columns='TeamID', axis=1)

df_test = pd.merge(df_test, df_features_season, how='left', left_on=['Season', 'TeamIdB'], right_on=['Season', 'TeamID']).rename(columns={
    'NumWins': 'NumWinsB', 'NumLosses': 'NumLossesB', 'WinRatio': 'WinRatioB',
}).drop(columns='TeamID', axis=1)

df_test = df_test.drop(["NumWinsA","NumLossesA","NumWinsB","NumLossesB"],axis=1)
df_test['WinRatioDiff'] = df_test['WinRatioA'] - df_test['WinRatioB']

display(df_test[0:3])

features = [
    'WinRatioA',
    'WinRatioB',
    'WinRatioDiff',
]
```

```python
def lgbm_predict(df, df_test_=None, plot=False, verbose=0):
    pred_tests = []
    target = "WinA"

    lgb_params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'learning_rate': 0.05,
        'num_leaves': 31,
        'max_depth': -1,
        'min_child_samples': 20,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'reg_alpha': 0.1,
        'reg_lambda': 0.1,
        'n_estimators': 300,
        'random_state': 42,
        'verbose': -1,
    }

    for season in [2021, 2022, 2023, 2024, 2025]:
        df_train = df[df['Season'] < season].reset_index(drop=True)  
        df_valid = df[df['Season'] == season].reset_index(drop=True) 

        model = lgb.LGBMClassifier(**lgb_params)
        model.fit(
            df_train[features], df_train[target],
            eval_set=[(df_valid[features], df_valid[target])],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(verbose)]
        )

        pred_valid = model.predict_proba(df_valid[features])[:, 1]
        brier = np.mean((pred_valid - df_valid[target])**2)
        print(f"Season {season} - Brier Score: {brier:.4f}")

        if df_test_ is not None:
            pred_test = model.predict_proba(df_test_[features])[:, 1]               
            pred_tests.append(pred_test)
            print(pred_test)
            print(pred_test.shape)
        
    return np.array(pred_tests).reshape(df_test_.shape[0], 5).mean(axis=1)

pred_test = lgbm_predict(df, df_test, plot=False)

sub = df_test[['ID', 'Pred']].copy()
sub['Pred'] = pred_test
sub.to_csv('submission.csv', index=False)
display(sub)
_ = sns.histplot(sub['Pred'])
```

---

## 댓글

수집 불가 (Kaggle 공식 API가 댓글 조회를 미지원)

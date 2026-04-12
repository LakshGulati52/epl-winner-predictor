import pandas as pd
import numpy as np
import os

# =========================
# STEP 1: LOAD ALL DATA
# =========================

data_path = "data/raw/"

all_files = os.listdir(data_path)

dfs = []

for file in all_files:
    if file.endswith(".csv"):
        file_path = os.path.join(data_path, file)
        df = pd.read_csv(file_path)

        # Add season column
        df["season"] = file

        dfs.append(df)

# Combine all seasons
full_df = pd.concat(dfs, ignore_index=True)

print("✅ Data loaded successfully")
print("Total matches:", len(full_df))


# =========================
# STEP 2: SELECT REQUIRED COLUMNS
# =========================

required_columns = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]

full_df = full_df[required_columns + ["season"]]

print("\n✅ Columns filtered:")
print(full_df.columns)


# =========================
# STEP 3: CLEAN DATA
# =========================

# Drop missing values
full_df = full_df.dropna()

# Convert Date column to datetime
full_df["Date"] = pd.to_datetime(full_df["Date"], dayfirst=True)

# Sort by date
full_df = full_df.sort_values(by="Date").reset_index(drop=True)

print("\n✅ Data cleaned")


# =========================
# STEP 4: CREATE TARGET VARIABLE
# =========================

def get_result(row):
    if row["FTHG"] > row["FTAG"]:
        return 2  # Home win
    elif row["FTHG"] < row["FTAG"]:
        return 0  # Away win
    else:
        return 1  # Draw

full_df["result"] = full_df.apply(get_result, axis=1)

print("\n✅ Target variable created")


# =========================
# STEP 5: BASIC CHECK
# =========================

print("\nSample data:")
print(full_df.head())

print("\nResult distribution:")
print(full_df["result"].value_counts())


# =========================
# STEP 6: SAVE PROCESSED DATA
# =========================

output_path = "data/processed/combined_data.csv"
full_df.to_csv(output_path, index=False)

print(f"\n✅ Processed data saved to {output_path}")
# =========================
# STEP 7.1: ADD TEAM FORM (LAST 5 MATCHES)
# =========================

# Initialize form columns
full_df["home_form"] = 0
full_df["away_form"] = 0

# Dictionary to store past results
team_history = {}

for i in range(len(full_df)):
    row = full_df.iloc[i]
    home = row["HomeTeam"]
    away = row["AwayTeam"]

    # Initialize if not present
    if home not in team_history:
        team_history[home] = []
    if away not in team_history:
        team_history[away] = []

    # Calculate form (last 5 matches)
    home_last5 = team_history[home][-5:]
    away_last5 = team_history[away][-5:]

    full_df.at[i, "home_form"] = sum(home_last5)
    full_df.at[i, "away_form"] = sum(away_last5)

    # Assign points for current match
    if row["result"] == 2:  # home win
        team_history[home].append(3)
        team_history[away].append(0)
    elif row["result"] == 0:  # away win
        team_history[home].append(0)
        team_history[away].append(3)
    else:  # draw
        team_history[home].append(1)
        team_history[away].append(1)

print("\n✅ Form features created")
print(full_df[["HomeTeam", "AwayTeam", "home_form", "away_form"]].head())
# =========================
# STEP 7.2: ADD GOAL FEATURES
# =========================

full_df["home_goals_avg"] = 0.0
full_df["away_goals_avg"] = 0.0
full_df["home_concede_avg"] = 0.0
full_df["away_concede_avg"] = 0.0

team_goals_for = {}
team_goals_against = {}

for i in range(len(full_df)):
    row = full_df.iloc[i]
    home = row["HomeTeam"]
    away = row["AwayTeam"]

    if home not in team_goals_for:
        team_goals_for[home] = []
        team_goals_against[home] = []
    if away not in team_goals_for:
        team_goals_for[away] = []
        team_goals_against[away] = []

    full_df.at[i, "home_goals_avg"] = (
        sum(team_goals_for[home][-5:]) / len(team_goals_for[home][-5:])
        if len(team_goals_for[home]) > 0 else 0
    )

    full_df.at[i, "away_goals_avg"] = (
        sum(team_goals_for[away][-5:]) / len(team_goals_for[away][-5:])
        if len(team_goals_for[away]) > 0 else 0
    )

    full_df.at[i, "home_concede_avg"] = (
        sum(team_goals_against[home][-5:]) / len(team_goals_against[home][-5:])
        if len(team_goals_against[home]) > 0 else 0
    )

    full_df.at[i, "away_concede_avg"] = (
        sum(team_goals_against[away][-5:]) / len(team_goals_against[away][-5:])
        if len(team_goals_against[away]) > 0 else 0
    )

    team_goals_for[home].append(row["FTHG"])
    team_goals_against[home].append(row["FTAG"])

    team_goals_for[away].append(row["FTAG"])
    team_goals_against[away].append(row["FTHG"])

print("\n✅ Goal features added")
# =========================
# STEP 7.3: ADD ADVANCED FEATURES
# =========================

# Strength (normalized form)
full_df["home_strength"] = full_df["home_form"] / 5
full_df["away_strength"] = full_df["away_form"] / 5

# Differences (VERY IMPORTANT)
full_df["form_diff"] = full_df["home_form"] - full_df["away_form"]
full_df["goal_diff"] = full_df["home_goals_avg"] - full_df["away_goals_avg"]
full_df["defense_diff"] = full_df["away_concede_avg"] - full_df["home_concede_avg"]

print("\n✅ Advanced features added")
# =========================
# STEP 7.4: ELO RATING SYSTEM
# =========================

# Initialize ratings
elo_ratings = {team: 1500 for team in set(full_df["HomeTeam"])}

full_df["home_elo"] = 0.0
full_df["away_elo"] = 0.0

K = 20  # adjustment factor

for i in range(len(full_df)):
    row = full_df.iloc[i]
    home = row["HomeTeam"]
    away = row["AwayTeam"]

    home_elo = elo_ratings[home]
    away_elo = elo_ratings[away]

    full_df.at[i, "home_elo"] = home_elo
    full_df.at[i, "away_elo"] = away_elo

    # Expected results
    expected_home = 1 / (1 + 10 ** ((away_elo - home_elo) / 400))
    expected_away = 1 - expected_home

    # Actual results
    if row["result"] == 2:
        actual_home, actual_away = 1, 0
    elif row["result"] == 0:
        actual_home, actual_away = 0, 1
    else:
        actual_home, actual_away = 0.5, 0.5

    # Update ratings
    elo_ratings[home] += K * (actual_home - expected_home)
    elo_ratings[away] += K * (actual_away - expected_away)

print("✅ ELO ratings added")
# =========================
# STEP 7.5: GOAL DIFFERENCE FORM
# =========================

full_df["home_goal_diff_form"] = 0.0
full_df["away_goal_diff_form"] = 0.0

team_goal_diff = {}

for i in range(len(full_df)):
    row = full_df.iloc[i]
    home = row["HomeTeam"]
    away = row["AwayTeam"]

    if home not in team_goal_diff:
        team_goal_diff[home] = []
    if away not in team_goal_diff:
        team_goal_diff[away] = []

    home_last5 = team_goal_diff[home][-5:]
    away_last5 = team_goal_diff[away][-5:]

    full_df.at[i, "home_goal_diff_form"] = sum(home_last5) / len(home_last5) if home_last5 else 0
    full_df.at[i, "away_goal_diff_form"] = sum(away_last5) / len(away_last5) if away_last5 else 0
    full_df["elo_diff"] = full_df["home_elo"] - full_df["away_elo"]

    # update
    team_goal_diff[home].append(row["FTHG"] - row["FTAG"])
    team_goal_diff[away].append(row["FTAG"] - row["FTHG"])

print("✅ Goal difference form added")
# =========================
# STEP 7.7: HOME/AWAY PERFORMANCE
# =========================

full_df["home_win_rate"] = 0.0
full_df["away_win_rate"] = 0.0

team_home_results = {}
team_away_results = {}

for i in range(len(full_df)):
    row = full_df.iloc[i]
    home = row["HomeTeam"]
    away = row["AwayTeam"]

    if home not in team_home_results:
        team_home_results[home] = []
    if away not in team_away_results:
        team_away_results[away] = []

    # Calculate win rates (last 5 matches)
    home_last5 = team_home_results[home][-5:]
    away_last5 = team_away_results[away][-5:]

    full_df.at[i, "home_win_rate"] = sum(home_last5)/len(home_last5) if home_last5 else 0
    full_df.at[i, "away_win_rate"] = sum(away_last5)/len(away_last5) if away_last5 else 0

    # Update history
    if row["result"] == 2:
        team_home_results[home].append(1)
        team_away_results[away].append(0)
    elif row["result"] == 0:
        team_home_results[home].append(0)
        team_away_results[away].append(1)
    else:
        team_home_results[home].append(0)
        team_away_results[away].append(0)

print("✅ Home/Away performance added")
# =========================
# STEP 7.8: TRAIN-TEST SPLIT BY SEASON
# =========================

train_df = full_df[full_df["season"] != "epl_2024.csv"]
test_df = full_df[full_df["season"] == "epl_2024.csv"]

print("\nTraining matches:", len(train_df))
print("Testing matches:", len(test_df))
# =========================
# STEP 8: TRAIN ML MODEL
# =========================

from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score

# Features and target
features = [
    "home_form",
    "away_form",
    "home_strength",
    "away_strength",
    "form_diff",
    "goal_diff",
    "defense_diff",
    "home_goals_avg",
    "away_goals_avg",
    "home_concede_avg",
    "away_concede_avg",
    "home_win_rate",
    "away_win_rate",
    "home_elo",
    "away_elo",
    "home_goal_diff_form",
    "away_goal_diff_form",
    "elo_diff"
]
X_train = train_df[features]
y_train = train_df["result"]

# Train model
model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.03,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric="mlogloss"
)
model.fit(X_train, y_train)

# Predictions
print("\n✅ Model trained on past seasons")
# =========================
# STEP 9: EVALUATE MODEL ON TEST SEASON
# =========================

from sklearn.metrics import accuracy_score

X_test = test_df[features]
y_test = test_df["result"]

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n📊 Model Accuracy on 2024 season:", round(accuracy * 100, 2), "%")
# =========================
# STEP 10: SEASON SIMULATION
# =========================

# Initialize points table
teams = list(set(test_df["HomeTeam"]))
points_table = {team: 0 for team in teams}

# Loop through matches
for i in range(len(test_df)):
    row = test_df.iloc[i]

    home = row["HomeTeam"]
    away = row["AwayTeam"]

    # Features for prediction
    match_features = pd.DataFrame([{
        "home_form": row["home_form"],
        "away_form": row["away_form"],
        "home_strength": row["home_strength"],
        "away_strength": row["away_strength"],
        "form_diff": row["form_diff"],
        "goal_diff": row["goal_diff"],
        "defense_diff": row["defense_diff"],
        "home_goals_avg": row["home_goals_avg"],
        "away_goals_avg": row["away_goals_avg"],
        "home_concede_avg": row["home_concede_avg"],
        "away_concede_avg": row["away_concede_avg"],
        "home_win_rate": row["home_win_rate"],
        "away_win_rate": row["away_win_rate"],
        "home_elo": row["home_elo"],
        "away_elo": row["away_elo"],
        "home_goal_diff_form": row["home_goal_diff_form"],
        "away_goal_diff_form": row["away_goal_diff_form"],
        "elo_diff": row["elo_diff"]
    }])
    probs = model.predict_proba(match_features)[0]
    prediction = np.random.choice([0, 1, 2], p=probs)

    # Assign points
    if prediction == 2:  # Home win
        points_table[home] += 3
    elif prediction == 0:  # Away win
        points_table[away] += 3
    else:  # Draw
        points_table[home] += 1
        points_table[away] += 1

# Sort table
sorted_table = sorted(points_table.items(), key=lambda x: x[1], reverse=True)

print("\n🏆 Predicted EPL Table:")
for i, (team, pts) in enumerate(sorted_table[:10], start=1):
    print(f"{i}. {team}: {pts} pts")

# Winner
winner = sorted_table[0][0]
print(f"\n🔥 Predicted EPL Winner: {winner}")
import pickle

# Save model
with open("app/model.pkl", "wb") as f:
    pickle.dump(model, f)

# Save processed dataframe (VERY IMPORTANT)
with open("app/data.pkl", "wb") as f:
    pickle.dump(full_df, f)

print("✅ Model and data saved")
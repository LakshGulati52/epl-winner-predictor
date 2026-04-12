from flask import Flask, render_template, request
import pickle
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load model and data
model = pickle.load(open("model.pkl", "rb"))
df = pickle.load(open("data.pkl", "rb"))

teams = sorted(df["HomeTeam"].unique())

@app.route("/", methods=["GET", "POST"])
def home():
    result = None

    if request.method == "POST":
        home_team = request.form["home_team"]
        away_team = request.form["away_team"]

        home_data = df[df["HomeTeam"] == home_team].iloc[-1]
        away_data = df[df["AwayTeam"] == away_team].iloc[-1]

        match_features = pd.DataFrame([{
            "home_form": home_data["home_form"],
            "away_form": away_data["away_form"],
            "home_strength": home_data["home_strength"],
            "away_strength": away_data["away_strength"],
            "form_diff": home_data["home_form"] - away_data["away_form"],
            "goal_diff": home_data["home_goals_avg"] - away_data["away_goals_avg"],
            "defense_diff": away_data["away_concede_avg"] - home_data["home_concede_avg"],
            "home_goals_avg": home_data["home_goals_avg"],
            "away_goals_avg": away_data["away_goals_avg"],
            "home_concede_avg": home_data["home_concede_avg"],
            "away_concede_avg": away_data["away_concede_avg"],
            "home_win_rate": home_data["home_win_rate"],
            "away_win_rate": away_data["away_win_rate"],
            "home_elo": home_data["home_elo"],
            "away_elo": away_data["away_elo"],
            "home_goal_diff_form": home_data["home_goal_diff_form"],
            "away_goal_diff_form": away_data["away_goal_diff_form"],
            "elo_diff": home_data["home_elo"] - away_data["away_elo"]
            }])

        probs = model.predict_proba(match_features)[0]

        result = {
            "home": home_team,
            "away": away_team,
            "home_win": round(probs[2] * 100, 2),
            "draw": round(probs[1] * 100, 2),
            "away_win": round(probs[0] * 100, 2)
        }

    return render_template("index.html", teams=teams, result=result)

if __name__ == "__main__":
    app.run(debug=True)
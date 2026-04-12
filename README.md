# ⚽ EPL Winner Predictor

A Machine Learning-powered web application that predicts English Premier League (EPL) match outcomes and simulates the league table.

---

## 🚀 Features

- 🔮 Predict match outcome probabilities:
  - Home Win %
  - Draw %
  - Away Win %

- 📊 Uses advanced ML model (XGBoost)

- 🧠 Feature engineering includes:
  - Team form (last matches)
  - Goal averages (scored & conceded)
  - Win rates
  - ELO ratings
  - Goal difference momentum

- 🏆 Simulates full EPL season table

- 🌐 Interactive web interface using Flask

---

## 🧠 Model Details

- Algorithm: XGBoost Classifier
- Training Data: EPL seasons (2018–2025)
- Accuracy: ~52–53%

### Features Used:
- home_form, away_form
- home_goals_avg, away_goals_avg
- home_concede_avg, away_concede_avg
- home_win_rate, away_win_rate
- home_elo, away_elo
- elo_diff
- goal_diff, defense_diff
- home_goal_diff_form, away_goal_diff_form

---

## 🛠️ Tech Stack

- Python
- Flask (Web Framework)
- Pandas & NumPy
- XGBoost
- Scikit-learn
- HTML, CSS

---

## 📁 Project Structure

epl-winner-predictor/

│

├── app/

│   ├── app.py

│   ├── model.pkl

│   ├── data.pkl

│   ├── templates/

│   │   └── index.html

│   └── static/

│       └── style.css

│

├── data/

│   └── processed/

│       └── combined_data.csv

│

├── main.py

└── README.md

---

## ▶️ How to Run Locally

1. Clone the repository

git clone https://github.com/LakshGulati52/epl-winner-predictor.git  
cd epl-winner-predictor/app  

---

2. Install dependencies

pip install flask pandas numpy xgboost scikit-learn  

---

3. Run the app

python app.py  

---

4. Open in browser

http://127.0.0.1:5000  

---

## 🎯 Example Output

Arsenal vs Liverpool:
- Home Win: 48%
- Draw: 27%
- Away Win: 25%

---

## 📈 Future Improvements

- Add team logos
- Add interactive charts
- Full season simulation UI
- Live data integration (API)
- Deploy online

---

## 🤝 Contributing

Feel free to fork this repo and improve the model or UI.

---

## 📬 Contact

Laksh Gulati  
GitHub: https://github.com/LakshGulati52

---

## ⭐ If you like this project

Give it a star ⭐ on GitHub!

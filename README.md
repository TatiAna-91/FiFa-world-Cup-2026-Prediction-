# ⚽ FIFA World Cup 2026 AI Predictor

An end-to-end Python machine learning pipeline and interactive web dashboard to predict the 2026 FIFA World Cup outcomes using 10,000+ Monte Carlo simulations.

## Overview
This complete data science project predicts international football matches. It combines over 30 years of historical match data and FIFA rankings to engineer advanced features (like team form and goal averages). 

Features include:
- A trained Machine Learning model (Logistic Regression & Random Forest) achieving ~57% accuracy on 3-way outcomes (Win/Draw/Loss).
- A 10,000-run Monte Carlo tournament simulator.
- A stunning, glassmorphic Flask web dashboard to visualize insights.

## Project Structure
- `data/`: Contains historical match data, FIFA rankings, and generated simulation results.
- `src/prediction_engine.py`: The core machine learning pipeline (loads data, builds features, trains models, runs Monte Carlo sim).
- `src/models/`: Saved models (`best_model.pkl`).
- `app/`: The Flask web application dashboard.
  - `app/templates/`: HTML templates.
  - `app/static/`: CSS styling, JS logic, and EDA visualization images.

## Setup Instructions

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run the prediction engine:**
   ```bash
   cd src
   python prediction_engine.py
   ```
   *(This will run the EDA, train the model, and simulate the tournament. It takes a minute or two.)*
3. **Start the Web Dashboard:**
   ```bash
   cd ../app
   python app.py
   ```
4. **View the Dashboard:**
   Open your browser and navigate to `http://localhost:5050`

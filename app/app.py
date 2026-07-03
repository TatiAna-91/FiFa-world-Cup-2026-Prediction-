"""
FIFA World Cup 2026 — Professional Web Dashboard
=================================================
Flask application serving a stunning, dark-themed UI for
match predictions, tournament simulation results, and EDA insights.
"""

import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from flask import Flask, render_template, jsonify, request
import pandas as pd
import numpy as np
import joblib

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODEL_DIR = os.path.join(BASE_DIR, 'src', 'models')

# ── Load model and data at startup ───────────────────────────────────────────
model = None
feature_cols = None
df = None
sim_results = None
teams_list = []

def load_resources():
    global model, feature_cols, df, sim_results, teams_list
    try:
        model = joblib.load(os.path.join(MODEL_DIR, 'best_model.pkl'))
        feature_cols = joblib.load(os.path.join(MODEL_DIR, 'feature_cols.pkl'))
        df = pd.read_csv(os.path.join(DATA_DIR, 'processed_matches.csv'))
        df['date'] = pd.to_datetime(df['date'])
        sim_results = pd.read_csv(os.path.join(DATA_DIR, 'simulation_results.csv'))
        teams_list = sorted(set(df['home_team'].unique()) | set(df['away_team'].unique()))
        print("  ✅ Resources loaded successfully!")
    except Exception as e:
        print(f"  ⚠️  Could not load resources: {e}")
        print("  → Run src/prediction_engine.py first to generate data and models.")


# ── Helper: get team features ────────────────────────────────────────────────
def get_team_features(team_name, window=10):
    home_matches = df[df['home_team'] == team_name].tail(window)
    away_matches = df[df['away_team'] == team_name].tail(window)

    goals_scored, goals_conceded, all_results = [], [], []

    for _, row in home_matches.iterrows():
        goals_scored.append(row['home_score'])
        goals_conceded.append(row['away_score'])
        all_results.append(3 if row['home_score'] > row['away_score'] else
                          (1 if row['home_score'] == row['away_score'] else 0))

    for _, row in away_matches.iterrows():
        goals_scored.append(row['away_score'])
        goals_conceded.append(row['home_score'])
        all_results.append(3 if row['away_score'] > row['home_score'] else
                          (1 if row['home_score'] == row['away_score'] else 0))

    wins = sum(1 for r in all_results if r == 3)
    total = len(all_results) if all_results else 1

    latest_home = df[df['home_team'] == team_name].sort_values('date').tail(1)
    latest_away = df[df['away_team'] == team_name].sort_values('date').tail(1)

    rank, points = 100, 0.0
    if len(latest_home) > 0 and len(latest_away) > 0:
        if latest_home['date'].values[0] > latest_away['date'].values[0]:
            rank = float(latest_home['home_rank'].values[0])
            points = float(latest_home['home_points'].values[0])
        else:
            rank = float(latest_away['away_rank'].values[0])
            points = float(latest_away['away_points'].values[0])
    elif len(latest_home) > 0:
        rank = float(latest_home['home_rank'].values[0])
        points = float(latest_home['home_points'].values[0])
    elif len(latest_away) > 0:
        rank = float(latest_away['away_rank'].values[0])
        points = float(latest_away['away_points'].values[0])

    return {
        'rank': rank,
        'points': points,
        'win_pct': wins / total,
        'avg_goals_scored': float(np.mean(goals_scored)) if goals_scored else 0,
        'avg_goals_conceded': float(np.mean(goals_conceded)) if goals_conceded else 0,
        'form': float(np.mean(all_results)) / 3 if all_results else 0,
    }


# ── Routes ───────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/teams')
def api_teams():
    return jsonify({'teams': teams_list})


@app.route('/api/predict', methods=['POST'])
def api_predict():
    data = request.get_json()
    team_a = data.get('team_a', '')
    team_b = data.get('team_b', '')

    if not team_a or not team_b or team_a == team_b:
        return jsonify({'error': 'Please select two different teams'}), 400

    if model is None:
        return jsonify({'error': 'Model not loaded. Run prediction_engine.py first.'}), 500

    try:
        stats_a = get_team_features(team_a)
        stats_b = get_team_features(team_b)

        feature_map = {
            'home_rank': stats_a['rank'],
            'away_rank': stats_b['rank'],
            'rank_diff': stats_b['rank'] - stats_a['rank'],
            'points_diff': stats_a['points'] - stats_b['points'],
            'home_points': stats_a['points'],
            'away_points': stats_b['points'],
            'is_major': 1,
            'is_friendly': 0,
            'neutral': 1,
            'home_win_pct': stats_a['win_pct'],
            'away_win_pct': stats_b['win_pct'],
            'home_avg_goals_scored': stats_a['avg_goals_scored'],
            'away_avg_goals_scored': stats_b['avg_goals_scored'],
            'home_avg_goals_conceded': stats_a['avg_goals_conceded'],
            'away_avg_goals_conceded': stats_b['avg_goals_conceded'],
            'home_form': stats_a['form'],
            'away_form': stats_b['form'],
        }

        X = np.array([[feature_map.get(f, 0) for f in feature_cols]])
        proba = model.predict_proba(X)[0]

        exp_a = (stats_a['avg_goals_scored'] + stats_b['avg_goals_conceded']) / 2
        exp_b = (stats_b['avg_goals_scored'] + stats_a['avg_goals_conceded']) / 2
        
        score_a = int(round(exp_a))
        score_b = int(round(exp_b))
        
        outcome = np.argmax(proba)
        
        if outcome == 2: # Team A wins
            if score_a <= score_b:
                score_a = score_b + 1
        elif outcome == 0: # Team B wins
            if score_b <= score_a:
                score_b = score_a + 1
        else: # Draw
            avg_score = int(round((score_a + score_b) / 2))
            score_a = score_b = avg_score
            
        predicted_score = f"{score_a} - {score_b}"

        result = {
            'team_a': team_a,
            'team_b': team_b,
            'prob_a': round(float(proba[2]) * 100, 1),
            'prob_draw': round(float(proba[1]) * 100, 1),
            'prob_b': round(float(proba[0]) * 100, 1),
            'predicted_score': predicted_score,
            'stats_a': stats_a,
            'stats_b': stats_b,
        }
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/simulation')
def api_simulation():
    if sim_results is None:
        return jsonify({'error': 'Simulation results not found. Run prediction_engine.py first.'}), 500

    top_20 = sim_results.head(20).to_dict('records')
    return jsonify({'results': top_20})


@app.route('/api/eda-images')
def api_eda_images():
    img_dir = os.path.join(app.static_folder, 'img')
    images = []
    if os.path.exists(img_dir):
        for f in sorted(os.listdir(img_dir)):
            if f.endswith('.png'):
                title = f.replace('.png', '').replace('_', ' ').title()
                images.append({'filename': f, 'title': title})
    return jsonify({'images': images})


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    load_resources()
    app.run(debug=True, port=5051, host='0.0.0.0')

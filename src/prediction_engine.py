"""
FIFA World Cup 2026 Prediction Engine
======================================
Complete data science pipeline: data loading, cleaning, feature engineering,
model training, match prediction, and Monte Carlo tournament simulation.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except (ImportError, OSError):
    HAS_XGBOOST = False
    print("  ⚠️  XGBoost not available, skipping. Install libomp: brew install libomp")
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
IMG_DIR = os.path.join(BASE_DIR, 'app', 'static', 'img')
MODEL_DIR = os.path.join(BASE_DIR, 'src', 'models')

os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# Premium color palette for visualizations
COLORS = {
    'primary': '#6C63FF',
    'secondary': '#FF6584',
    'accent': '#43E97B',
    'dark': '#1A1A2E',
    'darker': '#16213E',
    'gold': '#FFD700',
    'silver': '#C0C0C0',
    'bronze': '#CD7F32',
    'gradient': ['#6C63FF', '#7B68EE', '#9370DB', '#BA55D3', '#FF6584'],
    'heatmap': 'magma',
}

plt.rcParams.update({
    'figure.facecolor': '#1A1A2E',
    'axes.facecolor': '#16213E',
    'axes.edgecolor': '#333366',
    'axes.labelcolor': '#E0E0E0',
    'text.color': '#E0E0E0',
    'xtick.color': '#B0B0B0',
    'ytick.color': '#B0B0B0',
    'grid.color': '#333366',
    'grid.alpha': 0.3,
    'font.family': 'sans-serif',
    'font.size': 11,
})


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 1 & 2: DATA LOADING, CLEANING & PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def load_and_clean_data():
    """Load all datasets and perform cleaning & merging."""
    print("=" * 60)
    print("  PHASE 1 & 2: DATA LOADING & PREPROCESSING")
    print("=" * 60)

    # ── Load datasets ────────────────────────────────────────────
    matches = pd.read_csv(os.path.join(DATA_DIR, 'results.csv'))
    rankings = pd.read_csv(os.path.join(DATA_DIR, 'fifa_ranking.csv'))
    wc_matches = pd.read_csv(os.path.join(DATA_DIR, '..', 'WorldCupMatches.csv'))

    print(f"  → International matches loaded: {len(matches):,} rows")
    print(f"  → FIFA rankings loaded:         {len(rankings):,} rows")
    print(f"  → World Cup matches loaded:     {len(wc_matches):,} rows")

    # ── Clean Rankings ───────────────────────────────────────────
    rankings = rankings[['rank', 'country_full', 'country_abrv',
                         'cur_year_avg_weighted', 'rank_date',
                         'two_year_ago_weighted', 'three_year_ago_weighted']].copy()
    rankings['rank_date'] = pd.to_datetime(rankings['rank_date'])
    rankings['weighted_points'] = (rankings['cur_year_avg_weighted']
                                   + rankings['two_year_ago_weighted']
                                   + rankings['three_year_ago_weighted'])

    # ── Clean Matches ────────────────────────────────────────────
    matches['date'] = pd.to_datetime(matches['date'])
    # Filter to after FIFA rankings began
    matches = matches[matches['date'] >= '1993-08-08'].reset_index(drop=True)
    # Only keep matches with valid scores
    matches = matches.dropna(subset=['home_score', 'away_score']).reset_index(drop=True)
    matches['home_score'] = matches['home_score'].astype(int)
    matches['away_score'] = matches['away_score'].astype(int)

    # Standardize team names
    name_map = {
        "IR Iran": "Iran",
        "United States": "USA",
        "Cape Verde": "Cape Verde Islands",
        "DR Congo": "Congo DR",
        "North Korea": "Korea DPR",
        "South Korea": "Korea Republic",
        "Swaziland": "Eswatini",
        "Macedonia": "North Macedonia",
        "Czech Republic": "Czechia",
        "Curaçao": "Curacao",
        "Brunei": "Brunei Darussalam",
        "Chinese Taipei": "Chinese Taipei",
    }
    matches['home_team'] = matches['home_team'].replace(name_map)
    matches['away_team'] = matches['away_team'].replace(name_map)
    rankings['country_full'] = rankings['country_full'].replace(name_map)

    # ── Merge rankings into matches ──────────────────────────────
    # For each match, find the most recent ranking before the match date
    matches_with_ranks = _merge_rankings(matches, rankings)

    print(f"  → Merged dataset shape:          {matches_with_ranks.shape}")
    print(f"  → Date range: {matches_with_ranks['date'].min().date()} → {matches_with_ranks['date'].max().date()}")

    return matches_with_ranks, wc_matches, rankings


def _merge_rankings(matches, rankings):
    """Merge each match with the most recent FIFA ranking for both teams."""
    # Get unique ranking dates sorted
    rank_dates = rankings['rank_date'].sort_values().unique()

    matches['rank_date'] = matches['date'].apply(
        lambda d: rank_dates[rank_dates <= d][-1] if len(rank_dates[rank_dates <= d]) > 0 else pd.NaT
    )
    matches = matches.dropna(subset=['rank_date']).reset_index(drop=True)

    # Merge home team
    home_rank = rankings[['rank', 'country_full', 'weighted_points', 'rank_date']].rename(
        columns={'rank': 'home_rank', 'weighted_points': 'home_points', 'country_full': 'home_team_r'}
    )
    matches = matches.merge(home_rank, how='left',
                            left_on=['rank_date', 'home_team'],
                            right_on=['rank_date', 'home_team_r'])
    matches.drop(columns=['home_team_r'], inplace=True, errors='ignore')

    # Merge away team
    away_rank = rankings[['rank', 'country_full', 'weighted_points', 'rank_date']].rename(
        columns={'rank': 'away_rank', 'weighted_points': 'away_points', 'country_full': 'away_team_r'}
    )
    matches = matches.merge(away_rank, how='left',
                            left_on=['rank_date', 'away_team'],
                            right_on=['rank_date', 'away_team_r'])
    matches.drop(columns=['away_team_r'], inplace=True, errors='ignore')

    # Drop rows missing rankings
    matches = matches.dropna(subset=['home_rank', 'away_rank']).reset_index(drop=True)
    return matches


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 3: EXPLORATORY DATA ANALYSIS (EDA)
# ─────────────────────────────────────────────────────────────────────────────

def run_eda(df, wc_matches):
    """Generate all EDA visualizations and save them."""
    print("\n" + "=" * 60)
    print("  PHASE 3: EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    _plot_top_scorers(wc_matches)
    _plot_top_winners(df)
    _plot_goals_per_wc(wc_matches)
    _plot_correlation_heatmap(df)
    _plot_goal_distribution(df)
    _plot_home_advantage(df)
    _plot_rankings_distribution(df)

    print("  → All visualizations saved to app/static/img/")


def _plot_top_scorers(wc):
    """Top 15 scoring teams in World Cup history."""
    wc = wc.dropna(subset=['Home Team Goals', 'Away Team Goals'])
    home = wc.groupby('Home Team Name')['Home Team Goals'].sum()
    away = wc.groupby('Away Team Name')['Away Team Goals'].sum()
    total = (home.add(away, fill_value=0)).sort_values(ascending=True).tail(15)

    fig, ax = plt.subplots(figsize=(12, 7))
    bars = ax.barh(total.index, total.values, color=COLORS['gradient'][0], edgecolor='none', height=0.6)
    # Add gradient-like effect
    for i, bar in enumerate(bars):
        bar.set_color(plt.cm.cool(i / len(bars)))
        bar.set_alpha(0.85)
    ax.set_title('🏆 Top 15 Scoring Teams in World Cup History', fontsize=16, fontweight='bold', pad=15)
    ax.set_xlabel('Total Goals', fontsize=12)
    for i, v in enumerate(total.values):
        ax.text(v + 1, i, str(int(v)), va='center', fontsize=10, color='#FFD700', fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, 'top_scorers.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  → Saved: top_scorers.png")


def _plot_top_winners(df):
    """Top 15 teams by total international wins."""
    home_wins = df[df['home_score'] > df['away_score']].groupby('home_team').size()
    away_wins = df[df['away_score'] > df['home_score']].groupby('away_team').size()
    total_wins = home_wins.add(away_wins, fill_value=0).sort_values(ascending=True).tail(15)

    fig, ax = plt.subplots(figsize=(12, 7))
    bars = ax.barh(total_wins.index, total_wins.values, height=0.6)
    for i, bar in enumerate(bars):
        bar.set_color(plt.cm.plasma(i / len(bars)))
        bar.set_alpha(0.85)
    ax.set_title('🏅 Top 15 Teams by International Wins (since 1993)', fontsize=16, fontweight='bold', pad=15)
    ax.set_xlabel('Total Wins', fontsize=12)
    for i, v in enumerate(total_wins.values):
        ax.text(v + 2, i, str(int(v)), va='center', fontsize=10, color='#43E97B', fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, 'top_winners.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  → Saved: top_winners.png")


def _plot_goals_per_wc(wc):
    """Total goals scored per World Cup."""
    wc = wc.dropna(subset=['Home Team Goals', 'Away Team Goals'])
    wc['total_goals'] = wc['Home Team Goals'] + wc['Away Team Goals']
    goals_per_year = wc.groupby('Year')['total_goals'].sum()

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.fill_between(goals_per_year.index, goals_per_year.values, alpha=0.3, color=COLORS['primary'])
    ax.plot(goals_per_year.index, goals_per_year.values, marker='o', color=COLORS['primary'],
            linewidth=2.5, markersize=8, markerfacecolor=COLORS['gold'], markeredgecolor=COLORS['primary'])
    ax.set_title('⚽ Total Goals per FIFA World Cup', fontsize=16, fontweight='bold', pad=15)
    ax.set_xlabel('Year', fontsize=12)
    ax.set_ylabel('Total Goals', fontsize=12)
    ax.grid(True, alpha=0.2)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, 'goals_per_wc.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  → Saved: goals_per_wc.png")


def _plot_correlation_heatmap(df):
    """Correlation heatmap for numerical features."""
    numeric_cols = ['home_score', 'away_score', 'home_rank', 'away_rank',
                    'home_points', 'away_points']
    existing = [c for c in numeric_cols if c in df.columns]
    corr = df[existing].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
                center=0, linewidths=0.5, ax=ax,
                annot_kws={'size': 11, 'fontweight': 'bold'},
                cbar_kws={'shrink': 0.8})
    ax.set_title('📊 Feature Correlation Heatmap', fontsize=16, fontweight='bold', pad=15)
    plt.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, 'correlation_heatmap.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  → Saved: correlation_heatmap.png")


def _plot_goal_distribution(df):
    """Distribution of goals scored per match."""
    df['total_goals'] = df['home_score'] + df['away_score']

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Total goals
    sns.histplot(df['total_goals'], bins=range(0, 15), ax=axes[0], color=COLORS['primary'],
                 edgecolor='white', alpha=0.8, kde=True)
    axes[0].set_title('Total Goals per Match', fontsize=13, fontweight='bold')
    axes[0].set_xlabel('Goals')

    # Home goals
    sns.histplot(df['home_score'], bins=range(0, 12), ax=axes[1], color=COLORS['accent'],
                 edgecolor='white', alpha=0.8, kde=True)
    axes[1].set_title('Home Team Goals', fontsize=13, fontweight='bold')
    axes[1].set_xlabel('Goals')

    # Away goals
    sns.histplot(df['away_score'], bins=range(0, 12), ax=axes[2], color=COLORS['secondary'],
                 edgecolor='white', alpha=0.8, kde=True)
    axes[2].set_title('Away Team Goals', fontsize=13, fontweight='bold')
    axes[2].set_xlabel('Goals')

    for ax in axes:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    fig.suptitle('📈 Goal Distribution Analysis', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, 'goal_distribution.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  → Saved: goal_distribution.png")


def _plot_home_advantage(df):
    """Pie chart: Home win vs Away win vs Draw."""
    home_wins = len(df[df['home_score'] > df['away_score']])
    away_wins = len(df[df['away_score'] > df['home_score']])
    draws = len(df[df['home_score'] == df['away_score']])

    fig, ax = plt.subplots(figsize=(8, 8))
    sizes = [home_wins, draws, away_wins]
    labels = [f'Home Win\n{home_wins:,}', f'Draw\n{draws:,}', f'Away Win\n{away_wins:,}']
    colors_pie = [COLORS['accent'], COLORS['gold'], COLORS['secondary']]
    explode = (0.05, 0.02, 0.02)
    wedges, texts, autotexts = ax.pie(sizes, labels=labels, colors=colors_pie,
                                       autopct='%1.1f%%', startangle=90, explode=explode,
                                       textprops={'fontsize': 12},
                                       wedgeprops={'edgecolor': COLORS['dark'], 'linewidth': 2})
    for autotext in autotexts:
        autotext.set_fontweight('bold')
        autotext.set_fontsize(13)
    ax.set_title('🏠 Home Advantage Analysis', fontsize=16, fontweight='bold', pad=15)
    plt.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, 'home_advantage.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  → Saved: home_advantage.png")


def _plot_rankings_distribution(df):
    """Distribution of team rankings."""
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.kdeplot(df['home_rank'], ax=ax, color=COLORS['primary'], fill=True, alpha=0.3, label='Home Team Rank', linewidth=2)
    sns.kdeplot(df['away_rank'], ax=ax, color=COLORS['secondary'], fill=True, alpha=0.3, label='Away Team Rank', linewidth=2)
    ax.set_title('📊 FIFA Ranking Distribution of Teams in Matches', fontsize=16, fontweight='bold', pad=15)
    ax.set_xlabel('FIFA Ranking', fontsize=12)
    ax.legend(fontsize=11, framealpha=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, 'rankings_distribution.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  → Saved: rankings_distribution.png")


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 4: FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────

def engineer_features(df):
    """Create advanced features for ML models."""
    print("\n" + "=" * 60)
    print("  PHASE 4: FEATURE ENGINEERING")
    print("=" * 60)

    df = df.copy()

    # ── Result encoding ──────────────────────────────────────────
    # 2 = home win, 1 = draw, 0 = away win
    df['result'] = np.where(df['home_score'] > df['away_score'], 2,
                   np.where(df['home_score'] == df['away_score'], 1, 0))

    # ── Ranking-based features ───────────────────────────────────
    df['rank_diff'] = df['away_rank'] - df['home_rank']   # positive = home team ranked higher
    df['points_diff'] = df['home_points'] - df['away_points']

    # ── Tournament importance ────────────────────────────────────
    major_tournaments = ['FIFA World Cup', 'FIFA World Cup qualification',
                         'UEFA Euro', 'UEFA Euro qualification',
                         'Copa América', 'African Cup of Nations',
                         'AFC Asian Cup', 'CONCACAF Gold Cup',
                         'UEFA Nations League', 'Confederations Cup']
    df['is_major'] = df['tournament'].isin(major_tournaments).astype(int)
    df['is_friendly'] = (df['tournament'] == 'Friendly').astype(int)
    df['is_worldcup'] = df['tournament'].str.contains('FIFA World Cup', na=False).astype(int)

    # ── Neutral venue ────────────────────────────────────────────
    df['neutral'] = df['neutral'].map({True: 1, False: 0, 'TRUE': 1, 'FALSE': 0}).fillna(0).astype(int)

    # ── Rolling form: last N matches for each team ───────────────
    df = df.sort_values('date').reset_index(drop=True)
    df = _compute_rolling_stats(df, window=10)

    print(f"  → Engineered feature set: {df.shape[1]} columns")
    print(f"  → Key features: rank_diff, points_diff, form metrics, goal averages")

    return df


def _compute_rolling_stats(df, window=10):
    """Compute rolling win rate, avg goals scored/conceded for home and away teams."""
    teams = set(df['home_team'].unique()) | set(df['away_team'].unique())

    # Initialize columns
    for prefix in ['home', 'away']:
        df[f'{prefix}_win_pct'] = 0.0
        df[f'{prefix}_avg_goals_scored'] = 0.0
        df[f'{prefix}_avg_goals_conceded'] = 0.0
        df[f'{prefix}_form'] = 0.0

    # Build a team history lookup for efficiency
    team_stats = {}

    for idx, row in df.iterrows():
        for side, team in [('home', row['home_team']), ('away', row['away_team'])]:
            if team in team_stats and len(team_stats[team]) > 0:
                recent = team_stats[team][-window:]
                wins = sum(1 for r in recent if r['win'])
                goals_scored = np.mean([r['scored'] for r in recent])
                goals_conceded = np.mean([r['conceded'] for r in recent])
                form = sum(r['points'] for r in recent) / (len(recent) * 3)

                df.at[idx, f'{side}_win_pct'] = wins / len(recent)
                df.at[idx, f'{side}_avg_goals_scored'] = goals_scored
                df.at[idx, f'{side}_avg_goals_conceded'] = goals_conceded
                df.at[idx, f'{side}_form'] = form

        # After using the stats, update the history
        ht, at = row['home_team'], row['away_team']
        hs, as_ = row['home_score'], row['away_score']

        if ht not in team_stats:
            team_stats[ht] = []
        if at not in team_stats:
            team_stats[at] = []

        team_stats[ht].append({
            'win': hs > as_, 'scored': hs, 'conceded': as_,
            'points': 3 if hs > as_ else (1 if hs == as_ else 0)
        })
        team_stats[at].append({
            'win': as_ > hs, 'scored': as_, 'conceded': hs,
            'points': 3 if as_ > hs else (1 if hs == as_ else 0)
        })

    return df


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 5: MODEL TRAINING & EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

FEATURE_COLS = [
    'home_rank', 'away_rank', 'rank_diff', 'points_diff',
    'home_points', 'away_points',
    'is_major', 'is_friendly', 'neutral',
    'home_win_pct', 'away_win_pct',
    'home_avg_goals_scored', 'away_avg_goals_scored',
    'home_avg_goals_conceded', 'away_avg_goals_conceded',
    'home_form', 'away_form',
]

def train_models(df):
    """Train and evaluate multiple ML models."""
    print("\n" + "=" * 60)
    print("  PHASE 5: MODEL TRAINING & EVALUATION")
    print("=" * 60)

    # Prepare data
    feature_cols = [c for c in FEATURE_COLS if c in df.columns]
    X = df[feature_cols].values
    y = df['result'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    results = {}
    models = {}

    # ── Logistic Regression ──────────────────────────────────────
    print("\n  ┌─ Logistic Regression ─────────────────────────────")
    lr = LogisticRegression(max_iter=1000, multi_class='multinomial', random_state=42)
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)
    lr_acc = accuracy_score(y_test, lr_pred)
    results['Logistic Regression'] = lr_acc
    models['lr'] = lr
    print(f"  │  Accuracy: {lr_acc:.4f}")
    print(f"  └────────────────────────────────────────────────────")

    # ── Random Forest ────────────────────────────────────────────
    print("\n  ┌─ Random Forest ──────────────────────────────────")
    rf = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_pred)
    results['Random Forest'] = rf_acc
    models['rf'] = rf
    print(f"  │  Accuracy: {rf_acc:.4f}")
    print(f"  └────────────────────────────────────────────────────")

    # ── XGBoost ──────────────────────────────────────────────────
    xgb_pred = None
    if HAS_XGBOOST:
        print("\n  ┌─ XGBoost ───────────────────────────────────────────")
        xgb = XGBClassifier(n_estimators=200, max_depth=8, learning_rate=0.1,
                            random_state=42, use_label_encoder=False,
                            eval_metric='mlogloss', verbosity=0)
        xgb.fit(X_train, y_train)
        xgb_pred = xgb.predict(X_test)
        xgb_acc = accuracy_score(y_test, xgb_pred)
        results['XGBoost'] = xgb_acc
        models['xgb'] = xgb
        print(f"  │  Accuracy: {xgb_acc:.4f}")
        print(f"  └────────────────────────────────────────────────────")
    else:
        print("\n  ⚠️  Skipping XGBoost (not available)")

    # ── Best model selection ─────────────────────────────────────
    best_name = max(results, key=results.get)
    best_key_map = {'Logistic Regression': 'lr', 'Random Forest': 'rf', 'XGBoost': 'xgb'}
    best_key = best_key_map[best_name]
    best_model = models[best_key]
    pred_map = {'Logistic Regression': lr_pred, 'Random Forest': rf_pred}
    if xgb_pred is not None:
        pred_map['XGBoost'] = xgb_pred
    best_pred = pred_map[best_name]

    print(f"\n  ★ Best Model: {best_name} ({results[best_name]:.4f})")

    # Save best model
    joblib.dump(best_model, os.path.join(MODEL_DIR, 'best_model.pkl'))
    joblib.dump(feature_cols, os.path.join(MODEL_DIR, 'feature_cols.pkl'))
    print(f"  → Model saved to src/models/best_model.pkl")

    # ── Visualization: Model Comparison ──────────────────────────
    _plot_model_comparison(results)
    _plot_confusion_matrix(y_test, best_pred, best_name)
    _plot_feature_importance(best_model, feature_cols, best_name)

    return models, results, feature_cols


def _plot_model_comparison(results):
    """Bar chart comparing model accuracies."""
    fig, ax = plt.subplots(figsize=(10, 6))
    names = list(results.keys())
    accs = list(results.values())
    colors_bar = [COLORS['primary'], COLORS['accent'], COLORS['secondary']]

    bars = ax.bar(names, accs, color=colors_bar[:len(names)], edgecolor='white',
                  linewidth=0.5, width=0.5, alpha=0.9)
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f'{acc:.2%}', ha='center', fontsize=14, fontweight='bold', color=COLORS['gold'])

    ax.set_ylim(0, 1.0)
    ax.set_title('🤖 Model Performance Comparison', fontsize=16, fontweight='bold', pad=15)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.2)
    plt.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, 'model_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  → Saved: model_comparison.png")


def _plot_confusion_matrix(y_true, y_pred, model_name):
    """Confusion matrix for the best model."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Away Win', 'Draw', 'Home Win'],
                yticklabels=['Away Win', 'Draw', 'Home Win'],
                annot_kws={'size': 14, 'fontweight': 'bold'},
                linewidths=1, linecolor=COLORS['dark'])
    ax.set_title(f'🎯 Confusion Matrix — {model_name}', fontsize=16, fontweight='bold', pad=15)
    ax.set_ylabel('Actual', fontsize=12)
    ax.set_xlabel('Predicted', fontsize=12)
    plt.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, 'confusion_matrix.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  → Saved: confusion_matrix.png")


def _plot_feature_importance(model, feature_cols, model_name):
    """Feature importance chart."""
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_).mean(axis=0)
    else:
        return

    sorted_idx = np.argsort(importances)
    fig, ax = plt.subplots(figsize=(10, 8))
    bars = ax.barh(np.array(feature_cols)[sorted_idx], importances[sorted_idx], height=0.6)
    for i, bar in enumerate(bars):
        bar.set_color(plt.cm.viridis(i / len(bars)))
        bar.set_alpha(0.85)
    ax.set_title(f'📊 Feature Importance — {model_name}', fontsize=16, fontweight='bold', pad=15)
    ax.set_xlabel('Importance', fontsize=12)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, 'feature_importance.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  → Saved: feature_importance.png")


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 6: MATCH PREDICTION
# ─────────────────────────────────────────────────────────────────────────────

def get_team_features(df, team_name, window=10):
    """Get the latest stats for a team from the dataset."""
    home_matches = df[df['home_team'] == team_name].tail(window)
    away_matches = df[df['away_team'] == team_name].tail(window)

    all_results = []
    goals_scored = []
    goals_conceded = []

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

    # Sort by date and take last N
    wins = sum(1 for r in all_results if r == 3)
    total = len(all_results) if all_results else 1

    # Get latest ranking
    latest_home = df[df['home_team'] == team_name].sort_values('date').tail(1)
    latest_away = df[df['away_team'] == team_name].sort_values('date').tail(1)

    rank = 100  # default
    points = 0.0
    if len(latest_home) > 0 and len(latest_away) > 0:
        if latest_home['date'].values[0] > latest_away['date'].values[0]:
            rank = latest_home['home_rank'].values[0]
            points = latest_home['home_points'].values[0]
        else:
            rank = latest_away['away_rank'].values[0]
            points = latest_away['away_points'].values[0]
    elif len(latest_home) > 0:
        rank = latest_home['home_rank'].values[0]
        points = latest_home['home_points'].values[0]
    elif len(latest_away) > 0:
        rank = latest_away['away_rank'].values[0]
        points = latest_away['away_points'].values[0]

    return {
        'rank': rank,
        'points': points,
        'win_pct': wins / total,
        'avg_goals_scored': np.mean(goals_scored) if goals_scored else 0,
        'avg_goals_conceded': np.mean(goals_conceded) if goals_conceded else 0,
        'form': np.mean(all_results) / 3 if all_results else 0,
    }


def predict_match(model, df, feature_cols, team_a, team_b, neutral=1):
    """Predict match outcome probabilities between two teams."""
    stats_a = get_team_features(df, team_a)
    stats_b = get_team_features(df, team_b)

    # Build feature vector (team_a as home, team_b as away)
    feature_map = {
        'home_rank': stats_a['rank'],
        'away_rank': stats_b['rank'],
        'rank_diff': stats_b['rank'] - stats_a['rank'],
        'points_diff': stats_a['points'] - stats_b['points'],
        'home_points': stats_a['points'],
        'away_points': stats_b['points'],
        'is_major': 1,
        'is_friendly': 0,
        'neutral': neutral,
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

    # Classes: 0=away win, 1=draw, 2=home win
    return {
        team_a: round(float(proba[2]) * 100, 1),
        'Draw': round(float(proba[1]) * 100, 1),
        team_b: round(float(proba[0]) * 100, 1),
    }


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 7: MONTE CARLO TOURNAMENT SIMULATION
# ─────────────────────────────────────────────────────────────────────────────

# FIFA World Cup 2026 — 48 teams in 12 groups of 4
# Top 2 from each group + 8 best third-place teams = 32 teams advance to knockout
# For simulation purposes, we'll use expected qualified teams and seedings

WC_2026_TEAMS = [
    # Pot 1 (hosts + top ranked)
    "USA", "Mexico", "Canada", "Brazil", "Argentina", "France",
    "England", "Spain", "Germany", "Belgium", "Netherlands", "Portugal",
    # Pot 2
    "Italy", "Croatia", "Uruguay", "Colombia", "Japan", "Korea Republic",
    "Morocco", "Senegal", "Iran", "Australia", "Switzerland", "Denmark",
    # Pot 3
    "Austria", "Sweden", "Serbia", "Poland", "Ukraine", "Turkey",
    "Wales", "Algeria", "Nigeria", "Cameroon", "Ghana", "Ecuador",
    # Pot 4
    "Saudi Arabia", "Qatar", "Tunisia", "Egypt", "Costa Rica", "Peru",
    "Paraguay", "Chile", "Jamaica", "Honduras", "New Zealand", "China PR",
    # Extras to fill 48
    "Czech Republic", "Scotland", "Norway", "Hungary",
]


def simulate_tournament(model, df, feature_cols, teams=None, n_simulations=10000):
    """Monte Carlo simulation of the World Cup knockout stage."""
    print("\n" + "=" * 60)
    print("  PHASE 7: MONTE CARLO TOURNAMENT SIMULATION")
    print(f"  Running {n_simulations:,} simulations...")
    print("=" * 60)

    if teams is None:
        teams = WC_2026_TEAMS[:48]

    # Pre-compute team features
    team_features = {}
    for team in teams:
        team_features[team] = get_team_features(df, team)

    # Track wins
    tournament_wins = {team: 0 for team in teams}
    final_appearances = {team: 0 for team in teams}
    semi_appearances = {team: 0 for team in teams}

    for sim in range(n_simulations):
        if (sim + 1) % 2000 == 0:
            print(f"  → Simulation {sim + 1:,}/{n_simulations:,}...")

        # Shuffle teams and create a bracket of 32 (simulating group stage advancement)
        # Simplification: top 32 teams by ranking advance, with some randomness
        shuffled = list(teams)
        np.random.shuffle(shuffled)
        bracket = shuffled[:32]  # top 32 advance from groups

        # Run knockout rounds
        current_round = bracket
        round_name = "Round of 32"

        while len(current_round) > 1:
            next_round = []
            for i in range(0, len(current_round), 2):
                if i + 1 >= len(current_round):
                    next_round.append(current_round[i])
                    continue

                team_a = current_round[i]
                team_b = current_round[i + 1]

                # Get prediction
                proba = _fast_predict(model, feature_cols, team_features, team_a, team_b)
                # In knockout, no draws: redistribute draw probability
                p_a = proba[2] + proba[1] * 0.5
                p_b = proba[0] + proba[1] * 0.5

                # Normalize
                total = p_a + p_b
                p_a /= total
                p_b /= total

                winner = team_a if np.random.random() < p_a else team_b
                next_round.append(winner)

            # Track semi-finals and finals
            if len(current_round) == 4:
                for t in current_round:
                    semi_appearances[t] += 1
            if len(current_round) == 2:
                for t in current_round:
                    final_appearances[t] += 1

            current_round = next_round

        # Winner
        tournament_wins[current_round[0]] += 1

    # Calculate probabilities
    win_probs = {team: (wins / n_simulations) * 100
                 for team, wins in tournament_wins.items()}
    win_probs = dict(sorted(win_probs.items(), key=lambda x: x[1], reverse=True))

    final_probs = {team: (apps / n_simulations) * 100
                   for team, apps in final_appearances.items()}

    semi_probs = {team: (apps / n_simulations) * 100
                  for team, apps in semi_appearances.items()}

    # Print top 15
    print("\n  ╔══════════════════════════════════════════════════════╗")
    print("  ║         🏆 TOURNAMENT WIN PROBABILITIES             ║")
    print("  ╠══════════════════════════════════════════════════════╣")
    for i, (team, prob) in enumerate(list(win_probs.items())[:15]):
        medal = "🥇" if i == 0 else "🥈" if i == 1 else "🥉" if i == 2 else "  "
        bar = "█" * int(prob * 2) + "░" * max(0, 40 - int(prob * 2))
        print(f"  ║ {medal} {team:20s} {prob:6.2f}% {bar[:30]} ║")
    print("  ╚══════════════════════════════════════════════════════╝")

    # Visualize
    _plot_tournament_probabilities(win_probs)
    _plot_tournament_bracket_viz(win_probs, final_probs, semi_probs)

    return win_probs, final_probs, semi_probs


def _fast_predict(model, feature_cols, team_features, team_a, team_b):
    """Fast prediction using pre-computed features."""
    sa = team_features.get(team_a, {'rank': 100, 'points': 0, 'win_pct': 0.3,
                                     'avg_goals_scored': 1, 'avg_goals_conceded': 1, 'form': 0.3})
    sb = team_features.get(team_b, {'rank': 100, 'points': 0, 'win_pct': 0.3,
                                     'avg_goals_scored': 1, 'avg_goals_conceded': 1, 'form': 0.3})

    feature_map = {
        'home_rank': sa['rank'],
        'away_rank': sb['rank'],
        'rank_diff': sb['rank'] - sa['rank'],
        'points_diff': sa['points'] - sb['points'],
        'home_points': sa['points'],
        'away_points': sb['points'],
        'is_major': 1,
        'is_friendly': 0,
        'neutral': 1,
        'home_win_pct': sa['win_pct'],
        'away_win_pct': sb['win_pct'],
        'home_avg_goals_scored': sa['avg_goals_scored'],
        'away_avg_goals_scored': sb['avg_goals_scored'],
        'home_avg_goals_conceded': sa['avg_goals_conceded'],
        'away_avg_goals_conceded': sb['avg_goals_conceded'],
        'home_form': sa['form'],
        'away_form': sb['form'],
    }

    X = np.array([[feature_map.get(f, 0) for f in feature_cols]])
    return model.predict_proba(X)[0]


def _plot_tournament_probabilities(win_probs):
    """Bar chart of top 20 teams' winning probabilities."""
    top = dict(list(win_probs.items())[:20])

    fig, ax = plt.subplots(figsize=(14, 8))
    teams_list = list(top.keys())[::-1]
    probs = [top[t] for t in teams_list]

    bars = ax.barh(teams_list, probs, height=0.65)
    for i, bar in enumerate(bars):
        bar.set_color(plt.cm.inferno(0.2 + 0.6 * i / len(bars)))
        bar.set_alpha(0.9)
    for i, (team, prob) in enumerate(zip(teams_list, probs)):
        if prob > 0:
            ax.text(prob + 0.3, i, f'{prob:.1f}%', va='center', fontsize=10,
                    color=COLORS['gold'], fontweight='bold')

    ax.set_title('🏆 World Cup 2026 — Winning Probability (Monte Carlo Simulation)',
                 fontsize=16, fontweight='bold', pad=15)
    ax.set_xlabel('Probability (%)', fontsize=12)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='x', alpha=0.2)
    plt.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, 'tournament_probabilities.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  → Saved: tournament_probabilities.png")


def _plot_tournament_bracket_viz(win_probs, final_probs, semi_probs):
    """Visualize tournament stages progression."""
    top_teams = list(win_probs.keys())[:10]

    fig, ax = plt.subplots(figsize=(14, 8))
    x = np.arange(len(top_teams))
    width = 0.25

    semi_vals = [semi_probs.get(t, 0) for t in top_teams]
    final_vals = [final_probs.get(t, 0) for t in top_teams]
    win_vals = [win_probs.get(t, 0) for t in top_teams]

    ax.bar(x - width, semi_vals, width, label='Semi-Finals', color=COLORS['primary'], alpha=0.8)
    ax.bar(x, final_vals, width, label='Finals', color=COLORS['accent'], alpha=0.8)
    ax.bar(x + width, win_vals, width, label='Champion', color=COLORS['gold'], alpha=0.9)

    ax.set_xticks(x)
    ax.set_xticklabels(top_teams, rotation=45, ha='right', fontsize=10)
    ax.set_title('🎯 Tournament Progression Probability — Top 10 Teams',
                 fontsize=16, fontweight='bold', pad=15)
    ax.set_ylabel('Probability (%)', fontsize=12)
    ax.legend(fontsize=11, framealpha=0.5, loc='upper right')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.2)
    plt.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, 'tournament_stages.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print("  → Saved: tournament_stages.png")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def run_pipeline():
    """Run the complete data science pipeline."""
    print("\n" + "═" * 60)
    print("  ⚽ FIFA WORLD CUP 2026 PREDICTION ENGINE")
    print("  ═" * 30)
    print("═" * 60 + "\n")

    # Phase 1 & 2
    df, wc_matches, rankings = load_and_clean_data()

    # Phase 3
    run_eda(df, wc_matches)

    # Phase 4
    df = engineer_features(df)

    # Phase 5
    models, results, feature_cols = train_models(df)

    # Phase 6: Example prediction — pick the best model
    best_key_map = {'Logistic Regression': 'lr', 'Random Forest': 'rf', 'XGBoost': 'xgb'}
    best_name = max(results, key=results.get)
    best_model = models[best_key_map[best_name]]

    print("\n" + "=" * 60)
    print("  PHASE 6: SAMPLE MATCH PREDICTIONS")
    print("=" * 60)
    sample_matches = [
        ("Netherlands", "Morocco"),
        ("Brazil", "Argentina"),
        ("France", "Germany"),
        ("England", "Spain"),
        ("USA", "Mexico"),
    ]
    for team_a, team_b in sample_matches:
        pred = predict_match(best_model, df, feature_cols, team_a, team_b)
        print(f"\n  {team_a} vs {team_b}:")
        for k, v in pred.items():
            print(f"    {k:20s}: {v:.1f}%")

    # Phase 7
    win_probs, final_probs, semi_probs = simulate_tournament(
        best_model, df, feature_cols, n_simulations=10000
    )

    # Save processed data and simulation results for the web app
    df.to_csv(os.path.join(DATA_DIR, 'processed_matches.csv'), index=False)

    sim_results = pd.DataFrame({
        'team': list(win_probs.keys()),
        'win_prob': list(win_probs.values()),
        'final_prob': [final_probs.get(t, 0) for t in win_probs.keys()],
        'semi_prob': [semi_probs.get(t, 0) for t in win_probs.keys()],
    })
    sim_results.to_csv(os.path.join(DATA_DIR, 'simulation_results.csv'), index=False)

    print("\n" + "═" * 60)
    print("  ✅ PIPELINE COMPLETE!")
    print("  → All visualizations saved to app/static/img/")
    print("  → Model saved to src/models/best_model.pkl")
    print("  → Processed data saved to data/processed_matches.csv")
    print("  → Simulation results saved to data/simulation_results.csv")
    print("═" * 60 + "\n")

    return df, models, results, feature_cols, win_probs


if __name__ == "__main__":
    run_pipeline()

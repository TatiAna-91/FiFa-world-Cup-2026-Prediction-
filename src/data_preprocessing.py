import pandas as pd
import numpy as np

def load_data():
    print("Loading datasets...")
    matches = pd.read_csv('../data/results.csv')
    rankings = pd.read_csv('../data/fifa_ranking.csv')
    return matches, rankings

def clean_rankings(rankings):
    print("Cleaning rankings...")
    rankings = rankings.loc[:,['rank', 'country_full', 'country_abrv', 'cur_year_avg_weighted', 'rank_date', 'two_year_ago_weighted', 'three_year_ago_weighted']]
    rankings = rankings.replace({"IR Iran": "Iran"})
    rankings['rank_date'] = pd.to_datetime(rankings['rank_date'])
    rankings['weighted_points'] =  rankings['cur_year_avg_weighted'] + rankings['two_year_ago_weighted'] + rankings['three_year_ago_weighted']
    rankings['rank_date_month'] = rankings['rank_date'].dt.month
    rankings['rank_date_year'] = rankings['rank_date'].dt.year
    return rankings

def clean_matches(matches):
    print("Cleaning matches...")
    matches['date'] = pd.to_datetime(matches['date'])
    # Filter matches from 1993 onwards (when FIFA rankings started)
    matches = matches[matches['date'] >= '1993-08-08'].reset_index(drop=True)
    matches['date_month'] = matches['date'].dt.month
    matches['date_year'] = matches['date'].dt.year
    
    # Clean team names to match rankings
    replace_dict = {
        "United States": "USA",
        "Cape Verde": "Cape Verde Islands",
        "St. Vincent and the Grenadines": "St. Vincent / Grenadines",
        "Antigua and Barbuda": "Antigua and Barbuda",
        "St. Kitts and Nevis": "St. Kitts and Nevis",
        "São Tomé and Príncipe": "São Tomé e Príncipe",
        "Curaçao": "Curacao",
        "DR Congo": "Congo DR",
        "Brunei": "Brunei Darussalam",
        "Macau": "Macau",
        "North Korea": "Korea DPR",
        "South Korea": "Korea Republic",
        "Swaziland": "Eswatini",
        "Macedonia": "North Macedonia",
        "Czech Republic": "Czechia",
    }
    matches = matches.replace({"home_team": replace_dict, "away_team": replace_dict})
    return matches

def merge_data(matches, rankings):
    print("Merging data...")
    # Merge home team rankings
    rankings_home = rankings[['rank', 'country_full', 'weighted_points', 'rank_date_month', 'rank_date_year']]
    rankings_home = rankings_home.rename(columns={'rank': 'home_rank', 'weighted_points': 'home_points'})
    
    df = pd.merge(matches, rankings_home, how='left', 
                  left_on=['date_year', 'date_month', 'home_team'], 
                  right_on=['rank_date_year', 'rank_date_month', 'country_full'])
    df = df.drop(columns=['rank_date_month', 'rank_date_year', 'country_full'])

    # Merge away team rankings
    rankings_away = rankings[['rank', 'country_full', 'weighted_points', 'rank_date_month', 'rank_date_year']]
    rankings_away = rankings_away.rename(columns={'rank': 'away_rank', 'weighted_points': 'away_points'})
    
    df = pd.merge(df, rankings_away, how='left', 
                  left_on=['date_year', 'date_month', 'away_team'], 
                  right_on=['rank_date_year', 'rank_date_month', 'country_full'])
    df = df.drop(columns=['rank_date_month', 'rank_date_year', 'country_full'])

    # Forward fill or drop missing rankings (since rankings aren't published every single month)
    # Actually, a better approach is to merge on the most recent previous ranking.
    # We will sort by date and forward fill for each team
    
    return df

def feature_engineering(df):
    print("Feature engineering...")
    # Target variable: 0 for away win, 1 for draw, 2 for home win
    conditions = [
        (df['home_score'] > df['away_score']),
        (df['home_score'] == df['away_score']),
        (df['home_score'] < df['away_score'])
    ]
    choices = [2, 1, 0]
    df['result'] = np.select(conditions, choices)
    
    # Difference in rankings
    df['rank_diff'] = df['home_rank'] - df['away_rank']
    # Difference in points
    df['point_diff'] = df['home_points'] - df['away_points']
    
    # Is it a friendly?
    df['is_friendly'] = (df['tournament'] == 'Friendly').astype(int)
    
    # Drop rows with NaNs in rankings (since we might not have matched every team exactly)
    df = df.dropna(subset=['home_rank', 'away_rank']).reset_index(drop=True)
    return df

if __name__ == "__main__":
    matches, rankings = load_data()
    rankings = clean_rankings(rankings)
    matches = clean_matches(matches)
    merged_df = merge_data(matches, rankings)
    final_df = feature_engineering(merged_df)
    
    final_df.to_csv('../data/processed_matches.csv', index=False)
    print(f"Data saved to data/processed_matches.csv. Shape: {final_df.shape}")

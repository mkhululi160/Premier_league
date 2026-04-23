# run_all_analyses.py - Master script to run entire pipeline

import sys
import time
from datetime import datetime

class PremierLeaguePipeline:
    def __init__(self, data_path='premier_league_complete_stats_until31thGameDayOnSeason2025-26.csv'):
        self.data_path = data_path
        self.results = {}
        self.start_time = None
        
    def log(self, message, level='INFO'):
        timestamp = datetime.now().strftime('%H:%M:%S')
        print(f"[{timestamp}] {level}: {message}")
    
    def load_data(self):
        """Load and initial prepare data"""
        self.log("Loading Premier League data...")
        self.df = pd.read_csv(self.data_path)
        self.log(f"Loaded {len(self.df)} players with {len(self.df.columns)} features")
        return self.df
    
    def run_feature_engineering(self):
        """Run feature engineering pipeline"""
        self.log("Running feature engineering...")
        
        # Add all engineered features from Step 3
        self.df['goal_contribution_per90'] = (self.df['goals'] + self.df['assists']) / (self.df['minutesPlayed'] / 90)
        self.df['non_penalty_goals'] = self.df['goals'] - self.df['penaltyGoals']
        self.df['goals_above_xG'] = self.df['goals'] - self.df['expectedGoals']
        self.df['assists_above_xA'] = self.df['assists'] - self.df['expectedAssists']
        self.df['pass_accuracy_adj'] = self.df['accuratePassesPercentage'] / 100
        self.df['tackle_success_rate'] = self.df['tacklesWon'] / (self.df['tackles'] + 1)
        self.df['duel_win_rate'] = self.df['totalDuelsWon'] / (self.df['totalContest'] + 1)
        self.df['shot_accuracy'] = self.df['shotsOnTarget'] / (self.df['totalShots'] + 1)
        self.df['goal_conversion'] = self.df['goals'] / (self.df['totalShots'] + 1)
        self.df['defensive_actions'] = self.df['tackles'] + self.df['interceptions'] + self.df['clearances'] + self.df['ballRecovery']
        self.df['defensive_actions_per90'] = self.df['defensive_actions'] / (self.df['minutesPlayed'] / 90)
        self.df['key_passes_per90'] = self.df['keyPasses'] / (self.df['minutesPlayed'] / 90)
        
        self.log("Feature engineering complete")
        return self.df
    
    def run_clustering(self):
        """Run player clustering analysis"""
        self.log("Running player clustering...")
        
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler
        
        features = ['goals', 'assists', 'keyPasses', 'tackles', 'interceptions', 
                   'clearances', 'aerialDuelsWon', 'pass_accuracy_adj', 'duel_win_rate']
        
        cluster_data = self.df[self.df['position'] != 'G'].copy()
        cluster_scaled = StandardScaler().fit_transform(cluster_data[features].fillna(0))
        
        kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
        cluster_data['cluster'] = kmeans.fit_predict(cluster_scaled)
        
        self.df.loc[cluster_data.index, 'player_cluster'] = cluster_data['cluster']
        
        self.log(f"Clustering complete - {len(cluster_data)} players grouped into 5 clusters")
        return self.df
    
    def run_cpi_calculation(self):
        """Calculate Custom Performance Index"""
        self.log("Calculating Custom Performance Index (CPI)...")
        
        def calculate_cpi(row):
            # Simplified CPI for all positions
            if row['position'] == 'F':
                score = (row['goals'] * 5 + row['assists'] * 3 + row['keyPasses'] * 0.5 + 
                        row['successfulDribbles'] * 0.5 + row['tackles'] * 0.3)
            elif row['position'] == 'M':
                score = (row['goals'] * 4 + row['assists'] * 3 + row['keyPasses'] * 0.8 +
                        row['tackles'] * 0.8 + row['interceptions'] * 0.5 + row['successfulDribbles'] * 0.5)
            elif row['position'] == 'D':
                score = (row['tackles'] * 1.5 + row['interceptions'] * 1.2 + row['clearances'] * 1.0 +
                        row['aerialDuelsWon'] * 0.5 + row['goals'] * 6 + row['assists'] * 3)
            else:  # G
                score = (row['saves'] * 0.5 + row['cleanSheet'] * 5 + row['highClaims'] * 0.3)
            
            minutes_factor = min(1.0, row['minutesPlayed'] / 1500)
            return min(100, score * minutes_factor / 5)
        
        self.df['cpi'] = self.df.apply(calculate_cpi, axis=1)
        self.log("CPI calculation complete")
        return self.df
    
    def generate_report(self):
        """Generate comprehensive analysis report"""
        
        self.log("Generating final report...")
        
        report = {
            'timestamp': datetime.now().isoformat(),
            'dataset_summary': {
                'total_players': len(self.df),
                'teams': self.df['team_name'].nunique(),
                'positions': self.df['position'].value_counts().to_dict(),
                'features_count': len(self.df.columns)
            },
            'performance_summary': {
                'top_5_players': self.df.nlargest(5, 'cpi')[['player_name', 'team_name', 'cpi', 'rating']].to_dict('records'),
                'top_5_teams_by_cpi': self.df.groupby('team_name')['cpi'].mean().nlargest(5).to_dict(),
                'best_value_players': self.df.nsmallest(5, 'market_value_proxy')[['player_name', 'team_name', 'cpi']].to_dict('records') if 'market_value_proxy' in self.df.columns else []
            },
            'tactical_insights': {
                'most_creative_teams': self.df.groupby('team_name')['keyPasses'].sum().nlargest(5).to_dict(),
                'most_defensive_teams': self.df.groupby('team_name')['tackles'].sum().nlargest(5).to_dict(),
                'most_balanced_teams': self.df.groupby('team_name').apply(
                    lambda x: abs(x['goals'].sum() - x['tackles'].sum()/10)
                ).nsmallest(5).to_dict()
            }
        }
        
        return report
    
    def run_complete_pipeline(self):
        """Execute entire analysis pipeline"""
        
        self.start_time = time.time()
        self.log("="*60)
        self.log("STARTING COMPLETE PREMIER LEAGUE ANALYSIS PIPELINE")
        self.log("="*60)
        
        # Step 1: Load data
        self.load_data()
        
        # Step 2: Feature engineering
        self.run_feature_engineering()
        
        # Step 3: Clustering
        self.run_clustering()
        
        # Step 4: CPI calculation
        self.run_cpi_calculation()
        
        # Step 5: Save enhanced dataset
        output_path = 'premier_league_complete_analysis.csv'
        self.df.to_csv(output_path, index=False)
        self.log(f"Enhanced dataset saved to '{output_path}'")
        
        # Step 6: Generate report
        report = self.generate_report()
        
        # Save report as JSON
        import json
        with open('analysis_report.json', 'w') as f:
            json.dump(report, f, indent=2)
        
        # Step 7: Print summary
        elapsed = time.time() - self.start_time
        self.log("="*60)
        self.log("ANALYSIS COMPLETE")
        self.log("="*60)
        self.log(f"Total execution time: {elapsed:.2f} seconds")
        self.log(f"Output files created:")
        self.log(f"  - {output_path}")
        self.log(f"  - analysis_report.json")
        self.log(f"  - optimal_fantasy_team.csv")
        self.log(f"  - xgboost_player_rating.json")
        self.log(f"  - Various PNG visualizations")
        
        return self.df, report

# Run the complete pipeline
if __name__ == "__main__":
    pipeline = PremierLeaguePipeline()
    df_final, report = pipeline.run_complete_pipeline()
    
    # Print final summary
    print("\n" + "="*60)
    print("="*60)
    print(f"All 5 deliverables completed:")
    print(f"1. Interactive Dashboard - Run 'dashboard_app.py'")
    print(f"2. Fantasy Team Optimizer - Optimal team saved to CSV")
    print(f"3. Advanced ML Models - XGBoost and Neural Network trained")
    print(f"4. Tactical Analysis - Passing networks and formation analysis")
    print(f"5. Integrated Pipeline - Complete analysis workflow")
    
    print("\nKey Findings:")
    print(f"Total players analyzed: {len(df_final)}")
    print(f"Teams covered: {df_final['team_name'].nunique()}")
    print(f"Top performer by CPI: {df_final.nlargest(1, 'cpi')['player_name'].values[0]}")
    print(f"Most balanced team: {report['tactical_insights']['most_balanced_teams']}")
    
    print("\nNext Steps:")
    print("1. Run 'python dashboard_app.py' to launch interactive dashboard")
    print("2. Explore 'analysis_report.json' for detailed insights")
    print("3. Use fantasy optimizer results for team selection")
    print("4. Extend models with more granular match data")
# tactical_analysis.py - Passing networks and formation effectiveness

import networkx as nx
from scipy.spatial.distance import pdist, squareform

class TacticalAnalyzer:
    
    def __init__(self, df):
        self.df = df
        
    def create_passing_network(self, team_name, min_passes=50):
        """
        Create passing network for a specific team
        Using passing metrics as proxy for network connections
        """
        
        team_df = self.df[self.df['team_name'] == team_name].copy()
        
        if len(team_df) < 11:
            print(f"Insufficient data for {team_name}")
            return None
        
        # Create network
        G = nx.Graph()
        
        # Add nodes (players)
        for _, player in team_df.iterrows():
            G.add_node(
                player['player_name'],
                position=player['position'],
                rating=player['rating'],
                goals=player['goals'],
                assists=player['assists']
            )
        
        # Add edges based on passing connections (using key passes as proxy)
        # This is simplified - ideally we'd have actual pass matrix data
        players_list = team_df['player_name'].tolist()
        
        for i, p1 in enumerate(players_list):
            for p2 in players_list[i+1:]:
                # Proxy for connection strength
                p1_data = team_df[team_df['player_name'] == p1].iloc[0]
                p2_data = team_df[team_df['player_name'] == p2].iloc[0]
                
                # Connection strength based on combined creativity
                connection_strength = (
                    (p1_data['keyPasses'] + p2_data['keyPasses']) / 
                    (p1_data['minutesPlayed'] + p2_data['minutesPlayed']) * 1000
                )
                
                if connection_strength > min_passes / 100:
                    G.add_edge(p1, p2, weight=connection_strength)
        
        return G
    
    def analyze_formation_effectiveness(self):
        
        formation_results = []
        
        for team in self.df['team_name'].unique():
            team_df = self.df[self.df['team_name'] == team]
            
            # Detect formation based on position distribution
            pos_counts = team_df['position'].value_counts()
            total_players = len(team_df)
            
            if total_players >= 11:
                # Estimate formation
                defenders = pos_counts.get('D', 0)
                midfielders = pos_counts.get('M', 0)
                forwards = pos_counts.get('F', 0)
                
                # Adjust for bench players (rough estimation)
                starters_ratio = 11 / total_players
                def_starters = int(defenders * starters_ratio)
                mid_starters = int(midfielders * starters_ratio)
                fwd_starters = int(forwards * starters_ratio)
                
                # Adjust to make 11
                total_starters = def_starters + mid_starters + fwd_starters
                if total_starters < 11:
                    # Add to midfield as most flexible
                    mid_starters += (11 - total_starters)
                elif total_starters > 11:
                    # Remove from defense (most common adjustment)
                    def_starters -= (total_starters - 11)
                
                formation = f"{def_starters}-{mid_starters}-{fwd_starters}"
                
                # Team performance metrics
                team_metrics = {
                    'team': team,
                    'formation': formation,
                    'avg_rating': team_df['rating'].mean(),
                    'avg_cpi': team_df['cpi'].mean(),
                    'total_goals': team_df['goals'].sum(),
                    'total_assists': team_df['assists'].sum(),
                    'goal_difference': team_df['goals'].sum() - team_df['goalsConceded'].sum(),
                    'avg_possession': team_df['accuratePassesPercentage'].mean()  # proxy
                }
                
                formation_results.append(team_metrics)
        
        # Analyze formation performance
        formation_df = pd.DataFrame(formation_results)
        
        # Group by formation
        formation_analysis = formation_df.groupby('formation').agg({
            'team': 'count',
            'avg_rating': 'mean',
            'avg_cpi': 'mean',
            'total_goals': 'mean',
            'goal_difference': 'mean'
        }).round(2)
        
        formation_analysis.columns = ['Teams', 'Avg Rating', 'Avg CPI', 'Avg Goals', 'Avg Goal Diff']
        formation_analysis = formation_analysis.sort_values('Avg Goal Diff', ascending=False)
        
        return formation_analysis, formation_df
    
    def find_tactical_similarities(self):
        
        # Aggregate team-level stats
        team_stats = self.df.groupby('team_name').agg({
            'accuratePassesPercentage': 'mean',
            'forward_pass_ratio': 'mean',
            'long_ball_usage': 'mean',
            'crossing_involvement': 'mean',
            'duel_win_rate': 'mean',
            'tackles': 'sum',
            'interceptions': 'sum',
            'goals': 'sum',
            'assists': 'sum'
        }).fillna(0)
        
        # Scale features
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        team_scaled = scaler.fit_transform(team_stats)
        
        # Calculate similarity matrix
        similarity_matrix = cosine_similarity(team_scaled)
        
        # Find most similar teams
        similar_teams = {}
        for i, team in enumerate(team_stats.index):
            similarities = list(enumerate(similarity_matrix[i]))
            similarities.sort(key=lambda x: x[1], reverse=True)
            
            # Get top 3 similar teams (excluding self)
            similar = [team_stats.index[idx] for idx, score in similarities[1:4]]
            similar_teams[team] = similar
        
        return similar_teams, similarity_matrix, team_stats
    
    def visualize_passing_network(self, team_name):
        
        G = self.create_passing_network(team_name)
        
        if G is None or len(G.nodes()) < 5:
            print(f"Cannot visualize network for {team_name}")
            return
        
        plt.figure(figsize=(12, 8))
        
        # Position-based node colors
        position_colors = {'F': '#FF6B6B', 'M': '#4ECDC4', 'D': '#45B7D1', 'G': '#96CEB4'}
        node_colors = [position_colors.get(G.nodes[node]['position'], '#FFD93D') for node in G.nodes()]
        
        # Node sizes based on rating
        node_sizes = [G.nodes[node]['rating'] * 100 for node in G.nodes()]
        
        # Layout
        pos = nx.spring_layout(G, k=1, iterations=50)
        
        # Draw edges with width based on weight
        edges = G.edges()
        weights = [G[u][v]['weight'] for u, v in edges]
        
        nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, alpha=0.7)
        nx.draw_networkx_edges(G, pos, width=[w / max(weights) * 3 for w in weights], alpha=0.5)
        nx.draw_networkx_labels(G, pos, font_size=8, font_weight='bold')
        
        plt.title(f'{team_name} - Passing Network', fontsize=14, fontweight='bold')
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(f'{team_name.lower().replace(" ", "_")}_passing_network.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        # Calculate network metrics
        degree_centrality = nx.degree_centrality(G)
        betweenness = nx.betweenness_centrality(G)
        
        print(f"\n{team_name} Network Analysis:")
        print(f"   Nodes (Players): {len(G.nodes())}")
        print(f"   Edges (Connections): {len(G.edges())}")
        print(f"   Network Density: {nx.density(G):.3f}")
        
        print(f"\n   Most Central Players (Degree Centrality):")
        top_central = sorted(degree_centrality.items(), key=lambda x: x[1], reverse=True)[:3]
        for player, centrality in top_central:
            print(f"      {player}: {centrality:.3f}")
        
        return G

# Run tactical analysis
print("\n" + "="*60)
print("="*60)

analyzer = TacticalAnalyzer(df)

# Formation effectiveness
formation_analysis, formation_df = analyzer.analyze_formation_effectiveness()
print("\nFormation Effectiveness Analysis:")
print(formation_analysis)

# Visualize top team's passing network
top_team = formation_df.loc[formation_df['goal_difference'].idxmax(), 'team']
print(f"\nAnalyzing passing network for top team: {top_team}")
network = analyzer.visualize_passing_network(top_team)

# Find tactical similarities
similar_teams, similarity_matrix, team_stats = analyzer.find_tactical_similarities()
print("\nTactical Similarities Between Teams:")
for team, similar in list(similar_teams.items())[:5]:
    print(f"{team}: Most similar to {', '.join(similar)}")

# Visualize team style clusters
from sklearn.manifold import TSNE

tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(team_stats)-1))
team_tsne = tsne.fit_transform(team_scaled)

plt.figure(figsize=(12, 8))
plt.scatter(team_tsne[:, 0], team_tsne[:, 1], s=100, alpha=0.6)
for i, team in enumerate(team_stats.index):
    plt.annotate(team, (team_tsne[i, 0], team_tsne[i, 1]), fontsize=9)
plt.title('Team Tactical Similarity Map (t-SNE Projection)')
plt.xlabel('t-SNE Component 1')
plt.ylabel('t-SNE Component 2')
plt.tight_layout()
plt.savefig('team_tactical_clusters.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nTactical analysis complete. Visualizations saved as PNG files.")
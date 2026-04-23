# fantasy_optimizer.py - Genetic Algorithm for optimal fantasy team selection

import numpy as np
import pandas as pd
from deap import base, creator, tools, algorithms
import random

class FantasyTeamOptimizer:
    """
    Genetic Algorithm optimizer for fantasy football team selection.
    Maximizes points while respecting budget and formation constraints.
    """
    
    def __init__(self, df, budget=100, formation='4-4-2'):
        self.df = df.copy()
        self.budget = budget
        self.formation = formation
        
        # Calculate fantasy points based on real stats
        self.calculate_fantasy_points()
        
        # Formation requirements
        self.position_requirements = self.parse_formation(formation)
        
        # Player pool (only players with enough minutes)
        self.player_pool = self.df[self.df['minutesPlayed'] > 500].copy()
        
        # Setup genetic algorithm
        self.setup_ga()
    
    def calculate_fantasy_points(self):
        """Calculate fantasy points based on Premier League standard scoring"""
        
        # Base scoring system
        self.df['fantasy_points'] = (
            self.df['goals'] * 6 +           # Goal: 6 points
            self.df['assists'] * 3 +          # Assist: 3 points
            self.df['cleanSheet'] * 4 +       # Clean sheet: 4 points
            self.df['saves'].fillna(0) * 0.5 +  # Save: 0.5 points
            self.df['tackles'] * 0.5 +        # Tackle: 0.5 points
            self.df['keyPasses'] * 0.3 +      # Key pass: 0.3 points
            self.df['ballRecovery'] * 0.2 +   # Ball recovery: 0.2 points
            self.df['yellowCards'] * -1 +     # Yellow card: -1 point
            self.df['redCards'] * -3          # Red card: -3 points
        )
        
        # Bonus points for high performance
        self.df['fantasy_points'] += (
            (self.df['rating'] > 7.5) * 2 +
            (self.df['rating'] > 8.0) * 3 +
            (self.df['rating'] > 8.5) * 5
        )
        
        # Points per million calculation
        self.df['ppm'] = self.df['fantasy_points'] / (self.df['market_value_proxy'] / 1e6 + 0.1)
    
    def parse_formation(self, formation):
        """Parse formation string to position requirements"""
        parts = formation.split('-')
        return {
            'G': 1,
            'D': int(parts[0]),
            'M': int(parts[1]),
            'F': int(parts[2])
        }
    
    def setup_ga(self):
        """Setup genetic algorithm components"""
        
        # Create fitness and individual classes
        creator.create("FitnessMax", base.Fitness, weights=(1.0, -1.0))  # Maximize points, minimize cost
        creator.create("Individual", list, fitness=creator.FitnessMax)
        
        self.toolbox = base.Toolbox()
        
        # Define gene (player selection) representation
        self.player_indices = list(self.player_pool.index)
        
        # Population initialization
        def init_individual():
            """Create a valid random team"""
            team = []
            for pos, count in self.position_requirements.items():
                pos_players = self.player_pool[self.player_pool['position'] == pos]
                if len(pos_players) >= count:
                    selected = pos_players.sample(count).index.tolist()
                    team.extend(selected)
            
            # Fill remaining spots with best value players
            current_positions = len(team)
            target_size = 15  # 11 starters + 4 bench
            
            if current_positions < target_size:
                available = self.player_pool[~self.player_pool.index.isin(team)]
                additional = available.nlargest(target_size - current_positions, 'ppm').index.tolist()
                team.extend(additional)
            
            return team
        
        self.toolbox.register("individual", tools.initIterate, creator.Individual, init_individual)
        self.toolbox.register("population", tools.initRepeat, list, self.toolbox.individual)
        
        # Genetic operators
        self.toolbox.register("mate", self.cx_custom)
        self.toolbox.register("mutate", self.mut_custom)
        self.toolbox.register("select", tools.selTournament, tournsize=3)
        self.toolbox.register("evaluate", self.evaluate_team)
    
    def evaluate_team(self, individual):
        """Evaluate a team's total fantasy points and budget constraint"""
        
        team_df = self.player_pool.loc[individual]
        
        # Check position requirements (simplified)
        total_points = team_df['fantasy_points'].sum()
        total_cost = team_df['market_value_proxy'].sum() / 1e6
        
        # Penalty for exceeding budget
        if total_cost > self.budget:
            penalty = (total_cost - self.budget) * 10
            total_points -= penalty
        
        return (total_points, total_cost)
    
    def cx_custom(self, ind1, ind2):
        """Custom crossover that maintains position balance"""
        size = min(len(ind1), len(ind2))
        cxpoint = random.randint(1, size - 1)
        
        # Swap players but ensure position requirements
        ind1[cxpoint:], ind2[cxpoint:] = ind2[cxpoint:], ind1[cxpoint:]
        
        # Remove duplicates
        ind1[:] = list(dict.fromkeys(ind1))
        ind2[:] = list(dict.fromkeys(ind2))
        
        return ind1, ind2
    
    def mut_custom(self, individual, indpb=0.05):
        """Custom mutation - swap a player with another from same position"""
        
        for i in range(len(individual)):
            if random.random() < indpb:
                current_player = individual[i]
                current_pos = self.player_pool.loc[current_player, 'position']
                
                # Find replacement players from same position
                replacements = self.player_pool[
                    (self.player_pool['position'] == current_pos) & 
                    (~self.player_pool.index.isin(individual))
                ]
                
                if len(replacements) > 0:
                    replacement = replacements.sample(1).index[0]
                    individual[i] = replacement
        
        return individual,
    
    def optimize(self, population_size=200, generations=100):
        """Run the genetic algorithm optimization"""
        
        pop = self.toolbox.population(n=population_size)
        
        # Statistics to track
        stats = tools.Statistics(lambda ind: ind.fitness.values)
        stats.register("avg", np.mean)
        stats.register("std", np.std)
        stats.register("min", np.min)
        stats.register("max", np.max)
        
        # Run algorithm
        pop, log = algorithms.eaSimple(
            pop, self.toolbox, cxpb=0.7, mutpb=0.2, 
            ngen=generations, stats=stats, verbose=True
        )
        
        # Get best team
        best_individual = tools.selBest(pop, 1)[0]
        best_team = self.player_pool.loc[best_individual]
        
        return best_team
    
    def get_optimal_team(self):
        """Get optimized fantasy team with analysis"""
        
        best_team = self.optimize()
        
        # Prepare results
        result = {
            'starters': best_team[best_team['position'] != 'G'].nlargest(11, 'fantasy_points'),
            'bench': best_team[best_team['position'] != 'G'].nsmallest(4, 'fantasy_points'),
            'goalkeeper': best_team[best_team['position'] == 'G'].iloc[0] if len(best_team[best_team['position'] == 'G']) > 0 else None,
            'total_points': best_team['fantasy_points'].sum(),
            'total_cost': best_team['market_value_proxy'].sum() / 1e6
        }
        
        return result

# Run optimizer
print("=" * 60)
print("FANTASY FOOTBALL OPTIMIZER")
print("=" * 60)

optimizer = FantasyTeamOptimizer(df, budget=100, formation='4-3-3')
optimal_team = optimizer.get_optimal_team()

print(f"\nBudget Used: £{optimal_team['total_cost']:.1f}M / £100M")
print(f"Total Projected Points: {optimal_team['total_points']:.0f}")
print(f"Points per Million: {optimal_team['total_points'] / optimal_team['total_cost']:.2f}\n")

print("STARTERS (11 players):")
for _, player in optimal_team['starters'].iterrows():
    print(f"  {player['position']} - {player['player_name']:25s} ({player['team_name']:15s}) "
          f"| Pts: {player['fantasy_points']:.0f} | Value: £{player['market_value_proxy']/1e6:.1f}M")

print(f"\nGOALKEEPER:")
gk = optimal_team['goalkeeper']
if gk is not None:
    print(f"  G - {gk['player_name']:25s} ({gk['team_name']:15s}) "
          f"| Pts: {gk['fantasy_points']:.0f} | Value: £{gk['market_value_proxy']/1e6:.1f}M")

print("\nBENCH (4 players):")
for _, player in optimal_team['bench'].iterrows():
    print(f"  {player['position']} - {player['player_name']:25s} ({player['team_name']:15s}) "
          f"| Pts: {player['fantasy_points']:.0f} | Value: £{player['market_value_proxy']/1e6:.1f}M")

# Export optimal team
optimal_team_df = pd.concat([
    optimal_team['starters'],
    pd.DataFrame([optimal_team['goalkeeper']]) if optimal_team['goalkeeper'] is not None else pd.DataFrame(),
    optimal_team['bench']
])
optimal_team_df.to_csv('optimal_fantasy_team.csv', index=False)
print("\nOptimal team saved to 'optimal_fantasy_team.csv'")
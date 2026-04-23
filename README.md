# 🏆 Premier League 2025-26 Analytics Suite

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Dash](https://img.shields.io/badge/Dash-2.14.0-green.svg)](https://dash.plotly.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style](https://img.shields.io/badge/code%20style-black-black.svg)](https://github.com/psf/black)

A comprehensive data science and analytics platform for Premier League football statistics, featuring machine learning models, player performance prediction, fantasy football optimization, and interactive visualizations.

## 📊 Project Overview

This project analyzes player performance data from the Premier League 2025-26 season (through Game Day 31) using advanced data science techniques. It provides actionable insights for coaches, analysts, fantasy football players, and football enthusiasts.

### Key Features

- **📈 Interactive Dashboard** - Real-time visualization of player and team statistics
- **🤖 Machine Learning Models** - XGBoost and Neural Network for performance prediction
- **⭐ Custom Performance Index (CPI)** - Position-aware player evaluation metric
- **🎯 Fantasy Football Optimizer** - Genetic algorithm for optimal team selection
- **🎨 Tactical Analysis** - Passing networks, formation effectiveness, team similarity
- **💰 Market Value Prediction** - Estimated player valuations based on performance
- **🔄 Player Similarity Search** - Find similar playing styles across the league

## 🚀 Quick Start

### Prerequisites

```bash
Python 3.11 or higher
pip package manager
Git (optional)

# Clone the repository
git clone https://github.com/yourusername/premier-league-analytics.git
cd premier-league-analytics

# Install dependencies
pip install -r requirements.txt

# Run the complete analysis pipeline
python run_all_analyses.py

# Launch the interactive dashboard
python dashboard_app.py

premier-league-analytics/
│
├── data/
│   └── premier_league_stats.csv          # Input dataset
│
├── notebooks/
│   ├── 01_EDA.ipynb                      # Exploratory analysis
│   ├── 02_Feature_Engineering.ipynb      # Feature creation
│   └── 03_Modeling.ipynb                 # Model development
│
├── src/
│   ├── dashboard_app.py                  # Dash application
│   ├── fantasy_optimizer.py              # GA optimizer
│   ├── advanced_models.py                # ML models
│   ├── tactical_analysis.py              # Tactical insights
│   └── run_all_analyses.py               # Pipeline orchestrator
│
├── outputs/
│   ├── premier_league_enhanced_analysis.csv  # Processed data
│   ├── optimal_fantasy_team.csv          # Fantasy recommendations
│   ├── analysis_report.json              # JSON report
│   ├── xgboost_player_rating.json        # Trained model
│   └── *.png                             # Visualizations
│
├── requirements.txt                      # Dependencies
├── Dockerfile                           # Container config
├── Procfile                             # Deployment config
├── deploy.py                            # Deployment helper
└── README.md                           # This file


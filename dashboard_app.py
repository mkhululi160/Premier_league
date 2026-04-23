# dashboard_app.py - Complete interactive dashboard for Premier League analysis

import dash
from dash import dcc, html, Input, Output, State
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from scipy import stats

# Load the enhanced dataset
df = pd.read_csv('premier_league_enhanced_analysis.csv')

# Prepare data for dashboard
df['value_for_money_category'] = pd.cut(df['value_for_money'], 
                                         bins=[0, 20, 40, 60, 80, 100], 
                                         labels=['Poor', 'Fair', 'Good', 'Very Good', 'Excellent'])

# Team colors for consistent styling
team_colors = {
    'Arsenal': '#EF0107', 'Manchester City': '#6CABDD', 'Liverpool': '#C8102E',
    'Chelsea': '#034694', 'Manchester United': '#DA291C', 'Tottenham Hotspur': '#132257',
    'Newcastle United': '#241F20', 'Aston Villa': '#95BFE5', 'Brighton': '#0057B8',
    'Fulham': '#000000', 'Brentford': '#E30613', 'Crystal Palace': '#1B458F',
    'Everton': '#003399', 'West Ham United': '#7A2E3A', 'Wolverhampton': '#FDB913',
    'Bournemouth': '#DA291C', 'Nottingham Forest': '#E53233', 'Burnley': '#6C1D45',
    'Leeds United': '#FFFFFF', 'Sunderland': '#EB172B'
}

# Initialize Dash app
app = dash.Dash(__name__, title='Premier League Analytics Dashboard')

app.layout = html.Div([
    html.H1('Premier League 2025-26 Analytics Dashboard', 
            style={'textAlign': 'center', 'color': '#1a1a1a', 'padding': '20px'}),
    
    # Filters Row
    html.Div([
        html.Div([
            html.Label('Select Team:', style={'fontWeight': 'bold'}),
            dcc.Dropdown(
                id='team-filter',
                options=[{'label': 'All Teams', 'value': 'All'}] + 
                        [{'label': t, 'value': t} for t in sorted(df['team_name'].unique())],
                value='All',
                clearable=False
            )
        ], style={'width': '30%', 'display': 'inline-block', 'padding': '10px'}),
        
        html.Div([
            html.Label('Select Position:', style={'fontWeight': 'bold'}),
            dcc.Dropdown(
                id='position-filter',
                options=[{'label': 'All Positions', 'value': 'All'}] +
                        [{'label': p, 'value': p} for p in sorted(df['position'].unique())],
                value='All',
                clearable=False
            )
        ], style={'width': '30%', 'display': 'inline-block', 'padding': '10px'}),
        
        html.Div([
            html.Label('Min Minutes Played:', style={'fontWeight': 'bold'}),
            dcc.Slider(
                id='minutes-slider',
                min=0,
                max=2000,
                value=500,
                marks={0: '0', 500: '500', 1000: '1000', 1500: '1500', 2000: '2000+'},
                step=100
            )
        ], style={'width': '35%', 'display': 'inline-block', 'padding': '10px'})
    ], style={'backgroundColor': '#f8f9fa', 'padding': '20px', 'borderRadius': '10px', 'margin': '10px'}),
    
    # KPI Cards Row
    html.Div([
        html.Div(id='kpi-players', className='kpi-card'),
        html.Div(id='kpi-teams', className='kpi-card'),
        html.Div(id='kpi-goals', className='kpi-card'),
        html.Div(id='kpi-value', className='kpi-card')
    ], style={'display': 'flex', 'gap': '20px', 'padding': '20px'}),
    
    # Charts Row 1
    html.Div([
        html.Div([
            dcc.Graph(id='scatter-plot')
        ], style={'width': '50%', 'display': 'inline-block'}),
        
        html.Div([
            dcc.Graph(id='radar-chart')
        ], style={'width': '50%', 'display': 'inline-block'})
    ]),
    
    # Charts Row 2
    html.Div([
        html.Div([
            dcc.Graph(id='top-players-bar')
        ], style={'width': '50%', 'display': 'inline-block'}),
        
        html.Div([
            dcc.Graph(id='team-comparison')
        ], style={'width': '50%', 'display': 'inline-block'})
    ]),
    
    # Player Search and Detail Section
    html.Div([
        html.H3('Player Deep Dive', style={'marginTop': '30px'}),
        html.Div([
            dcc.Dropdown(
                id='player-search',
                options=[{'label': f"{p['player_name']} ({p['team_name']})", 
                         'value': p['player_name']} 
                        for _, p in df.iterrows()],
                placeholder='Search for a player...',
                clearable=True
            )
        ], style={'width': '50%', 'margin': 'auto'}),
        
        html.Div(id='player-detail-card', style={'marginTop': '20px', 'padding': '20px'})
    ]),
    
    # Download Section
    html.Div([
        html.Button('Download Filtered Data', id='download-btn', 
                   style={'backgroundColor': '#4CAF50', 'color': 'white', 
                          'padding': '10px 20px', 'margin': '20px', 'border': 'none', 
                          'borderRadius': '5px', 'cursor': 'pointer'}),
        dcc.Download(id='download-data')
    ], style={'textAlign': 'center'})
], style={'fontFamily': 'Arial, sans-serif', 'maxWidth': '1400px', 'margin': 'auto'})

# Add custom CSS
app.index_string = '''
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            .kpi-card {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 20px;
                border-radius: 10px;
                text-align: center;
                flex: 1;
                box-shadow: 0 4px 6px rgba(0,0,0,0.1);
            }
            .kpi-card h3 { margin: 0; font-size: 14px; opacity: 0.9; }
            .kpi-card .value { font-size: 32px; font-weight: bold; margin: 10px 0; }
            .kpi-card .unit { font-size: 12px; opacity: 0.8; }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
'''

# Callbacks
@app.callback(
    [Output('kpi-players', 'children'),
     Output('kpi-teams', 'children'),
     Output('kpi-goals', 'children'),
     Output('kpi-value', 'children')],
    [Input('team-filter', 'value'),
     Input('position-filter', 'value'),
     Input('minutes-slider', 'value')]
)
def update_kpis(team, position, minutes):
    filtered_df = filter_data(team, position, minutes)
    
    players_count = len(filtered_df)
    teams_count = filtered_df['team_name'].nunique()
    total_goals = filtered_df['goals'].sum()
    total_value = filtered_df['market_value_proxy'].sum() / 1e6
    
    return [
        html.Div([html.H3('Players Analyzed'), html.Div(str(players_count), className='value')]),
        html.Div([html.H3('Teams'), html.Div(str(teams_count), className='value')]),
        html.Div([html.H3('Total Goals'), html.Div(str(int(total_goals)), className='value')]),
        html.Div([html.H3('Market Value'), html.Div(f'£{total_value:.0f}M', className='value')])
    ]

@app.callback(
    Output('scatter-plot', 'figure'),
    [Input('team-filter', 'value'),
     Input('position-filter', 'value'),
     Input('minutes-slider', 'value')]
)
def update_scatter(team, position, minutes):
    filtered_df = filter_data(team, position, minutes)
    
    fig = px.scatter(
        filtered_df, x='cpi', y='rating', 
        color='position', size='market_value_proxy',
        hover_data=['player_name', 'team_name', 'goals', 'assists'],
        title='CPI vs Official Rating',
        labels={'cpi': 'Custom Performance Index (CPI)', 'rating': 'Official Rating'},
        color_discrete_map={'F': '#FF6B6B', 'M': '#4ECDC4', 'D': '#45B7D1', 'G': '#96CEB4'}
    )
    
    fig.add_hline(y=filtered_df['rating'].mean(), line_dash="dash", 
                  annotation_text=f"Avg Rating: {filtered_df['rating'].mean():.2f}")
    fig.add_vline(x=filtered_df['cpi'].mean(), line_dash="dash",
                  annotation_text=f"Avg CPI: {filtered_df['cpi'].mean():.1f}")
    
    fig.update_layout(height=500, template='plotly_white')
    return fig

@app.callback(
    Output('top-players-bar', 'figure'),
    [Input('team-filter', 'value'),
     Input('position-filter', 'value'),
     Input('minutes-slider', 'value')]
)
def update_top_players(team, position, minutes):
    filtered_df = filter_data(team, position, minutes)
    top_players = filtered_df.nlargest(15, 'master_score')
    
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=top_players['master_score'],
        y=top_players['player_name'],
        orientation='h',
        marker_color=top_players['master_score'],
        marker_colorscale='Viridis',
        text=top_players['team_name'],
        textposition='outside',
        hovertemplate='<b>%{y}</b><br>Score: %{x:.1f}<br>Team: %{text}<extra></extra>'
    ))
    
    fig.update_layout(
        title='Top 15 Players by Master Performance Score',
        xaxis_title='Master Score (0-100)',
        yaxis_title='Player',
        height=500,
        template='plotly_white'
    )
    return fig

@app.callback(
    Output('player-detail-card', 'children'),
    [Input('player-search', 'value')]
)
def show_player_details(player_name):
    if not player_name:
        return html.Div("Select a player to see detailed statistics", 
                       style={'textAlign': 'center', 'color': '#666', 'padding': '40px'})
    
    player = df[df['player_name'] == player_name].iloc[0]
    
    # Create radar chart data
    categories = ['CPI', 'Rating', 'Goals/90', 'Assists/90', 
                  'Def Actions/90', 'Pass Accuracy', 'Duel Win Rate']
    
    values = [
        player['cpi'] / 10,
        player['rating'],
        player['goals'] / (player['minutesPlayed'] / 90),
        player['assists'] / (player['minutesPlayed'] / 90),
        player['defensive_actions_per90'],
        player.get('pass_accuracy_adj', 0) * 100,
        player['duel_win_rate'] * 100
    ]
    
    # Normalize values to 0-10 scale
    max_vals = [10, 10, 1, 1, 20, 100, 100]
    normalized = [min(10, v / max_vals[i] * 10) for i, v in enumerate(values)]
    
    fig = go.Figure(data=go.Scatterpolar(
        r=normalized,
        theta=categories,
        fill='toself',
        marker=dict(color=team_colors.get(player['team_name'], '#FF6B6B')),
        name=player['player_name']
    ))
    
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 10])),
        showlegend=True,
        height=400,
        title=f"{player['player_name']} - Performance Profile"
    )
    
    return html.Div([
        html.Div([
            html.H3(f"{player['player_name']} - {player['team_name']} ({player['position']})",
                   style={'color': team_colors.get(player['team_name'], '#333')}),
            html.Hr()
        ], style={'textAlign': 'center'}),
        
        html.Div([
            html.Div([
                html.H4('Key Metrics'),
                html.Table([
                    html.Tr([html.Td('Master Score:'), html.Td(f"{player['master_score']:.1f}/100", style={'fontWeight': 'bold'})]),
                    html.Tr([html.Td('CPI:'), html.Td(f"{player['cpi']:.1f}/100")]),
                    html.Tr([html.Td('Official Rating:'), html.Td(f"{player['rating']:.2f}")]),
                    html.Tr([html.Td('Est. Market Value:'), html.Td(f"£{player['market_value_proxy']/1e6:.1f}M")]),
                    html.Tr([html.Td('Performance Tier:'), html.Td(player['performance_tier'])]),
                ], style={'width': '100%'})
            ], style={'width': '30%', 'display': 'inline-block', 'verticalAlign': 'top'}),
            
            html.Div([
                html.H4('Statistical Profile'),
                html.Table([
                    html.Tr([html.Td('Goals:'), html.Td(str(int(player['goals'])))]),
                    html.Tr([html.Td('Assists:'), html.Td(str(int(player['assists'])))]),
                    html.Tr([html.Td('Key Passes:'), html.Td(str(int(player['keyPasses'])))]),
                    html.Tr([html.Td('Tackles:'), html.Td(str(int(player['tackles'])))]),
                    html.Tr([html.Td('Interceptions:'), html.Td(str(int(player['interceptions'])))]),
                ], style={'width': '100%'})
            ], style={'width': '30%', 'display': 'inline-block', 'verticalAlign': 'top'}),
            
            html.Div([
                dcc.Graph(figure=fig)
            ], style={'width': '35%', 'display': 'inline-block'})
        ])
    ])

def filter_data(team, position, minutes):
    filtered = df[df['minutesPlayed'] >= minutes]
    if team != 'All':
        filtered = filtered[filtered['team_name'] == team]
    if position != 'All':
        filtered = filtered[filtered['position'] == position]
    return filtered

if __name__ == '__main__':
    app.run_server(debug=True, port=8050)
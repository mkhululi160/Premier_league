# advanced_models.py - XGBoost and Neural Network implementations

import xgboost as xgb
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks
from sklearn.model_selection import KFold
from sklearn.preprocessing import RobustScaler

class AdvancedPerformancePredictor:
    
    def __init__(self, df):
        self.df = df.copy()
        self.prepare_features()
        
    def prepare_features(self):
        """Prepare features for modeling"""
        
        # Select advanced features
        self.features = [
            'expectedGoals', 'expectedAssists', 'keyPasses', 'successfulDribbles',
            'totalShots', 'shotsOnTarget', 'tackles', 'interceptions', 'clearances',
            'aerialDuelsWon', 'ballRecovery', 'accuratePassesPercentage',
            'duel_win_rate', 'goal_conversion', 'forward_pass_ratio',
            'defensive_actions_per90', 'bigChancesCreated', 'bigChancesMissed'
        ]
        
        # Filter for players with enough minutes
        self.model_data = self.df[self.df['minutesPlayed'] > 500].copy()
        
        # Target variables
        self.targets = {
            'rating': 'rating',
            'goal_contribution': 'goal_contribution_per90',
            'fantasy_points': 'fantasy_points' if 'fantasy_points' in self.df.columns else None
        }
        
        # Prepare feature matrix
        self.X = self.model_data[self.features].fillna(0)
        
        # Scale features
        self.scaler = RobustScaler()
        self.X_scaled = self.scaler.fit_transform(self.X)
    
    def xgboost_model(self, target='rating', cv_folds=5):
        """XGBoost model with cross-validation"""
        
        print(f"\n{'='*50}")
        print(f"XGBOOST MODEL - Predicting {target}")
        print(f"{'='*50}")
        
        y = self.model_data[target].values
        
        # Setup XGBoost parameters
        params = {
            'n_estimators': 200,
            'max_depth': 6,
            'learning_rate': 0.05,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42,
            'early_stopping_rounds': 20
        }
        
        # Cross-validation
        kf = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
        cv_scores = []
        feature_importance_all = []
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(self.X_scaled)):
            X_train, X_val = self.X_scaled[train_idx], self.X_scaled[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            model = xgb.XGBRegressor(**params)
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False
            )
            
            y_pred = model.predict(X_val)
            r2 = r2_score(y_val, y_pred)
            rmse = np.sqrt(mean_squared_error(y_val, y_pred))
            cv_scores.append({'fold': fold+1, 'R2': r2, 'RMSE': rmse})
            
            # Store feature importance
            feature_importance_all.append(model.feature_importances_)
            
            print(f"Fold {fold+1}: R² = {r2:.4f}, RMSE = {rmse:.3f}")
        
        # Aggregate results
        avg_r2 = np.mean([s['R2'] for s in cv_scores])
        avg_rmse = np.mean([s['RMSE'] for s in cv_scores])
        
        print(f"\nCV Results: Avg R² = {avg_r2:.4f}, Avg RMSE = {avg_rmse:.3f}")
        
        # Final model on all data
        final_model = xgb.XGBRegressor(**params)
        final_model.fit(self.X_scaled, y)
        
        # Feature importance
        importance_df = pd.DataFrame({
            'feature': self.features,
            'importance': final_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print(f"\nTop 5 Most Important Features:")
        for i, row in importance_df.head(5).iterrows():
            print(f"   {row['feature']}: {row['importance']:.4f}")
        
        return final_model, importance_df, cv_scores
    
    def neural_network_model(self, target='rating', epochs=100):
        """Deep Neural Network for performance prediction"""
        
        print(f"\n{'='*50}")
        print(f"NEURAL NETWORK MODEL - Predicting {target}")
        print(f"{'='*50}")
        
        y = self.model_data[target].values
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            self.X_scaled, y, test_size=0.2, random_state=42
        )
        
        # Build model
        model = keras.Sequential([
            layers.Input(shape=(len(self.features),)),
            layers.Dense(128, activation='relu', kernel_regularizer=keras.regularizers.l2(0.01)),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            
            layers.Dense(64, activation='relu', kernel_regularizer=keras.regularizers.l2(0.01)),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.2),
            
            layers.Dense(1, activation='linear')
        ])
        
        # Compile with learning rate scheduling
        initial_learning_rate = 0.001
        lr_schedule = keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate, decay_steps=100, decay_rate=0.96, staircase=True
        )
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=lr_schedule),
            loss='mse',
            metrics=['mae', 'mse']
        )
        
        # Callbacks
        early_stop = callbacks.EarlyStopping(
            monitor='val_loss', patience=20, restore_best_weights=True
        )
        reduce_lr = callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=10, min_lr=0.00001
        )
        
        # Train
        history = model.fit(
            X_train, y_train,
            validation_split=0.2,
            epochs=epochs,
            batch_size=32,
            callbacks=[early_stop, reduce_lr],
            verbose=0
        )
        
        # Evaluate
        y_pred = model.predict(X_test, verbose=0).flatten()
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        
        print(f"\nTest Set Results:")
        print(f"   R² Score: {r2:.4f}")
        print(f"   RMSE: {rmse:.3f}")
        print(f"   MAE: {mae:.3f}")
        
        # Plot training history
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        axes[0].plot(history.history['loss'], label='Training Loss')
        axes[0].plot(history.history['val_loss'], label='Validation Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training History - Loss')
        axes[0].legend()
        
        axes[1].plot(history.history['mae'], label='Training MAE')
        axes[1].plot(history.history['val_mae'], label='Validation MAE')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('MAE')
        axes[1].set_title('Training History - MAE')
        axes[1].legend()
        
        plt.tight_layout()
        plt.savefig('neural_network_training.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        # Predictions vs Actual plot
        plt.figure(figsize=(8, 6))
        plt.scatter(y_test, y_pred, alpha=0.5)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        plt.xlabel('Actual Values')
        plt.ylabel('Predicted Values')
        plt.title(f'Neural Network Predictions vs Actual (R² = {r2:.3f})')
        plt.tight_layout()
        plt.savefig('nn_predictions.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        return model, history, {'r2': r2, 'rmse': rmse, 'mae': mae}

# Run advanced models
print("\n" + "="*60)
print("ADVANCED MACHINE LEARNING MODELS")
print("="*60)

predictor = AdvancedPerformancePredictor(df)

# XGBoost for rating prediction
xgb_model, xgb_importance, xgb_cv = predictor.xgboost_model(target='rating', cv_folds=5)

# Neural Network for rating prediction
nn_model, nn_history, nn_metrics = predictor.neural_network_model(target='rating', epochs=100)

# Compare models
print(f"\n{'='*50}")
print("MODEL COMPARISON")
print(f"{'='*50}")
print(f"{'Model':<20} {'R² Score':<12} {'RMSE':<12}")
print(f"{'-'*40}")
print(f"{'XGBoost':<20} {np.mean([s['R2'] for s in xgb_cv]):<12.4f} {np.mean([s['RMSE'] for s in xgb_cv]):<12.3f}")
print(f"{'Neural Network':<20} {nn_metrics['r2']:<12.4f} {nn_metrics['rmse']:<12.3f}")

# Save XGBoost model
xgb_model.save_model('xgboost_player_rating.json')
print("\nXGBoost model saved to 'xgboost_player_rating.json'")
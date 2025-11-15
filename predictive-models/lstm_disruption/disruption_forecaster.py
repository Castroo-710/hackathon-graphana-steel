"""
LSTM-based Predictive Model for Supply Chain Disruption Forecasting
Forecasts disruptions 2-4 weeks ahead using sequential historical data.
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.preprocessing import StandardScaler
import joblib
import json
from typing import Dict, List, Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DisruptionForecaster:
    """
    LSTM-based model to forecast supply chain disruptions 2-4 weeks ahead.
    
    Uses sequential data:
    - Historical delay patterns
    - Port congestion metrics
    - Weather events
    - Geopolitical risk scores
    """
    
    def __init__(
        self,
        sequence_length: int = 14,  # 2 weeks of daily data
        forecast_horizon: int = 28,  # Forecast up to 4 weeks (28 days)
        lstm_units: List[int] = [128, 64, 32],
        dropout_rate: float = 0.2,
        learning_rate: float = 0.001
    ):
        """
        Initialize the disruption forecaster.
        
        Args:
            sequence_length: Number of historical time steps to use
            forecast_horizon: Days ahead to forecast (14-28 for 2-4 weeks)
            lstm_units: List of LSTM layer units
            dropout_rate: Dropout rate for regularization
            learning_rate: Learning rate for optimizer
        """
        self.sequence_length = sequence_length
        self.forecast_horizon = forecast_horizon
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        
        self.model = None
        self.scaler_features = StandardScaler()
        self.scaler_target = StandardScaler()
        self.feature_names = None
        self.is_fitted = False
        self.history = None
        
    def _build_model(self, n_features: int):
        """Build the LSTM model architecture."""
        inputs = layers.Input(shape=(self.sequence_length, n_features))
        
        x = inputs
        # Stacked LSTM layers
        for i, units in enumerate(self.lstm_units):
            return_sequences = i < len(self.lstm_units) - 1
            x = layers.LSTM(
                units,
                return_sequences=return_sequences,
                dropout=self.dropout_rate,
                recurrent_dropout=self.dropout_rate
            )(x)
            x = layers.BatchNormalization()(x)
        
        # Dense layers for multi-step forecasting
        x = layers.Dense(64, activation='relu')(x)
        x = layers.Dropout(self.dropout_rate)(x)
        x = layers.Dense(32, activation='relu')(x)
        
        # Output layer: forecast for multiple time steps
        outputs = layers.Dense(self.forecast_horizon)(x)
        
        model = keras.Model(inputs=inputs, outputs=outputs)
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='mse',
            metrics=['mae', 'mse']
        )
        
        return model
    
    def _create_sequences(
        self,
        data: np.ndarray,
        target: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sequences for LSTM training.
        
        Args:
            data: Feature data (n_samples, n_features)
            target: Target disruption score (n_samples,)
            
        Returns:
            X: Sequences (n_sequences, sequence_length, n_features)
            y: Forecast targets (n_sequences, forecast_horizon)
        """
        X, y = [], []
        
        for i in range(len(data) - self.sequence_length - self.forecast_horizon + 1):
            X.append(data[i:i + self.sequence_length])
            y.append(target[i + self.sequence_length:i + self.sequence_length + self.forecast_horizon])
        
        return np.array(X), np.array(y)
    
    def fit(
        self,
        df: pd.DataFrame,
        target_col: str = 'disruption_score',
        epochs: int = 50,
        batch_size: int = 32,
        validation_split: float = 0.2,
        verbose: int = 1
    ) -> Dict:
        """
        Train the LSTM forecaster.
        
        Args:
            df: DataFrame with time-series data
            target_col: Column name for disruption score
            epochs: Number of training epochs
            batch_size: Batch size for training
            validation_split: Validation data proportion
            verbose: Verbosity level
            
        Returns:
            Training history and metrics
        """
        logger.info("Preparing data for LSTM training...")
        
        # Store feature names (excluding target and time columns)
        feature_cols = [col for col in df.columns 
                       if col not in [target_col, 'date', 'timestamp']]
        self.feature_names = feature_cols
        
        X = df[feature_cols].values
        y = df[target_col].values
        
        # Scale features and target
        X_scaled = self.scaler_features.fit_transform(X)
        y_scaled = self.scaler_target.fit_transform(y.reshape(-1, 1)).flatten()
        
        # Create sequences
        X_seq, y_seq = self._create_sequences(X_scaled, y_scaled)
        
        logger.info(f"Created {len(X_seq)} sequences")
        logger.info(f"Input shape: {X_seq.shape}")
        logger.info(f"Output shape: {y_seq.shape}")
        
        # Build model
        self.model = self._build_model(n_features=len(feature_cols))
        
        logger.info(f"Model architecture:\n{self.model.summary()}")
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6
            )
        ]
        
        # Train
        logger.info("Training LSTM model...")
        self.history = self.model.fit(
            X_seq, y_seq,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=verbose
        )
        
        self.is_fitted = True
        
        # Calculate metrics
        y_pred = self.model.predict(X_seq)
        mse = np.mean((y_seq - y_pred) ** 2)
        mae = np.mean(np.abs(y_seq - y_pred))
        
        results = {
            'final_train_loss': self.history.history['loss'][-1],
            'final_val_loss': self.history.history['val_loss'][-1],
            'mse': float(mse),
            'mae': float(mae),
            'n_sequences': len(X_seq),
            'n_features': len(feature_cols)
        }
        
        logger.info(f"Training complete - MSE: {mse:.4f}, MAE: {mae:.4f}")
        
        return results
    
    def predict(
        self,
        df: pd.DataFrame,
        return_confidence: bool = True
    ) -> Dict:
        """
        Forecast disruptions for the next 2-4 weeks.
        
        Args:
            df: DataFrame with recent time-series data
            return_confidence: Whether to return confidence intervals
            
        Returns:
            Dictionary with forecasts and metadata
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        # Prepare input data
        X = df[self.feature_names].values
        X_scaled = self.scaler_features.transform(X)
        
        # Take the last sequence_length time steps
        if len(X_scaled) < self.sequence_length:
            raise ValueError(
                f"Need at least {self.sequence_length} time steps for prediction"
            )
        
        X_input = X_scaled[-self.sequence_length:].reshape(1, self.sequence_length, -1)
        
        # Predict
        y_pred_scaled = self.model.predict(X_input, verbose=0)[0]
        
        # Inverse transform
        y_pred = self.scaler_target.inverse_transform(
            y_pred_scaled.reshape(-1, 1)
        ).flatten()
        
        # Generate forecast dates (assuming daily data)
        if 'date' in df.columns:
            last_date = pd.to_datetime(df['date'].iloc[-1])
            forecast_dates = pd.date_range(
                start=last_date + pd.Timedelta(days=1),
                periods=self.forecast_horizon,
                freq='D'
            )
        else:
            forecast_dates = list(range(1, self.forecast_horizon + 1))
        
        results = {
            'forecast': y_pred.tolist(),
            'forecast_dates': [str(d) for d in forecast_dates],
            'forecast_horizon_days': self.forecast_horizon,
            'disruption_risk_level': self._assess_risk_level(y_pred),
            'peak_risk_day': int(np.argmax(y_pred) + 1),
            'peak_risk_score': float(np.max(y_pred))
        }
        
        if return_confidence:
            # Monte Carlo dropout for uncertainty estimation
            predictions = []
            for _ in range(100):
                pred = self.model(X_input, training=True)
                pred_unscaled = self.scaler_target.inverse_transform(
                    pred.numpy().reshape(-1, 1)
                ).flatten()
                predictions.append(pred_unscaled)
            
            predictions = np.array(predictions)
            results['confidence_lower'] = np.percentile(predictions, 5, axis=0).tolist()
            results['confidence_upper'] = np.percentile(predictions, 95, axis=0).tolist()
            results['std_dev'] = np.std(predictions, axis=0).tolist()
        
        return results
    
    def _assess_risk_level(self, forecast: np.ndarray) -> str:
        """Assess overall risk level from forecast."""
        mean_score = np.mean(forecast)
        max_score = np.max(forecast)
        
        if mean_score > 0.7 or max_score > 0.85:
            return 'CRITICAL'
        elif mean_score > 0.5 or max_score > 0.7:
            return 'HIGH'
        elif mean_score > 0.3 or max_score > 0.5:
            return 'MODERATE'
        else:
            return 'LOW'
    
    def get_feature_importance(self, df: pd.DataFrame, n_samples: int = 100) -> pd.DataFrame:
        """
        Estimate feature importance using permutation method.
        
        Args:
            df: DataFrame with time-series data
            n_samples: Number of samples for importance estimation
            
        Returns:
            DataFrame with feature importance scores
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before feature importance calculation")
        
        X = df[self.feature_names].values
        X_scaled = self.scaler_features.transform(X)
        X_seq, y_seq = self._create_sequences(
            X_scaled,
            self.scaler_target.transform(df['disruption_score'].values.reshape(-1, 1)).flatten()
        )
        
        # Use subset of data
        indices = np.random.choice(len(X_seq), min(n_samples, len(X_seq)), replace=False)
        X_sample = X_seq[indices]
        y_sample = y_seq[indices]
        
        # Baseline score
        baseline_pred = self.model.predict(X_sample, verbose=0)
        baseline_mse = np.mean((y_sample - baseline_pred) ** 2)
        
        importance_scores = []
        
        for i, feature in enumerate(self.feature_names):
            # Permute feature
            X_permuted = X_sample.copy()
            X_permuted[:, :, i] = np.random.permutation(X_permuted[:, :, i])
            
            # Calculate degradation
            permuted_pred = self.model.predict(X_permuted, verbose=0)
            permuted_mse = np.mean((y_sample - permuted_pred) ** 2)
            
            importance = permuted_mse - baseline_mse
            importance_scores.append(importance)
        
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance_scores
        }).sort_values('importance', ascending=False)
        
        return importance_df
    
    def save(self, filepath: str):
        """Save model and scalers."""
        import os
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save model
        self.model.save(f"{filepath}_model.keras")
        
        # Save scalers and config
        joblib.dump(self.scaler_features, f"{filepath}_scaler_features.pkl")
        joblib.dump(self.scaler_target, f"{filepath}_scaler_target.pkl")
        
        config = {
            'sequence_length': self.sequence_length,
            'forecast_horizon': self.forecast_horizon,
            'lstm_units': self.lstm_units,
            'dropout_rate': self.dropout_rate,
            'learning_rate': self.learning_rate,
            'feature_names': self.feature_names,
            'is_fitted': self.is_fitted
        }
        
        with open(f"{filepath}_config.json", 'w') as f:
            json.dump(config, f, indent=2)
        
        logger.info(f"Model saved to {filepath}")
    
    @classmethod
    def load(cls, filepath: str):
        """Load model and scalers."""
        # Load config
        with open(f"{filepath}_config.json", 'r') as f:
            config = json.load(f)
        
        # Create instance
        instance = cls(
            sequence_length=config['sequence_length'],
            forecast_horizon=config['forecast_horizon'],
            lstm_units=config['lstm_units'],
            dropout_rate=config['dropout_rate'],
            learning_rate=config['learning_rate']
        )
        
        # Load model and scalers
        instance.model = keras.models.load_model(f"{filepath}_model.keras")
        instance.scaler_features = joblib.load(f"{filepath}_scaler_features.pkl")
        instance.scaler_target = joblib.load(f"{filepath}_scaler_target.pkl")
        instance.feature_names = config['feature_names']
        instance.is_fitted = config['is_fitted']
        
        logger.info(f"Model loaded from {filepath}")
        
        return instance

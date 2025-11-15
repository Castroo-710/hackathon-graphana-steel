"""
Attention-Based Time-Series Forecasting Model
Identifies which historical factors most influence future disruption risks
using attention mechanisms.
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


class AttentionLayer(layers.Layer):
    """Custom attention layer for time-series data."""
    
    def __init__(self, units: int, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)
        self.units = units
        self.W = None
        self.b = None
        self.u = None
        
    def build(self, input_shape):
        """Build the attention weights."""
        self.W = self.add_weight(
            name='attention_weight',
            shape=(input_shape[-1], self.units),
            initializer='glorot_uniform',
            trainable=True
        )
        self.b = self.add_weight(
            name='attention_bias',
            shape=(self.units,),
            initializer='zeros',
            trainable=True
        )
        self.u = self.add_weight(
            name='attention_vector',
            shape=(self.units, 1),
            initializer='glorot_uniform',
            trainable=True
        )
        super(AttentionLayer, self).build(input_shape)
    
    def call(self, inputs):
        """
        Compute attention weights and context vector.
        
        Args:
            inputs: (batch_size, time_steps, features)
            
        Returns:
            context: Weighted context vector
            attention_weights: Attention scores for each time step
        """
        # Calculate attention scores
        # (batch_size, time_steps, units)
        score = tf.nn.tanh(tf.tensordot(inputs, self.W, axes=1) + self.b)
        
        # (batch_size, time_steps, 1)
        attention_weights = tf.nn.softmax(
            tf.tensordot(score, self.u, axes=1),
            axis=1
        )
        
        # (batch_size, features)
        context = tf.reduce_sum(attention_weights * inputs, axis=1)
        
        return context, attention_weights
    
    def get_config(self):
        config = super(AttentionLayer, self).get_config()
        config.update({'units': self.units})
        return config


class AttentionForecaster:
    """
    Time-series forecasting model using attention mechanisms.
    
    Identifies which historical factors most influence future disruption risks:
    - Port congestion patterns
    - Seasonal patterns
    - Supplier delays
    - Weather events
    - Geopolitical events
    """
    
    def __init__(
        self,
        sequence_length: int = 30,
        forecast_steps: int = 14,
        lstm_units: int = 128,
        attention_units: int = 64,
        dense_units: List[int] = [64, 32],
        dropout_rate: float = 0.2,
        learning_rate: float = 0.001
    ):
        """
        Initialize the attention-based forecaster.
        
        Args:
            sequence_length: Number of historical time steps
            forecast_steps: Number of steps to forecast ahead
            lstm_units: Number of LSTM units
            attention_units: Dimensionality of attention mechanism
            dense_units: Hidden layer sizes after attention
            dropout_rate: Dropout rate for regularization
            learning_rate: Learning rate for optimizer
        """
        self.sequence_length = sequence_length
        self.forecast_steps = forecast_steps
        self.lstm_units = lstm_units
        self.attention_units = attention_units
        self.dense_units = dense_units
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = None
        self.is_fitted = False
        self.history = None
        self.attention_model = None  # For extracting attention weights
        
    def _build_model(self, n_features: int):
        """Build the attention-based forecasting model."""
        inputs = layers.Input(
            shape=(self.sequence_length, n_features),
            name='sequence_input'
        )
        
        # Bidirectional LSTM to capture temporal patterns
        lstm_out = layers.Bidirectional(
            layers.LSTM(
                self.lstm_units,
                return_sequences=True,
                dropout=self.dropout_rate,
                recurrent_dropout=self.dropout_rate
            ),
            name='bidirectional_lstm'
        )(inputs)
        
        # Attention mechanism
        attention_layer = AttentionLayer(self.attention_units, name='attention')
        context, attention_weights = attention_layer(lstm_out)
        
        # Dense layers for forecasting
        x = context
        for i, units in enumerate(self.dense_units):
            x = layers.Dense(units, activation='relu', name=f'dense_{i}')(x)
            x = layers.BatchNormalization(name=f'bn_{i}')(x)
            x = layers.Dropout(self.dropout_rate, name=f'dropout_{i}')(x)
        
        # Output layer for multi-step forecasting
        output = layers.Dense(self.forecast_steps, name='forecast_output')(x)
        
        # Main model
        model = keras.Model(inputs=inputs, outputs=output, name='AttentionForecaster')
        
        # Compile
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='mse',
            metrics=['mae', 'mse']
        )
        
        # Model for extracting attention weights
        self.attention_model = keras.Model(
            inputs=inputs,
            outputs=attention_weights,
            name='AttentionExtractor'
        )
        
        return model
    
    def _create_sequences(
        self,
        data: np.ndarray,
        target: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Create sequences for training."""
        X, y = [], []
        
        for i in range(len(data) - self.sequence_length - self.forecast_steps + 1):
            X.append(data[i:i + self.sequence_length])
            y.append(target[i + self.sequence_length:i + self.sequence_length + self.forecast_steps])
        
        return np.array(X), np.array(y)
    
    def fit(
        self,
        df: pd.DataFrame,
        target_col: str = 'disruption_risk',
        epochs: int = 50,
        batch_size: int = 32,
        validation_split: float = 0.2,
        verbose: int = 1
    ) -> Dict:
        """
        Train the attention-based forecaster.
        
        Args:
            df: DataFrame with time-series data
            target_col: Column name for target variable
            epochs: Number of training epochs
            batch_size: Batch size for training
            validation_split: Validation data proportion
            verbose: Verbosity level
            
        Returns:
            Training history and metrics
        """
        logger.info("Preparing data for attention model training...")
        
        # Store feature names
        feature_cols = [col for col in df.columns 
                       if col not in [target_col, 'date', 'timestamp']]
        self.feature_names = feature_cols
        
        X = df[feature_cols].values
        y = df[target_col].values
        
        # Scale data
        X_scaled = self.scaler.fit_transform(X)
        
        # Create sequences
        X_seq, y_seq = self._create_sequences(X_scaled, y)
        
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
                min_lr=1e-7
            )
        ]
        
        # Train
        logger.info("Training attention-based model...")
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
        y_pred = self.model.predict(X_seq, verbose=0)
        mse = np.mean((y_seq - y_pred) ** 2)
        mae = np.mean(np.abs(y_seq - y_pred))
        
        results = {
            'final_train_loss': float(self.history.history['loss'][-1]),
            'final_val_loss': float(self.history.history['val_loss'][-1]),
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
        return_attention: bool = True
    ) -> Dict:
        """
        Forecast future disruption risks with attention weights.
        
        Args:
            df: DataFrame with recent time-series data
            return_attention: Whether to return attention weights
            
        Returns:
            Dictionary with forecasts and attention analysis
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        # Prepare input
        X = df[self.feature_names].values
        X_scaled = self.scaler.transform(X)
        
        if len(X_scaled) < self.sequence_length:
            raise ValueError(
                f"Need at least {self.sequence_length} time steps for prediction"
            )
        
        X_input = X_scaled[-self.sequence_length:].reshape(1, self.sequence_length, -1)
        
        # Predict
        forecast = self.model.predict(X_input, verbose=0)[0]
        
        # Generate forecast dates
        if 'date' in df.columns:
            last_date = pd.to_datetime(df['date'].iloc[-1])
            forecast_dates = pd.date_range(
                start=last_date + pd.Timedelta(days=1),
                periods=self.forecast_steps,
                freq='D'
            )
        else:
            forecast_dates = list(range(1, self.forecast_steps + 1))
        
        results = {
            'forecast': forecast.tolist(),
            'forecast_dates': [str(d) for d in forecast_dates],
            'forecast_horizon': self.forecast_steps,
            'mean_risk': float(np.mean(forecast)),
            'max_risk': float(np.max(forecast)),
            'peak_risk_day': int(np.argmax(forecast) + 1)
        }
        
        if return_attention:
            # Extract attention weights
            attention_weights = self.attention_model.predict(X_input, verbose=0)[0]
            attention_weights = attention_weights.flatten()
            
            # Map attention to dates
            if 'date' in df.columns:
                attention_dates = df['date'].iloc[-self.sequence_length:].tolist()
            else:
                attention_dates = list(range(len(attention_weights)))
            
            results['attention_weights'] = attention_weights.tolist()
            results['attention_dates'] = [str(d) for d in attention_dates]
            
            # Identify most influential time periods
            top_k = min(5, len(attention_weights))
            top_indices = np.argsort(attention_weights)[-top_k:][::-1]
            
            results['top_influential_periods'] = {
                'indices': top_indices.tolist(),
                'dates': [str(attention_dates[i]) for i in top_indices],
                'weights': [float(attention_weights[i]) for i in top_indices]
            }
        
        return results
    
    def get_feature_importance_timeline(
        self,
        df: pd.DataFrame,
        n_samples: int = 100
    ) -> pd.DataFrame:
        """
        Analyze which features are most important at different time points.
        
        Args:
            df: DataFrame with time-series data
            n_samples: Number of samples to analyze
            
        Returns:
            DataFrame with temporal feature importance
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before analysis")
        
        X = df[self.feature_names].values
        X_scaled = self.scaler.transform(X)
        
        # Create sequences
        X_seq, _ = self._create_sequences(
            X_scaled,
            df[df.columns[-1]].values  # Use any target
        )
        
        # Sample sequences
        if len(X_seq) > n_samples:
            indices = np.random.choice(len(X_seq), n_samples, replace=False)
            X_sample = X_seq[indices]
        else:
            X_sample = X_seq
        
        # Get attention weights for all samples
        attention_weights = self.attention_model.predict(X_sample, verbose=0)
        
        # Average attention across samples
        avg_attention = np.mean(attention_weights, axis=0).flatten()
        
        # Create timeline importance
        timeline_data = []
        for t in range(self.sequence_length):
            timeline_data.append({
                'time_step': t,
                'relative_position': t - self.sequence_length,  # Negative values (days ago)
                'attention_weight': float(avg_attention[t])
            })
        
        timeline_df = pd.DataFrame(timeline_data)
        
        return timeline_df
    
    def analyze_factor_influence(
        self,
        df: pd.DataFrame,
        factor_groups: Dict[str, List[str]]
    ) -> pd.DataFrame:
        """
        Analyze influence of different factor groups (port congestion,
        seasonal patterns, supplier delays, etc.).
        
        Args:
            df: DataFrame with time-series data
            factor_groups: Dictionary mapping factor names to feature columns
            
        Returns:
            DataFrame with factor influence scores
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before analysis")
        
        X = df[self.feature_names].values
        X_scaled = self.scaler.transform(X)
        
        if len(X_scaled) < self.sequence_length:
            raise ValueError("Insufficient data for analysis")
        
        X_input = X_scaled[-self.sequence_length:].reshape(1, self.sequence_length, -1)
        
        # Baseline prediction
        baseline_pred = self.model.predict(X_input, verbose=0)[0]
        
        factor_influence = []
        
        for factor_name, feature_cols in factor_groups.items():
            # Get feature indices
            feature_indices = [
                self.feature_names.index(col)
                for col in feature_cols
                if col in self.feature_names
            ]
            
            if not feature_indices:
                continue
            
            # Zero out these features
            X_modified = X_input.copy()
            X_modified[:, :, feature_indices] = 0
            
            # Predict with modified input
            modified_pred = self.model.predict(X_modified, verbose=0)[0]
            
            # Calculate influence (change in prediction)
            influence = np.mean(np.abs(baseline_pred - modified_pred))
            
            factor_influence.append({
                'factor': factor_name,
                'influence_score': float(influence),
                'n_features': len(feature_indices)
            })
        
        influence_df = pd.DataFrame(factor_influence).sort_values(
            'influence_score',
            ascending=False
        )
        
        return influence_df
    
    def visualize_attention_heatmap(
        self,
        df: pd.DataFrame,
        top_features: int = 10
    ) -> np.ndarray:
        """
        Create attention heatmap data for visualization.
        
        Args:
            df: DataFrame with time-series data
            top_features: Number of top features to include
            
        Returns:
            Numpy array (time_steps, top_features) with attention scores
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before visualization")
        
        X = df[self.feature_names].values
        X_scaled = self.scaler.transform(X)
        
        if len(X_scaled) < self.sequence_length:
            raise ValueError("Insufficient data")
        
        X_input = X_scaled[-self.sequence_length:].reshape(1, self.sequence_length, -1)
        
        # Get attention weights
        attention_weights = self.attention_model.predict(X_input, verbose=0)[0]
        
        # Get feature importance
        feature_importance = []
        for i, feature in enumerate(self.feature_names):
            # Mean attention-weighted feature value
            importance = np.mean(np.abs(X_input[0, :, i] * attention_weights.flatten()))
            feature_importance.append((feature, importance))
        
        # Sort and select top features
        feature_importance.sort(key=lambda x: x[1], reverse=True)
        top_feature_names = [f[0] for f in feature_importance[:top_features]]
        top_feature_indices = [self.feature_names.index(f) for f in top_feature_names]
        
        # Create heatmap data
        heatmap = np.zeros((self.sequence_length, top_features))
        for t in range(self.sequence_length):
            for i, feat_idx in enumerate(top_feature_indices):
                heatmap[t, i] = X_input[0, t, feat_idx] * attention_weights[0, t, 0]
        
        return heatmap, top_feature_names
    
    def save(self, filepath: str):
        """Save model and scaler."""
        import os
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save model
        self.model.save(f"{filepath}_model.keras")
        self.attention_model.save(f"{filepath}_attention_model.keras")
        
        # Save scaler
        joblib.dump(self.scaler, f"{filepath}_scaler.pkl")
        
        # Save config
        config = {
            'sequence_length': self.sequence_length,
            'forecast_steps': self.forecast_steps,
            'lstm_units': self.lstm_units,
            'attention_units': self.attention_units,
            'dense_units': self.dense_units,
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
        """Load model and scaler."""
        # Load config
        with open(f"{filepath}_config.json", 'r') as f:
            config = json.load(f)
        
        # Create instance
        instance = cls(
            sequence_length=config['sequence_length'],
            forecast_steps=config['forecast_steps'],
            lstm_units=config['lstm_units'],
            attention_units=config['attention_units'],
            dense_units=config['dense_units'],
            dropout_rate=config['dropout_rate'],
            learning_rate=config['learning_rate']
        )
        
        # Load model and scaler
        instance.model = keras.models.load_model(
            f"{filepath}_model.keras",
            custom_objects={'AttentionLayer': AttentionLayer}
        )
        instance.attention_model = keras.models.load_model(
            f"{filepath}_attention_model.keras",
            custom_objects={'AttentionLayer': AttentionLayer}
        )
        instance.scaler = joblib.load(f"{filepath}_scaler.pkl")
        instance.feature_names = config['feature_names']
        instance.is_fitted = config['is_fitted']
        
        logger.info(f"Model loaded from {filepath}")
        
        return instance

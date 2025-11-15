"""
Hybrid Anomaly Detection System: Isolation Forest + LSTM
For detecting anomalies in time-series shipping delays and port congestion data.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import pickle
import logging
from typing import Dict, List, Tuple, Optional, Union
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HybridAnomalyDetector:
    """
    Two-stage anomaly detection combining Isolation Forest and LSTM networks.
    
    Stage 1: Isolation Forest - Fast initial filtering of obvious outliers
    Stage 2: LSTM Network - Deep pattern analysis for temporal dependencies
    
    This hybrid approach balances speed and accuracy, with the Isolation Forest
    providing rapid preliminary screening and the LSTM capturing complex temporal
    patterns that might be missed by the first stage.
    """
    
    def __init__(
        self,
        isolation_contamination: float = 0.1,
        isolation_n_estimators: int = 100,
        lstm_sequence_length: int = 30,
        lstm_units: int = 64,
        lstm_dropout: float = 0.2,
        lstm_learning_rate: float = 0.001,
        ensemble_weight: float = 0.6,
        threshold_percentile: float = 95
    ):
        """
        Initialize the hybrid detector.
        
        Args:
            isolation_contamination: Expected proportion of outliers (0.0 to 0.5)
            isolation_n_estimators: Number of trees in Isolation Forest
            lstm_sequence_length: Number of time steps for LSTM sequences
            lstm_units: Number of LSTM units in each layer
            lstm_dropout: Dropout rate for LSTM
            lstm_learning_rate: Learning rate for LSTM training
            ensemble_weight: Weight for Isolation Forest (1-weight for LSTM)
            threshold_percentile: Percentile threshold for anomaly scores
        """
        self.isolation_contamination = isolation_contamination
        self.isolation_n_estimators = isolation_n_estimators
        self.sequence_length = lstm_sequence_length
        self.lstm_units = lstm_units
        self.lstm_dropout = lstm_dropout
        self.lstm_learning_rate = lstm_learning_rate
        self.ensemble_weight = ensemble_weight
        self.threshold_percentile = threshold_percentile
        
        # Initialize models
        self.isolation_forest = None
        self.lstm_model = None
        self.scaler = StandardScaler()
        self.feature_names = None
        self.is_fitted = False
        self.anomaly_threshold = None
        
        # Metrics tracking
        self.training_history = {
            'isolation_scores': [],
            'lstm_loss': [],
            'combined_scores': []
        }
        
    def _build_lstm_model(self, input_shape: Tuple[int, int]) -> keras.Model:
        """
        Build LSTM autoencoder architecture.
        
        Args:
            input_shape: (sequence_length, n_features)
            
        Returns:
            Compiled Keras model
        """
        model = keras.Sequential([
            # Encoder
            layers.LSTM(
                self.lstm_units,
                activation='tanh',
                return_sequences=True,
                input_shape=input_shape,
                name='encoder_lstm_1'
            ),
            layers.Dropout(self.lstm_dropout),
            layers.LSTM(
                self.lstm_units // 2,
                activation='tanh',
                return_sequences=False,
                name='encoder_lstm_2'
            ),
            layers.Dropout(self.lstm_dropout),
            
            # Bottleneck
            layers.RepeatVector(input_shape[0]),
            
            # Decoder
            layers.LSTM(
                self.lstm_units // 2,
                activation='tanh',
                return_sequences=True,
                name='decoder_lstm_1'
            ),
            layers.Dropout(self.lstm_dropout),
            layers.LSTM(
                self.lstm_units,
                activation='tanh',
                return_sequences=True,
                name='decoder_lstm_2'
            ),
            layers.Dropout(self.lstm_dropout),
            
            # Output
            layers.TimeDistributed(
                layers.Dense(input_shape[1]),
                name='output'
            )
        ])
        
        optimizer = keras.optimizers.Adam(learning_rate=self.lstm_learning_rate)
        model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
        
        return model
    
    def _create_sequences(
        self,
        data: np.ndarray,
        labels: Optional[np.ndarray] = None
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Create sliding window sequences for LSTM.
        
        Args:
            data: Input data (n_samples, n_features)
            labels: Optional labels for supervised learning
            
        Returns:
            Sequences and optionally labels
        """
        sequences = []
        seq_labels = []
        
        for i in range(len(data) - self.sequence_length + 1):
            seq = data[i:i + self.sequence_length]
            sequences.append(seq)
            
            if labels is not None:
                seq_labels.append(labels[i + self.sequence_length - 1])
        
        sequences = np.array(sequences)
        
        if labels is not None:
            return sequences, np.array(seq_labels)
        return sequences
    
    def fit(
        self,
        data: Union[pd.DataFrame, np.ndarray],
        epochs: int = 50,
        batch_size: int = 32,
        validation_split: float = 0.2,
        verbose: int = 1
    ) -> Dict:
        """
        Train both Isolation Forest and LSTM models.
        
        Args:
            data: Training data (time-series format)
            epochs: Number of training epochs for LSTM
            batch_size: Batch size for LSTM training
            validation_split: Validation split ratio
            verbose: Verbosity level
            
        Returns:
            Training history and metrics
        """
        logger.info("Starting hybrid model training...")
        
        # Convert to numpy if DataFrame
        if isinstance(data, pd.DataFrame):
            self.feature_names = data.columns.tolist()
            data_array = data.values
        else:
            data_array = np.array(data)
            self.feature_names = [f"feature_{i}" for i in range(data_array.shape[1])]
        
        # Stage 1: Train Isolation Forest
        logger.info("Stage 1: Training Isolation Forest...")
        self.isolation_forest = IsolationForest(
            contamination=self.isolation_contamination,
            n_estimators=self.isolation_n_estimators,
            random_state=42,
            n_jobs=-1
        )
        
        # Normalize data
        data_scaled = self.scaler.fit_transform(data_array)
        
        # Fit Isolation Forest
        self.isolation_forest.fit(data_scaled)
        
        # Get isolation scores for monitoring
        isolation_scores = -self.isolation_forest.score_samples(data_scaled)
        self.training_history['isolation_scores'] = isolation_scores
        
        logger.info(f"Isolation Forest trained. Mean score: {isolation_scores.mean():.4f}")
        
        # Stage 2: Train LSTM
        logger.info("Stage 2: Training LSTM autoencoder...")
        
        # Create sequences
        sequences = self._create_sequences(data_scaled)
        
        # Build LSTM model
        input_shape = (self.sequence_length, data_array.shape[1])
        self.lstm_model = self._build_lstm_model(input_shape)
        
        if verbose:
            logger.info("LSTM Architecture:")
            self.lstm_model.summary(print_fn=logger.info)
        
        # Train LSTM
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )
        
        reduce_lr = keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6
        )
        
        history = self.lstm_model.fit(
            sequences,
            sequences,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=[early_stopping, reduce_lr],
            verbose=verbose
        )
        
        self.training_history['lstm_loss'] = history.history['loss']
        
        # Calculate reconstruction errors for threshold
        reconstructions = self.lstm_model.predict(sequences, verbose=0)
        reconstruction_errors = np.mean(np.square(sequences - reconstructions), axis=(1, 2))
        
        # Set anomaly threshold
        self.anomaly_threshold = np.percentile(
            reconstruction_errors,
            self.threshold_percentile
        )
        
        logger.info(f"LSTM trained. Anomaly threshold: {self.anomaly_threshold:.4f}")
        
        self.is_fitted = True
        
        return {
            'isolation_forest_scores': isolation_scores,
            'lstm_history': history.history,
            'anomaly_threshold': self.anomaly_threshold
        }
    
    def predict(
        self,
        data: Union[pd.DataFrame, np.ndarray],
        return_scores: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, Dict]]:
        """
        Detect anomalies using the hybrid approach.
        
        Args:
            data: Input data for prediction
            return_scores: Whether to return detailed scores
            
        Returns:
            Anomaly predictions (-1 for anomaly, 1 for normal)
            Optionally also returns score dictionary
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        # Convert to numpy if DataFrame
        if isinstance(data, pd.DataFrame):
            data_array = data.values
        else:
            data_array = np.array(data)
        
        # Normalize data
        data_scaled = self.scaler.transform(data_array)
        
        # Stage 1: Isolation Forest scores
        isolation_scores = -self.isolation_forest.score_samples(data_scaled)
        isolation_predictions = self.isolation_forest.predict(data_scaled)
        
        # Stage 2: LSTM reconstruction errors
        sequences = self._create_sequences(data_scaled)
        reconstructions = self.lstm_model.predict(sequences, verbose=0)
        lstm_errors = np.mean(np.square(sequences - reconstructions), axis=(1, 2))
        
        # Pad LSTM errors to match input length
        lstm_errors_padded = np.pad(
            lstm_errors,
            (self.sequence_length - 1, 0),
            mode='edge'
        )
        
        # Normalize scores to [0, 1] range
        isolation_norm = (isolation_scores - isolation_scores.min()) / \
                        (isolation_scores.max() - isolation_scores.min() + 1e-8)
        lstm_norm = (lstm_errors_padded - lstm_errors_padded.min()) / \
                   (lstm_errors_padded.max() - lstm_errors_padded.min() + 1e-8)
        
        # Ensemble: weighted combination
        combined_scores = (
            self.ensemble_weight * isolation_norm +
            (1 - self.ensemble_weight) * lstm_norm
        )
        
        # Determine anomalies based on combined scores
        threshold = np.percentile(combined_scores, self.threshold_percentile)
        predictions = np.where(combined_scores > threshold, -1, 1)
        
        if return_scores:
            scores = {
                'isolation_scores': isolation_scores,
                'lstm_errors': lstm_errors_padded,
                'combined_scores': combined_scores,
                'predictions': predictions,
                'threshold': threshold,
                'anomaly_indices': np.where(predictions == -1)[0].tolist()
            }
            return predictions, scores
        
        return predictions
    
    def predict_proba(self, data: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Return anomaly probabilities.
        
        Args:
            data: Input data
            
        Returns:
            Anomaly probabilities (0 to 1)
        """
        _, scores = self.predict(data, return_scores=True)
        probabilities = scores['combined_scores']
        return probabilities
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        Estimate feature importance based on Isolation Forest.
        
        Returns:
            DataFrame with feature importance scores
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")
        
        # Use permutation-based feature importance approximation
        importance_scores = np.abs(self.isolation_forest.estimators_[0].feature_importances_)
        
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance_scores
        }).sort_values('importance', ascending=False)
        
        return importance_df
    
    def save_model(self, filepath: str):
        """
        Save the trained model to disk.
        
        Args:
            filepath: Path to save the model
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
        
        model_data = {
            'isolation_forest': self.isolation_forest,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'anomaly_threshold': self.anomaly_threshold,
            'config': {
                'isolation_contamination': self.isolation_contamination,
                'isolation_n_estimators': self.isolation_n_estimators,
                'sequence_length': self.sequence_length,
                'lstm_units': self.lstm_units,
                'lstm_dropout': self.lstm_dropout,
                'lstm_learning_rate': self.lstm_learning_rate,
                'ensemble_weight': self.ensemble_weight,
                'threshold_percentile': self.threshold_percentile
            }
        }
        
        # Save sklearn components
        with open(filepath + '.pkl', 'wb') as f:
            pickle.dump(model_data, f)
        
        # Save LSTM model
        self.lstm_model.save(filepath + '_lstm.h5')
        
        logger.info(f"Model saved to {filepath}")
    
    @classmethod
    def load_model(cls, filepath: str) -> 'HybridAnomalyDetector':
        """
        Load a trained model from disk.
        
        Args:
            filepath: Path to the saved model
            
        Returns:
            Loaded HybridAnomalyDetector instance
        """
        # Load sklearn components
        with open(filepath + '.pkl', 'rb') as f:
            model_data = pickle.load(f)
        
        # Create instance with saved config
        config = model_data['config']
        detector = cls(**config)
        
        # Load components
        detector.isolation_forest = model_data['isolation_forest']
        detector.scaler = model_data['scaler']
        detector.feature_names = model_data['feature_names']
        detector.anomaly_threshold = model_data['anomaly_threshold']
        detector.lstm_model = keras.models.load_model(filepath + '_lstm.h5')
        detector.is_fitted = True
        
        logger.info(f"Model loaded from {filepath}")
        
        return detector
    
    def set_thresholds(self, thresholds: Dict[str, float]):
        """
        Adjust sensitivity thresholds.
        
        Args:
            thresholds: Dictionary with threshold values
        """
        if 'isolation_contamination' in thresholds:
            self.isolation_contamination = thresholds['isolation_contamination']
        if 'ensemble_weight' in thresholds:
            self.ensemble_weight = thresholds['ensemble_weight']
        if 'threshold_percentile' in thresholds:
            self.threshold_percentile = thresholds['threshold_percentile']
        
        logger.info(f"Thresholds updated: {thresholds}")
    
    def get_metrics(self) -> Dict:
        """
        Get model performance metrics.
        
        Returns:
            Dictionary of metrics
        """
        return {
            'is_fitted': self.is_fitted,
            'n_features': len(self.feature_names) if self.feature_names else 0,
            'sequence_length': self.sequence_length,
            'anomaly_threshold': self.anomaly_threshold,
            'ensemble_weight': self.ensemble_weight,
            'training_history': self.training_history
        }


if __name__ == "__main__":
    # Example usage
    logger.info("Hybrid Anomaly Detector - Example Usage")
    
    # Generate synthetic time-series data
    np.random.seed(42)
    n_samples = 1000
    n_features = 5
    
    # Normal data with some temporal patterns
    t = np.linspace(0, 10, n_samples)
    data = np.column_stack([
        np.sin(t) + np.random.normal(0, 0.1, n_samples),
        np.cos(t) + np.random.normal(0, 0.1, n_samples),
        t / 10 + np.random.normal(0, 0.1, n_samples),
        np.random.normal(0, 1, n_samples),
        np.random.normal(5, 2, n_samples)
    ])
    
    # Add anomalies
    anomaly_indices = np.random.choice(n_samples, size=50, replace=False)
    data[anomaly_indices] += np.random.normal(0, 5, (50, n_features))
    
    df = pd.DataFrame(data, columns=[f'feature_{i}' for i in range(n_features)])
    
    # Initialize and train detector
    detector = HybridAnomalyDetector(
        isolation_contamination=0.1,
        lstm_sequence_length=30,
        lstm_units=32
    )
    
    # Train
    history = detector.fit(df, epochs=20, verbose=1)
    
    # Predict
    predictions, scores = detector.predict(df, return_scores=True)
    
    # Results
    logger.info(f"\nDetected {(predictions == -1).sum()} anomalies")
    logger.info(f"Anomaly indices: {scores['anomaly_indices'][:10]}...")
    logger.info(f"Mean combined score: {scores['combined_scores'].mean():.4f}")

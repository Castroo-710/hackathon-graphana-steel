"""
Multi-Tier Anomaly Detection Pipeline
Combines statistical methods, clustering, and autoencoders for comprehensive anomaly detection.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import logging
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
import warnings

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class TierResults:
    """Container for results from each tier."""
    tier_name: str
    anomalies: np.ndarray
    scores: np.ndarray
    metadata: Dict


class StatisticalDetector:
    """
    Tier 1: Statistical anomaly detection using Z-scores.
    Fast, real-time detection for immediate alerts.
    """
    
    def __init__(self, z_threshold: float = 3.0, use_robust: bool = False):
        """
        Initialize statistical detector.
        
        Args:
            z_threshold: Number of standard deviations for anomaly threshold
            use_robust: Use robust statistics (median, MAD) instead of mean, std
        """
        self.z_threshold = z_threshold
        self.use_robust = use_robust
        self.means_ = None
        self.stds_ = None
        self.medians_ = None
        self.mads_ = None
        self.is_fitted = False
        
    def fit(self, data: np.ndarray):
        """Compute statistics from training data."""
        if self.use_robust:
            self.medians_ = np.median(data, axis=0)
            # Median Absolute Deviation
            self.mads_ = np.median(np.abs(data - self.medians_), axis=0)
        else:
            self.means_ = np.mean(data, axis=0)
            self.stds_ = np.std(data, axis=0)
        
        self.is_fitted = True
        logger.info("Statistical detector fitted")
        
    def predict(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect anomalies using Z-scores.
        
        Returns:
            Tuple of (anomaly_flags, z_scores)
        """
        if not self.is_fitted:
            raise ValueError("Detector must be fitted first")
        
        if self.use_robust:
            # Robust Z-score using MAD
            z_scores = 0.6745 * (data - self.medians_) / (self.mads_ + 1e-8)
        else:
            # Standard Z-score
            z_scores = (data - self.means_) / (self.stds_ + 1e-8)
        
        # Max absolute Z-score across features
        max_z_scores = np.max(np.abs(z_scores), axis=1)
        anomalies = max_z_scores > self.z_threshold
        
        return anomalies, max_z_scores


class ClusteringDetector:
    """
    Tier 2: DBSCAN clustering for supplier performance grouping.
    Identifies outliers as points not belonging to any cluster.
    """
    
    def __init__(
        self,
        eps: float = 0.5,
        min_samples: int = 5,
        metric: str = 'euclidean',
        n_components: Optional[int] = None
    ):
        """
        Initialize clustering detector.
        
        Args:
            eps: Maximum distance between samples for DBSCAN
            min_samples: Minimum samples in a neighborhood
            metric: Distance metric for clustering
            n_components: Optional PCA dimensionality reduction
        """
        self.eps = eps
        self.min_samples = min_samples
        self.metric = metric
        self.n_components = n_components
        self.dbscan = None
        self.pca = None
        self.scaler = StandardScaler()
        self.cluster_centers_ = None
        self.is_fitted = False
        
    def fit(self, data: np.ndarray):
        """Fit DBSCAN clustering."""
        # Scale data
        data_scaled = self.scaler.fit_transform(data)
        
        # Optional dimensionality reduction
        if self.n_components is not None:
            self.pca = PCA(n_components=self.n_components)
            data_scaled = self.pca.fit_transform(data_scaled)
        
        # Fit DBSCAN
        self.dbscan = DBSCAN(
            eps=self.eps,
            min_samples=self.min_samples,
            metric=self.metric,
            n_jobs=-1
        )
        self.dbscan.fit(data_scaled)
        
        # Compute cluster centers for non-outlier clusters
        labels = self.dbscan.labels_
        unique_labels = set(labels)
        if -1 in unique_labels:
            unique_labels.remove(-1)  # Remove noise cluster
        
        self.cluster_centers_ = {}
        for label in unique_labels:
            mask = labels == label
            self.cluster_centers_[label] = np.mean(data_scaled[mask], axis=0)
        
        self.is_fitted = True
        n_clusters = len(unique_labels)
        n_outliers = np.sum(labels == -1)
        logger.info(f"DBSCAN fitted: {n_clusters} clusters, {n_outliers} outliers")
        
    def predict(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Detect anomalies and assign cluster labels.
        
        Returns:
            Tuple of (anomaly_flags, cluster_labels, distances_to_nearest_cluster)
        """
        if not self.is_fitted:
            raise ValueError("Detector must be fitted first")
        
        # Scale and transform data
        data_scaled = self.scaler.transform(data)
        if self.pca is not None:
            data_scaled = self.pca.transform(data_scaled)
        
        # Predict clusters
        labels = self.dbscan.fit_predict(data_scaled)
        
        # Calculate distance to nearest cluster center
        distances = np.zeros(len(data))
        for i, point in enumerate(data_scaled):
            if labels[i] == -1:
                # Outlier: distance to nearest cluster
                min_dist = float('inf')
                for center in self.cluster_centers_.values():
                    dist = np.linalg.norm(point - center)
                    min_dist = min(min_dist, dist)
                distances[i] = min_dist
            else:
                # In cluster: distance to own cluster center
                distances[i] = np.linalg.norm(
                    point - self.cluster_centers_[labels[i]]
                )
        
        anomalies = labels == -1
        
        return anomalies, labels, distances


class AutoencoderDetector:
    """
    Tier 3: Deep autoencoder for complex multi-variable pattern detection.
    Uses reconstruction error for anomaly detection.
    """
    
    def __init__(
        self,
        encoding_dims: List[int] = [32, 16, 8],
        activation: str = 'relu',
        dropout_rate: float = 0.2,
        learning_rate: float = 0.001,
        threshold_percentile: float = 95
    ):
        """
        Initialize autoencoder detector.
        
        Args:
            encoding_dims: List of encoding layer dimensions
            activation: Activation function
            dropout_rate: Dropout rate for regularization
            learning_rate: Learning rate for training
            threshold_percentile: Percentile for anomaly threshold
        """
        self.encoding_dims = encoding_dims
        self.activation = activation
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.threshold_percentile = threshold_percentile
        self.autoencoder = None
        self.scaler = StandardScaler()
        self.threshold = None
        self.is_fitted = False
        
    def _build_autoencoder(self, input_dim: int) -> keras.Model:
        """Build autoencoder architecture."""
        # Encoder
        encoder_input = keras.Input(shape=(input_dim,))
        x = encoder_input
        
        for dim in self.encoding_dims:
            x = layers.Dense(dim, activation=self.activation)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(self.dropout_rate)(x)
        
        # Bottleneck
        bottleneck = x
        
        # Decoder (mirror of encoder)
        x = bottleneck
        for dim in reversed(self.encoding_dims[:-1]):
            x = layers.Dense(dim, activation=self.activation)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(self.dropout_rate)(x)
        
        # Output
        decoder_output = layers.Dense(input_dim, activation='linear')(x)
        
        # Create model
        autoencoder = keras.Model(encoder_input, decoder_output, name='autoencoder')
        
        optimizer = keras.optimizers.Adam(learning_rate=self.learning_rate)
        autoencoder.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
        
        return autoencoder
    
    def fit(
        self,
        data: np.ndarray,
        epochs: int = 100,
        batch_size: int = 64,
        validation_split: float = 0.2,
        verbose: int = 0
    ):
        """Train autoencoder."""
        # Scale data
        data_scaled = self.scaler.fit_transform(data)
        
        # Build model
        self.autoencoder = self._build_autoencoder(data.shape[1])
        
        # Callbacks
        early_stopping = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True
        )
        
        reduce_lr = keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=7,
            min_lr=1e-6
        )
        
        # Train
        history = self.autoencoder.fit(
            data_scaled,
            data_scaled,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=[early_stopping, reduce_lr],
            verbose=verbose
        )
        
        # Compute threshold based on reconstruction errors
        reconstructions = self.autoencoder.predict(data_scaled, verbose=0)
        reconstruction_errors = np.mean(np.square(data_scaled - reconstructions), axis=1)
        self.threshold = np.percentile(reconstruction_errors, self.threshold_percentile)
        
        self.is_fitted = True
        logger.info(f"Autoencoder fitted. Threshold: {self.threshold:.6f}")
        
        return history
    
    def predict(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect anomalies using reconstruction error.
        
        Returns:
            Tuple of (anomaly_flags, reconstruction_errors)
        """
        if not self.is_fitted:
            raise ValueError("Detector must be fitted first")
        
        # Scale data
        data_scaled = self.scaler.transform(data)
        
        # Reconstruct
        reconstructions = self.autoencoder.predict(data_scaled, verbose=0)
        
        # Calculate errors
        reconstruction_errors = np.mean(np.square(data_scaled - reconstructions), axis=1)
        
        # Detect anomalies
        anomalies = reconstruction_errors > self.threshold
        
        return anomalies, reconstruction_errors


class MultiTierAnomalyPipeline:
    """
    Comprehensive multi-tier anomaly detection pipeline.
    
    Tier 1: Statistical (Z-scores) - Real-time alerts
    Tier 2: Clustering (DBSCAN) - Supplier grouping
    Tier 3: Autoencoder - Complex patterns
    """
    
    def __init__(
        self,
        z_threshold: float = 3.0,
        dbscan_eps: float = 0.5,
        dbscan_min_samples: int = 5,
        autoencoder_layers: List[int] = [32, 16, 8],
        autoencoder_threshold: float = 95,
        tier_weights: Optional[Dict[str, float]] = None
    ):
        """
        Initialize multi-tier pipeline.
        
        Args:
            z_threshold: Z-score threshold for Tier 1
            dbscan_eps: DBSCAN epsilon parameter
            dbscan_min_samples: DBSCAN min samples
            autoencoder_layers: Autoencoder layer dimensions
            autoencoder_threshold: Percentile threshold for autoencoder
            tier_weights: Weights for combining tier results
        """
        # Initialize detectors
        self.tier1 = StatisticalDetector(z_threshold=z_threshold)
        self.tier2 = ClusteringDetector(
            eps=dbscan_eps,
            min_samples=dbscan_min_samples
        )
        self.tier3 = AutoencoderDetector(
            encoding_dims=autoencoder_layers,
            threshold_percentile=autoencoder_threshold
        )
        
        # Tier weights for ensemble
        self.tier_weights = tier_weights or {
            'tier1': 0.3,
            'tier2': 0.3,
            'tier3': 0.4
        }
        
        self.is_fitted = False
        
    def fit(
        self,
        data: Union[pd.DataFrame, np.ndarray],
        autoencoder_epochs: int = 100,
        autoencoder_batch_size: int = 64,
        verbose: int = 1
    ) -> Dict:
        """
        Train all tiers.
        
        Args:
            data: Training data
            autoencoder_epochs: Epochs for autoencoder training
            autoencoder_batch_size: Batch size for autoencoder
            verbose: Verbosity level
            
        Returns:
            Training metrics
        """
        logger.info("Training multi-tier anomaly detection pipeline...")
        
        # Convert to numpy
        if isinstance(data, pd.DataFrame):
            data_array = data.values
        else:
            data_array = np.array(data)
        
        # Train Tier 1: Statistical
        logger.info("Training Tier 1: Statistical detector...")
        self.tier1.fit(data_array)
        
        # Train Tier 2: Clustering
        logger.info("Training Tier 2: Clustering detector...")
        self.tier2.fit(data_array)
        
        # Train Tier 3: Autoencoder
        logger.info("Training Tier 3: Autoencoder detector...")
        ae_history = self.tier3.fit(
            data_array,
            epochs=autoencoder_epochs,
            batch_size=autoencoder_batch_size,
            verbose=verbose
        )
        
        self.is_fitted = True
        logger.info("Multi-tier pipeline training complete")
        
        return {
            'tier1': 'Statistical detector fitted',
            'tier2': f'DBSCAN: {len(self.tier2.cluster_centers_)} clusters',
            'tier3': f'Autoencoder threshold: {self.tier3.threshold:.6f}',
            'autoencoder_history': ae_history.history if ae_history else None
        }
    
    def detect(
        self,
        data: Union[pd.DataFrame, np.ndarray],
        return_details: bool = True
    ) -> Dict:
        """
        Run anomaly detection through all tiers.
        
        Args:
            data: Input data
            return_details: Whether to return detailed results
            
        Returns:
            Detection results from all tiers
        """
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted first")
        
        # Convert to numpy
        if isinstance(data, pd.DataFrame):
            data_array = data.values
        else:
            data_array = np.array(data)
        
        results = {}
        
        # Tier 1: Statistical
        tier1_anomalies, tier1_scores = self.tier1.predict(data_array)
        results['tier1_statistical'] = TierResults(
            tier_name='Statistical',
            anomalies=tier1_anomalies,
            scores=tier1_scores,
            metadata={
                'n_anomalies': np.sum(tier1_anomalies),
                'anomaly_rate': np.mean(tier1_anomalies)
            }
        )
        
        # Tier 2: Clustering
        tier2_anomalies, tier2_labels, tier2_distances = self.tier2.predict(data_array)
        results['tier2_clustering'] = TierResults(
            tier_name='Clustering',
            anomalies=tier2_anomalies,
            scores=tier2_distances,
            metadata={
                'n_anomalies': np.sum(tier2_anomalies),
                'anomaly_rate': np.mean(tier2_anomalies),
                'cluster_labels': tier2_labels,
                'n_clusters': len(np.unique(tier2_labels[tier2_labels != -1]))
            }
        )
        
        # Tier 3: Autoencoder
        tier3_anomalies, tier3_errors = self.tier3.predict(data_array)
        results['tier3_autoencoder'] = TierResults(
            tier_name='Autoencoder',
            anomalies=tier3_anomalies,
            scores=tier3_errors,
            metadata={
                'n_anomalies': np.sum(tier3_anomalies),
                'anomaly_rate': np.mean(tier3_anomalies),
                'mean_error': np.mean(tier3_errors),
                'max_error': np.max(tier3_errors)
            }
        )
        
        # Ensemble: Weighted voting
        normalized_scores = {
            'tier1': tier1_scores / (np.max(tier1_scores) + 1e-8),
            'tier2': tier2_distances / (np.max(tier2_distances) + 1e-8),
            'tier3': tier3_errors / (np.max(tier3_errors) + 1e-8)
        }
        
        ensemble_scores = (
            self.tier_weights['tier1'] * normalized_scores['tier1'] +
            self.tier_weights['tier2'] * normalized_scores['tier2'] +
            self.tier_weights['tier3'] * normalized_scores['tier3']
        )
        
        # Ensemble threshold: median + 2*MAD
        median = np.median(ensemble_scores)
        mad = np.median(np.abs(ensemble_scores - median))
        ensemble_threshold = median + 2 * mad
        ensemble_anomalies = ensemble_scores > ensemble_threshold
        
        results['ensemble'] = TierResults(
            tier_name='Ensemble',
            anomalies=ensemble_anomalies,
            scores=ensemble_scores,
            metadata={
                'n_anomalies': np.sum(ensemble_anomalies),
                'anomaly_rate': np.mean(ensemble_anomalies),
                'threshold': ensemble_threshold,
                'anomaly_indices': np.where(ensemble_anomalies)[0].tolist()
            }
        )
        
        if return_details:
            return results
        else:
            return {
                'anomalies': ensemble_anomalies,
                'scores': ensemble_scores
            }
    
    def get_tier_summary(self) -> pd.DataFrame:
        """Get summary of tier configurations."""
        summary = pd.DataFrame({
            'Tier': ['Tier 1', 'Tier 2', 'Tier 3'],
            'Method': ['Z-Score', 'DBSCAN', 'Autoencoder'],
            'Speed': ['Real-time', 'Near real-time', 'Batch'],
            'Use Case': [
                'Statistical outliers',
                'Supplier grouping',
                'Complex patterns'
            ],
            'Weight': [
                self.tier_weights['tier1'],
                self.tier_weights['tier2'],
                self.tier_weights['tier3']
            ]
        })
        return summary


if __name__ == "__main__":
    logger.info("Multi-Tier Anomaly Detection Pipeline - Example Usage")
    
    # Generate synthetic supply chain data
    np.random.seed(42)
    n_samples = 1000
    n_features = 8
    
    # Normal supplier performance data
    normal_data = np.random.randn(n_samples, n_features)
    
    # Add some structure (clusters)
    cluster1 = normal_data[:300] + np.array([2, 2, 0, 0, 1, 1, 0, 0])
    cluster2 = normal_data[300:600] + np.array([-2, -1, 1, 1, 0, 0, 1, 1])
    cluster3 = normal_data[600:900] + np.array([0, 1, -2, -2, 1, 0, 0, 1])
    outliers = normal_data[900:] + np.random.randn(100, n_features) * 5
    
    data = np.vstack([cluster1, cluster2, cluster3, outliers])
    
    df = pd.DataFrame(
        data,
        columns=['fill_rate', 'on_time', 'quality', 'cost', 
                'lead_time', 'flexibility', 'reliability', 'sustainability']
    )
    
    # Initialize pipeline
    pipeline = MultiTierAnomalyPipeline(
        z_threshold=3.0,
        dbscan_eps=0.8,
        dbscan_min_samples=10,
        autoencoder_layers=[16, 8, 4]
    )
    
    # Train
    training_results = pipeline.fit(df, autoencoder_epochs=50, verbose=0)
    
    # Detect anomalies
    results = pipeline.detect(df)
    
    # Print results
    logger.info("\n=== Detection Results ===")
    for tier_name, tier_result in results.items():
        logger.info(f"\n{tier_name.upper()}:")
        logger.info(f"  Anomalies detected: {tier_result.metadata['n_anomalies']}")
        logger.info(f"  Anomaly rate: {tier_result.metadata['anomaly_rate']:.2%}")
    
    # Show tier summary
    logger.info("\n=== Tier Summary ===")
    logger.info(f"\n{pipeline.get_tier_summary().to_string()}")

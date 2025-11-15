"""
Gaussian Mixture Model (GMM) Anomaly Detector
Implements probabilistic anomaly detection using GMM for Phase 2 completion.

This detector models normal data as a mixture of Gaussian distributions and identifies
anomalies based on their probability density under the learned model.
"""

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.stats import chi2
import logging
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
import warnings
import joblib

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class GMMDetectionResult:
    """Container for GMM detection results."""
    anomalies: np.ndarray  # Boolean array of anomaly flags
    log_probabilities: np.ndarray  # Log probability densities
    mahalanobis_distances: np.ndarray  # Mahalanobis distances to cluster centers
    cluster_assignments: np.ndarray  # Most likely cluster for each sample
    anomaly_scores: np.ndarray  # Normalized anomaly scores (0-1, higher = more anomalous)
    metadata: Dict  # Additional information


class GMMStatisticalDetector:
    """
    Gaussian Mixture Model for statistical anomaly detection.
    
    Uses probabilistic modeling to identify anomalies based on:
    1. Low probability density under the learned GMM
    2. Large Mahalanobis distance to cluster centers
    3. Combination of both for robust detection
    
    Key advantages over simple Z-scores:
    - Handles multi-modal distributions naturally
    - Captures covariance structure between features
    - Provides probabilistic interpretability
    - More robust to varying data densities
    """
    
    def __init__(
        self,
        n_components: int = 3,
        covariance_type: str = 'full',
        contamination: float = 0.1,
        threshold_method: str = 'probability',
        threshold_percentile: float = 95,
        use_pca: bool = False,
        n_pca_components: Optional[int] = None,
        random_state: int = 42
    ):
        """
        Initialize GMM anomaly detector.
        
        Args:
            n_components: Number of Gaussian components in mixture
            covariance_type: Type of covariance matrix
                - 'full': Each component has own covariance matrix
                - 'tied': All components share same covariance
                - 'diag': Diagonal covariance (independent features)
                - 'spherical': Single variance per component
            contamination: Expected proportion of outliers (for threshold setting)
            threshold_method: Method for anomaly detection
                - 'probability': Use log probability threshold
                - 'mahalanobis': Use Mahalanobis distance
                - 'combined': Combine both methods
            threshold_percentile: Percentile for automatic threshold (if not using contamination)
            use_pca: Whether to apply PCA before GMM
            n_pca_components: Number of PCA components (if use_pca=True)
            random_state: Random seed for reproducibility
        """
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.contamination = contamination
        self.threshold_method = threshold_method
        self.threshold_percentile = threshold_percentile
        self.use_pca = use_pca
        self.n_pca_components = n_pca_components
        self.random_state = random_state
        
        # Components
        self.gmm = None
        self.scaler = StandardScaler()
        self.pca = None
        
        # Thresholds
        self.log_prob_threshold = None
        self.mahalanobis_threshold = None
        self.combined_threshold = None
        
        # Fitted flag
        self.is_fitted = False
        
    def fit(self, data: Union[pd.DataFrame, np.ndarray], verbose: bool = True) -> Dict:
        """
        Fit GMM on training data.
        
        Args:
            data: Training data (normal behavior)
            verbose: Whether to print fitting progress
            
        Returns:
            Fitting metrics and information
        """
        if verbose:
            logger.info("Fitting Gaussian Mixture Model...")
        
        # Convert to numpy if needed
        if isinstance(data, pd.DataFrame):
            data_array = data.values
            feature_names = data.columns.tolist()
        else:
            data_array = np.array(data)
            feature_names = [f"feature_{i}" for i in range(data_array.shape[1])]
        
        n_samples, n_features = data_array.shape
        
        # Standardize data
        data_scaled = self.scaler.fit_transform(data_array)
        
        # Optional PCA
        if self.use_pca:
            if self.n_pca_components is None:
                # Automatic determination: capture 95% variance
                self.pca = PCA(n_components=0.95, random_state=self.random_state)
            else:
                self.pca = PCA(n_components=self.n_pca_components, random_state=self.random_state)
            
            data_scaled = self.pca.fit_transform(data_scaled)
            
            if verbose:
                logger.info(f"PCA reduced dimensions: {n_features} -> {data_scaled.shape[1]}")
                logger.info(f"Explained variance: {self.pca.explained_variance_ratio_.sum():.2%}")
        
        # Fit GMM
        self.gmm = GaussianMixture(
            n_components=self.n_components,
            covariance_type=self.covariance_type,
            random_state=self.random_state,
            max_iter=200,
            n_init=10,
            init_params='kmeans'
        )
        
        self.gmm.fit(data_scaled)
        
        # Calculate thresholds based on training data
        log_probs = self.gmm.score_samples(data_scaled)
        mahal_distances = self._compute_mahalanobis_distances(data_scaled)
        
        if self.threshold_method == 'probability':
            # Use contamination rate or percentile
            self.log_prob_threshold = np.percentile(
                log_probs, 
                self.contamination * 100
            )
        elif self.threshold_method == 'mahalanobis':
            # Use chi-squared distribution (Mahalanobis follows chi-squared)
            dof = data_scaled.shape[1]
            self.mahalanobis_threshold = chi2.ppf(
                1 - self.contamination,
                dof
            )
        else:  # combined
            # Normalize and combine
            combined_scores = self._compute_combined_scores(log_probs, mahal_distances)
            self.combined_threshold = np.percentile(
                combined_scores,
                100 - (self.contamination * 100)
            )
        
        self.is_fitted = True
        
        # Compute fitting metrics
        bic = self.gmm.bic(data_scaled)
        aic = self.gmm.aic(data_scaled)
        mean_log_prob = np.mean(log_probs)
        
        metrics = {
            'n_samples': n_samples,
            'n_features': n_features,
            'n_components': self.n_components,
            'covariance_type': self.covariance_type,
            'converged': self.gmm.converged_,
            'n_iterations': self.gmm.n_iter_,
            'bic': bic,
            'aic': aic,
            'mean_log_likelihood': mean_log_prob,
            'log_prob_threshold': self.log_prob_threshold,
            'mahalanobis_threshold': self.mahalanobis_threshold,
            'combined_threshold': self.combined_threshold
        }
        
        if verbose:
            logger.info(f"GMM fitted successfully:")
            logger.info(f"  Converged: {metrics['converged']}")
            logger.info(f"  Iterations: {metrics['n_iterations']}")
            logger.info(f"  BIC: {bic:.2f}")
            logger.info(f"  AIC: {aic:.2f}")
            logger.info(f"  Mean log-likelihood: {mean_log_prob:.4f}")
            
            # Component information
            for i in range(self.n_components):
                weight = self.gmm.weights_[i]
                logger.info(f"  Component {i}: weight = {weight:.3f}")
        
        return metrics
    
    def _compute_mahalanobis_distances(self, data_scaled: np.ndarray) -> np.ndarray:
        """
        Compute Mahalanobis distance of each sample to its nearest cluster center.
        
        Args:
            data_scaled: Scaled input data
            
        Returns:
            Array of Mahalanobis distances
        """
        # Get most likely cluster for each sample
        cluster_assignments = self.gmm.predict(data_scaled)
        
        mahal_distances = np.zeros(len(data_scaled))
        
        for i, (sample, cluster) in enumerate(zip(data_scaled, cluster_assignments)):
            mean = self.gmm.means_[cluster]
            
            if self.covariance_type == 'full':
                cov = self.gmm.covariances_[cluster]
            elif self.covariance_type == 'tied':
                cov = self.gmm.covariances_
            elif self.covariance_type == 'diag':
                cov = np.diag(self.gmm.covariances_[cluster])
            else:  # spherical
                cov = np.eye(len(mean)) * self.gmm.covariances_[cluster]
            
            # Mahalanobis distance
            diff = sample - mean
            try:
                cov_inv = np.linalg.inv(cov)
                mahal_distances[i] = np.sqrt(diff @ cov_inv @ diff)
            except np.linalg.LinAlgError:
                # Use pseudo-inverse if singular
                cov_inv = np.linalg.pinv(cov)
                mahal_distances[i] = np.sqrt(diff @ cov_inv @ diff)
        
        return mahal_distances
    
    def _compute_combined_scores(
        self,
        log_probs: np.ndarray,
        mahal_distances: np.ndarray
    ) -> np.ndarray:
        """
        Combine log probabilities and Mahalanobis distances into unified score.
        
        Args:
            log_probs: Log probability densities
            mahal_distances: Mahalanobis distances
            
        Returns:
            Combined anomaly scores (normalized to [0, 1])
        """
        # Normalize log probabilities (invert so higher = more anomalous)
        log_probs_norm = (log_probs.max() - log_probs) / (log_probs.max() - log_probs.min() + 1e-8)
        
        # Normalize Mahalanobis distances
        mahal_norm = (mahal_distances - mahal_distances.min()) / (
            mahal_distances.max() - mahal_distances.min() + 1e-8
        )
        
        # Combine (equal weighting)
        combined = 0.5 * log_probs_norm + 0.5 * mahal_norm
        
        return combined
    
    def predict(
        self,
        data: Union[pd.DataFrame, np.ndarray],
        return_proba: bool = False
    ) -> Union[GMMDetectionResult, Tuple[np.ndarray, np.ndarray]]:
        """
        Detect anomalies in new data.
        
        Args:
            data: Input data to check for anomalies
            return_proba: If True, return (anomalies, probabilities) tuple
            
        Returns:
            GMMDetectionResult object or (anomalies, probabilities) tuple
        """
        if not self.is_fitted:
            raise ValueError("Detector must be fitted before prediction")
        
        # Convert to numpy if needed
        if isinstance(data, pd.DataFrame):
            data_array = data.values
        else:
            data_array = np.array(data)
        
        # Scale data
        data_scaled = self.scaler.transform(data_array)
        
        # Apply PCA if used during training
        if self.pca is not None:
            data_scaled = self.pca.transform(data_scaled)
        
        # Compute log probabilities
        log_probs = self.gmm.score_samples(data_scaled)
        
        # Compute Mahalanobis distances
        mahal_distances = self._compute_mahalanobis_distances(data_scaled)
        
        # Get cluster assignments
        cluster_assignments = self.gmm.predict(data_scaled)
        
        # Detect anomalies based on threshold method
        if self.threshold_method == 'probability':
            anomalies = log_probs < self.log_prob_threshold
            anomaly_scores = (self.log_prob_threshold - log_probs) / (
                self.log_prob_threshold - log_probs.min() + 1e-8
            )
        elif self.threshold_method == 'mahalanobis':
            anomalies = mahal_distances > self.mahalanobis_threshold
            anomaly_scores = mahal_distances / (mahal_distances.max() + 1e-8)
        else:  # combined
            combined_scores = self._compute_combined_scores(log_probs, mahal_distances)
            anomalies = combined_scores > self.combined_threshold
            anomaly_scores = combined_scores
        
        # Clip anomaly scores to [0, 1]
        anomaly_scores = np.clip(anomaly_scores, 0, 1)
        
        if return_proba:
            return anomalies, anomaly_scores
        
        # Create detailed result
        result = GMMDetectionResult(
            anomalies=anomalies,
            log_probabilities=log_probs,
            mahalanobis_distances=mahal_distances,
            cluster_assignments=cluster_assignments,
            anomaly_scores=anomaly_scores,
            metadata={
                'n_anomalies': np.sum(anomalies),
                'anomaly_rate': np.mean(anomalies),
                'mean_log_prob': np.mean(log_probs),
                'mean_mahal_distance': np.mean(mahal_distances),
                'anomaly_indices': np.where(anomalies)[0].tolist(),
                'threshold_used': self.threshold_method,
                'cluster_distribution': {
                    int(i): int(np.sum(cluster_assignments == i))
                    for i in range(self.n_components)
                }
            }
        )
        
        return result
    
    def predict_proba(self, data: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Predict probability of belonging to each Gaussian component.
        
        Args:
            data: Input data
            
        Returns:
            Array of shape (n_samples, n_components) with probabilities
        """
        if not self.is_fitted:
            raise ValueError("Detector must be fitted before prediction")
        
        # Convert to numpy if needed
        if isinstance(data, pd.DataFrame):
            data_array = data.values
        else:
            data_array = np.array(data)
        
        # Scale and transform
        data_scaled = self.scaler.transform(data_array)
        if self.pca is not None:
            data_scaled = self.pca.transform(data_scaled)
        
        # Get component probabilities
        return self.gmm.predict_proba(data_scaled)
    
    def get_cluster_info(self) -> pd.DataFrame:
        """
        Get information about fitted GMM components.
        
        Returns:
            DataFrame with component statistics
        """
        if not self.is_fitted:
            raise ValueError("Detector must be fitted first")
        
        info = []
        for i in range(self.n_components):
            component_info = {
                'component': i,
                'weight': self.gmm.weights_[i],
                'mean_norm': np.linalg.norm(self.gmm.means_[i])
            }
            
            # Add covariance info
            if self.covariance_type == 'full':
                cov = self.gmm.covariances_[i]
                component_info['det_cov'] = np.linalg.det(cov)
                component_info['trace_cov'] = np.trace(cov)
            elif self.covariance_type == 'diag':
                component_info['mean_variance'] = np.mean(self.gmm.covariances_[i])
            elif self.covariance_type == 'spherical':
                component_info['variance'] = self.gmm.covariances_[i]
            
            info.append(component_info)
        
        return pd.DataFrame(info)
    
    def save_model(self, filepath: str):
        """Save fitted model to disk."""
        if not self.is_fitted:
            raise ValueError("Cannot save unfitted model")
        
        model_dict = {
            'gmm': self.gmm,
            'scaler': self.scaler,
            'pca': self.pca,
            'log_prob_threshold': self.log_prob_threshold,
            'mahalanobis_threshold': self.mahalanobis_threshold,
            'combined_threshold': self.combined_threshold,
            'params': {
                'n_components': self.n_components,
                'covariance_type': self.covariance_type,
                'contamination': self.contamination,
                'threshold_method': self.threshold_method,
                'use_pca': self.use_pca
            }
        }
        
        joblib.dump(model_dict, filepath)
        logger.info(f"Model saved to {filepath}")
    
    @classmethod
    def load_model(cls, filepath: str) -> 'GMMStatisticalDetector':
        """Load fitted model from disk."""
        model_dict = joblib.load(filepath)
        
        # Create instance
        detector = cls(**model_dict['params'])
        
        # Restore components
        detector.gmm = model_dict['gmm']
        detector.scaler = model_dict['scaler']
        detector.pca = model_dict['pca']
        detector.log_prob_threshold = model_dict['log_prob_threshold']
        detector.mahalanobis_threshold = model_dict['mahalanobis_threshold']
        detector.combined_threshold = model_dict['combined_threshold']
        detector.is_fitted = True
        
        logger.info(f"Model loaded from {filepath}")
        return detector


if __name__ == "__main__":
    logger.info("=== GMM Statistical Anomaly Detector - Demo ===\n")
    
    # Generate synthetic supply chain data
    np.random.seed(42)
    
    # Create multi-modal normal data (3 supplier performance clusters)
    n_samples = 1000
    n_features = 6
    
    # Cluster 1: High performers
    cluster1 = np.random.randn(300, n_features) * 0.5 + np.array([8, 9, 8.5, 9, 8, 8.5])
    
    # Cluster 2: Medium performers
    cluster2 = np.random.randn(400, n_features) * 0.7 + np.array([6, 6.5, 6, 7, 6.5, 6])
    
    # Cluster 3: Low performers
    cluster3 = np.random.randn(250, n_features) * 0.6 + np.array([4, 4.5, 4, 5, 4.5, 4])
    
    # Anomalies: unexpected behavior
    anomalies = np.random.randn(50, n_features) * 2 + np.array([2, 2, 9, 2, 9, 2])
    
    # Combine data
    data = np.vstack([cluster1, cluster2, cluster3, anomalies])
    np.random.shuffle(data)
    
    # Create DataFrame
    df = pd.DataFrame(
        data,
        columns=['on_time_delivery', 'quality_score', 'cost_efficiency',
                'lead_time_performance', 'flexibility', 'reliability']
    )
    
    # Initialize detector
    logger.info("Initializing GMM detector with 3 components...")
    detector = GMMStatisticalDetector(
        n_components=3,
        covariance_type='full',
        contamination=0.05,
        threshold_method='combined'
    )
    
    # Fit on first 900 samples (training)
    logger.info("Fitting GMM on training data...")
    train_metrics = detector.fit(df[:900])
    
    # Show cluster info
    logger.info("\n=== Cluster Information ===")
    cluster_info = detector.get_cluster_info()
    print(cluster_info.to_string())
    
    # Detect anomalies on all data
    logger.info("\n=== Anomaly Detection ===")
    results = detector.predict(df)
    
    logger.info(f"\nAnomalies detected: {results.metadata['n_anomalies']}")
    logger.info(f"Anomaly rate: {results.metadata['anomaly_rate']:.2%}")
    logger.info(f"Mean log probability: {results.metadata['mean_log_prob']:.4f}")
    logger.info(f"Mean Mahalanobis distance: {results.metadata['mean_mahal_distance']:.4f}")
    
    logger.info("\nCluster distribution:")
    for cluster, count in results.metadata['cluster_distribution'].items():
        logger.info(f"  Cluster {cluster}: {count} samples")
    
    # Show top 10 anomalies
    logger.info("\n=== Top 10 Anomalies ===")
    top_anomaly_indices = np.argsort(results.anomaly_scores)[-10:][::-1]
    for idx in top_anomaly_indices:
        logger.info(
            f"Index {idx}: score={results.anomaly_scores[idx]:.4f}, "
            f"log_prob={results.log_probabilities[idx]:.4f}, "
            f"mahal_dist={results.mahalanobis_distances[idx]:.4f}"
        )
    
    # Test model save/load
    logger.info("\n=== Testing Model Persistence ===")
    detector.save_model('/tmp/gmm_detector.pkl')
    loaded_detector = GMMStatisticalDetector.load_model('/tmp/gmm_detector.pkl')
    logger.info("Model saved and loaded successfully!")

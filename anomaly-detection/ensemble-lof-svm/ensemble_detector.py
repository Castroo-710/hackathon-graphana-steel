"""
Ensemble Anomaly Detection: Local Outlier Factor + One-Class SVM
For sparse, high-dimensional supplier and route performance data.
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import TruncatedSVD
from scipy.sparse import issparse
import pickle
import logging
from typing import Dict, List, Tuple, Optional, Union
from enum import Enum

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VotingStrategy(Enum):
    """Voting strategies for ensemble."""
    MAJORITY = "majority"
    WEIGHTED = "weighted"
    UNANIMOUS = "unanimous"
    ANY = "any"


class EnsembleAnomalyDetector:
    """
    Ensemble anomaly detector combining LOF and One-Class SVM.
    
    - LOF: Detects local density deviations
    - One-Class SVM: Establishes global normal behavior boundaries
    - Ensemble: Combines predictions for robustness
    
    Designed for sparse, high-dimensional data common in supplier
    and route performance metrics.
    """
    
    def __init__(
        self,
        lof_neighbors: int = 20,
        lof_contamination: float = 0.1,
        lof_metric: str = 'minkowski',
        svm_nu: float = 0.1,
        svm_kernel: str = 'rbf',
        svm_gamma: str = 'scale',
        voting_strategy: str = 'weighted',
        voting_threshold: float = 0.5,
        lof_weight: float = 0.5,
        svm_weight: float = 0.5,
        use_dimensionality_reduction: bool = False,
        n_components: Optional[int] = None,
        handle_sparse: bool = True
    ):
        """
        Initialize ensemble detector.
        
        Args:
            lof_neighbors: Number of neighbors for LOF
            lof_contamination: Expected proportion of outliers for LOF
            lof_metric: Distance metric for LOF
            svm_nu: Upper bound on fraction of outliers for SVM
            svm_kernel: Kernel type for SVM
            svm_gamma: Kernel coefficient for SVM
            voting_strategy: Strategy for combining predictions
            voting_threshold: Threshold for weighted voting
            lof_weight: Weight for LOF predictions
            svm_weight: Weight for SVM predictions
            use_dimensionality_reduction: Whether to reduce dimensions
            n_components: Number of components for SVD
            handle_sparse: Whether to handle sparse matrices efficiently
        """
        self.lof_neighbors = lof_neighbors
        self.lof_contamination = lof_contamination
        self.lof_metric = lof_metric
        self.svm_nu = svm_nu
        self.svm_kernel = svm_kernel
        self.svm_gamma = svm_gamma
        self.voting_strategy = VotingStrategy(voting_strategy)
        self.voting_threshold = voting_threshold
        self.lof_weight = lof_weight
        self.svm_weight = svm_weight
        self.use_dimensionality_reduction = use_dimensionality_reduction
        self.n_components = n_components
        self.handle_sparse = handle_sparse
        
        # Initialize models
        self.lof = None
        self.svm = None
        self.scaler = StandardScaler(with_mean=not handle_sparse)
        self.svd = None
        self.is_fitted = False
        
        # Metrics
        self.feature_names = None
        self.anomaly_threshold = None
        
    def _initialize_models(self):
        """Initialize LOF and SVM models."""
        # Local Outlier Factor
        self.lof = LocalOutlierFactor(
            n_neighbors=self.lof_neighbors,
            contamination=self.lof_contamination,
            metric=self.lof_metric,
            novelty=True,  # Enable predict method
            n_jobs=-1
        )
        
        # One-Class SVM
        self.svm = OneClassSVM(
            nu=self.svm_nu,
            kernel=self.svm_kernel,
            gamma=self.svm_gamma
        )
        
        logger.info("Models initialized: LOF and One-Class SVM")
    
    def fit(
        self,
        data: Union[pd.DataFrame, np.ndarray],
        sample_weight: Optional[np.ndarray] = None
    ) -> Dict:
        """
        Train both LOF and SVM models.
        
        Args:
            data: Training data (normal behavior examples)
            sample_weight: Optional sample weights
            
        Returns:
            Training metrics
        """
        logger.info("Training ensemble anomaly detector...")
        
        # Convert to appropriate format
        if isinstance(data, pd.DataFrame):
            self.feature_names = data.columns.tolist()
            data_array = data.values
        else:
            data_array = np.array(data)
            self.feature_names = [f"feature_{i}" for i in range(data_array.shape[1])]
        
        # Check if data is sparse
        is_sparse_data = issparse(data_array)
        
        # Scale data
        if is_sparse_data and self.handle_sparse:
            logger.info("Handling sparse data efficiently")
            data_scaled = self.scaler.fit_transform(data_array)
        else:
            if is_sparse_data:
                data_array = data_array.toarray()
            data_scaled = self.scaler.fit_transform(data_array)
        
        # Optional dimensionality reduction
        if self.use_dimensionality_reduction:
            n_comp = self.n_components or min(50, data_array.shape[1] // 2)
            logger.info(f"Reducing dimensions to {n_comp} components")
            self.svd = TruncatedSVD(n_components=n_comp, random_state=42)
            data_scaled = self.svd.fit_transform(data_scaled)
            explained_var = self.svd.explained_variance_ratio_.sum()
            logger.info(f"Explained variance: {explained_var:.2%}")
        
        # Initialize models
        self._initialize_models()
        
        # Train LOF
        logger.info("Training Local Outlier Factor...")
        self.lof.fit(data_scaled)
        
        # Get LOF scores for reference
        lof_scores = -self.lof.negative_outlier_factor_
        logger.info(f"LOF scores - Mean: {lof_scores.mean():.4f}, Std: {lof_scores.std():.4f}")
        
        # Train One-Class SVM
        logger.info("Training One-Class SVM...")
        self.svm.fit(data_scaled, sample_weight=sample_weight)
        
        # Get decision function scores
        svm_scores = -self.svm.decision_function(data_scaled)
        logger.info(f"SVM scores - Mean: {svm_scores.mean():.4f}, Std: {svm_scores.std():.4f}")
        
        self.is_fitted = True
        logger.info("Ensemble training complete")
        
        return {
            'lof_stats': {
                'mean_score': float(lof_scores.mean()),
                'std_score': float(lof_scores.std()),
                'n_neighbors': self.lof_neighbors
            },
            'svm_stats': {
                'mean_score': float(svm_scores.mean()),
                'std_score': float(svm_scores.std()),
                'n_support': int(self.svm.support_.shape[0])
            },
            'dimensionality': {
                'original': data_array.shape[1],
                'reduced': data_scaled.shape[1] if self.svd else data_array.shape[1]
            }
        }
    
    def predict(
        self,
        data: Union[pd.DataFrame, np.ndarray],
        return_scores: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, Dict]]:
        """
        Detect anomalies using ensemble approach.
        
        Args:
            data: Input data for prediction
            return_scores: Whether to return detailed scores
            
        Returns:
            Anomaly predictions (-1 for anomaly, 1 for normal)
            Optionally also returns score dictionary
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        # Convert to array
        if isinstance(data, pd.DataFrame):
            data_array = data.values
        else:
            data_array = np.array(data)
        
        # Check sparsity
        is_sparse_data = issparse(data_array)
        if is_sparse_data and not self.handle_sparse:
            data_array = data_array.toarray()
        
        # Scale data
        data_scaled = self.scaler.transform(data_array)
        
        # Apply dimensionality reduction if used
        if self.svd is not None:
            data_scaled = self.svd.transform(data_scaled)
        
        # Get predictions from both models
        lof_predictions = self.lof.predict(data_scaled)
        svm_predictions = self.svm.predict(data_scaled)
        
        # Get anomaly scores
        lof_scores = -self.lof.score_samples(data_scaled)
        svm_scores = -self.svm.decision_function(data_scaled)
        
        # Normalize scores to [0, 1]
        lof_scores_norm = self._normalize_scores(lof_scores)
        svm_scores_norm = self._normalize_scores(svm_scores)
        
        # Ensemble voting
        if self.voting_strategy == VotingStrategy.MAJORITY:
            # Simple majority vote
            ensemble_predictions = self._majority_vote(lof_predictions, svm_predictions)
        elif self.voting_strategy == VotingStrategy.WEIGHTED:
            # Weighted combination of scores
            combined_scores = (
                self.lof_weight * lof_scores_norm +
                self.svm_weight * svm_scores_norm
            )
            ensemble_predictions = np.where(
                combined_scores > self.voting_threshold, -1, 1
            )
        elif self.voting_strategy == VotingStrategy.UNANIMOUS:
            # Both must agree
            ensemble_predictions = np.where(
                (lof_predictions == -1) & (svm_predictions == -1), -1, 1
            )
        elif self.voting_strategy == VotingStrategy.ANY:
            # Either can flag anomaly
            ensemble_predictions = np.where(
                (lof_predictions == -1) | (svm_predictions == -1), -1, 1
            )
        else:
            raise ValueError(f"Unknown voting strategy: {self.voting_strategy}")
        
        if return_scores:
            # Compute combined scores
            combined_scores = (
                self.lof_weight * lof_scores_norm +
                self.svm_weight * svm_scores_norm
            )
            
            scores = {
                'lof_predictions': lof_predictions,
                'svm_predictions': svm_predictions,
                'lof_scores': lof_scores,
                'svm_scores': svm_scores,
                'lof_scores_normalized': lof_scores_norm,
                'svm_scores_normalized': svm_scores_norm,
                'combined_scores': combined_scores,
                'ensemble_predictions': ensemble_predictions,
                'anomaly_indices': np.where(ensemble_predictions == -1)[0].tolist(),
                'agreement_rate': float(np.mean(lof_predictions == svm_predictions))
            }
            return ensemble_predictions, scores
        
        return ensemble_predictions
    
    def _normalize_scores(self, scores: np.ndarray) -> np.ndarray:
        """Normalize scores to [0, 1] range."""
        min_score = np.min(scores)
        max_score = np.max(scores)
        if max_score - min_score == 0:
            return np.zeros_like(scores)
        return (scores - min_score) / (max_score - min_score)
    
    def _majority_vote(
        self,
        lof_pred: np.ndarray,
        svm_pred: np.ndarray
    ) -> np.ndarray:
        """Simple majority voting."""
        # Count votes for anomaly (-1)
        anomaly_votes = (lof_pred == -1).astype(int) + (svm_pred == -1).astype(int)
        return np.where(anomaly_votes >= 1, -1, 1)
    
    def predict_proba(self, data: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """
        Return anomaly probabilities.
        
        Args:
            data: Input data
            
        Returns:
            Anomaly probabilities (0 to 1)
        """
        _, scores = self.predict(data, return_scores=True)
        return scores['combined_scores']
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        Estimate feature importance based on SVM support vectors.
        
        Returns:
            DataFrame with approximate feature importance
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")
        
        if self.svm_kernel != 'linear':
            logger.warning(
                "Feature importance is approximate for non-linear kernels"
            )
        
        # Approximate importance using support vector statistics
        support_vectors = self.svm.support_vectors_
        
        # Calculate feature variance in support vectors
        if self.svd is not None:
            # If dimensionality reduction was used, transform back
            importance_scores = np.var(support_vectors, axis=0)
            # Approximate original space importance
            original_importance = np.abs(self.svd.components_.T).dot(importance_scores)
        else:
            original_importance = np.var(support_vectors, axis=0)
        
        # Normalize
        original_importance = original_importance / (original_importance.sum() + 1e-8)
        
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': original_importance
        }).sort_values('importance', ascending=False)
        
        return importance_df
    
    def get_anomaly_explanation(
        self,
        data: Union[pd.DataFrame, np.ndarray],
        instance_idx: int
    ) -> Dict:
        """
        Explain why a specific instance was flagged as anomaly.
        
        Args:
            data: Input data
            instance_idx: Index of instance to explain
            
        Returns:
            Dictionary with explanation details
        """
        predictions, scores = self.predict(data, return_scores=True)
        
        if isinstance(data, pd.DataFrame):
            data_array = data.values
        else:
            data_array = np.array(data)
        
        instance = data_array[instance_idx:instance_idx+1]
        
        explanation = {
            'instance_index': instance_idx,
            'is_anomaly': predictions[instance_idx] == -1,
            'lof_flagged': scores['lof_predictions'][instance_idx] == -1,
            'svm_flagged': scores['svm_predictions'][instance_idx] == -1,
            'lof_score': float(scores['lof_scores'][instance_idx]),
            'svm_score': float(scores['svm_scores'][instance_idx]),
            'combined_score': float(scores['combined_scores'][instance_idx]),
            'contributing_features': self._get_contributing_features(instance)
        }
        
        return explanation
    
    def _get_contributing_features(
        self,
        instance: np.ndarray
    ) -> List[Dict[str, Union[str, float]]]:
        """Identify features contributing most to anomaly score."""
        # Scale instance
        instance_scaled = self.scaler.transform(instance)
        
        if self.svd is not None:
            instance_scaled = self.svd.transform(instance_scaled)
        
        # Get distance to normal region for each feature
        feature_deviations = np.abs(instance_scaled[0])
        
        # Sort by deviation
        sorted_indices = np.argsort(feature_deviations)[::-1]
        
        contributing = []
        for idx in sorted_indices[:5]:  # Top 5 features
            if self.svd is not None:
                # Map back to original features (approximate)
                original_contrib = np.abs(self.svd.components_[idx])
                top_original_idx = np.argmax(original_contrib)
                feature_name = self.feature_names[top_original_idx]
            else:
                feature_name = self.feature_names[idx]
            
            contributing.append({
                'feature': feature_name,
                'deviation_score': float(feature_deviations[idx])
            })
        
        return contributing
    
    def save_model(self, filepath: str):
        """Save the trained model to disk."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
        
        model_data = {
            'lof': self.lof,
            'svm': self.svm,
            'scaler': self.scaler,
            'svd': self.svd,
            'feature_names': self.feature_names,
            'config': {
                'lof_neighbors': self.lof_neighbors,
                'lof_contamination': self.lof_contamination,
                'lof_metric': self.lof_metric,
                'svm_nu': self.svm_nu,
                'svm_kernel': self.svm_kernel,
                'svm_gamma': self.svm_gamma,
                'voting_strategy': self.voting_strategy.value,
                'voting_threshold': self.voting_threshold,
                'lof_weight': self.lof_weight,
                'svm_weight': self.svm_weight,
                'use_dimensionality_reduction': self.use_dimensionality_reduction,
                'n_components': self.n_components,
                'handle_sparse': self.handle_sparse
            }
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        logger.info(f"Model saved to {filepath}")
    
    @classmethod
    def load_model(cls, filepath: str) -> 'EnsembleAnomalyDetector':
        """Load a trained model from disk."""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        # Create instance with saved config
        config = model_data['config']
        detector = cls(**config)
        
        # Load components
        detector.lof = model_data['lof']
        detector.svm = model_data['svm']
        detector.scaler = model_data['scaler']
        detector.svd = model_data['svd']
        detector.feature_names = model_data['feature_names']
        detector.is_fitted = True
        
        logger.info(f"Model loaded from {filepath}")
        
        return detector
    
    def set_voting_strategy(
        self,
        strategy: str,
        threshold: Optional[float] = None
    ):
        """
        Change voting strategy.
        
        Args:
            strategy: New voting strategy
            threshold: New threshold if applicable
        """
        self.voting_strategy = VotingStrategy(strategy)
        if threshold is not None:
            self.voting_threshold = threshold
        
        logger.info(f"Voting strategy updated to: {strategy}")
    
    def get_metrics(self) -> Dict:
        """Get model metrics and configuration."""
        return {
            'is_fitted': self.is_fitted,
            'n_features': len(self.feature_names) if self.feature_names else 0,
            'lof': {
                'n_neighbors': self.lof_neighbors,
                'contamination': self.lof_contamination,
                'metric': self.lof_metric
            },
            'svm': {
                'nu': self.svm_nu,
                'kernel': self.svm_kernel,
                'n_support_vectors': int(self.svm.support_.shape[0]) if self.is_fitted else 0
            },
            'ensemble': {
                'voting_strategy': self.voting_strategy.value,
                'lof_weight': self.lof_weight,
                'svm_weight': self.svm_weight
            },
            'dimensionality_reduction': self.use_dimensionality_reduction
        }


if __name__ == "__main__":
    logger.info("Ensemble Anomaly Detector - Example Usage")
    
    # Generate synthetic high-dimensional sparse data
    np.random.seed(42)
    n_samples = 500
    n_features = 50
    
    # Normal data (sparse)
    normal_data = np.random.randn(n_samples, n_features)
    # Make it sparse by zeroing out many values
    normal_data[np.abs(normal_data) < 1.0] = 0
    
    # Add anomalies
    n_anomalies = 50
    anomaly_data = np.random.randn(n_anomalies, n_features) * 3
    anomaly_data[np.abs(anomaly_data) < 1.5] = 0
    
    # Combine
    all_data = np.vstack([normal_data, anomaly_data])
    
    feature_names = [f'metric_{i}' for i in range(n_features)]
    df = pd.DataFrame(all_data, columns=feature_names)
    
    # Split into train (normal) and test (normal + anomalies)
    train_data = df[:n_samples]
    test_data = df
    
    # Initialize ensemble
    ensemble = EnsembleAnomalyDetector(
        lof_neighbors=20,
        svm_nu=0.1,
        voting_strategy='weighted',
        voting_threshold=0.5,
        use_dimensionality_reduction=True,
        n_components=20,
        handle_sparse=True
    )
    
    # Train
    training_results = ensemble.fit(train_data)
    logger.info(f"\nTraining results: {training_results}")
    
    # Predict
    predictions, scores = ensemble.predict(test_data, return_scores=True)
    
    # Results
    logger.info(f"\n=== Detection Results ===")
    logger.info(f"Total samples: {len(predictions)}")
    logger.info(f"Anomalies detected: {(predictions == -1).sum()}")
    logger.info(f"Detection rate: {(predictions == -1).mean():.2%}")
    logger.info(f"LOF-SVM agreement: {scores['agreement_rate']:.2%}")
    
    # Show top anomalies
    top_anomalies = scores['anomaly_indices'][:5]
    logger.info(f"\nTop anomaly indices: {top_anomalies}")
    
    # Explain first anomaly
    if top_anomalies:
        explanation = ensemble.get_anomaly_explanation(test_data, top_anomalies[0])
        logger.info(f"\nAnomaly Explanation for index {top_anomalies[0]}:")
        logger.info(f"  LOF flagged: {explanation['lof_flagged']}")
        logger.info(f"  SVM flagged: {explanation['svm_flagged']}")
        logger.info(f"  Combined score: {explanation['combined_score']:.4f}")
        logger.info(f"  Top contributing features:")
        for feat in explanation['contributing_features'][:3]:
            logger.info(f"    - {feat['feature']}: {feat['deviation_score']:.4f}")

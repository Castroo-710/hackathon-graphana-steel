"""
K-Means Clustering-Based Risk Scoring System

Groups suppliers by performance similarity, then applies weighted scoring across
multiple dimensions: delivery punctuality, quality metrics, sustainability compliance,
and financial stability.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')


@dataclass
class RiskDimension:
    """Represents a risk dimension with its weight and scoring function"""
    name: str
    weight: float
    min_value: float = 0.0
    max_value: float = 1.0
    invert: bool = False  # True if higher values mean lower risk


class ClusteringRiskScorer:
    """
    K-Means Clustering-Based Risk Scoring System
    
    This system groups suppliers by performance similarity using k-means clustering,
    then applies weighted scoring across multiple dimensions to generate composite
    risk scores. Suppliers are compared against their cluster peers for more
    contextual risk assessment.
    
    Risk Dimensions:
    - Delivery Punctuality (30% weight)
    - Quality Metrics (25% weight)
    - Sustainability Compliance (20% weight)
    - Financial Stability (25% weight)
    
    Example:
        >>> scorer = ClusteringRiskScorer(n_clusters=5)
        >>> scorer.fit(supplier_data)
        >>> risk_scores = scorer.predict(new_suppliers)
        >>> print(f"High Risk Suppliers: {risk_scores[risk_scores['risk_level'] == 'high']}")
    """
    
    def __init__(self,
                 n_clusters: int = 5,
                 random_state: int = 42,
                 custom_weights: Optional[Dict[str, float]] = None):
        """
        Initialize the Clustering Risk Scorer
        
        Args:
            n_clusters: Number of supplier clusters to create
            random_state: Random seed for reproducibility
            custom_weights: Optional custom dimension weights
        """
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.kmeans = None
        self.scaler = StandardScaler()
        self.cluster_profiles = {}
        self.is_fitted = False
        
        # Define risk dimensions with default weights
        self.dimensions = self._setup_dimensions(custom_weights)
        
        # Risk thresholds
        self.risk_thresholds = {
            'low': (0, 0.3),
            'moderate': (0.3, 0.6),
            'high': (0.6, 0.8),
            'critical': (0.8, 1.0)
        }
    
    def _setup_dimensions(self, custom_weights: Optional[Dict[str, float]] = None) -> Dict[str, RiskDimension]:
        """Setup risk dimensions with weights"""
        default_weights = {
            'delivery_punctuality': 0.30,
            'quality_metrics': 0.25,
            'sustainability_compliance': 0.20,
            'financial_stability': 0.25
        }
        
        if custom_weights:
            total_weight = sum(custom_weights.values())
            if abs(total_weight - 1.0) > 0.01:
                raise ValueError(f"Weights must sum to 1.0, got {total_weight}")
            weights = custom_weights
        else:
            weights = default_weights
        
        dimensions = {
            'delivery_punctuality': RiskDimension(
                name='delivery_punctuality',
                weight=weights['delivery_punctuality'],
                invert=True  # Higher punctuality = lower risk
            ),
            'quality_metrics': RiskDimension(
                name='quality_metrics',
                weight=weights['quality_metrics'],
                invert=True  # Higher quality = lower risk
            ),
            'sustainability_compliance': RiskDimension(
                name='sustainability_compliance',
                weight=weights['sustainability_compliance'],
                invert=True  # Higher compliance = lower risk
            ),
            'financial_stability': RiskDimension(
                name='financial_stability',
                weight=weights['financial_stability'],
                invert=True  # Higher stability = lower risk
            )
        }
        
        return dimensions
    
    def _extract_features(self, data: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
        """
        Extract and validate features from data
        
        Args:
            data: DataFrame with supplier performance data
            
        Returns:
            Tuple of (feature matrix, feature names)
        """
        expected_features = [
            'delivery_punctuality',
            'quality_metrics',
            'sustainability_compliance',
            'financial_stability'
        ]
        
        # Check for required features
        missing_features = [f for f in expected_features if f not in data.columns]
        if missing_features:
            raise ValueError(f"Missing required features: {missing_features}")
        
        # Extract feature matrix
        features = data[expected_features].values
        
        # Handle missing values
        if np.isnan(features).any():
            # Fill with median values
            for i in range(features.shape[1]):
                col_median = np.nanmedian(features[:, i])
                features[np.isnan(features[:, i]), i] = col_median
        
        return features, expected_features
    
    def fit(self, data: pd.DataFrame, optimize_clusters: bool = False) -> 'ClusteringRiskScorer':
        """
        Fit the clustering model and establish cluster profiles
        
        Args:
            data: DataFrame with supplier performance data
            optimize_clusters: Whether to optimize number of clusters using silhouette score
            
        Returns:
            Self for method chaining
        """
        # Extract features
        features, feature_names = self._extract_features(data)
        
        # Normalize features
        features_scaled = self.scaler.fit_transform(features)
        
        # Optimize number of clusters if requested
        if optimize_clusters:
            self.n_clusters = self._optimize_clusters(features_scaled)
        
        # Fit K-Means
        self.kmeans = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init=10
        )
        cluster_labels = self.kmeans.fit_predict(features_scaled)
        
        # Build cluster profiles
        self._build_cluster_profiles(data, cluster_labels, feature_names)
        
        self.is_fitted = True
        return self
    
    def _optimize_clusters(self, features: np.ndarray, max_clusters: int = 10) -> int:
        """
        Optimize number of clusters using silhouette score
        
        Args:
            features: Scaled feature matrix
            max_clusters: Maximum number of clusters to try
            
        Returns:
            Optimal number of clusters
        """
        silhouette_scores = []
        cluster_range = range(2, min(max_clusters + 1, len(features) // 2))
        
        for n in cluster_range:
            kmeans_temp = KMeans(n_clusters=n, random_state=self.random_state, n_init=10)
            labels = kmeans_temp.fit_predict(features)
            score = silhouette_score(features, labels)
            silhouette_scores.append(score)
        
        optimal_idx = np.argmax(silhouette_scores)
        optimal_clusters = list(cluster_range)[optimal_idx]
        
        return optimal_clusters
    
    def _build_cluster_profiles(self, data: pd.DataFrame, 
                               cluster_labels: np.ndarray,
                               feature_names: List[str]):
        """
        Build statistical profiles for each cluster
        
        Args:
            data: Original data
            cluster_labels: Cluster assignments
            feature_names: Names of features
        """
        data_with_clusters = data.copy()
        data_with_clusters['cluster'] = cluster_labels
        
        for cluster_id in range(self.n_clusters):
            cluster_data = data_with_clusters[data_with_clusters['cluster'] == cluster_id]
            
            profile = {
                'size': len(cluster_data),
                'centroids': {},
                'std_devs': {},
                'percentiles': {}
            }
            
            for feature in feature_names:
                profile['centroids'][feature] = cluster_data[feature].mean()
                profile['std_devs'][feature] = cluster_data[feature].std()
                profile['percentiles'][feature] = {
                    'p25': cluster_data[feature].quantile(0.25),
                    'p50': cluster_data[feature].quantile(0.50),
                    'p75': cluster_data[feature].quantile(0.75)
                }
            
            # Calculate cluster risk level
            cluster_risk_scores = self._calculate_dimension_scores(cluster_data)
            avg_cluster_risk = cluster_risk_scores.mean()
            
            profile['avg_risk_score'] = avg_cluster_risk
            profile['risk_level'] = self._get_risk_level(avg_cluster_risk)
            
            self.cluster_profiles[cluster_id] = profile
    
    def _calculate_dimension_scores(self, data: pd.DataFrame) -> pd.Series:
        """
        Calculate risk scores for each dimension
        
        Args:
            data: DataFrame with performance metrics
            
        Returns:
            Series of composite risk scores
        """
        composite_scores = pd.Series(0.0, index=data.index)
        
        for dim_name, dimension in self.dimensions.items():
            if dim_name in data.columns:
                values = data[dim_name].values
                
                # Normalize to 0-1 range
                normalized = (values - dimension.min_value) / (dimension.max_value - dimension.min_value)
                normalized = np.clip(normalized, 0, 1)
                
                # Invert if higher is better
                if dimension.invert:
                    risk_scores = 1.0 - normalized
                else:
                    risk_scores = normalized
                
                # Add weighted contribution
                composite_scores += risk_scores * dimension.weight
        
        return composite_scores
    
    def _get_risk_level(self, score: float) -> str:
        """Convert numeric risk score to categorical level"""
        for level, (low, high) in self.risk_thresholds.items():
            if low <= score < high:
                return level
        return 'critical'
    
    def predict(self, data: pd.DataFrame, return_detailed: bool = True) -> pd.DataFrame:
        """
        Calculate risk scores for new suppliers
        
        Args:
            data: DataFrame with supplier performance data
            return_detailed: Whether to include detailed breakdown
            
        Returns:
            DataFrame with risk scores and classifications
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction. Call fit() first.")
        
        # Extract features
        features, feature_names = self._extract_features(data)
        
        # Normalize features
        features_scaled = self.scaler.transform(features)
        
        # Assign to clusters
        cluster_assignments = self.kmeans.predict(features_scaled)
        
        # Calculate risk scores
        results = data.copy()
        results['cluster_id'] = cluster_assignments
        
        # Calculate dimension-specific risk scores
        dimension_scores = {}
        for dim_name, dimension in self.dimensions.items():
            if dim_name in data.columns:
                values = data[dim_name].values
                normalized = (values - dimension.min_value) / (dimension.max_value - dimension.min_value)
                normalized = np.clip(normalized, 0, 1)
                
                if dimension.invert:
                    risk_scores = 1.0 - normalized
                else:
                    risk_scores = normalized
                
                dimension_scores[f'{dim_name}_risk'] = risk_scores
        
        # Calculate composite risk score
        composite_scores = self._calculate_dimension_scores(data)
        results['composite_risk_score'] = composite_scores
        results['risk_level'] = composite_scores.apply(self._get_risk_level)
        
        # Add cluster context
        results['cluster_avg_risk'] = results['cluster_id'].apply(
            lambda x: self.cluster_profiles[x]['avg_risk_score']
        )
        results['cluster_risk_level'] = results['cluster_id'].apply(
            lambda x: self.cluster_profiles[x]['risk_level']
        )
        
        # Calculate relative performance within cluster
        results['relative_to_cluster'] = (
            results['composite_risk_score'] - results['cluster_avg_risk']
        )
        
        if return_detailed:
            # Add dimension scores
            for dim_name, scores in dimension_scores.items():
                results[dim_name] = scores
            
            # Add percentile rankings within cluster
            for idx, row in results.iterrows():
                cluster_id = row['cluster_id']
                cluster_profile = self.cluster_profiles[cluster_id]
                
                for feature in feature_names:
                    value = row[feature]
                    percentiles = cluster_profile['percentiles'][feature]
                    
                    if value < percentiles['p25']:
                        percentile = '0-25'
                    elif value < percentiles['p50']:
                        percentile = '25-50'
                    elif value < percentiles['p75']:
                        percentile = '50-75'
                    else:
                        percentile = '75-100'
                    
                    results.at[idx, f'{feature}_percentile'] = percentile
        
        return results
    
    def get_cluster_summary(self) -> pd.DataFrame:
        """
        Get summary statistics for each cluster
        
        Returns:
            DataFrame with cluster profiles
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted first. Call fit().")
        
        summary_data = []
        
        for cluster_id, profile in self.cluster_profiles.items():
            row = {
                'cluster_id': cluster_id,
                'size': profile['size'],
                'avg_risk_score': profile['avg_risk_score'],
                'risk_level': profile['risk_level']
            }
            
            # Add centroid values
            for feature, value in profile['centroids'].items():
                row[f'{feature}_centroid'] = value
            
            summary_data.append(row)
        
        return pd.DataFrame(summary_data)
    
    def identify_high_risk_suppliers(self, data: pd.DataFrame, 
                                    threshold: float = 0.6) -> pd.DataFrame:
        """
        Identify suppliers with risk scores above threshold
        
        Args:
            data: DataFrame with supplier performance data
            threshold: Risk score threshold (0-1)
            
        Returns:
            DataFrame with high-risk suppliers
        """
        predictions = self.predict(data, return_detailed=True)
        high_risk = predictions[predictions['composite_risk_score'] >= threshold]
        
        return high_risk.sort_values('composite_risk_score', ascending=False)
    
    def compare_suppliers(self, supplier_ids: List[Any], 
                         data: pd.DataFrame) -> pd.DataFrame:
        """
        Compare specific suppliers and their risk profiles
        
        Args:
            supplier_ids: List of supplier identifiers
            data: DataFrame with supplier performance data
            
        Returns:
            DataFrame with comparison metrics
        """
        # Ensure supplier_id column exists
        if 'supplier_id' not in data.columns:
            data = data.copy()
            data['supplier_id'] = data.index
        
        # Filter to specified suppliers
        supplier_data = data[data['supplier_id'].isin(supplier_ids)].copy()
        
        if len(supplier_data) == 0:
            raise ValueError("No suppliers found with specified IDs")
        
        # Get predictions
        predictions = self.predict(supplier_data, return_detailed=True)
        
        return predictions
    
    def recommend_improvements(self, supplier_data: pd.Series) -> List[str]:
        """
        Generate recommendations for supplier improvement
        
        Args:
            supplier_data: Series with supplier performance metrics
            
        Returns:
            List of recommendations
        """
        recommendations = []
        
        # Check each dimension
        for dim_name, dimension in self.dimensions.items():
            if dim_name in supplier_data:
                value = supplier_data[dim_name]
                
                # Convert to risk score
                normalized = (value - dimension.min_value) / (dimension.max_value - dimension.min_value)
                normalized = np.clip(normalized, 0, 1)
                
                if dimension.invert:
                    risk_score = 1.0 - normalized
                else:
                    risk_score = normalized
                
                # Generate recommendation if high risk
                if risk_score > 0.6:
                    if dim_name == 'delivery_punctuality':
                        recommendations.append(
                            f"PRIORITY: Improve delivery punctuality (current risk: {risk_score:.2f}). "
                            "Consider process optimization or alternative logistics partners."
                        )
                    elif dim_name == 'quality_metrics':
                        recommendations.append(
                            f"PRIORITY: Address quality issues (current risk: {risk_score:.2f}). "
                            "Implement enhanced quality control measures."
                        )
                    elif dim_name == 'sustainability_compliance':
                        recommendations.append(
                            f"PRIORITY: Improve sustainability compliance (current risk: {risk_score:.2f}). "
                            "Review environmental standards and certification requirements."
                        )
                    elif dim_name == 'financial_stability':
                        recommendations.append(
                            f"CRITICAL: Financial stability concerns (current risk: {risk_score:.2f}). "
                            "Consider credit insurance or alternative suppliers."
                        )
        
        if not recommendations:
            recommendations.append("Supplier performance is within acceptable parameters. Continue monitoring.")
        
        return recommendations
    
    def export_model(self, filepath: str):
        """Export model state for later use"""
        import joblib
        
        if not self.is_fitted:
            raise ValueError("Cannot export unfitted model")
        
        model_state = {
            'kmeans': self.kmeans,
            'scaler': self.scaler,
            'cluster_profiles': self.cluster_profiles,
            'dimensions': self.dimensions,
            'n_clusters': self.n_clusters,
            'risk_thresholds': self.risk_thresholds
        }
        
        joblib.dump(model_state, filepath)
    
    def load_model(self, filepath: str):
        """Load previously exported model"""
        import joblib
        
        model_state = joblib.load(filepath)
        
        self.kmeans = model_state['kmeans']
        self.scaler = model_state['scaler']
        self.cluster_profiles = model_state['cluster_profiles']
        self.dimensions = model_state['dimensions']
        self.n_clusters = model_state['n_clusters']
        self.risk_thresholds = model_state['risk_thresholds']
        self.is_fitted = True

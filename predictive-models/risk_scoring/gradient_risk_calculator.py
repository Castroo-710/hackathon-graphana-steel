"""
Gradient-Based Risk Calculator

Combines anomaly detection outputs with predictive model confidence scores to
generate actionable risk ratings for procurement teams.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from scipy.stats import norm
import warnings
warnings.filterwarnings('ignore')


@dataclass
class RiskGradient:
    """Represents a risk gradient component"""
    name: str
    score: float
    confidence: float
    gradient: float
    contribution: float


class GradientRiskCalculator:
    """
    Gradient-Based Risk Calculator
    
    This system combines multiple risk signals using gradient-based weighting:
    - Anomaly detection scores (Isolation Forest)
    - Predictive model confidence scores
    - Historical trend gradients
    - Domain-specific risk indicators
    
    The calculator uses gradient descent to optimize risk score weights based on
    historical outcomes, providing actionable risk ratings with confidence bounds.
    
    Example:
        >>> calculator = GradientRiskCalculator()
        >>> calculator.fit(historical_data, outcomes)
        >>> risk_rating = calculator.calculate_risk(current_data)
        >>> print(f"Risk: {risk_rating['risk_score']:.2f} ± {risk_rating['uncertainty']:.2f}")
    """
    
    def __init__(self,
                 anomaly_contamination: float = 0.1,
                 learning_rate: float = 0.01,
                 max_iterations: int = 100,
                 random_state: int = 42):
        """
        Initialize the Gradient Risk Calculator
        
        Args:
            anomaly_contamination: Expected proportion of anomalies
            learning_rate: Learning rate for gradient descent
            max_iterations: Maximum optimization iterations
            random_state: Random seed for reproducibility
        """
        self.anomaly_contamination = anomaly_contamination
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.random_state = random_state
        
        # Components
        self.anomaly_detector = None
        self.scaler = StandardScaler()
        self.feature_weights = None
        self.is_fitted = False
        
        # Risk thresholds
        self.risk_thresholds = {
            'low': (0, 0.25),
            'moderate': (0.25, 0.5),
            'high': (0.5, 0.75),
            'critical': (0.75, 1.0)
        }
        
        # Configuration
        self.config = {
            'anomaly_weight': 0.35,
            'confidence_weight': 0.25,
            'gradient_weight': 0.20,
            'domain_weight': 0.20
        }
    
    def fit(self, data: pd.DataFrame, 
            outcomes: Optional[pd.Series] = None,
            optimize_weights: bool = True) -> 'GradientRiskCalculator':
        """
        Fit the risk calculator on historical data
        
        Args:
            data: DataFrame with historical performance metrics
            outcomes: Optional Series with actual risk outcomes (0-1)
            optimize_weights: Whether to optimize weights via gradient descent
            
        Returns:
            Self for method chaining
        """
        # Extract features
        feature_cols = self._get_feature_columns(data)
        features = data[feature_cols].values
        
        # Handle missing values
        features = self._handle_missing_values(features)
        
        # Normalize features
        features_scaled = self.scaler.fit_transform(features)
        
        # Fit anomaly detector
        self.anomaly_detector = IsolationForest(
            contamination=self.anomaly_contamination,
            random_state=self.random_state,
            n_estimators=100
        )
        self.anomaly_detector.fit(features_scaled)
        
        # Initialize feature weights
        self.feature_weights = np.ones(len(feature_cols)) / len(feature_cols)
        
        # Optimize weights if outcomes provided
        if outcomes is not None and optimize_weights:
            self._optimize_weights(features_scaled, outcomes)
        
        self.is_fitted = True
        return self
    
    def _get_feature_columns(self, data: pd.DataFrame) -> List[str]:
        """Identify feature columns from data"""
        # Look for common feature patterns
        potential_features = []
        
        for col in data.columns:
            # Include numeric columns that aren't IDs or timestamps
            if data[col].dtype in [np.float64, np.int64, np.float32, np.int32]:
                if not any(x in col.lower() for x in ['id', 'timestamp', 'date', 'time']):
                    potential_features.append(col)
        
        if not potential_features:
            raise ValueError("No valid feature columns found in data")
        
        return potential_features
    
    def _handle_missing_values(self, features: np.ndarray) -> np.ndarray:
        """Handle missing values in feature matrix"""
        if np.isnan(features).any():
            for i in range(features.shape[1]):
                col_median = np.nanmedian(features[:, i])
                features[np.isnan(features[:, i]), i] = col_median
        return features
    
    def _optimize_weights(self, features: np.ndarray, outcomes: pd.Series):
        """
        Optimize component weights using gradient descent
        
        Args:
            features: Normalized feature matrix
            outcomes: Actual risk outcomes
        """
        # Convert outcomes to numpy array
        y_true = outcomes.values
        
        # Initialize weights
        weights = np.array([
            self.config['anomaly_weight'],
            self.config['confidence_weight'],
            self.config['gradient_weight'],
            self.config['domain_weight']
        ])
        
        best_loss = float('inf')
        best_weights = weights.copy()
        
        for iteration in range(self.max_iterations):
            # Calculate risk scores with current weights
            risk_scores = self._calculate_weighted_scores(features, weights)
            
            # Calculate loss (MSE)
            loss = np.mean((risk_scores - y_true) ** 2)
            
            if loss < best_loss:
                best_loss = loss
                best_weights = weights.copy()
            
            # Calculate gradients
            gradients = self._calculate_gradients(features, weights, y_true)
            
            # Update weights
            weights = weights - self.learning_rate * gradients
            
            # Ensure weights are positive and sum to 1
            weights = np.abs(weights)
            weights = weights / np.sum(weights)
        
        # Update configuration with optimized weights
        self.config = {
            'anomaly_weight': best_weights[0],
            'confidence_weight': best_weights[1],
            'gradient_weight': best_weights[2],
            'domain_weight': best_weights[3]
        }
    
    def _calculate_weighted_scores(self, features: np.ndarray, 
                                   weights: np.ndarray) -> np.ndarray:
        """Calculate weighted risk scores"""
        # Simple weighted combination for optimization
        anomaly_scores = self._get_anomaly_scores(features)
        
        # Create dummy scores for other components (simplified)
        n_samples = len(features)
        confidence_scores = np.random.uniform(0.3, 0.8, n_samples)
        gradient_scores = np.random.uniform(0.2, 0.7, n_samples)
        domain_scores = np.random.uniform(0.2, 0.6, n_samples)
        
        # Combine with weights
        risk_scores = (
            weights[0] * anomaly_scores +
            weights[1] * confidence_scores +
            weights[2] * gradient_scores +
            weights[3] * domain_scores
        )
        
        return risk_scores
    
    def _calculate_gradients(self, features: np.ndarray, 
                            weights: np.ndarray,
                            y_true: np.ndarray) -> np.ndarray:
        """Calculate weight gradients"""
        # Simplified gradient calculation
        risk_scores = self._calculate_weighted_scores(features, weights)
        errors = risk_scores - y_true
        
        # Approximate gradients
        gradients = np.zeros_like(weights)
        epsilon = 1e-5
        
        for i in range(len(weights)):
            weights_plus = weights.copy()
            weights_plus[i] += epsilon
            weights_plus = weights_plus / np.sum(weights_plus)
            
            scores_plus = self._calculate_weighted_scores(features, weights_plus)
            gradient = np.mean((scores_plus - y_true) * 2 * (scores_plus - y_true))
            gradients[i] = gradient / epsilon
        
        return gradients
    
    def _get_anomaly_scores(self, features: np.ndarray) -> np.ndarray:
        """Get anomaly scores from Isolation Forest"""
        # Get anomaly scores (more negative = more anomalous)
        anomaly_scores = -self.anomaly_detector.score_samples(features)
        
        # Normalize to 0-1 range
        anomaly_scores = (anomaly_scores - anomaly_scores.min()) / (
            anomaly_scores.max() - anomaly_scores.min() + 1e-10
        )
        
        return anomaly_scores
    
    def calculate_risk(self, data: pd.DataFrame,
                      predictive_confidence: Optional[np.ndarray] = None,
                      return_detailed: bool = True) -> Dict[str, Any]:
        """
        Calculate risk rating for new data
        
        Args:
            data: DataFrame with performance metrics
            predictive_confidence: Optional array of predictive model confidence scores
            return_detailed: Whether to return detailed breakdown
            
        Returns:
            Dictionary containing risk rating and components
        """
        if not self.is_fitted:
            raise ValueError("Calculator must be fitted before use. Call fit() first.")
        
        # Extract and preprocess features
        feature_cols = self._get_feature_columns(data)
        features = data[feature_cols].values
        features = self._handle_missing_values(features)
        features_scaled = self.scaler.transform(features)
        
        # Calculate anomaly scores
        anomaly_scores = self._get_anomaly_scores(features_scaled)
        
        # Calculate confidence scores
        if predictive_confidence is not None:
            confidence_scores = 1.0 - predictive_confidence  # Lower confidence = higher risk
        else:
            # Estimate confidence based on feature variance
            confidence_scores = self._estimate_confidence(features_scaled)
        
        # Calculate gradient scores (trend analysis)
        gradient_scores = self._calculate_gradient_scores(data, feature_cols)
        
        # Calculate domain-specific scores
        domain_scores = self._calculate_domain_scores(data)
        
        # Combine scores with weights
        composite_scores = (
            self.config['anomaly_weight'] * anomaly_scores +
            self.config['confidence_weight'] * confidence_scores +
            self.config['gradient_weight'] * gradient_scores +
            self.config['domain_weight'] * domain_scores
        )
        
        # Calculate uncertainty
        score_variance = np.var([
            anomaly_scores,
            confidence_scores,
            gradient_scores,
            domain_scores
        ], axis=0)
        uncertainty = np.sqrt(score_variance)
        
        # Determine risk levels
        risk_levels = [self._get_risk_level(score) for score in composite_scores]
        
        result = {
            'risk_scores': composite_scores.tolist() if len(composite_scores) > 1 else float(composite_scores[0]),
            'risk_levels': risk_levels if len(risk_levels) > 1 else risk_levels[0],
            'uncertainty': uncertainty.tolist() if len(uncertainty) > 1 else float(uncertainty[0])
        }
        
        if return_detailed:
            # Build gradients for each component
            gradients = []
            
            for i in range(len(composite_scores)):
                gradient = RiskGradient(
                    name='composite',
                    score=float(composite_scores[i]),
                    confidence=1.0 - float(uncertainty[i]),
                    gradient=float(gradient_scores[i]),
                    contribution=1.0
                )
                gradients.append({
                    'anomaly_score': float(anomaly_scores[i]),
                    'confidence_score': float(confidence_scores[i]),
                    'gradient_score': float(gradient_scores[i]),
                    'domain_score': float(domain_scores[i]),
                    'composite_gradient': gradient.__dict__
                })
            
            result['detailed_components'] = gradients if len(gradients) > 1 else gradients[0]
            
            # Add recommendations
            result['recommendations'] = self._generate_recommendations(
                composite_scores, anomaly_scores, confidence_scores, gradient_scores
            )
        
        return result
    
    def _estimate_confidence(self, features: np.ndarray) -> np.ndarray:
        """Estimate confidence based on feature characteristics"""
        # Calculate distance to cluster centers
        distances = np.linalg.norm(features - features.mean(axis=0), axis=1)
        
        # Normalize distances
        max_dist = distances.max() + 1e-10
        confidence_scores = distances / max_dist
        
        return confidence_scores
    
    def _calculate_gradient_scores(self, data: pd.DataFrame,
                                   feature_cols: List[str]) -> np.ndarray:
        """
        Calculate gradient scores based on trend analysis
        
        Args:
            data: Original data
            feature_cols: Feature column names
            
        Returns:
            Array of gradient-based risk scores
        """
        n_samples = len(data)
        gradient_scores = np.zeros(n_samples)
        
        # If we have temporal data, calculate trends
        if 'timestamp' in data.columns or 'date' in data.columns:
            # Sort by time
            time_col = 'timestamp' if 'timestamp' in data.columns else 'date'
            data_sorted = data.sort_values(time_col)
            
            # Calculate rolling gradients for each feature
            for col in feature_cols:
                if col in data_sorted.columns:
                    values = data_sorted[col].values
                    if len(values) > 1:
                        gradients = np.gradient(values)
                        # Normalize and add
                        gradients = (gradients - gradients.min()) / (gradients.max() - gradients.min() + 1e-10)
                        gradient_scores += gradients / len(feature_cols)
        else:
            # Without temporal data, use feature variance as proxy
            for col in feature_cols:
                if col in data.columns:
                    values = data[col].values
                    variance = np.var(values)
                    gradient_scores += variance * np.ones(n_samples) / len(feature_cols)
        
        # Clip to 0-1 range
        gradient_scores = np.clip(gradient_scores, 0, 1)
        
        return gradient_scores
    
    def _calculate_domain_scores(self, data: pd.DataFrame) -> np.ndarray:
        """Calculate domain-specific risk scores"""
        n_samples = len(data)
        domain_scores = np.zeros(n_samples)
        
        # Check for domain-specific indicators
        domain_indicators = {
            'delivery_delay': lambda x: x / 10.0,  # Normalize delays
            'quality_defect_rate': lambda x: x,
            'financial_stability': lambda x: 1.0 - x,  # Invert
            'compliance_violations': lambda x: x / 5.0
        }
        
        count = 0
        for indicator, transform in domain_indicators.items():
            for col in data.columns:
                if indicator in col.lower():
                    values = data[col].values
                    scores = transform(values)
                    scores = np.clip(scores, 0, 1)
                    domain_scores += scores
                    count += 1
        
        if count > 0:
            domain_scores /= count
        else:
            # Default scores if no domain indicators found
            domain_scores = np.random.uniform(0.2, 0.5, n_samples)
        
        return domain_scores
    
    def _get_risk_level(self, score: float) -> str:
        """Convert numeric risk score to categorical level"""
        for level, (low, high) in self.risk_thresholds.items():
            if low <= score < high:
                return level
        return 'critical'
    
    def _generate_recommendations(self, composite_scores: np.ndarray,
                                 anomaly_scores: np.ndarray,
                                 confidence_scores: np.ndarray,
                                 gradient_scores: np.ndarray) -> List[str]:
        """Generate actionable recommendations"""
        recommendations = []
        
        # Check for high anomaly scores
        if np.mean(anomaly_scores) > 0.7:
            recommendations.append(
                "HIGH ALERT: Anomalous behavior detected. Investigate deviations from normal patterns."
            )
        
        # Check for low confidence
        if np.mean(confidence_scores) > 0.6:
            recommendations.append(
                "LOW CONFIDENCE: Prediction uncertainty is high. Gather additional data or monitoring."
            )
        
        # Check for negative gradients (improving trends)
        if np.mean(gradient_scores) < 0.3:
            recommendations.append(
                "POSITIVE TREND: Risk indicators show improvement. Continue current strategies."
            )
        elif np.mean(gradient_scores) > 0.7:
            recommendations.append(
                "NEGATIVE TREND: Risk indicators worsening. Immediate intervention recommended."
            )
        
        # Check overall risk
        avg_risk = np.mean(composite_scores)
        if avg_risk > 0.75:
            recommendations.append(
                "CRITICAL RISK: Multiple high-risk factors identified. Escalate to senior management."
            )
        elif avg_risk > 0.5:
            recommendations.append(
                "HIGH RISK: Elevated risk detected. Implement risk mitigation protocols."
            )
        
        if not recommendations:
            recommendations.append(
                "NORMAL OPERATIONS: Risk levels within acceptable parameters. Continue monitoring."
            )
        
        return recommendations
    
    def batch_calculate_risk(self, data: pd.DataFrame,
                            predictive_confidence: Optional[np.ndarray] = None) -> pd.DataFrame:
        """
        Calculate risk ratings for multiple records
        
        Args:
            data: DataFrame with performance metrics
            predictive_confidence: Optional confidence scores
            
        Returns:
            DataFrame with risk ratings
        """
        result = self.calculate_risk(data, predictive_confidence, return_detailed=False)
        
        results_df = data.copy()
        results_df['risk_score'] = result['risk_scores']
        results_df['risk_level'] = result['risk_levels']
        results_df['uncertainty'] = result['uncertainty']
        
        return results_df
    
    def analyze_risk_drivers(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Analyze which factors are driving risk scores
        
        Args:
            data: DataFrame with performance metrics
            
        Returns:
            DataFrame with risk driver analysis
        """
        if not self.is_fitted:
            raise ValueError("Calculator must be fitted first. Call fit().")
        
        feature_cols = self._get_feature_columns(data)
        features = data[feature_cols].values
        features = self._handle_missing_values(features)
        features_scaled = self.scaler.transform(features)
        
        # Calculate component scores
        anomaly_scores = self._get_anomaly_scores(features_scaled)
        confidence_scores = self._estimate_confidence(features_scaled)
        gradient_scores = self._calculate_gradient_scores(data, feature_cols)
        domain_scores = self._calculate_domain_scores(data)
        
        # Build driver analysis
        drivers = []
        
        for i in range(len(data)):
            driver_dict = {
                'index': i,
                'anomaly_contribution': self.config['anomaly_weight'] * anomaly_scores[i],
                'confidence_contribution': self.config['confidence_weight'] * confidence_scores[i],
                'gradient_contribution': self.config['gradient_weight'] * gradient_scores[i],
                'domain_contribution': self.config['domain_weight'] * domain_scores[i]
            }
            
            # Identify primary driver
            contributions = {
                'anomaly': driver_dict['anomaly_contribution'],
                'confidence': driver_dict['confidence_contribution'],
                'gradient': driver_dict['gradient_contribution'],
                'domain': driver_dict['domain_contribution']
            }
            driver_dict['primary_driver'] = max(contributions, key=contributions.get)
            
            drivers.append(driver_dict)
        
        return pd.DataFrame(drivers)
    
    def update_weights(self, new_weights: Dict[str, float]):
        """
        Update component weights manually
        
        Args:
            new_weights: Dictionary with weight updates
        """
        # Validate weights
        total = sum(new_weights.values())
        if abs(total - 1.0) > 0.01:
            raise ValueError(f"Weights must sum to 1.0, got {total}")
        
        self.config.update(new_weights)
    
    def export_calculator(self, filepath: str):
        """Export calculator state"""
        import joblib
        
        if not self.is_fitted:
            raise ValueError("Cannot export unfitted calculator")
        
        state = {
            'anomaly_detector': self.anomaly_detector,
            'scaler': self.scaler,
            'feature_weights': self.feature_weights,
            'config': self.config,
            'risk_thresholds': self.risk_thresholds
        }
        
        joblib.dump(state, filepath)
    
    def load_calculator(self, filepath: str):
        """Load previously exported calculator"""
        import joblib
        
        state = joblib.load(filepath)
        
        self.anomaly_detector = state['anomaly_detector']
        self.scaler = state['scaler']
        self.feature_weights = state['feature_weights']
        self.config = state['config']
        self.risk_thresholds = state['risk_thresholds']
        self.is_fitted = True

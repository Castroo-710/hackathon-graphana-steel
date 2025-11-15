"""
Risk Aggregator

Integrates multiple risk scoring approaches (Bayesian, Clustering, Gradient-based)
to provide comprehensive risk assessments for procurement teams.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
import json

from .bayesian_risk_scorer import BayesianRiskScorer
from .clustering_risk_scorer import ClusteringRiskScorer
from .gradient_risk_calculator import GradientRiskCalculator


@dataclass
class AggregatedRisk:
    """Represents an aggregated risk assessment"""
    composite_score: float
    risk_level: str
    confidence: float
    method_scores: Dict[str, float]
    method_levels: Dict[str, str]
    consensus: float
    recommendations: List[str]


class RiskAggregator:
    """
    Risk Aggregator - Unified Risk Scoring Interface
    
    Combines three complementary risk scoring approaches:
    1. Bayesian Network: Probabilistic causal relationships
    2. K-Means Clustering: Peer comparison and segmentation
    3. Gradient-based: Anomaly detection and trend analysis
    
    The aggregator provides:
    - Ensemble risk scores with confidence intervals
    - Method consensus analysis
    - Comprehensive recommendations
    - Configurable aggregation strategies
    
    Example:
        >>> aggregator = RiskAggregator()
        >>> aggregator.fit_all(training_data)
        >>> risk = aggregator.assess_risk(supplier_data)
        >>> print(f"Risk: {risk.composite_score:.2f} (Consensus: {risk.consensus:.2f})")
    """
    
    def __init__(self,
                 aggregation_method: str = 'weighted',
                 weights: Optional[Dict[str, float]] = None):
        """
        Initialize the Risk Aggregator
        
        Args:
            aggregation_method: Method to combine scores ('weighted', 'average', 'max', 'voting')
            weights: Optional custom weights for each method
        """
        self.aggregation_method = aggregation_method
        
        # Initialize individual scorers
        self.bayesian_scorer = BayesianRiskScorer()
        self.clustering_scorer = ClusteringRiskScorer()
        self.gradient_calculator = GradientRiskCalculator()
        
        # Set default weights
        self.weights = weights or {
            'bayesian': 0.35,
            'clustering': 0.35,
            'gradient': 0.30
        }
        
        # Validate weights
        total_weight = sum(self.weights.values())
        if abs(total_weight - 1.0) > 0.01:
            raise ValueError(f"Weights must sum to 1.0, got {total_weight}")
        
        self.is_fitted = False
        
        # Risk thresholds
        self.risk_thresholds = {
            'low': (0, 0.3),
            'moderate': (0.3, 0.6),
            'high': (0.6, 0.8),
            'critical': (0.8, 1.0)
        }
    
    def fit_all(self,
                data: pd.DataFrame,
                outcomes: Optional[pd.Series] = None,
                fit_bayesian: bool = True,
                fit_clustering: bool = True,
                fit_gradient: bool = True) -> 'RiskAggregator':
        """
        Fit all risk scoring models
        
        Args:
            data: Training data with performance metrics
            outcomes: Optional actual risk outcomes for optimization
            fit_bayesian: Whether to fit Bayesian network
            fit_clustering: Whether to fit clustering model
            fit_gradient: Whether to fit gradient calculator
            
        Returns:
            Self for method chaining
        """
        if fit_bayesian:
            # Bayesian network is already initialized with default structure
            pass
        
        if fit_clustering:
            self.clustering_scorer.fit(data)
        
        if fit_gradient:
            self.gradient_calculator.fit(data, outcomes)
        
        self.is_fitted = True
        return self
    
    def assess_risk(self,
                   data: pd.DataFrame,
                   return_details: bool = True) -> AggregatedRisk:
        """
        Assess risk using all methods and aggregate results
        
        Args:
            data: DataFrame with supplier/route performance data
            return_details: Whether to include detailed breakdowns
            
        Returns:
            AggregatedRisk object with composite assessment
        """
        if not self.is_fitted:
            raise ValueError("Aggregator must be fitted first. Call fit_all().")
        
        # Get individual assessments
        method_scores = {}
        method_levels = {}
        method_confidences = {}
        all_recommendations = []
        
        # Bayesian assessment
        try:
            bayesian_result = self.bayesian_scorer.calculate_risk(
                data.iloc[0].to_dict() if len(data) == 1 else data.to_dict('records')[0],
                return_detailed=return_details
            )
            method_scores['bayesian'] = bayesian_result['composite_score']
            method_levels['bayesian'] = bayesian_result['risk_level']
            method_confidences['bayesian'] = bayesian_result['confidence']
            if 'recommendations' in bayesian_result:
                all_recommendations.extend([
                    f"[Bayesian] {rec}" for rec in bayesian_result['recommendations']
                ])
        except Exception as e:
            method_scores['bayesian'] = 0.5
            method_levels['bayesian'] = 'moderate'
            method_confidences['bayesian'] = 0.5
        
        # Clustering assessment
        try:
            clustering_result = self.clustering_scorer.predict(data, return_detailed=False)
            method_scores['clustering'] = float(clustering_result['composite_risk_score'].iloc[0])
            method_levels['clustering'] = clustering_result['risk_level'].iloc[0]
            method_confidences['clustering'] = 1.0 - abs(
                clustering_result['relative_to_cluster'].iloc[0]
            )
            
            # Generate clustering recommendations
            if method_scores['clustering'] > 0.6:
                all_recommendations.append(
                    "[Clustering] Supplier performance below cluster average. Review operations."
                )
        except Exception as e:
            method_scores['clustering'] = 0.5
            method_levels['clustering'] = 'moderate'
            method_confidences['clustering'] = 0.5
        
        # Gradient assessment
        try:
            gradient_result = self.gradient_calculator.calculate_risk(
                data,
                return_detailed=return_details
            )
            
            score = gradient_result['risk_scores']
            if isinstance(score, list):
                score = score[0]
            
            level = gradient_result['risk_levels']
            if isinstance(level, list):
                level = level[0]
            
            uncertainty = gradient_result['uncertainty']
            if isinstance(uncertainty, list):
                uncertainty = uncertainty[0]
            
            method_scores['gradient'] = float(score)
            method_levels['gradient'] = level
            method_confidences['gradient'] = 1.0 - float(uncertainty)
            
            if 'recommendations' in gradient_result:
                all_recommendations.extend([
                    f"[Gradient] {rec}" for rec in gradient_result['recommendations']
                ])
        except Exception as e:
            method_scores['gradient'] = 0.5
            method_levels['gradient'] = 'moderate'
            method_confidences['gradient'] = 0.5
        
        # Aggregate scores
        composite_score = self._aggregate_scores(method_scores)
        
        # Calculate consensus
        consensus = self._calculate_consensus(method_scores, method_levels)
        
        # Determine aggregated risk level
        risk_level = self._get_risk_level(composite_score)
        
        # Calculate overall confidence
        confidence = np.mean(list(method_confidences.values()))
        
        # Generate aggregated recommendations
        recommendations = self._generate_aggregated_recommendations(
            composite_score,
            risk_level,
            method_scores,
            method_levels,
            consensus,
            all_recommendations
        )
        
        return AggregatedRisk(
            composite_score=composite_score,
            risk_level=risk_level,
            confidence=confidence,
            method_scores=method_scores,
            method_levels=method_levels,
            consensus=consensus,
            recommendations=recommendations
        )
    
    def _aggregate_scores(self, method_scores: Dict[str, float]) -> float:
        """
        Aggregate scores from different methods
        
        Args:
            method_scores: Dictionary of scores from each method
            
        Returns:
            Aggregated composite score
        """
        if self.aggregation_method == 'weighted':
            # Weighted average
            composite = sum(
                self.weights[method] * score
                for method, score in method_scores.items()
                if method in self.weights
            )
        
        elif self.aggregation_method == 'average':
            # Simple average
            composite = np.mean(list(method_scores.values()))
        
        elif self.aggregation_method == 'max':
            # Maximum (most conservative)
            composite = max(method_scores.values())
        
        elif self.aggregation_method == 'voting':
            # Voting based on risk levels
            # Convert scores to categorical and take mode
            levels = [self._get_risk_level(score) for score in method_scores.values()]
            level_scores = {
                'low': 0.15, 'moderate': 0.45, 'high': 0.7, 'critical': 0.9
            }
            most_common_level = max(set(levels), key=levels.count)
            composite = level_scores[most_common_level]
        
        else:
            raise ValueError(f"Unknown aggregation method: {self.aggregation_method}")
        
        return float(np.clip(composite, 0, 1))
    
    def _calculate_consensus(self,
                           method_scores: Dict[str, float],
                           method_levels: Dict[str, str]) -> float:
        """
        Calculate consensus among different methods
        
        Args:
            method_scores: Scores from each method
            method_levels: Risk levels from each method
            
        Returns:
            Consensus score (0-1, higher = more agreement)
        """
        # Calculate score variance
        scores = list(method_scores.values())
        score_variance = np.var(scores)
        score_consensus = 1.0 / (1.0 + score_variance * 10)
        
        # Calculate level agreement
        levels = list(method_levels.values())
        most_common_count = max([levels.count(level) for level in set(levels)])
        level_consensus = most_common_count / len(levels)
        
        # Combined consensus
        consensus = (score_consensus + level_consensus) / 2
        
        return float(consensus)
    
    def _get_risk_level(self, score: float) -> str:
        """Convert numeric risk score to categorical level"""
        for level, (low, high) in self.risk_thresholds.items():
            if low <= score < high:
                return level
        return 'critical'
    
    def _generate_aggregated_recommendations(self,
                                           composite_score: float,
                                           risk_level: str,
                                           method_scores: Dict[str, float],
                                           method_levels: Dict[str, str],
                                           consensus: float,
                                           all_recommendations: List[str]) -> List[str]:
        """Generate comprehensive recommendations based on all methods"""
        recommendations = []
        
        # Consensus-based recommendations
        if consensus < 0.5:
            recommendations.append(
                "⚠️  LOW CONSENSUS: Different methods show conflicting risk signals. "
                "Conduct deeper investigation before making decisions."
            )
        elif consensus > 0.8:
            recommendations.append(
                "✓ HIGH CONSENSUS: All methods agree on risk assessment. "
                f"Confidence in {risk_level} risk level is high."
            )
        
        # Risk level recommendations
        if risk_level == 'critical':
            recommendations.append(
                "🔴 CRITICAL RISK: Immediate executive attention required. "
                "Consider emergency procurement protocols."
            )
        elif risk_level == 'high':
            recommendations.append(
                "🟠 HIGH RISK: Urgent action needed. Activate contingency plans "
                "and increase monitoring frequency."
            )
        elif risk_level == 'moderate':
            recommendations.append(
                "🟡 MODERATE RISK: Enhanced monitoring recommended. "
                "Review supplier performance and prepare mitigation strategies."
            )
        else:
            recommendations.append(
                "🟢 LOW RISK: Continue standard procedures. "
                "Maintain regular monitoring schedule."
            )
        
        # Method-specific insights
        if abs(method_scores['bayesian'] - composite_score) > 0.2:
            recommendations.append(
                "📊 Bayesian analysis shows different risk pattern. "
                "Review causal relationships and dependencies."
            )
        
        if abs(method_scores['clustering'] - composite_score) > 0.2:
            recommendations.append(
                "👥 Clustering analysis indicates divergence from peer group. "
                "Compare with similar suppliers for context."
            )
        
        if abs(method_scores['gradient'] - composite_score) > 0.2:
            recommendations.append(
                "📈 Gradient analysis detects anomalies or trends. "
                "Investigate recent changes in performance patterns."
            )
        
        # Add method-specific recommendations (deduplicated)
        unique_recs = set()
        for rec in all_recommendations:
            rec_clean = rec.split('] ', 1)[-1] if '] ' in rec else rec
            if rec_clean not in unique_recs:
                unique_recs.add(rec_clean)
                recommendations.append(rec)
        
        return recommendations[:10]  # Limit to top 10 recommendations
    
    def batch_assess_risk(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Assess risk for multiple suppliers/routes
        
        Args:
            data: DataFrame with multiple records
            
        Returns:
            DataFrame with aggregated risk assessments
        """
        results = []
        
        for idx, row in data.iterrows():
            row_df = pd.DataFrame([row])
            try:
                risk_assessment = self.assess_risk(row_df, return_details=False)
                results.append({
                    'index': idx,
                    'composite_score': risk_assessment.composite_score,
                    'risk_level': risk_assessment.risk_level,
                    'confidence': risk_assessment.confidence,
                    'consensus': risk_assessment.consensus,
                    'bayesian_score': risk_assessment.method_scores.get('bayesian', np.nan),
                    'clustering_score': risk_assessment.method_scores.get('clustering', np.nan),
                    'gradient_score': risk_assessment.method_scores.get('gradient', np.nan)
                })
            except Exception as e:
                results.append({
                    'index': idx,
                    'composite_score': np.nan,
                    'risk_level': 'unknown',
                    'confidence': 0.0,
                    'consensus': 0.0,
                    'bayesian_score': np.nan,
                    'clustering_score': np.nan,
                    'gradient_score': np.nan
                })
        
        return pd.DataFrame(results)
    
    def compare_methods(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        Compare how different methods assess the same data
        
        Args:
            data: DataFrame with performance metrics
            
        Returns:
            Dictionary with comparison metrics
        """
        risk_assessment = self.assess_risk(data, return_details=True)
        
        comparison = {
            'composite_score': risk_assessment.composite_score,
            'risk_level': risk_assessment.risk_level,
            'consensus': risk_assessment.consensus,
            'method_breakdown': {
                'scores': risk_assessment.method_scores,
                'levels': risk_assessment.method_levels
            },
            'score_variance': float(np.var(list(risk_assessment.method_scores.values()))),
            'score_range': {
                'min': min(risk_assessment.method_scores.values()),
                'max': max(risk_assessment.method_scores.values()),
                'spread': max(risk_assessment.method_scores.values()) - 
                         min(risk_assessment.method_scores.values())
            }
        }
        
        return comparison
    
    def get_top_risks(self,
                     data: pd.DataFrame,
                     n: int = 10,
                     sort_by: str = 'composite_score') -> pd.DataFrame:
        """
        Identify top risk suppliers/routes
        
        Args:
            data: DataFrame with multiple records
            n: Number of top risks to return
            sort_by: Column to sort by ('composite_score', 'consensus')
            
        Returns:
            DataFrame with top n risks
        """
        results = self.batch_assess_risk(data)
        
        # Add original data
        results = pd.concat([data.reset_index(drop=True), results.drop('index', axis=1)], axis=1)
        
        # Sort and get top n
        top_risks = results.nlargest(n, sort_by)
        
        return top_risks
    
    def export_assessment(self, risk_assessment: AggregatedRisk, filepath: str):
        """Export risk assessment to JSON"""
        assessment_dict = {
            'composite_score': risk_assessment.composite_score,
            'risk_level': risk_assessment.risk_level,
            'confidence': risk_assessment.confidence,
            'consensus': risk_assessment.consensus,
            'method_scores': risk_assessment.method_scores,
            'method_levels': risk_assessment.method_levels,
            'recommendations': risk_assessment.recommendations
        }
        
        with open(filepath, 'w') as f:
            json.dump(assessment_dict, f, indent=2)
    
    def generate_report(self, data: pd.DataFrame) -> str:
        """
        Generate a comprehensive risk assessment report
        
        Args:
            data: DataFrame with performance metrics
            
        Returns:
            Formatted report string
        """
        risk_assessment = self.assess_risk(data, return_details=True)
        
        report_lines = [
            "=" * 70,
            "COMPREHENSIVE RISK ASSESSMENT REPORT",
            "=" * 70,
            "",
            f"Overall Risk Level: {risk_assessment.risk_level.upper()}",
            f"Composite Risk Score: {risk_assessment.composite_score:.3f}",
            f"Assessment Confidence: {risk_assessment.confidence:.3f}",
            f"Method Consensus: {risk_assessment.consensus:.3f}",
            "",
            "-" * 70,
            "METHOD BREAKDOWN",
            "-" * 70,
            ""
        ]
        
        for method, score in risk_assessment.method_scores.items():
            level = risk_assessment.method_levels[method]
            report_lines.append(
                f"  {method.capitalize():15} Score: {score:.3f}  Level: {level.upper()}"
            )
        
        report_lines.extend([
            "",
            "-" * 70,
            "RECOMMENDATIONS",
            "-" * 70,
            ""
        ])
        
        for i, rec in enumerate(risk_assessment.recommendations, 1):
            report_lines.append(f"  {i}. {rec}")
        
        report_lines.extend([
            "",
            "=" * 70,
            f"Aggregation Method: {self.aggregation_method}",
            f"Weights: {self.weights}",
            "=" * 70
        ])
        
        return "\n".join(report_lines)

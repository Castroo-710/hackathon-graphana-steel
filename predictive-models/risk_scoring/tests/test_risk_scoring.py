"""
Unit Tests for Risk Scoring Engine

Tests all three risk scoring approaches and the aggregator.
"""

import sys
sys.path.append('..')

import pytest
import numpy as np
import pandas as pd
from risk_scoring import (
    BayesianRiskScorer,
    ClusteringRiskScorer,
    GradientRiskCalculator,
    RiskAggregator
)


@pytest.fixture
def sample_data():
    """Generate sample supplier data for testing"""
    np.random.seed(42)
    return pd.DataFrame({
        'supplier_id': [f'SUP_{i:03d}' for i in range(50)],
        'delivery_punctuality': np.random.beta(8, 2, 50),
        'quality_metrics': np.random.beta(7, 3, 50),
        'sustainability_compliance': np.random.beta(6, 4, 50),
        'financial_stability': np.random.beta(7, 3, 50),
        'geopolitical_events': np.random.choice(['low', 'medium', 'high'], 50),
        'supplier_financial_health': np.random.choice(['strong', 'moderate', 'weak'], 50),
        'route_congestion': np.random.choice(['low', 'moderate', 'severe'], 50)
    })


class TestBayesianRiskScorer:
    """Test Bayesian Network-Based Risk Scorer"""
    
    def test_initialization(self):
        scorer = BayesianRiskScorer()
        assert scorer.nodes is not None
        assert len(scorer.nodes) > 0
        assert 'composite_risk' in scorer.nodes
    
    def test_calculate_risk_basic(self):
        scorer = BayesianRiskScorer()
        evidence = {
            'geopolitical_events': 'low',
            'supplier_financial_health': 'strong',
            'route_congestion': 'low'
        }
        risk = scorer.calculate_risk(evidence, return_detailed=False)
        
        assert 'composite_score' in risk
        assert 'risk_level' in risk
        assert 'confidence' in risk
        assert 0 <= risk['composite_score'] <= 1
        assert risk['risk_level'] in ['low', 'moderate', 'high', 'critical']
    
    def test_calculate_risk_detailed(self):
        scorer = BayesianRiskScorer()
        evidence = {
            'geopolitical_events': 'high',
            'supplier_financial_health': 'weak',
            'route_congestion': 'severe'
        }
        risk = scorer.calculate_risk(evidence, return_detailed=True)
        
        assert 'factor_contributions' in risk
        assert 'recommendations' in risk
        assert len(risk['recommendations']) > 0
    
    def test_discretization(self):
        scorer = BayesianRiskScorer()
        evidence = {
            'geopolitical_tension': 0.8,  # Should map to 'high'
            ' score': 0.2  # Should map to 'weak'
        }
        discretized = scorer._discretize_evidence(evidence)
        assert all(isinstance(v, str) for v in discretized.values())
    
    def test_batch_calculation(self, sample_data):
        scorer = BayesianRiskScorer()
        results = scorer.batch_calculate_risk(sample_data.head(10))
        
        assert len(results) == 10
        assert 'composite_score' in results.columns
        assert 'risk_level' in results.columns
    
    def test_sensitivity_analysis(self):
        scorer = BayesianRiskScorer()
        base_evidence = {
            'supplier_financial_health': 'moderate',
            'route_congestion': 'moderate'
        }
        
        sensitivity = scorer.sensitivity_analysis(
            base_evidence,
            'geopolitical_events',
            ['low', 'medium', 'high']
        )
        
        assert len(sensitivity) == 3
        assert 'composite_score' in sensitivity.columns
    
    def test_network_visualization(self):
        scorer = BayesianRiskScorer()
        viz = scorer.visualize_network()
        assert isinstance(viz, str)
        assert 'Bayesian Network' in viz


class TestClusteringRiskScorer:
    """Test K-Means Clustering Risk Scorer"""
    
    def test_initialization(self):
        scorer = ClusteringRiskScorer(n_clusters=3)
        assert scorer.n_clusters == 3
        assert not scorer.is_fitted
    
    def test_fit(self, sample_data):
        scorer = ClusteringRiskScorer(n_clusters=3)
        scorer.fit(sample_data)
        
        assert scorer.is_fitted
        assert scorer.kmeans is not None
        assert len(scorer.cluster_profiles) == 3
    
    def test_predict(self, sample_data):
        scorer = ClusteringRiskScorer(n_clusters=3)
        scorer.fit(sample_data[:30])
        
        predictions = scorer.predict(sample_data[30:40], return_detailed=False)
        
        assert len(predictions) == 10
        assert 'composite_risk_score' in predictions.columns
        assert 'risk_level' in predictions.columns
        assert 'cluster_id' in predictions.columns
    
    def test_predict_detailed(self, sample_data):
        scorer = ClusteringRiskScorer(n_clusters=3)
        scorer.fit(sample_data[:30])
        
        predictions = scorer.predict(sample_data[30:35], return_detailed=True)
        
        assert 'delivery_punctuality_risk' in predictions.columns
        assert 'delivery_punctuality_percentile' in predictions.columns
    
    def test_cluster_summary(self, sample_data):
        scorer = ClusteringRiskScorer(n_clusters=3)
        scorer.fit(sample_data)
        
        summary = scorer.get_cluster_summary()
        
        assert len(summary) == 3
        assert 'cluster_id' in summary.columns
        assert 'avg_risk_score' in summary.columns
    
    def test_identify_high_risk(self, sample_data):
        scorer = ClusteringRiskScorer(n_clusters=3)
        scorer.fit(sample_data)
        
        high_risk = scorer.identify_high_risk_suppliers(sample_data, threshold=0.5)
        
        assert all(high_risk['composite_risk_score'] >= 0.5)
    
    def test_custom_weights(self):
        custom_weights = {
            'delivery_punctuality': 0.4,
            'quality_metrics': 0.3,
            'sustainability_compliance': 0.2,
            'financial_stability': 0.1
        }
        scorer = ClusteringRiskScorer(custom_weights=custom_weights)
        assert scorer.dimensions['delivery_punctuality'].weight == 0.4
    
    def test_invalid_weights(self):
        with pytest.raises(ValueError):
            ClusteringRiskScorer(custom_weights={'test': 0.5})  # Doesn't sum to 1


class TestGradientRiskCalculator:
    """Test Gradient-Based Risk Calculator"""
    
    def test_initialization(self):
        calculator = GradientRiskCalculator()
        assert not calculator.is_fitted
        assert calculator.anomaly_detector is None
    
    def test_fit(self, sample_data):
        calculator = GradientRiskCalculator()
        calculator.fit(sample_data)
        
        assert calculator.is_fitted
        assert calculator.anomaly_detector is not None
    
    def test_fit_with_outcomes(self, sample_data):
        calculator = GradientRiskCalculator()
        outcomes = pd.Series(np.random.uniform(0, 1, len(sample_data)))
        
        calculator.fit(sample_data, outcomes=outcomes, optimize_weights=True)
        
        assert calculator.is_fitted
        assert sum(calculator.config.values()) > 0
    
    def test_calculate_risk(self, sample_data):
        calculator = GradientRiskCalculator()
        calculator.fit(sample_data[:30])
        
        risk = calculator.calculate_risk(sample_data[30:35], return_detailed=False)
        
        assert 'risk_scores' in risk
        assert 'risk_levels' in risk
        assert 'uncertainty' in risk
    
    def test_calculate_risk_detailed(self, sample_data):
        calculator = GradientRiskCalculator()
        calculator.fit(sample_data[:30])
        
        risk = calculator.calculate_risk(sample_data[30:31], return_detailed=True)
        
        assert 'detailed_components' in risk
        assert 'recommendations' in risk
    
    def test_batch_calculate(self, sample_data):
        calculator = GradientRiskCalculator()
        calculator.fit(sample_data[:30])
        
        results = calculator.batch_calculate_risk(sample_data[30:40])
        
        assert len(results) == 10
        assert 'risk_score' in results.columns
    
    def test_analyze_risk_drivers(self, sample_data):
        calculator = GradientRiskCalculator()
        calculator.fit(sample_data[:30])
        
        drivers = calculator.analyze_risk_drivers(sample_data[30:35])
        
        assert len(drivers) == 5
        assert 'primary_driver' in drivers.columns
        assert 'anomaly_contribution' in drivers.columns
    
    def test_update_weights(self, sample_data):
        calculator = GradientRiskCalculator()
        calculator.fit(sample_data)
        
        new_weights = {
            'anomaly_weight': 0.4,
            'confidence_weight': 0.3,
            'gradient_weight': 0.2,
            'domain_weight': 0.1
        }
        calculator.update_weights(new_weights)
        
        assert calculator.config['anomaly_weight'] == 0.4


class TestRiskAggregator:
    """Test Unified Risk Aggregator"""
    
    def test_initialization(self):
        aggregator = RiskAggregator()
        assert aggregator.bayesian_scorer is not None
        assert aggregator.clustering_scorer is not None
        assert aggregator.gradient_calculator is not None
    
    def test_fit_all(self, sample_data):
        aggregator = RiskAggregator()
        outcomes = pd.Series(np.random.uniform(0, 1, len(sample_data)))
        
        aggregator.fit_all(sample_data, outcomes=outcomes)
        
        assert aggregator.is_fitted
    
    def test_assess_risk(self, sample_data):
        aggregator = RiskAggregator()
        outcomes = pd.Series(np.random.uniform(0, 1, len(sample_data)))
        aggregator.fit_all(sample_data[:30], outcomes=outcomes[:30])
        
        risk = aggregator.assess_risk(sample_data[30:31], return_details=True)
        
        assert risk.composite_score is not None
        assert risk.risk_level in ['low', 'moderate', 'high', 'critical']
        assert 0 <= risk.consensus <= 1
        assert len(risk.method_scores) == 3
    
    def test_batch_assess(self, sample_data):
        aggregator = RiskAggregator()
        outcomes = pd.Series(np.random.uniform(0, 1, len(sample_data)))
        aggregator.fit_all(sample_data[:30], outcomes=outcomes[:30])
        
        results = aggregator.batch_assess_risk(sample_data[30:40])
        
        assert len(results) == 10
        assert 'composite_score' in results.columns
        assert 'consensus' in results.columns
    
    def test_compare_methods(self, sample_data):
        aggregator = RiskAggregator()
        outcomes = pd.Series(np.random.uniform(0, 1, len(sample_data)))
        aggregator.fit_all(sample_data[:30], outcomes=outcomes[:30])
        
        comparison = aggregator.compare_methods(sample_data[30:31])
        
        assert 'composite_score' in comparison
        assert 'consensus' in comparison
        assert 'score_variance' in comparison
    
    def test_get_top_risks(self, sample_data):
        aggregator = RiskAggregator()
        outcomes = pd.Series(np.random.uniform(0, 1, len(sample_data)))
        aggregator.fit_all(sample_data[:30], outcomes=outcomes[:30])
        
        top_risks = aggregator.get_top_risks(sample_data[30:40], n=3)
        
        assert len(top_risks) == 3
    
    def test_generate_report(self, sample_data):
        aggregator = RiskAggregator()
        outcomes = pd.Series(np.random.uniform(0, 1, len(sample_data)))
        aggregator.fit_all(sample_data[:30], outcomes=outcomes[:30])
        
        report = aggregator.generate_report(sample_data[30:31])
        
        assert isinstance(report, str)
        assert 'RISK ASSESSMENT REPORT' in report
    
    def test_aggregation_methods(self, sample_data):
        outcomes = pd.Series(np.random.uniform(0, 1, len(sample_data)))
        
        for method in ['weighted', 'average', 'max', 'voting']:
            aggregator = RiskAggregator(aggregation_method=method)
            aggregator.fit_all(sample_data[:30], outcomes=outcomes[:30])
            risk = aggregator.assess_risk(sample_data[30:31])
            assert risk.composite_score is not None


class TestIntegration:
    """Integration tests across all components"""
    
    def test_end_to_end_workflow(self, sample_data):
        """Test complete workflow from data to assessment"""
        # Split data
        train_data = sample_data[:30]
        test_data = sample_data[30:35]
        outcomes = pd.Series(np.random.uniform(0, 1, len(train_data)))
        
        # Initialize and fit
        aggregator = RiskAggregator()
        aggregator.fit_all(train_data, outcomes=outcomes)
        
        # Assess individual
        risk = aggregator.assess_risk(test_data.iloc[[0]], return_details=True)
        assert risk.composite_score is not None
        assert len(risk.recommendations) > 0
        
        # Batch assess
        batch_results = aggregator.batch_assess_risk(test_data)
        assert len(batch_results) == len(test_data)
        
        # Get top risks
        top_risks = aggregator.get_top_risks(test_data, n=2)
        assert len(top_risks) == 2
    
    def test_missing_values_handling(self):
        """Test handling of missing values"""
        data_with_na = pd.DataFrame({
            'delivery_punctuality': [0.8, np.nan, 0.9, 0.7],
            'quality_metrics': [0.7, 0.8, np.nan, 0.9],
            'sustainability_compliance': [0.6, 0.7, 0.8, 0.9],
            'financial_stability': [0.8, 0.9, 0.7, np.nan]
        })
        
        calculator = GradientRiskCalculator()
        calculator.fit(data_with_na)
        
        # Should handle missing values without error
        risk = calculator.calculate_risk(data_with_na[[0]])
        assert risk is not None
    
    def test_consensus_calculation(self, sample_data):
        """Test consensus metric accuracy"""
        aggregator = RiskAggregator()
        outcomes = pd.Series(np.random.uniform(0, 1, len(sample_data)))
        aggregator.fit_all(sample_data[:30], outcomes=outcomes[:30])
        
        risk = aggregator.assess_risk(sample_data[30:31])
        
        # Consensus should be between 0 and 1
        assert 0 <= risk.consensus <= 1
        
        # If all methods agree closely, consensus should be high
        scores = list(risk.method_scores.values())
        if max(scores) - min(scores) < 0.1:
            assert risk.consensus > 0.7


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

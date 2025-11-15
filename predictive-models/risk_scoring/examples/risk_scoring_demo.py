"""
Comprehensive Risk Scoring Engine Demo

Demonstrates all three risk scoring approaches:
1. Bayesian Network-Based Risk Scoring
2. K-Means Clustering Risk Scoring
3. Gradient-Based Risk Calculator

Plus the unified Risk Aggregator for comprehensive assessments.
"""

import sys
sys.path.append('..')

import numpy as np
import pandas as pd
from risk_scoring import (
    BayesianRiskScorer,
    ClusteringRiskScorer,
    GradientRiskCalculator,
    RiskAggregator
)


def generate_sample_data(n_suppliers: int = 100) -> pd.DataFrame:
    """Generate synthetic supplier performance data"""
    np.random.seed(42)
    
    data = pd.DataFrame({
        'supplier_id': [f'SUP_{i:04d}' for i in range(n_suppliers)],
        
        # Clustering features
        'delivery_punctuality': np.random.beta(8, 2, n_suppliers),
        'quality_metrics': np.random.beta(7, 3, n_suppliers),
        'sustainability_compliance': np.random.beta(6, 4, n_suppliers),
        'financial_stability': np.random.beta(7, 3, n_suppliers),
        
        # Bayesian features
        'geopolitical_events': np.random.choice(['low', 'medium', 'high'], n_suppliers, p=[0.5, 0.35, 0.15]),
        'supplier_financial_health': np.random.choice(['strong', 'moderate', 'weak'], n_suppliers, p=[0.4, 0.45, 0.15]),
        'route_congestion': np.random.choice(['low', 'moderate', 'severe'], n_suppliers, p=[0.45, 0.40, 0.15]),
        
        # Additional features
        'delivery_delay': np.random.exponential(2, n_suppliers),
        'quality_defect_rate': np.random.beta(2, 8, n_suppliers) * 0.1,
        'compliance_violations': np.random.poisson(1, n_suppliers),
    })
    
    return data


def demo_bayesian_scorer():
    """Demonstrate Bayesian Network-Based Risk Scoring"""
    print("\n" + "=" * 70)
    print("BAYESIAN NETWORK-BASED RISK SCORING")
    print("=" * 70)
    
    # Initialize scorer
    scorer = BayesianRiskScorer()
    
    # Print network structure
    print("\n" + scorer.visualize_network())
    
    # Example 1: Low risk scenario
    print("\n" + "-" * 70)
    print("Example 1: Low Risk Supplier")
    print("-" * 70)
    
    evidence_low = {
        'geopolitical_events': 'low',
        'supplier_financial_health': 'strong',
        'route_congestion': 'low'
    }
    
    risk = scorer.calculate_risk(evidence_low, return_detailed=True)
    print(f"\nComposite Risk Score: {risk['composite_score']:.3f}")
    print(f"Risk Level: {risk['risk_level'].upper()}")
    print(f"Confidence: {risk['confidence']:.3f}")
    
    print("\nProbability Distribution:")
    for state, prob in risk['probabilities'].items():
        print(f"  {state:10}: {prob:.3f} {'█' * int(prob * 50)}")
    
    print("\nFactor Contributions:")
    for factor, details in risk['factor_contributions'].items():
        print(f"  {factor}: {details['score']:.3f}")
    
    print("\nRecommendations:")
    for i, rec in enumerate(risk['recommendations'], 1):
        print(f"  {i}. {rec}")
    
    # Example 2: High risk scenario
    print("\n" + "-" * 70)
    print("Example 2: High Risk Supplier")
    print("-" * 70)
    
    evidence_high = {
        'geopolitical_events': 'high',
        'supplier_financial_health': 'weak',
        'route_congestion': 'severe'
    }
    
    risk = scorer.calculate_risk(evidence_high, return_detailed=True)
    print(f"\nComposite Risk Score: {risk['composite_score']:.3f}")
    print(f"Risk Level: {risk['risk_level'].upper()}")
    print(f"Confidence: {risk['confidence']:.3f}")
    
    print("\nRecommendations:")
    for i, rec in enumerate(risk['recommendations'], 1):
        print(f"  {i}. {rec}")
    
    # Example 3: Sensitivity analysis
    print("\n" + "-" * 70)
    print("Example 3: Sensitivity Analysis")
    print("-" * 70)
    
    base_evidence = {
        'supplier_financial_health': 'moderate',
        'route_congestion': 'moderate'
    }
    
    sensitivity = scorer.sensitivity_analysis(
        base_evidence,
        'geopolitical_events',
        ['low', 'medium', 'high']
    )
    
    print("\nImpact of Geopolitical Events:")
    print(sensitivity.to_string(index=False))


def demo_clustering_scorer():
    """Demonstrate K-Means Clustering Risk Scoring"""
    print("\n\n" + "=" * 70)
    print("K-MEANS CLUSTERING-BASED RISK SCORING")
    print("=" * 70)
    
    # Generate training data
    train_data = generate_sample_data(200)
    test_data = generate_sample_data(10)
    
    # Initialize and fit
    scorer = ClusteringRiskScorer(n_clusters=5, random_state=42)
    scorer.fit(train_data)
    
    print("\n" + "-" * 70)
    print("Cluster Summary")
    print("-" * 70)
    
    cluster_summary = scorer.get_cluster_summary()
    print(cluster_summary[['cluster_id', 'size', 'avg_risk_score', 'risk_level']].to_string(index=False))
    
    # Predict risk for test suppliers
    print("\n" + "-" * 70)
    print("Risk Assessment for Test Suppliers")
    print("-" * 70)
    
    predictions = scorer.predict(test_data, return_detailed=True)
    
    display_cols = [
        'supplier_id', 'composite_risk_score', 'risk_level',
        'cluster_id', 'relative_to_cluster'
    ]
    print(predictions[display_cols].head(5).to_string(index=False))
    
    # Identify high-risk suppliers
    print("\n" + "-" * 70)
    print("High-Risk Suppliers (threshold > 0.5)")
    print("-" * 70)
    
    high_risk = scorer.identify_high_risk_suppliers(test_data, threshold=0.5)
    if len(high_risk) > 0:
        print(high_risk[display_cols].to_string(index=False))
    else:
        print("No high-risk suppliers identified in test data")
    
    # Recommendations for worst performer
    if len(test_data) > 0:
        print("\n" + "-" * 70)
        print("Improvement Recommendations for Sample Supplier")
        print("-" * 70)
        
        worst_supplier = predictions.nlargest(1, 'composite_risk_score').iloc[0]
        recommendations = scorer.recommend_improvements(worst_supplier)
        
        print(f"\nSupplier: {worst_supplier['supplier_id']}")
        print(f"Risk Score: {worst_supplier['composite_risk_score']:.3f}")
        print("\nRecommendations:")
        for i, rec in enumerate(recommendations, 1):
            print(f"  {i}. {rec}")


def demo_gradient_calculator():
    """Demonstrate Gradient-Based Risk Calculator"""
    print("\n\n" + "=" * 70)
    print("GRADIENT-BASED RISK CALCULATOR")
    print("=" * 70)
    
    # Generate data
    train_data = generate_sample_data(150)
    test_data = generate_sample_data(5)
    
    # Create synthetic outcomes for training
    outcomes = (
        (1 - train_data['delivery_punctuality']) * 0.3 +
        (1 - train_data['quality_metrics']) * 0.25 +
        (1 - train_data['sustainability_compliance']) * 0.2 +
        (1 - train_data['financial_stability']) * 0.25
    )
    
    # Initialize and fit
    calculator = GradientRiskCalculator(
        anomaly_contamination=0.1,
        learning_rate=0.01,
        max_iterations=50
    )
    calculator.fit(train_data, outcomes=outcomes, optimize_weights=True)
    
    print("\n" + "-" * 70)
    print("Optimized Component Weights")
    print("-" * 70)
    
    for component, weight in calculator.config.items():
        if 'weight' in component:
            print(f"  {component:20}: {weight:.3f}")
    
    # Calculate risk for test data
    print("\n" + "-" * 70)
    print("Risk Assessment with Detailed Components")
    print("-" * 70)
    
    for idx in range(min(3, len(test_data))):
        supplier_data = test_data.iloc[[idx]]
        risk = calculator.calculate_risk(supplier_data, return_detailed=True)
        
        print(f"\nSupplier: {supplier_data['supplier_id'].iloc[0]}")
        print(f"Risk Score: {risk['risk_scores']:.3f} ± {risk['uncertainty']:.3f}")
        print(f"Risk Level: {risk['risk_levels'].upper()}")
        
        if isinstance(risk['detailed_components'], dict):
            components = risk['detailed_components']
            print("\nComponent Scores:")
            print(f"  Anomaly:    {components['anomaly_score']:.3f}")
            print(f"  Confidence: {components['confidence_score']:.3f}")
            print(f"  Gradient:   {components['gradient_score']:.3f}")
            print(f"  Domain:     {components['domain_score']:.3f}")
        
        print("\nRecommendations:")
        for i, rec in enumerate(risk['recommendations'][:3], 1):
            print(f"  {i}. {rec}")
    
    # Risk driver analysis
    print("\n" + "-" * 70)
    print("Risk Driver Analysis")
    print("-" * 70)
    
    drivers = calculator.analyze_risk_drivers(test_data.head(3))
    print(drivers[['index', 'primary_driver', 'anomaly_contribution', 
                   'confidence_contribution']].to_string(index=False))


def demo_risk_aggregator():
    """Demonstrate Risk Aggregator"""
    print("\n\n" + "=" * 70)
    print("UNIFIED RISK AGGREGATOR")
    print("=" * 70)
    
    # Generate data
    train_data = generate_sample_data(100)
    test_data = generate_sample_data(5)
    
    # Initialize aggregator
    aggregator = RiskAggregator(
        aggregation_method='weighted',
        weights={'bayesian': 0.35, 'clustering': 0.35, 'gradient': 0.30}
    )
    
    # Fit all models
    print("\nFitting all models...")
    outcomes = (
        (1 - train_data['delivery_punctuality']) * 0.3 +
        (1 - train_data['quality_metrics']) * 0.25 +
        (1 - train_data['sustainability_compliance']) * 0.2 +
        (1 - train_data['financial_stability']) * 0.25
    )
    aggregator.fit_all(train_data, outcomes=outcomes)
    print("✓ All models fitted successfully")
    
    # Assess risk for a single supplier
    print("\n" + "-" * 70)
    print("Comprehensive Risk Assessment - Single Supplier")
    print("-" * 70)
    
    supplier_data = test_data.iloc[[0]]
    risk_assessment = aggregator.assess_risk(supplier_data, return_details=True)
    
    print(f"\nSupplier: {supplier_data['supplier_id'].iloc[0]}")
    print(f"Composite Risk Score: {risk_assessment.composite_score:.3f}")
    print(f"Risk Level: {risk_assessment.risk_level.upper()}")
    print(f"Confidence: {risk_assessment.confidence:.3f}")
    print(f"Method Consensus: {risk_assessment.consensus:.3f}")
    
    print("\nMethod Breakdown:")
    for method, score in risk_assessment.method_scores.items():
        level = risk_assessment.method_levels[method]
        print(f"  {method.capitalize():12} - Score: {score:.3f}  Level: {level.upper()}")
    
    print("\nTop Recommendations:")
    for i, rec in enumerate(risk_assessment.recommendations[:5], 1):
        print(f"  {i}. {rec}")
    
    # Batch assessment
    print("\n" + "-" * 70)
    print("Batch Risk Assessment")
    print("-" * 70)
    
    batch_results = aggregator.batch_assess_risk(test_data)
    
    display_cols = [
        'index', 'composite_score', 'risk_level', 'confidence', 'consensus'
    ]
    print(batch_results[display_cols].to_string(index=False))
    
    # Compare methods
    print("\n" + "-" * 70)
    print("Method Comparison Analysis")
    print("-" * 70)
    
    comparison = aggregator.compare_methods(test_data.iloc[[0]])
    print(f"\nComposite Score: {comparison['composite_score']:.3f}")
    print(f"Risk Level: {comparison['risk_level'].upper()}")
    print(f"Consensus: {comparison['consensus']:.3f}")
    print(f"Score Variance: {comparison['score_variance']:.4f}")
    print(f"Score Range: {comparison['score_range']['min']:.3f} - {comparison['score_range']['max']:.3f}")
    
    # Generate comprehensive report
    print("\n" + "-" * 70)
    print("Comprehensive Risk Report")
    print("-" * 70)
    
    report = aggregator.generate_report(test_data.iloc[[0]])
    print(report)
    
    # Top risks
    print("\n" + "-" * 70)
    print("Top 3 High-Risk Suppliers")
    print("-" * 70)
    
    top_risks = aggregator.get_top_risks(test_data, n=3, sort_by='composite_score')
    
    display_cols = [
        'supplier_id', 'composite_score', 'risk_level', 'consensus'
    ]
    if 'supplier_id' in top_risks.columns:
        print(top_risks[display_cols].to_string(index=False))


def main():
    """Run all demonstrations"""
    print("\n")
    print("╔" + "═" * 68 + "╗")
    print("║" + " " * 15 + "RISK SCORING ENGINE DEMO" + " " * 29 + "║")
    print("║" + " " * 68 + "║")
    print("║" + "  Comprehensive Supply Chain Risk Assessment System" + " " * 17 + "║")
    print("╚" + "═" * 68 + "╝")
    
    try:
        demo_bayesian_scorer()
        demo_clustering_scorer()
        demo_gradient_calculator()
        demo_risk_aggregator()
        
        print("\n\n" + "=" * 70)
        print("DEMO COMPLETED SUCCESSFULLY")
        print("=" * 70)
        print("\nAll risk scoring approaches demonstrated successfully!")
        print("\nKey Takeaways:")
        print("  • Bayesian: Captures causal relationships and uncertainty")
        print("  • Clustering: Enables peer comparison and segmentation")
        print("  • Gradient: Detects anomalies and trends over time")
        print("  • Aggregator: Combines all approaches for comprehensive assessment")
        print("\n")
        
    except Exception as e:
        print(f"\n\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

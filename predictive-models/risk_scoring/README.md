# Risk Scoring Engine

Comprehensive supply chain risk assessment system with three complementary approaches: Bayesian network-based scoring, k-means clustering, and gradient-based risk calculation.

## Overview

The Risk Scoring Engine provides sophisticated risk assessment capabilities for supply chain management, combining probabilistic modeling, machine learning, and anomaly detection to generate actionable risk ratings for procurement teams.

### Key Features

- **Three Scoring Approaches**: Bayesian networks, clustering analysis, and gradient-based calculations
- **Unified Aggregator**: Combines all methods for comprehensive risk assessment
- **Confidence Measures**: Every prediction includes confidence/uncertainty metrics
- **Actionable Recommendations**: System-generated insights for risk mitigation
- **Real-time Scoring**: Fast inference for production environments
- **Batch Processing**: Efficient assessment of multiple suppliers/routes

## Architecture

```
Risk Scoring Engine
├── Bayesian Risk Scorer
│   ├── Probabilistic causal modeling
│   ├── Dependency network structure
│   └── Uncertainty quantification
├── Clustering Risk Scorer
│   ├── K-means supplier segmentation
│   ├── Peer comparison analysis
│   └── Multi-dimensional scoring
├── Gradient Risk Calculator
│   ├── Anomaly detection (Isolation Forest)
│   ├── Predictive confidence integration
│   └── Trend gradient analysis
└── Risk Aggregator
    ├── Ensemble scoring
    ├── Consensus analysis
    └── Comprehensive reporting
```

## Installation

```bash
# Navigate to the predictive-models directory
cd data-ingestion-architecture/predictive-models

# Install dependencies (if not already installed)
pip install -r requirements.txt

# Install additional dependencies for risk scoring
pip install scikit-learn scipy joblib
```

## Quick Start

### Bayesian Network-Based Risk Scoring

Models probabilistic relationships between risk factors:

```python
from risk_scoring import BayesianRiskScorer

# Initialize scorer
scorer = BayesianRiskScorer()

# Assess risk with evidence
evidence = {
    'geopolitical_events': 'high',
    'supplier_financial_health': 'weak',
    'route_congestion': 'severe'
}

risk = scorer.calculate_risk(evidence, return_detailed=True)

print(f"Risk Score: {risk['composite_score']:.2f}")
print(f"Risk Level: {risk['risk_level']}")
print(f"Confidence: {risk['confidence']:.2f}")

# View recommendations
for rec in risk['recommendations']:
    print(f"  • {rec}")
```

**Key Capabilities:**
- Captures causal dependencies between risk factors
- Handles uncertainty through probability distributions
- Provides confidence-weighted predictions
- Supports custom network structures

### K-Means Clustering Risk Scoring

Groups suppliers by performance similarity:

```python
from risk_scoring import ClusteringRiskScorer
import pandas as pd

# Initialize scorer
scorer = ClusteringRiskScorer(n_clusters=5, random_state=42)

# Fit on training data
train_data = pd.DataFrame({
    'delivery_punctuality': [...],
    'quality_metrics': [...],
    'sustainability_compliance': [...],
    'financial_stability': [...]
})

scorer.fit(train_data)

# Assess new suppliers
predictions = scorer.predict(test_data, return_detailed=True)

# Identify high-risk suppliers
high_risk = scorer.identify_high_risk_suppliers(test_data, threshold=0.6)

# Get recommendations
supplier = predictions.iloc[0]
recommendations = scorer.recommend_improvements(supplier)
```

**Key Capabilities:**
- Groups suppliers into performance clusters
- Compares suppliers against peer groups
- Weighted scoring across four dimensions:
  - Delivery Punctuality (30%)
  - Quality Metrics (25%)
  - Sustainability Compliance (20%)
  - Financial Stability (25%)

### Gradient-Based Risk Calculator

Combines anomaly detection with confidence scoring:

```python
from risk_scoring import GradientRiskCalculator

# Initialize calculator
calculator = GradientRiskCalculator(
    anomaly_contamination=0.1,
    learning_rate=0.01,
    max_iterations=100
)

# Fit with historical outcomes
calculator.fit(historical_data, outcomes=actual_risks)

# Calculate risk with uncertainty
risk = calculator.calculate_risk(current_data, return_detailed=True)

print(f"Risk: {risk['risk_scores']:.2f} ± {risk['uncertainty']:.2f}")
print(f"Components:")
print(f"  Anomaly: {risk['detailed_components']['anomaly_score']:.2f}")
print(f"  Confidence: {risk['detailed_components']['confidence_score']:.2f}")
print(f"  Gradient: {risk['detailed_components']['gradient_score']:.2f}")

# Analyze risk drivers
drivers = calculator.analyze_risk_drivers(current_data)
```

**Key Capabilities:**
- Anomaly detection using Isolation Forest
- Integrates predictive model confidence scores
- Trend analysis through gradient calculations
- Optimizes weights via gradient descent

### Unified Risk Aggregator

Combines all three approaches:

```python
from risk_scoring import RiskAggregator

# Initialize aggregator
aggregator = RiskAggregator(
    aggregation_method='weighted',
    weights={'bayesian': 0.35, 'clustering': 0.35, 'gradient': 0.30}
)

# Fit all models
aggregator.fit_all(training_data, outcomes=outcomes)

# Comprehensive risk assessment
risk = aggregator.assess_risk(supplier_data, return_details=True)

print(f"Composite Score: {risk.composite_score:.2f}")
print(f"Risk Level: {risk.risk_level}")
print(f"Consensus: {risk.consensus:.2f}")

# Method breakdown
for method, score in risk.method_scores.items():
    print(f"  {method}: {score:.2f} ({risk.method_levels[method]})")

# Batch assessment
results = aggregator.batch_assess_risk(multiple_suppliers)

# Generate report
report = aggregator.generate_report(supplier_data)
print(report)
```

**Key Capabilities:**
- Ensemble scoring with configurable weights
- Consensus analysis across methods
- Comprehensive recommendations
- Multiple aggregation strategies (weighted, average, max, voting)

## Risk Dimensions

### For Bayesian Network

- **Geopolitical Events**: Regional stability, trade tensions, sanctions
- **Supplier Financial Health**: Credit rating, cash flow, debt levels
- **Route Congestion**: Port delays, carrier availability, infrastructure
- **Supplier Reliability**: On-time delivery, quality consistency
- **Route Vulnerability**: Political risk, natural disaster exposure
- **Carbon Footprint**: Emissions, sustainability compliance

### For Clustering

- **Delivery Punctuality**: On-time delivery rate, lead time consistency
- **Quality Metrics**: Defect rates, returns, compliance scores
- **Sustainability Compliance**: Environmental certifications, carbon reporting
- **Financial Stability**: Credit score, payment history, financial ratios

### For Gradient Calculator

- **Anomaly Scores**: Deviations from normal performance patterns
- **Confidence Scores**: Predictive model uncertainty levels
- **Gradient Scores**: Trend direction and magnitude
- **Domain Scores**: Industry-specific risk indicators

## Risk Thresholds

All scorers use consistent risk level thresholds:

| Risk Level | Score Range | Action Required |
|------------|-------------|-----------------|
| **Low** | 0.0 - 0.3 | Standard monitoring |
| **Moderate** | 0.3 - 0.6 | Enhanced monitoring |
| **High** | 0.6 - 0.8 | Urgent mitigation needed |
| **Critical** | 0.8 - 1.0 | Immediate action required |

## Advanced Features

### Sensitivity Analysis

Test impact of individual factors:

```python
base_evidence = {
    'supplier_financial_health': 'moderate',
    'route_congestion': 'moderate'
}

sensitivity = bayesian_scorer.sensitivity_analysis(
    base_evidence,
    'geopolitical_events',
    ['low', 'medium', 'high']
)
```

### Cluster Analysis

Understand supplier segmentation:

```python
# Get cluster profiles
summary = clustering_scorer.get_cluster_summary()

# Compare specific suppliers
comparison = clustering_scorer.compare_suppliers(
    supplier_ids=['SUP_001', 'SUP_002', 'SUP_003'],
    data=supplier_data
)
```

### Risk Driver Analysis

Identify primary risk contributors:

```python
drivers = gradient_calculator.analyze_risk_drivers(data)

# Shows contribution from:
# - Anomaly detection
# - Confidence scores
# - Gradient trends
# - Domain-specific factors
```

### Method Comparison

Compare how different approaches assess the same risk:

```python
comparison = aggregator.compare_methods(supplier_data)

print(f"Consensus: {comparison['consensus']:.2f}")
print(f"Variance: {comparison['score_variance']:.4f}")
print(f"Spread: {comparison['score_range']['spread']:.2f}")
```

## Model Persistence

All models support saving and loading:

```python
# Bayesian Network
bayesian_scorer.export_network('bayesian_network.json')

# Clustering Model
clustering_scorer.export_model('clustering_model.pkl')

# Gradient Calculator
gradient_calculator.export_calculator('gradient_calc.pkl')

# Load models
clustering_scorer.load_model('clustering_model.pkl')
```

## Running the Demo

```bash
cd risk_scoring/examples
python risk_scoring_demo.py
```

The demo showcases:
- All three individual scoring methods
- The unified aggregator
- Batch processing
- Sensitivity analysis
- Comprehensive reporting

## Use Cases

### Strategic Procurement

```python
# Assess multiple suppliers for a critical component
supplier_risks = aggregator.batch_assess_risk(candidate_suppliers)

# Identify top risks
top_risks = aggregator.get_top_risks(
    supplier_risks, 
    n=10, 
    sort_by='composite_score'
)

# Focus on suppliers with low consensus (conflicting signals)
uncertain = supplier_risks[supplier_risks['consensus'] < 0.5]
```

### Supply Chain Monitoring

```python
# Daily risk assessment
for supplier in active_suppliers:
    risk = aggregator.assess_risk(supplier)
    
    if risk.risk_level in ['high', 'critical']:
        send_alert(supplier, risk)
        
    if risk.consensus < 0.5:
        flag_for_review(supplier, risk)
```

### Risk Mitigation Planning

```python
# Generate improvement plans
for supplier in high_risk_suppliers:
    risk = aggregator.assess_risk(supplier, return_details=True)
    
    # Get specific recommendations
    for rec in risk.recommendations:
        create_mitigation_task(supplier, rec)
    
    # Identify primary risk driver
    if risk.method_scores['gradient'] > risk.composite_score + 0.2:
        # Anomaly detected - investigate recent changes
        investigate_anomaly(supplier)
```

### Continuous Optimization

```python
# Retrain models with new outcomes
new_outcomes = collect_actual_risk_outcomes()

gradient_calculator.fit(
    current_data, 
    outcomes=new_outcomes, 
    optimize_weights=True
)

# Monitor model performance
comparison = aggregator.compare_methods(validation_set)
if comparison['score_variance'] > threshold:
    retrain_all_models()
```

## Configuration

### Custom Dimension Weights

```python
# Clustering scorer with custom weights
custom_weights = {
    'delivery_punctuality': 0.4,
    'quality_metrics': 0.3,
    'sustainability_compliance': 0.15,
    'financial_stability': 0.15
}

scorer = ClusteringRiskScorer(custom_weights=custom_weights)
```

### Custom Aggregation Strategy

```python
# Use most conservative estimate
aggregator = RiskAggregator(aggregation_method='max')

# Use voting
aggregator = RiskAggregator(aggregation_method='voting')

# Custom weights
aggregator = RiskAggregator(
    aggregation_method='weighted',
    weights={'bayesian': 0.5, 'clustering': 0.3, 'gradient': 0.2}
)
```

### Custom Risk Thresholds

```python
scorer.risk_thresholds = {
    'low': (0, 0.25),
    'moderate': (0.25, 0.55),
    'high': (0.55, 0.75),
    'critical': (0.75, 1.0)
}
```

## Performance Considerations

- **Bayesian Scorer**: Fast inference (<1ms per assessment)
- **Clustering Scorer**: Requires fitting (~100ms for 1000 suppliers)
- **Gradient Calculator**: Moderate fitting time (~1s with optimization)
- **Aggregator**: 3x individual scorer time (runs all three)

**Optimization Tips:**
- Fit models once, reuse for multiple predictions
- Use batch processing for multiple assessments
- Cache cluster profiles for repeated queries
- Consider async processing for large batches

## Testing

```bash
cd risk_scoring
python -m pytest tests/
```

## Best Practices

1. **Always fit models before prediction**
   ```python
   if not scorer.is_fitted:
       scorer.fit(training_data)
   ```

2. **Check consensus for conflicting signals**
   ```python
   if risk.consensus < 0.5:
       # Conflicting risk signals - investigate further
       perform_manual_review(supplier)
   ```

3. **Use appropriate method for use case**
   - Bayesian: When causal relationships are known
   - Clustering: For peer comparison and segmentation
   - Gradient: For anomaly detection and trend analysis
   - Aggregator: For comprehensive assessment

4. **Monitor and retrain regularly**
   ```python
   if datetime.now() - last_training > timedelta(days=30):
       retrain_models(new_data)
   ```

5. **Validate with domain experts**
   ```python
   high_consensus_high_risk = (risk.consensus > 0.8) and (risk.risk_level == 'high')
   if high_consensus_high_risk:
       # All methods agree - high confidence prediction
       escalate_to_procurement_team()
   ```

## Troubleshooting

### "Model must be fitted"
Ensure you call `fit()` before `predict()` or `calculate_risk()`.

### "Missing required features"
Check your data includes all required columns for the specific scorer.

### Low consensus scores
Conflicting signals between methods - investigate individual method outputs.

### High uncertainty
Gradient calculator shows high uncertainty - may need more training data.

## Support and Contributing

For questions, issues, or contributions:
- Review the example scripts in `examples/`
- Check the comprehensive demo: `examples/risk_scoring_demo.py`
- Consult individual module docstrings for detailed API documentation

## License

Internal use only - IKEA Supply Chain Analytics

## Version History

- **v1.0.0** (2024-11-14): Initial release
  - Bayesian Network Risk Scorer
  - K-Means Clustering Risk Scorer
  - Gradient-Based Risk Calculator
  - Unified Risk Aggregator
  - Comprehensive documentation and examples

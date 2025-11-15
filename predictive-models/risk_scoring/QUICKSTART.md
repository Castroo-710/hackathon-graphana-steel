# Risk Scoring Engine - Quickstart Guide

Get started with the Risk Scoring Engine in 5 minutes!

## Installation

```bash
# Navigate to the project directory
cd data-ingestion-architecture/predictive-models

# Install dependencies (if not already installed)
pip install numpy pandas scikit-learn scipy joblib
```

## Quick Example: Unified Aggregator (Recommended)

The easiest way to get comprehensive risk assessments:

```python
from risk_scoring import RiskAggregator
import pandas as pd
import numpy as np

# 1. Prepare training data
train_data = pd.DataFrame({
    'delivery_punctuality': [0.9, 0.7, 0.8, 0.6],
    'quality_metrics': [0.8, 0.75, 0.85, 0.7],
    'sustainability_compliance': [0.7, 0.8, 0.6, 0.75],
    'financial_stability': [0.85, 0.7, 0.8, 0.65],
    'geopolitical_events': ['low', 'medium', 'low', 'high'],
    'supplier_financial_health': ['strong', 'moderate', 'strong', 'weak'],
    'route_congestion': ['low', 'moderate', 'low', 'severe']
})

# 2. Initialize and fit aggregator
aggregator = RiskAggregator()
aggregator.fit_all(train_data)

# 3. Assess risk for a new supplier
new_supplier = pd.DataFrame({
    'delivery_punctuality': [0.6],
    'quality_metrics': [0.65],
    'sustainability_compliance': [0.55],
    'financial_stability': [0.7],
    'geopolitical_events': ['high'],
    'supplier_financial_health': ['weak'],
    'route_congestion': ['severe']
})

risk = aggregator.assess_risk(new_supplier, return_details=True)

# 4. View results
print(f"Risk Score: {risk.composite_score:.2f}")
print(f"Risk Level: {risk.risk_level}")
print(f"Consensus: {risk.consensus:.2f}")
print("\nRecommendations:")
for rec in risk.recommendations[:3]:
    print(f"  • {rec}")
```

**Output:**
```
Risk Score: 0.68
Risk Level: high
Consensus: 0.82

Recommendations:
  • 🟠 HIGH RISK: Urgent action needed. Activate contingency plans...
  • [Bayesian] Consider diversifying supplier base...
  • [Gradient] NEGATIVE TREND: Risk indicators worsening...
```

## Individual Scoring Methods

### 1. Bayesian Network Scoring

Best for: Understanding causal relationships and dependencies

```python
from risk_scoring import BayesianRiskScorer

scorer = BayesianRiskScorer()

evidence = {
    'geopolitical_events': 'high',
    'supplier_financial_health': 'weak',
    'route_congestion': 'severe'
}

risk = scorer.calculate_risk(evidence)
print(f"Risk: {risk['composite_score']:.2f} ({risk['risk_level']})")
print(f"Confidence: {risk['confidence']:.2f}")
```

### 2. Clustering Risk Scoring

Best for: Peer comparison and supplier segmentation

```python
from risk_scoring import ClusteringRiskScorer

scorer = ClusteringRiskScorer(n_clusters=5)
scorer.fit(train_data)

predictions = scorer.predict(test_data)
high_risk = scorer.identify_high_risk_suppliers(test_data, threshold=0.6)

print(f"Found {len(high_risk)} high-risk suppliers")
```

### 3. Gradient-Based Calculator

Best for: Anomaly detection and trend analysis

```python
from risk_scoring import GradientRiskCalculator

calculator = GradientRiskCalculator()
calculator.fit(train_data, outcomes=actual_outcomes)

risk = calculator.calculate_risk(test_data)
print(f"Risk: {risk['risk_scores']:.2f} ± {risk['uncertainty']:.2f}")

# Analyze what's driving the risk
drivers = calculator.analyze_risk_drivers(test_data)
print(f"Primary driver: {drivers['primary_driver'].iloc[0]}")
```

## Common Use Cases

### Use Case 1: Daily Supplier Monitoring

```python
# Monitor all active suppliers
aggregator = RiskAggregator()
aggregator.fit_all(historical_data, outcomes=outcomes)

# Get daily risk updates
daily_risks = aggregator.batch_assess_risk(current_suppliers)

# Alert on high-risk suppliers
alerts = daily_risks[daily_risks['risk_level'].isin(['high', 'critical'])]
for idx, supplier in alerts.iterrows():
    send_alert(supplier)
```

### Use Case 2: New Supplier Evaluation

```python
# Evaluate multiple candidates
candidates = pd.DataFrame({
    # ... candidate data
})

# Score all candidates
risks = aggregator.batch_assess_risk(candidates)

# Get top performers (lowest risk)
best_suppliers = risks.nsmallest(5, 'composite_score')

# Generate comparison report
for supplier_id in best_suppliers.index:
    report = aggregator.generate_report(candidates.loc[[supplier_id]])
    save_report(supplier_id, report)
```

### Use Case 3: Risk Trend Analysis

```python
# Track supplier over time
supplier_history = get_monthly_data(supplier_id)

calculator = GradientRiskCalculator()
calculator.fit(supplier_history)

# Analyze trends
risk = calculator.calculate_risk(supplier_history.tail(1), return_detailed=True)

if risk['detailed_components']['gradient_score'] > 0.7:
    print("WARNING: Risk is increasing. Investigate immediately.")
```

### Use Case 4: Sensitivity Analysis

```python
# Test impact of geopolitical changes
base_evidence = {
    'supplier_financial_health': 'moderate',
    'route_congestion': 'moderate'
}

sensitivity = bayesian_scorer.sensitivity_analysis(
    base_evidence,
    'geopolitical_events',
    ['low', 'medium', 'high']
)

# Visualize impact
print(sensitivity)
```

## Key Metrics Explained

- **Composite Score** (0-1): Overall risk level from all methods
- **Risk Level**: low | moderate | high | critical
- **Confidence** (0-1): How certain the assessment is
- **Consensus** (0-1): Agreement between different methods
  - High consensus (>0.8): All methods agree - high confidence
  - Low consensus (<0.5): Conflicting signals - investigate further

## Tips for Success

1. **Start with the Aggregator**: Use `RiskAggregator` for comprehensive assessments
2. **Train on Historical Data**: Provide actual outcomes when available for better accuracy
3. **Monitor Consensus**: Low consensus indicates conflicting signals - dig deeper
4. **Regular Retraining**: Update models monthly with new data
5. **Domain Expertise**: Combine automated scores with expert judgment

## Running the Full Demo

```bash
cd risk_scoring/examples
python risk_scoring_demo.py
```

This demonstrates all features with synthetic data.

## Next Steps

- Read the [Full Documentation](README.md) for advanced features
- Review [Example Scripts](examples/) for more use cases
- Check [Tests](tests/) for usage patterns
- Customize weights and thresholds for your use case

## Troubleshooting

**"Model must be fitted"**
```python
# Always fit before predicting
if not scorer.is_fitted:
    scorer.fit(training_data)
```

**"Missing required features"**
```python
# Check required columns:
# - delivery_punctuality
# - quality_metrics
# - sustainability_compliance
# - financial_stability
```

**Low consensus scores**
```python
# Investigate individual method outputs
comparison = aggregator.compare_methods(supplier_data)
print(comparison['method_breakdown'])
```

## Support

For detailed documentation, see [README.md](README.md)

For questions or issues, consult the example scripts or tests.

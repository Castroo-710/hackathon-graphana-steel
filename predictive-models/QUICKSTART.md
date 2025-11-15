# Quick Start Guide

Get started with the Supply Chain Predictive Models in 5 minutes.

## Installation

```bash
# Navigate to the project directory
cd data-ingestion-architecture/predictive-models

# Install dependencies
pip install -r requirements.txt
```

## Running Your First Prediction

### Option 1: Run Complete Demo (Recommended)

```bash
cd examples
python complete_demo.py
```

This will demonstrate all three models with synthetic data.

### Option 2: Quick Example - LSTM Disruption Forecaster

```python
from utils.data_generator import PredictiveDataGenerator
from lstm_disruption.disruption_forecaster import DisruptionForecaster

# Generate sample data
generator = PredictiveDataGenerator(seed=42)
data = generator.generate_disruption_timeseries(n_days=365)

# Train model
forecaster = DisruptionForecaster(
    sequence_length=14,  # 2 weeks
    forecast_horizon=28   # 4 weeks
)
forecaster.fit(data, target_col='disruption_score', epochs=30)

# Make predictions
predictions = forecaster.predict(data)
print(f"Risk Level: {predictions['disruption_risk_level']}")
print(f"Peak Risk Day: {predictions['peak_risk_day']}")
```

### Option 3: Quick Example - Stockout Predictor

```python
from utils.data_generator import PredictiveDataGenerator
from multi_input_stockout.stockout_predictor import StockoutPredictor

# Generate sample data
generator = PredictiveDataGenerator(seed=42)
data = generator.generate_stockout_data(n_products=1000)

# Define feature groups
shipping_cols = ['avg_transit_days', 'port_congestion_index', 'carrier_reliability']
material_cols = ['raw_material_availability', 'supplier_inventory_level']
supplier_cols = ['supplier_quality_score', 'on_time_delivery_rate']

# Train model
predictor = StockoutPredictor()
predictor.fit(
    data,
    shipping_cols=shipping_cols,
    material_cols=material_cols,
    supplier_cols=supplier_cols,
    target_col='stockout'
)

# Predict stockout risks
predictions = predictor.predict(data)
print(f"High-risk products: {predictions['high_risk_products']['count']}")
```

### Option 4: Quick Example - Attention Forecaster

```python
from utils.data_generator import PredictiveDataGenerator
from attention_forecasting.attention_forecaster import AttentionForecaster

# Generate sample data
generator = PredictiveDataGenerator(seed=42)
data = generator.generate_attention_timeseries(n_days=180)

# Train model
forecaster = AttentionForecaster(
    sequence_length=30,
    forecast_steps=14
)
forecaster.fit(data, target_col='disruption_risk', epochs=30)

# Predict with attention analysis
predictions = forecaster.predict(data, return_attention=True)
print(f"Mean Risk: {predictions['mean_risk']:.3f}")
print(f"Top Influential Periods:")
for date, weight in zip(
    predictions['top_influential_periods']['dates'][:3],
    predictions['top_influential_periods']['weights'][:3]
):
    print(f"  {date}: {weight:.4f}")
```

## Using Your Own Data

### Format Requirements

**Time-Series Data (LSTM & Attention Models)**:
- Must include a `date` column
- Features should be numeric
- Target column (e.g., `disruption_score`) should be normalized between 0-1

Example:
```python
import pandas as pd

your_data = pd.DataFrame({
    'date': pd.date_range('2024-01-01', periods=365),
    'port_congestion_score': [...],
    'weather_severity': [...],
    'disruption_score': [...]
})

forecaster.fit(your_data, target_col='disruption_score')
```

**Product Data (Stockout Predictor)**:
- Must separate features into three groups: shipping, material, supplier
- Target should be binary (0 or 1)

Example:
```python
your_data = pd.DataFrame({
    'product_id': [...],
    'avg_transit_days': [...],
    'raw_material_availability': [...],
    'supplier_quality_score': [...],
    'stockout': [0, 1, 0, ...]
})
```

## Model Persistence

### Saving Models

```python
# Train model
forecaster.fit(data)

# Save
forecaster.save('models_saved/my_forecaster')
```

### Loading Models

```python
from lstm_disruption.disruption_forecaster import DisruptionForecaster

# Load
forecaster = DisruptionForecaster.load('models_saved/my_forecaster')

# Use immediately
predictions = forecaster.predict(new_data)
```

## Running Tests

```bash
cd tests
pytest test_models.py -v
```

## Common Issues

### Issue: TensorFlow not found
```bash
pip install tensorflow>=2.10.0
```

### Issue: Out of memory during training
- Reduce batch_size parameter
- Reduce model size (e.g., fewer LSTM units)
- Use smaller sequences

### Issue: Poor predictions
- Check data quality and normalization
- Increase training epochs
- Adjust model architecture
- Verify sufficient training data

## Next Steps

1. **Read the full documentation**: `README.md`
2. **Explore examples**: `examples/complete_demo.py`
3. **Customize models**: Adjust hyperparameters for your use case
4. **Integrate into pipeline**: Use models in production workflow

## Support

- Documentation: See `README.md`
- Examples: See `examples/` directory
- Tests: See `tests/` directory

---

**Quick Reference Card**

| Model | Best For | Input | Output |
|-------|----------|-------|--------|
| LSTM Forecaster | Time-series forecasting | Sequential data | 2-4 week forecast |
| Stockout Predictor | Product-level risk | Multi-stream features | Per-product probability |
| Attention Forecaster | Explainable predictions | Time-series data | Forecast + attention weights |

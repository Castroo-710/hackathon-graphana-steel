# Supply Chain Predictive Models

Advanced deep learning models for forecasting supply chain disruptions and predicting stockout risks across IKEA's global operations.

## Overview

This package contains three state-of-the-art predictive models designed for supply chain management:

1. **LSTM Disruption Forecaster** - Forecasts supply chain disruptions 2-4 weeks ahead
2. **Multi-Input Stockout Predictor** - Predicts stockout probability across 1,000+ product lines
3. **Attention-Based Forecaster** - Identifies which historical factors most influence future disruption risks

## Models

### 1. LSTM Disruption Forecaster

**Location**: `lstm_disruption/disruption_forecaster.py`

**Purpose**: Forecast supply chain disruptions 2-4 weeks ahead using sequential time-series data.

**Input Features**:
- Historical delay patterns
- Port congestion metrics
- Weather events
- Geopolitical risk scores
- Fuel costs and carrier utilization
- Seasonal factors

**Key Capabilities**:
- Multi-step ahead forecasting (14-28 days)
- Confidence interval estimation via Monte Carlo dropout
- Feature importance analysis
- Risk level assessment (LOW, MODERATE, HIGH, CRITICAL)

**Example Usage**:
```python
from lstm_disruption.disruption_forecaster import DisruptionForecaster

# Initialize
forecaster = DisruptionForecaster(
    sequence_length=14,  # Use 2 weeks of history
    forecast_horizon=28,  # Forecast 4 weeks ahead
    lstm_units=[128, 64, 32]
)

# Train
forecaster.fit(train_data, target_col='disruption_score', epochs=50)

# Predict
predictions = forecaster.predict(test_data, return_confidence=True)
print(f"Risk Level: {predictions['disruption_risk_level']}")
print(f"Peak Risk Day: {predictions['peak_risk_day']}")
```

### 2. Multi-Input Stockout Predictor

**Location**: `multi_input_stockout/stockout_predictor.py`

**Purpose**: Predict stockout probability by correlating shipping delays, raw material availability, and supplier performance.

**Architecture**: Three-branch neural network with separate processing for:
- **Shipping delays**: Transit times, port congestion, carrier reliability
- **Material availability**: Inventory levels, supplier status, lead times
- **Supplier performance**: Quality scores, on-time delivery, financial health

**Key Capabilities**:
- Handles 1,000+ product lines simultaneously
- Per-product risk assessment
- Feature importance by input stream
- Class imbalance handling

**Example Usage**:
```python
from multi_input_stockout.stockout_predictor import StockoutPredictor

# Define feature groups
shipping_cols = ['avg_transit_days', 'port_congestion_index', 'carrier_reliability']
material_cols = ['raw_material_availability', 'supplier_inventory_level']
supplier_cols = ['supplier_quality_score', 'on_time_delivery_rate']

# Initialize and train
predictor = StockoutPredictor(
    shipping_layers=[64, 32],
    material_layers=[64, 32],
    supplier_layers=[64, 32],
    combined_layers=[128, 64, 32]
)

predictor.fit(
    train_data,
    shipping_cols=shipping_cols,
    material_cols=material_cols,
    supplier_cols=supplier_cols,
    target_col='stockout'
)

# Predict stockout risks
predictions = predictor.predict(test_data, return_probabilities=True)
high_risk = predictions['high_risk_products']
```

### 3. Attention-Based Forecaster

**Location**: `attention_forecasting/attention_forecaster.py`

**Purpose**: Use attention mechanisms to identify which historical factors (port congestion, seasonal patterns, supplier delays) most influence future disruption risks.

**Key Features**:
- **Temporal Attention**: Identifies most influential time periods
- **Factor Analysis**: Ranks factor groups by influence
- **Interpretability**: Provides explainable predictions
- **Bidirectional LSTM**: Captures forward and backward temporal dependencies

**Key Capabilities**:
- Attention weight visualization
- Temporal importance timeline
- Factor group influence ranking
- Attention heatmap generation

**Example Usage**:
```python
from attention_forecasting.attention_forecaster import AttentionForecaster

# Initialize
forecaster = AttentionForecaster(
    sequence_length=30,
    forecast_steps=14,
    lstm_units=128,
    attention_units=64
)

# Train
forecaster.fit(train_data, target_col='disruption_risk', epochs=50)

# Predict with attention analysis
predictions = forecaster.predict(test_data, return_attention=True)

# Analyze which factors are most influential
factor_groups = {
    'Port Congestion': ['port_congestion', 'weekly_shipments'],
    'Weather/External': ['weather_events', 'geopolitical_tension'],
    'Supplier Operations': ['supplier_delays', 'inventory_level']
}
influence = forecaster.analyze_factor_influence(test_data, factor_groups)
```

## Installation

### Requirements

- Python 3.8+
- TensorFlow 2.x
- NumPy
- Pandas
- scikit-learn
- joblib

### Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the complete demonstration:
```bash
cd examples
python complete_demo.py
```

## Data Generation

The package includes synthetic data generators for testing and development:

```python
from utils.data_generator import PredictiveDataGenerator

generator = PredictiveDataGenerator(seed=42)

# Generate disruption time-series data
disruption_data = generator.generate_disruption_timeseries(
    n_days=365,
    disruption_events=5
)

# Generate stockout data
stockout_data = generator.generate_stockout_data(
    n_products=1000,
    stockout_rate=0.15
)

# Generate complete dataset
datasets = generator.generate_combined_dataset(
    n_days=365,
    n_products=1000,
    save_path='./data'
)
```

## Model Persistence

All models support saving and loading:

```python
# Save
model.save('path/to/model')

# Load
from lstm_disruption.disruption_forecaster import DisruptionForecaster
loaded_model = DisruptionForecaster.load('path/to/model')
```

## Use Cases

### Strategic Planning
Use the LSTM Disruption Forecaster to:
- Anticipate disruptions 2-4 weeks in advance
- Allocate resources proactively
- Plan alternative routes or suppliers

### Inventory Optimization
Use the Multi-Input Stockout Predictor to:
- Identify high-risk products
- Optimize safety stock levels
- Prioritize procurement actions

### Root Cause Analysis
Use the Attention-Based Forecaster to:
- Understand which factors drive disruptions
- Identify intervention points
- Create explainable reports for stakeholders

## Performance Metrics

### LSTM Disruption Forecaster
- Mean Absolute Error (MAE): Typical values 0.05-0.15
- Mean Squared Error (MSE): Typical values 0.01-0.05
- Confidence intervals: 90% coverage typical

### Multi-Input Stockout Predictor
- Typical AUC: 0.85-0.95
- Precision/Recall: Balanced via class weights
- Handles class imbalance: 5-20% stockout rates

### Attention-Based Forecaster
- MAE: Typical values 0.05-0.15
- Attention interpretability: Top-5 influential periods identified
- Factor influence: Quantified importance scores

## Architecture Diagrams

### LSTM Disruption Forecaster
```
Input Sequence (14 days × features)
    ↓
LSTM Layers (128 → 64 → 32)
    ↓
Batch Normalization
    ↓
Dense Layers (64 → 32)
    ↓
Output (28-day forecast)
```

### Multi-Input Stockout Predictor
```
Shipping Features → Dense(64→32) ↘
Material Features → Dense(64→32) → Concatenate → Dense(128→64→32) → Sigmoid
Supplier Features → Dense(64→32) ↗
```

### Attention-Based Forecaster
```
Input Sequence
    ↓
Bidirectional LSTM (128 units)
    ↓
Attention Layer (64 units) ← Attention Weights
    ↓
Dense Layers (64 → 32)
    ↓
Output Forecast
```

## Configuration

Model configurations can be customized via constructor parameters or YAML files in the `config/` directory.

Example configuration:
```yaml
lstm_disruption:
  sequence_length: 14
  forecast_horizon: 28
  lstm_units: [128, 64, 32]
  dropout_rate: 0.2
  learning_rate: 0.001

multi_input_stockout:
  shipping_layers: [64, 32]
  material_layers: [64, 32]
  supplier_layers: [64, 32]
  combined_layers: [128, 64, 32]
  dropout_rate: 0.3

attention_forecaster:
  sequence_length: 30
  forecast_steps: 14
  lstm_units: 128
  attention_units: 64
  dense_units: [64, 32]
```

## Testing

Run unit tests:
```bash
cd tests
python -m pytest
```

## Contributing

When adding new models or features:
1. Follow the existing architecture patterns
2. Include comprehensive docstrings
3. Add unit tests
4. Update this README
5. Provide example usage

## License

Internal use only - IKEA Supply Chain Analytics

## Support

For questions or issues:
- Technical lead: Supply Chain Analytics Team
- Documentation: See `/docs` folder
- Examples: See `/examples` folder

## Changelog

### Version 1.0.0 (2024-11-14)
- Initial release
- LSTM Disruption Forecaster
- Multi-Input Stockout Predictor
- Attention-Based Forecaster
- Comprehensive data generators
- Example demonstrations

"""
Basic tests for all three predictive models.
"""

import sys
sys.path.append('..')

import numpy as np
import pandas as pd
import pytest
from utils.data_generator import PredictiveDataGenerator
from lstm_disruption.disruption_forecaster import DisruptionForecaster
from multi_input_stockout.stockout_predictor import StockoutPredictor
from attention_forecasting.attention_forecaster import AttentionForecaster


class TestDisruptionForecaster:
    """Test LSTM Disruption Forecaster."""
    
    def test_initialization(self):
        """Test model initialization."""
        forecaster = DisruptionForecaster(
            sequence_length=10,
            forecast_horizon=7,
            lstm_units=[32, 16]
        )
        assert forecaster.sequence_length == 10
        assert forecaster.forecast_horizon == 7
        assert not forecaster.is_fitted
    
    def test_training(self):
        """Test model training."""
        generator = PredictiveDataGenerator(seed=42)
        data = generator.generate_disruption_timeseries(n_days=100, disruption_events=2)
        
        forecaster = DisruptionForecaster(
            sequence_length=10,
            forecast_horizon=7,
            lstm_units=[32, 16]
        )
        
        results = forecaster.fit(
            data,
            target_col='disruption_score',
            epochs=2,
            batch_size=16,
            verbose=0
        )
        
        assert forecaster.is_fitted
        assert 'mse' in results
        assert 'mae' in results
        assert results['mse'] >= 0
    
    def test_prediction(self):
        """Test model prediction."""
        generator = PredictiveDataGenerator(seed=42)
        data = generator.generate_disruption_timeseries(n_days=100, disruption_events=2)
        
        forecaster = DisruptionForecaster(
            sequence_length=10,
            forecast_horizon=7,
            lstm_units=[32, 16]
        )
        
        forecaster.fit(data, target_col='disruption_score', epochs=2, verbose=0)
        predictions = forecaster.predict(data, return_confidence=False)
        
        assert 'forecast' in predictions
        assert len(predictions['forecast']) == 7
        assert 'disruption_risk_level' in predictions


class TestStockoutPredictor:
    """Test Multi-Input Stockout Predictor."""
    
    def test_initialization(self):
        """Test model initialization."""
        predictor = StockoutPredictor(
            shipping_layers=[32, 16],
            material_layers=[32, 16],
            supplier_layers=[32, 16]
        )
        assert predictor.shipping_layers == [32, 16]
        assert not predictor.is_fitted
    
    def test_training(self):
        """Test model training."""
        generator = PredictiveDataGenerator(seed=42)
        data = generator.generate_stockout_data(n_products=200, stockout_rate=0.15)
        
        shipping_cols = ['avg_transit_days', 'port_congestion_index', 'carrier_reliability']
        material_cols = ['raw_material_availability', 'supplier_inventory_level']
        supplier_cols = ['supplier_quality_score', 'on_time_delivery_rate']
        
        predictor = StockoutPredictor(
            shipping_layers=[32, 16],
            material_layers=[32, 16],
            supplier_layers=[32, 16]
        )
        
        results = predictor.fit(
            data,
            shipping_cols=shipping_cols,
            material_cols=material_cols,
            supplier_cols=supplier_cols,
            target_col='stockout',
            epochs=2,
            verbose=0
        )
        
        assert predictor.is_fitted
        assert 'accuracy' in results
        assert 'auc' in results
    
    def test_prediction(self):
        """Test model prediction."""
        generator = PredictiveDataGenerator(seed=42)
        data = generator.generate_stockout_data(n_products=200, stockout_rate=0.15)
        
        shipping_cols = ['avg_transit_days', 'port_congestion_index', 'carrier_reliability']
        material_cols = ['raw_material_availability', 'supplier_inventory_level']
        supplier_cols = ['supplier_quality_score', 'on_time_delivery_rate']
        
        predictor = StockoutPredictor(
            shipping_layers=[32, 16],
            material_layers=[32, 16],
            supplier_layers=[32, 16]
        )
        
        predictor.fit(
            data,
            shipping_cols=shipping_cols,
            material_cols=material_cols,
            supplier_cols=supplier_cols,
            target_col='stockout',
            epochs=2,
            verbose=0
        )
        
        predictions = predictor.predict(data, return_probabilities=True)
        
        assert 'predictions' in predictions
        assert 'probabilities' in predictions
        assert len(predictions['predictions']) == len(data)


class TestAttentionForecaster:
    """Test Attention-Based Forecaster."""
    
    def test_initialization(self):
        """Test model initialization."""
        forecaster = AttentionForecaster(
            sequence_length=20,
            forecast_steps=7,
            lstm_units=64,
            attention_units=32
        )
        assert forecaster.sequence_length == 20
        assert forecaster.forecast_steps == 7
        assert not forecaster.is_fitted
    
    def test_training(self):
        """Test model training."""
        generator = PredictiveDataGenerator(seed=42)
        data = generator.generate_attention_timeseries(n_days=100)
        
        forecaster = AttentionForecaster(
            sequence_length=20,
            forecast_steps=7,
            lstm_units=64,
            attention_units=32
        )
        
        results = forecaster.fit(
            data,
            target_col='disruption_risk',
            epochs=2,
            batch_size=16,
            verbose=0
        )
        
        assert forecaster.is_fitted
        assert 'mse' in results
        assert 'mae' in results
    
    def test_prediction_with_attention(self):
        """Test model prediction with attention analysis."""
        generator = PredictiveDataGenerator(seed=42)
        data = generator.generate_attention_timeseries(n_days=100)
        
        forecaster = AttentionForecaster(
            sequence_length=20,
            forecast_steps=7,
            lstm_units=64,
            attention_units=32
        )
        
        forecaster.fit(data, target_col='disruption_risk', epochs=2, verbose=0)
        predictions = forecaster.predict(data, return_attention=True)
        
        assert 'forecast' in predictions
        assert 'attention_weights' in predictions
        assert 'top_influential_periods' in predictions
        assert len(predictions['forecast']) == 7


class TestDataGenerator:
    """Test data generation utilities."""
    
    def test_disruption_timeseries_generation(self):
        """Test disruption time-series data generation."""
        generator = PredictiveDataGenerator(seed=42)
        data = generator.generate_disruption_timeseries(n_days=100)
        
        assert len(data) == 100
        assert 'date' in data.columns
        assert 'disruption_score' in data.columns
        assert data['disruption_score'].min() >= 0
        assert data['disruption_score'].max() <= 1
    
    def test_stockout_data_generation(self):
        """Test stockout data generation."""
        generator = PredictiveDataGenerator(seed=42)
        data = generator.generate_stockout_data(n_products=500)
        
        assert len(data) == 500
        assert 'product_id' in data.columns
        assert 'stockout' in data.columns
        assert set(data['stockout'].unique()).issubset({0, 1})
    
    def test_attention_timeseries_generation(self):
        """Test attention time-series data generation."""
        generator = PredictiveDataGenerator(seed=42)
        data = generator.generate_attention_timeseries(n_days=100)
        
        assert len(data) == 100
        assert 'date' in data.columns
        assert 'disruption_risk' in data.columns
        assert 'port_congestion' in data.columns


if __name__ == "__main__":
    pytest.main([__file__, '-v'])

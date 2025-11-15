"""
Comprehensive Demo: All Three Predictive Models
Demonstrates LSTM Disruption Forecaster, Multi-Input Stockout Predictor,
and Attention-Based Forecaster on supply chain data.
"""

import sys
sys.path.append('..')

import pandas as pd
import numpy as np
from utils.data_generator import PredictiveDataGenerator, create_train_test_split
from lstm_disruption.disruption_forecaster import DisruptionForecaster
from multi_input_stockout.stockout_predictor import StockoutPredictor
from attention_forecasting.attention_forecaster import AttentionForecaster
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def demo_lstm_disruption_forecaster():
    """Demonstrate LSTM-based disruption forecasting."""
    logger.info("\n" + "=" * 80)
    logger.info("MODEL 1: LSTM DISRUPTION FORECASTER")
    logger.info("Forecasting supply chain disruptions 2-4 weeks ahead")
    logger.info("=" * 80)
    
    # Generate data
    generator = PredictiveDataGenerator(seed=42)
    data = generator.generate_disruption_timeseries(n_days=365, disruption_events=8)
    
    logger.info(f"\nGenerated {len(data)} days of time-series data")
    logger.info(f"Features: {[col for col in data.columns if col not in ['date', 'disruption_score']]}")
    
    # Split data
    train_data, test_data = create_train_test_split(data, test_size=0.2, time_based=True)
    
    # Initialize and train model
    forecaster = DisruptionForecaster(
        sequence_length=14,  # 2 weeks
        forecast_horizon=28,  # 4 weeks
        lstm_units=[128, 64, 32],
        dropout_rate=0.2
    )
    
    logger.info("\n[1/3] Training LSTM forecaster...")
    train_results = forecaster.fit(
        train_data,
        target_col='disruption_score',
        epochs=30,
        batch_size=32,
        verbose=0
    )
    
    logger.info(f"✓ Training MSE: {train_results['mse']:.4f}")
    logger.info(f"✓ Training MAE: {train_results['mae']:.4f}")
    
    # Make predictions
    logger.info("\n[2/3] Forecasting future disruptions...")
    predictions = forecaster.predict(test_data, return_confidence=True)
    
    logger.info(f"✓ Forecast horizon: {predictions['forecast_horizon_days']} days")
    logger.info(f"✓ Risk level: {predictions['disruption_risk_level']}")
    logger.info(f"✓ Peak risk on day {predictions['peak_risk_day']} with score {predictions['peak_risk_score']:.3f}")
    logger.info(f"✓ Forecast dates: {predictions['forecast_dates'][0]} to {predictions['forecast_dates'][-1]}")
    
    # Feature importance
    logger.info("\n[3/3] Analyzing feature importance...")
    importance = forecaster.get_feature_importance(train_data, n_samples=50)
    logger.info(f"\nTop 5 Most Important Features:")
    for idx, row in importance.head(5).iterrows():
        logger.info(f"  {row['feature']}: {row['importance']:.4f}")
    
    return forecaster, predictions, train_results


def demo_multi_input_stockout_predictor():
    """Demonstrate multi-input neural network for stockout prediction."""
    logger.info("\n" + "=" * 80)
    logger.info("MODEL 2: MULTI-INPUT STOCKOUT PREDICTOR")
    logger.info("Predicting stockout probability across 1,000+ product lines")
    logger.info("=" * 80)
    
    # Generate data
    generator = PredictiveDataGenerator(seed=42)
    data = generator.generate_stockout_data(n_products=1200, stockout_rate=0.15)
    
    logger.info(f"\nGenerated data for {len(data)} products")
    logger.info(f"Stockout rate: {data['stockout'].mean():.1%}")
    
    # Define feature groups
    shipping_cols = ['avg_transit_days', 'port_congestion_index', 'carrier_reliability',
                     'customs_delay_hours', 'route_complexity_score']
    material_cols = ['raw_material_availability', 'supplier_inventory_level',
                     'material_lead_time_days', 'alternative_supplier_count',
                     'material_cost_volatility']
    supplier_cols = ['supplier_quality_score', 'on_time_delivery_rate',
                     'supplier_capacity_utilization', 'supplier_financial_health',
                     'communication_responsiveness']
    
    logger.info(f"Shipping features: {len(shipping_cols)}")
    logger.info(f"Material features: {len(material_cols)}")
    logger.info(f"Supplier features: {len(supplier_cols)}")
    
    # Split data
    train_data, test_data = create_train_test_split(data, test_size=0.2, time_based=False)
    
    # Initialize and train model
    predictor = StockoutPredictor(
        shipping_layers=[64, 32],
        material_layers=[64, 32],
        supplier_layers=[64, 32],
        combined_layers=[128, 64, 32],
        dropout_rate=0.3
    )
    
    logger.info("\n[1/4] Training multi-input neural network...")
    train_results = predictor.fit(
        train_data,
        shipping_cols=shipping_cols,
        material_cols=material_cols,
        supplier_cols=supplier_cols,
        target_col='stockout',
        epochs=30,
        batch_size=64,
        verbose=0
    )
    
    logger.info(f"✓ Accuracy: {train_results['accuracy']:.4f}")
    logger.info(f"✓ Precision: {train_results['precision']:.4f}")
    logger.info(f"✓ Recall: {train_results['recall']:.4f}")
    logger.info(f"✓ F1-Score: {train_results['f1_score']:.4f}")
    logger.info(f"✓ AUC: {train_results['auc']:.4f}")
    
    # Make predictions
    logger.info("\n[2/4] Predicting stockout probabilities...")
    predictions = predictor.predict(test_data, return_probabilities=True)
    
    logger.info(f"✓ Predicted stockouts: {predictions['n_predicted_stockouts']} ({predictions['stockout_rate']:.1%})")
    logger.info(f"✓ High-risk products: {predictions['high_risk_products']['count']}")
    logger.info(f"✓ Mean probability: {predictions['mean_probability']:.3f}")
    logger.info(f"✓ Max probability: {predictions['max_probability']:.3f}")
    
    # Product-level analysis
    logger.info("\n[3/4] Analyzing top risky products...")
    product_risk = predictor.predict_by_product_line(
        test_data,
        product_id_col='product_id',
        top_n=10
    )
    logger.info(f"\nTop 5 Highest Risk Products:")
    for idx, row in product_risk.head(5).iterrows():
        logger.info(f"  {row['product_id']}: {row['stockout_probability']:.3f} ({row['risk_level']})")
    
    # Feature importance
    logger.info("\n[4/4] Computing feature importance by stream...")
    importance = predictor.get_feature_importance(train_data, n_samples=200)
    logger.info(f"\nTop 3 Features by Stream:")
    for stream in ['shipping', 'material', 'supplier']:
        stream_features = importance[importance['stream'] == stream].head(3)
        logger.info(f"\n  {stream.upper()}:")
        for idx, row in stream_features.iterrows():
            logger.info(f"    {row['feature']}: {row['importance']:.4f}")
    
    return predictor, predictions, train_results


def demo_attention_forecaster():
    """Demonstrate attention-based time-series forecasting."""
    logger.info("\n" + "=" * 80)
    logger.info("MODEL 3: ATTENTION-BASED FORECASTER")
    logger.info("Identifying which historical factors most influence future disruption risks")
    logger.info("=" * 80)
    
    # Generate data
    generator = PredictiveDataGenerator(seed=42)
    data = generator.generate_attention_timeseries(n_days=180)
    
    logger.info(f"\nGenerated {len(data)} days of time-series data")
    logger.info(f"Features: {[col for col in data.columns if col not in ['date', 'disruption_risk']]}")
    
    # Split data
    train_data, test_data = create_train_test_split(data, test_size=0.2, time_based=True)
    
    # Initialize and train model
    forecaster = AttentionForecaster(
        sequence_length=30,
        forecast_steps=14,
        lstm_units=128,
        attention_units=64,
        dense_units=[64, 32],
        dropout_rate=0.2
    )
    
    logger.info("\n[1/4] Training attention-based forecaster...")
    train_results = forecaster.fit(
        train_data,
        target_col='disruption_risk',
        epochs=30,
        batch_size=32,
        verbose=0
    )
    
    logger.info(f"✓ Training MSE: {train_results['mse']:.4f}")
    logger.info(f"✓ Training MAE: {train_results['mae']:.4f}")
    
    # Make predictions with attention analysis
    logger.info("\n[2/4] Forecasting with attention analysis...")
    predictions = forecaster.predict(test_data, return_attention=True)
    
    logger.info(f"✓ Forecast horizon: {predictions['forecast_horizon']} days")
    logger.info(f"✓ Mean risk: {predictions['mean_risk']:.3f}")
    logger.info(f"✓ Peak risk day: {predictions['peak_risk_day']} with score {predictions['max_risk']:.3f}")
    
    logger.info(f"\nTop 5 Most Influential Historical Periods:")
    for period in predictions['top_influential_periods']['dates'][:5]:
        idx = predictions['top_influential_periods']['dates'].index(period)
        weight = predictions['top_influential_periods']['weights'][idx]
        logger.info(f"  {period}: attention weight {weight:.4f}")
    
    # Timeline analysis
    logger.info("\n[3/4] Analyzing temporal importance...")
    timeline = forecaster.get_feature_importance_timeline(train_data, n_samples=50)
    
    # Find most important time periods
    top_periods = timeline.nlargest(3, 'attention_weight')
    logger.info(f"\nMost Important Time Periods (relative to forecast):")
    for idx, row in top_periods.iterrows():
        logger.info(f"  {row['relative_position']} days ago: weight {row['attention_weight']:.4f}")
    
    # Factor influence analysis
    logger.info("\n[4/4] Analyzing factor group influence...")
    factor_groups = {
        'Port Congestion': ['port_congestion', 'weekly_shipments'],
        'Weather/External': ['weather_events', 'geopolitical_tension'],
        'Supplier Operations': ['supplier_delays', 'inventory_level'],
        'Economic Factors': ['fuel_cost_index', 'seasonal_demand']
    }
    
    influence = forecaster.analyze_factor_influence(test_data, factor_groups)
    logger.info(f"\nFactor Influence Ranking:")
    for idx, row in influence.iterrows():
        logger.info(f"  {row['factor']}: {row['influence_score']:.4f}")
    
    return forecaster, predictions, train_results


def benchmark_comparison():
    """Compare all three models' performance."""
    logger.info("\n" + "=" * 80)
    logger.info("BENCHMARK: MODEL COMPARISON & SUMMARY")
    logger.info("=" * 80)
    
    comparison_data = []
    
    logger.info("\n[1/3] LSTM Disruption Forecaster:")
    logger.info("  ✓ Forecasts disruptions 2-4 weeks ahead")
    logger.info("  ✓ Uses historical patterns and trends")
    logger.info("  ✓ Provides confidence intervals")
    logger.info("  ✓ Best for: Time-series forecasting, trend analysis")
    
    logger.info("\n[2/3] Multi-Input Stockout Predictor:")
    logger.info("  ✓ Predicts stockout probability per product")
    logger.info("  ✓ Integrates shipping, material, supplier data")
    logger.info("  ✓ Handles 1,000+ product lines")
    logger.info("  ✓ Best for: Product-level risk assessment, inventory planning")
    
    logger.info("\n[3/3] Attention-Based Forecaster:")
    logger.info("  ✓ Identifies influential historical factors")
    logger.info("  ✓ Provides interpretable predictions")
    logger.info("  ✓ Analyzes temporal importance")
    logger.info("  ✓ Best for: Root cause analysis, explainable AI")


def save_model_demonstration():
    """Demonstrate model saving and loading."""
    logger.info("\n" + "=" * 80)
    logger.info("DEMONSTRATION: MODEL PERSISTENCE")
    logger.info("=" * 80)
    
    generator = PredictiveDataGenerator(seed=42)
    
    # Quick training for save demo
    logger.info("\nTraining sample model for save demonstration...")
    data = generator.generate_disruption_timeseries(n_days=100, disruption_events=2)
    train_data, _ = create_train_test_split(data, test_size=0.2)
    
    forecaster = DisruptionForecaster(
        sequence_length=10,
        forecast_horizon=7,
        lstm_units=[32, 16]
    )
    
    forecaster.fit(train_data, target_col='disruption_score', epochs=5, verbose=0)
    
    # Save model
    save_path = '../models_saved/demo_forecaster'
    forecaster.save(save_path)
    logger.info(f"✓ Model saved to {save_path}")
    
    # Load model
    loaded_forecaster = DisruptionForecaster.load(save_path)
    logger.info(f"✓ Model loaded successfully")
    
    # Verify it works
    predictions = loaded_forecaster.predict(train_data, return_confidence=False)
    logger.info(f"✓ Loaded model predictions verified")
    logger.info(f"  Forecast horizon: {predictions['forecast_horizon_days']} days")
    logger.info(f"  Risk level: {predictions['disruption_risk_level']}")


def main():
    """Run complete demonstration."""
    logger.info("\n")
    logger.info("╔" + "=" * 78 + "╗")
    logger.info("║" + " " * 78 + "║")
    logger.info("║" + "  SUPPLY CHAIN PREDICTIVE MODELS - COMPREHENSIVE DEMO".center(78) + "║")
    logger.info("║" + " " * 78 + "║")
    logger.info("╚" + "=" * 78 + "╝")
    
    # Demo each model
    lstm_model, lstm_pred, lstm_results = demo_lstm_disruption_forecaster()
    stockout_model, stockout_pred, stockout_results = demo_multi_input_stockout_predictor()
    attention_model, attention_pred, attention_results = demo_attention_forecaster()
    
    # Comparison
    benchmark_comparison()
    
    # Model persistence demo
    save_model_demonstration()
    
    # Final summary
    logger.info("\n" + "=" * 80)
    logger.info("SUMMARY")
    logger.info("=" * 80)
    logger.info("""
Three advanced predictive models have been demonstrated:

1. LSTM DISRUPTION FORECASTER
   - Forecast horizon: 2-4 weeks (14-28 days)
   - Input: Sequential time-series data
   - Output: Disruption probability scores with confidence intervals
   - Key features: Historical delays, port congestion, weather, geopolitical risks
   - Use case: Strategic planning, proactive mitigation

2. MULTI-INPUT STOCKOUT PREDICTOR
   - Scale: 1,000+ product lines simultaneously
   - Architecture: Three parallel input streams (shipping, material, supplier)
   - Output: Per-product stockout probability and risk level
   - Key features: Transit times, material availability, supplier performance
   - Use case: Inventory optimization, procurement planning

3. ATTENTION-BASED FORECASTER
   - Capability: Identifies most influential historical factors
   - Mechanism: Temporal attention weights
   - Output: Forecasts + interpretable attention analysis
   - Key features: Port congestion, seasonal patterns, supplier delays
   - Use case: Root cause analysis, explainable predictions

All models support:
✓ Model persistence (save/load)
✓ Feature importance analysis
✓ Confidence/uncertainty estimation
✓ Scalable to production environments
✓ Real-time and batch prediction modes
    """)
    
    logger.info("=" * 80)
    logger.info("DEMO COMPLETED SUCCESSFULLY!")
    logger.info("=" * 80 + "\n")


if __name__ == "__main__":
    main()

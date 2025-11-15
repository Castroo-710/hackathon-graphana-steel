"""
Complete Example: Shipping Delay Anomaly Detection
Using Hybrid Isolation Forest + LSTM System
"""

import sys
sys.path.append('..')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from utils.data_generator import SupplyChainDataGenerator
from hybrid_isolation_lstm.hybrid_detector import HybridAnomalyDetector
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    """Complete workflow for shipping delay anomaly detection."""
    
    logger.info("=" * 80)
    logger.info("SHIPPING DELAY ANOMALY DETECTION - HYBRID SYSTEM")
    logger.info("=" * 80)
    
    # Step 1: Generate or Load Data
    logger.info("\n[Step 1] Generating synthetic shipping delay data...")
    generator = SupplyChainDataGenerator()
    
    # Generate training data (normal behavior)
    train_data = generator.generate_shipping_delays(
        n_samples=1500,
        anomaly_ratio=0.05,  # Small contamination in training
        seed=42
    )
    
    # Generate test data (includes anomalies)
    test_data = generator.generate_shipping_delays(
        n_samples=500,
        anomaly_ratio=0.15,  # Higher anomaly rate in test
        seed=123
    )
    
    logger.info(f"Training samples: {len(train_data)}")
    logger.info(f"Test samples: {len(test_data)}")
    logger.info(f"Features: {train_data.drop(['timestamp', 'is_anomaly'], axis=1).columns.tolist()}")
    
    # Prepare features (exclude timestamp and label)
    feature_cols = ['delay_hours', 'port_congestion_score', 'weather_severity', 
                   'fuel_cost_usd', 'vessel_utilization']
    
    X_train = train_data[feature_cols]
    X_test = test_data[feature_cols]
    y_test = test_data['is_anomaly'].values
    
    # Step 2: Initialize Detector
    logger.info("\n[Step 2] Initializing Hybrid Anomaly Detector...")
    detector = HybridAnomalyDetector(
        isolation_contamination=0.1,
        isolation_n_estimators=100,
        lstm_sequence_length=30,
        lstm_units=64,
        lstm_dropout=0.2,
        ensemble_weight=0.6,  # 60% Isolation Forest, 40% LSTM
        threshold_percentile=95
    )
    
    # Step 3: Train the Model
    logger.info("\n[Step 3] Training the model...")
    logger.info("This may take a few minutes...")
    
    training_results = detector.fit(
        X_train,
        epochs=30,
        batch_size=32,
        validation_split=0.2,
        verbose=1
    )
    
    logger.info("\nTraining completed!")
    logger.info(f"Isolation Forest mean score: {training_results['isolation_forest_scores'].mean():.4f}")
    logger.info(f"LSTM anomaly threshold: {training_results['anomaly_threshold']:.6f}")
    
    # Step 4: Make Predictions
    logger.info("\n[Step 4] Running anomaly detection on test data...")
    predictions, scores = detector.predict(X_test, return_scores=True)
    
    # Calculate metrics
    true_anomalies = np.sum(y_test)
    detected_anomalies = np.sum(predictions == -1)
    
    # True Positives, False Positives, etc.
    tp = np.sum((predictions == -1) & (y_test == 1))
    fp = np.sum((predictions == -1) & (y_test == 0))
    tn = np.sum((predictions == 1) & (y_test == 0))
    fn = np.sum((predictions == 1) & (y_test == 1))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    logger.info("\n[Step 5] Detection Results:")
    logger.info(f"True anomalies in test set: {true_anomalies}")
    logger.info(f"Detected anomalies: {detected_anomalies}")
    logger.info(f"")
    logger.info(f"Performance Metrics:")
    logger.info(f"  Precision: {precision:.2%}")
    logger.info(f"  Recall: {recall:.2%}")
    logger.info(f"  F1-Score: {f1_score:.2%}")
    logger.info(f"  Accuracy: {(tp + tn) / len(y_test):.2%}")
    
    # Step 6: Analyze Top Anomalies
    logger.info("\n[Step 6] Analyzing top anomalies...")
    anomaly_indices = scores['anomaly_indices'][:10]
    
    logger.info(f"\nTop 10 Anomalies:")
    for idx in anomaly_indices:
        logger.info(f"\n  Sample {idx}:")
        logger.info(f"    Delay Hours: {X_test.iloc[idx]['delay_hours']:.2f}")
        logger.info(f"    Port Congestion: {X_test.iloc[idx]['port_congestion_score']:.2f}")
        logger.info(f"    Weather Severity: {X_test.iloc[idx]['weather_severity']:.2f}")
        logger.info(f"    Combined Anomaly Score: {scores['combined_scores'][idx]:.4f}")
        logger.info(f"    Isolation Forest Score: {scores['isolation_scores'][idx]:.4f}")
        logger.info(f"    LSTM Error: {scores['lstm_errors'][idx]:.4f}")
        logger.info(f"    Actual Anomaly: {'Yes' if y_test[idx] else 'No'}")
    
    # Step 7: Feature Importance
    logger.info("\n[Step 7] Feature Importance Analysis:")
    importance_df = detector.get_feature_importance()
    logger.info(f"\n{importance_df.to_string()}")
    
    # Step 8: Visualize Results
    logger.info("\n[Step 8] Generating visualizations...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Shipping Delay Anomaly Detection Results', fontsize=16)
    
    # Plot 1: Time series with anomalies
    ax1 = axes[0, 0]
    ax1.plot(X_test['delay_hours'].values, label='Delay Hours', alpha=0.7)
    anomaly_mask = predictions == -1
    ax1.scatter(np.where(anomaly_mask)[0], 
               X_test['delay_hours'].values[anomaly_mask],
               color='red', label='Detected Anomalies', s=100, alpha=0.6)
    ax1.set_xlabel('Sample Index')
    ax1.set_ylabel('Delay Hours')
    ax1.set_title('Shipping Delays with Detected Anomalies')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Anomaly scores distribution
    ax2 = axes[0, 1]
    ax2.hist(scores['combined_scores'][predictions == 1], bins=50, 
            alpha=0.7, label='Normal', color='blue')
    ax2.hist(scores['combined_scores'][predictions == -1], bins=50, 
            alpha=0.7, label='Anomaly', color='red')
    ax2.axvline(scores['threshold'], color='black', linestyle='--', 
               label=f'Threshold: {scores["threshold"]:.3f}')
    ax2.set_xlabel('Combined Anomaly Score')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Distribution of Anomaly Scores')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Isolation Forest vs LSTM scores
    ax3 = axes[1, 0]
    scatter = ax3.scatter(scores['isolation_scores'], scores['lstm_errors'],
                         c=predictions, cmap='RdYlBu', alpha=0.6, s=50)
    ax3.set_xlabel('Isolation Forest Score')
    ax3.set_ylabel('LSTM Reconstruction Error')
    ax3.set_title('Isolation Forest vs LSTM Scores')
    plt.colorbar(scatter, ax=ax3, label='Prediction')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Feature correlation with anomalies
    ax4 = axes[1, 1]
    feature_importance = importance_df.set_index('feature')['importance'].values
    ax4.barh(importance_df['feature'], feature_importance, color='steelblue')
    ax4.set_xlabel('Importance Score')
    ax4.set_title('Feature Importance')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('shipping_delay_anomalies.png', dpi=300, bbox_inches='tight')
    logger.info("Visualization saved: shipping_delay_anomalies.png")
    
    # Step 9: Save Model
    logger.info("\n[Step 9] Saving trained model...")
    detector.save_model('models/shipping_delay_detector')
    logger.info("Model saved successfully!")
    
    # Step 10: Demonstrate Model Loading
    logger.info("\n[Step 10] Demonstrating model loading...")
    loaded_detector = HybridAnomalyDetector.load_model('models/shipping_delay_detector')
    logger.info("Model loaded successfully!")
    
    # Verify loaded model works
    test_predictions = loaded_detector.predict(X_test.head())
    logger.info(f"Test predictions from loaded model: {test_predictions}")
    
    logger.info("\n" + "=" * 80)
    logger.info("WORKFLOW COMPLETED SUCCESSFULLY!")
    logger.info("=" * 80)
    
    return detector, test_data, predictions, scores


if __name__ == "__main__":
    detector, test_data, predictions, scores = main()
    
    print("\n\nExample completed! You can now:")
    print("1. Examine the generated visualization: shipping_delay_anomalies.png")
    print("2. Load the saved model for production use")
    print("3. Modify parameters in the config file for different scenarios")

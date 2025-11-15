"""
Comprehensive Demo: All Three Anomaly Detection Systems
Demonstrates Hybrid, Multi-Tier, and Ensemble detectors on supply chain data.
"""

import sys
sys.path.append('..')

import pandas as pd
import numpy as np
from utils.data_generator import SupplyChainDataGenerator
from hybrid_isolation_lstm.hybrid_detector import HybridAnomalyDetector
from multi_tier_pipeline.multi_tier_detector import MultiTierAnomalyPipeline
from ensemble_lof_svm.ensemble_detector import EnsembleAnomalyDetector
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def demo_hybrid_system():
    """Demonstrate Hybrid Isolation Forest + LSTM system."""
    logger.info("\n" + "=" * 80)
    logger.info("SYSTEM 1: HYBRID ISOLATION FOREST + LSTM")
    logger.info("=" * 80)
    
    generator = SupplyChainDataGenerator()
    data = generator.generate_shipping_delays(n_samples=1000, seed=42)
    
    feature_cols = ['delay_hours', 'port_congestion_score', 'weather_severity',
                   'fuel_cost_usd', 'vessel_utilization']
    X = data[feature_cols]
    
    detector = HybridAnomalyDetector(
        isolation_contamination=0.1,
        lstm_sequence_length=30,
        lstm_units=32
    )
    
    logger.info("Training hybrid detector...")
    detector.fit(X, epochs=20, verbose=0)
    
    logger.info("Running detection...")
    predictions, scores = detector.predict(X, return_scores=True)
    
    n_anomalies = np.sum(predictions == -1)
    logger.info(f"✓ Detected {n_anomalies} anomalies ({n_anomalies/len(X):.1%})")
    logger.info(f"✓ Mean combined score: {scores['combined_scores'].mean():.4f}")
    logger.info(f"✓ LOF-LSTM agreement: {np.mean(scores['isolation_scores'] > 0.5) == np.mean(scores['lstm_errors'] > 0.5)}")
    
    return detector, scores


def demo_multitier_system():
    """Demonstrate Multi-Tier Pipeline system."""
    logger.info("\n" + "=" * 80)
    logger.info("SYSTEM 2: MULTI-TIER PIPELINE")
    logger.info("=" * 80)
    
    generator = SupplyChainDataGenerator()
    data = generator.generate_supplier_performance(n_suppliers=500, seed=42)
    
    feature_cols = ['order_fill_rate', 'on_time_delivery', 'quality_score',
                   'cost_variance', 'lead_time_days', 'flexibility_score',
                   'reliability', 'sustainability_score']
    X = data[feature_cols]
    
    pipeline = MultiTierAnomalyPipeline(
        z_threshold=3.0,
        dbscan_eps=0.8,
        dbscan_min_samples=10,
        autoencoder_layers=[16, 8, 4]
    )
    
    logger.info("Training multi-tier pipeline...")
    pipeline.fit(X, autoencoder_epochs=30, verbose=0)
    
    logger.info("Running multi-tier detection...")
    results = pipeline.detect(X)
    
    logger.info("\nResults by tier:")
    for tier_name, tier_result in results.items():
        logger.info(f"  {tier_name.upper()}:")
        logger.info(f"    - Anomalies: {tier_result.metadata['n_anomalies']}")
        logger.info(f"    - Rate: {tier_result.metadata['anomaly_rate']:.2%}")
        if tier_name == 'tier2_clustering':
            logger.info(f"    - Clusters: {tier_result.metadata['n_clusters']}")
    
    return pipeline, results


def demo_ensemble_system():
    """Demonstrate Ensemble LOF + SVM system."""
    logger.info("\n" + "=" * 80)
    logger.info("SYSTEM 3: ENSEMBLE LOF + ONE-CLASS SVM")
    logger.info("=" * 80)
    
    generator = SupplyChainDataGenerator()
    data = generator.generate_route_performance(
        n_routes=400,
        n_features=30,
        sparsity=0.6,
        seed=42
    )
    
    # Exclude metadata columns
    feature_cols = [col for col in data.columns if col not in ['route_id', 'is_anomaly']]
    X = data[feature_cols]
    
    ensemble = EnsembleAnomalyDetector(
        lof_neighbors=15,
        svm_nu=0.1,
        voting_strategy='weighted',
        use_dimensionality_reduction=True,
        n_components=15
    )
    
    logger.info("Training ensemble detector...")
    training_results = ensemble.fit(X)
    
    logger.info(f"✓ LOF training - Mean score: {training_results['lof_stats']['mean_score']:.4f}")
    logger.info(f"✓ SVM training - Support vectors: {training_results['svm_stats']['n_support']}")
    logger.info(f"✓ Dimensionality: {training_results['dimensionality']['original']} → "
               f"{training_results['dimensionality']['reduced']}")
    
    logger.info("\nRunning ensemble detection...")
    predictions, scores = ensemble.predict(X, return_scores=True)
    
    n_anomalies = np.sum(predictions == -1)
    logger.info(f"✓ Detected {n_anomalies} anomalies ({n_anomalies/len(X):.1%})")
    logger.info(f"✓ LOF-SVM agreement rate: {scores['agreement_rate']:.2%}")
    
    # Show example anomaly explanation
    if n_anomalies > 0:
        anomaly_idx = scores['anomaly_indices'][0]
        explanation = ensemble.get_anomaly_explanation(X, anomaly_idx)
        logger.info(f"\nExample anomaly explanation (index {anomaly_idx}):")
        logger.info(f"  LOF flagged: {explanation['lof_flagged']}")
        logger.info(f"  SVM flagged: {explanation['svm_flagged']}")
        logger.info(f"  Combined score: {explanation['combined_score']:.4f}")
    
    return ensemble, scores


def benchmark_comparison():
    """Compare all three systems on the same dataset."""
    logger.info("\n" + "=" * 80)
    logger.info("BENCHMARK: COMPARING ALL THREE SYSTEMS")
    logger.info("=" * 80)
    
    # Generate common dataset
    generator = SupplyChainDataGenerator()
    data = generator.generate_supplier_performance(n_suppliers=300, seed=42)
    
    feature_cols = ['order_fill_rate', 'on_time_delivery', 'quality_score',
                   'cost_variance', 'lead_time_days', 'flexibility_score',
                   'reliability', 'sustainability_score']
    X = data[feature_cols]
    y_true = data['is_anomaly'].values
    
    results = {}
    
    # System 1: Hybrid
    logger.info("\n[1/3] Testing Hybrid system...")
    hybrid = HybridAnomalyDetector(lstm_sequence_length=20, lstm_units=16)
    hybrid.fit(X, epochs=15, verbose=0)
    hybrid_pred, _ = hybrid.predict(X, return_scores=True)
    results['Hybrid'] = hybrid_pred
    
    # System 2: Multi-Tier
    logger.info("[2/3] Testing Multi-Tier system...")
    multitier = MultiTierAnomalyPipeline(autoencoder_layers=[8, 4])
    multitier.fit(X, autoencoder_epochs=20, verbose=0)
    multitier_results = multitier.detect(X, return_details=False)
    results['Multi-Tier'] = multitier_results['anomalies']
    
    # System 3: Ensemble
    logger.info("[3/3] Testing Ensemble system...")
    ensemble = EnsembleAnomalyDetector(lof_neighbors=10)
    ensemble.fit(X)
    ensemble_pred = ensemble.predict(X)
    results['Ensemble'] = ensemble_pred
    
    # Compare results
    logger.info("\n" + "=" * 80)
    logger.info("COMPARISON RESULTS")
    logger.info("=" * 80)
    
    comparison_data = []
    for system_name, predictions in results.items():
        anomalies_detected = np.sum(predictions == -1)
        detection_rate = anomalies_detected / len(predictions)
        
        # Calculate metrics vs ground truth
        tp = np.sum((predictions == -1) & (y_true == 1))
        fp = np.sum((predictions == -1) & (y_true == 0))
        tn = np.sum((predictions == 1) & (y_true == 0))
        fn = np.sum((predictions == 1) & (y_true == 1))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        comparison_data.append({
            'System': system_name,
            'Anomalies Detected': anomalies_detected,
            'Detection Rate': f"{detection_rate:.1%}",
            'Precision': f"{precision:.2%}",
            'Recall': f"{recall:.2%}",
            'F1-Score': f"{f1:.2%}"
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    logger.info(f"\n{comparison_df.to_string(index=False)}")
    
    # Agreement analysis
    logger.info("\n" + "-" * 80)
    logger.info("SYSTEM AGREEMENT ANALYSIS")
    logger.info("-" * 80)
    
    hybrid_anomalies = set(np.where(results['Hybrid'] == -1)[0])
    multitier_anomalies = set(np.where(results['Multi-Tier'] == -1)[0])
    ensemble_anomalies = set(np.where(results['Ensemble'] == -1)[0])
    
    all_three = hybrid_anomalies & multitier_anomalies & ensemble_anomalies
    any_two = (
        (hybrid_anomalies & multitier_anomalies) |
        (hybrid_anomalies & ensemble_anomalies) |
        (multitier_anomalies & ensemble_anomalies)
    )
    
    logger.info(f"Anomalies flagged by all three systems: {len(all_three)}")
    logger.info(f"Anomalies flagged by at least two systems: {len(any_two)}")
    logger.info(f"Total unique anomalies: {len(hybrid_anomalies | multitier_anomalies | ensemble_anomalies)}")


def main():
    """Run complete demonstration."""
    logger.info("\n")
    logger.info("╔" + "=" * 78 + "╗")
    logger.info("║" + " " * 78 + "║")
    logger.info("║" + "  SUPPLY CHAIN ANOMALY DETECTION - COMPREHENSIVE DEMO".center(78) + "║")
    logger.info("║" + " " * 78 + "║")
    logger.info("╚" + "=" * 78 + "╝")
    
    # Demo each system
    hybrid_detector, hybrid_scores = demo_hybrid_system()
    pipeline, tier_results = demo_multitier_system()
    ensemble, ensemble_scores = demo_ensemble_system()
    
    # Benchmark comparison
    benchmark_comparison()
    
    logger.info("\n" + "=" * 80)
    logger.info("SUMMARY")
    logger.info("=" * 80)
    logger.info("""
Three advanced anomaly detection systems have been demonstrated:

1. HYBRID ISOLATION FOREST + LSTM
   - Best for: Time-series data with temporal dependencies
   - Strengths: Captures both point and sequential anomalies
   - Use case: Shipping delays, port congestion patterns

2. MULTI-TIER PIPELINE
   - Best for: Multi-dimensional supplier/performance data
   - Strengths: Multiple detection strategies, real-time + batch
   - Use case: Supplier performance monitoring, quality control

3. ENSEMBLE LOF + ONE-CLASS SVM
   - Best for: Sparse, high-dimensional data
   - Strengths: Robust to noise, handles sparsity well
   - Use case: Route performance, high-dimensional metrics

All systems are production-ready with:
✓ Model persistence (save/load)
✓ Configurable parameters
✓ Performance metrics
✓ Feature importance analysis
✓ Explainable predictions
    """)
    
    logger.info("=" * 80)
    logger.info("DEMO COMPLETED SUCCESSFULLY!")
    logger.info("=" * 80 + "\n")


if __name__ == "__main__":
    main()

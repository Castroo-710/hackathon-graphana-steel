"""
Unit tests for GMM Statistical Anomaly Detector
Phase 2: Statistical Baseline Testing
"""

import unittest
import numpy as np
import pandas as pd
import tempfile
import os
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from gmm_statistical import GMMStatisticalDetector, GMMDetectionResult


class TestGMMStatisticalDetector(unittest.TestCase):
    """Test suite for GMM Statistical Anomaly Detector."""
    
    @classmethod
    def setUpClass(cls):
        """Set up test data used across multiple tests."""
        np.random.seed(42)
        
        # Generate synthetic multi-modal data
        cls.n_samples = 500
        cls.n_features = 5
        
        # Three clusters (normal behavior)
        cluster1 = np.random.randn(150, cls.n_features) * 0.5 + np.array([5, 5, 5, 5, 5])
        cluster2 = np.random.randn(200, cls.n_features) * 0.7 + np.array([0, 0, 0, 0, 0])
        cluster3 = np.random.randn(100, cls.n_features) * 0.6 + np.array([-3, -3, -3, -3, -3])
        
        # Anomalies
        anomalies = np.random.randn(50, cls.n_features) * 2 + np.array([10, -10, 10, -10, 10])
        
        # Combine
        cls.data = np.vstack([cluster1, cluster2, cluster3, anomalies])
        np.random.shuffle(cls.data)
        
        # Create DataFrame version
        cls.data_df = pd.DataFrame(
            cls.data,
            columns=[f'feature_{i}' for i in range(cls.n_features)]
        )
        
        # Create ground truth labels (last 50 are anomalies)
        cls.true_labels = np.zeros(cls.n_samples, dtype=bool)
        cls.true_labels[-50:] = True
        np.random.shuffle(cls.true_labels)
    
    def test_initialization(self):
        """Test detector initialization with various parameters."""
        # Default initialization
        detector = GMMStatisticalDetector()
        self.assertIsNotNone(detector)
        self.assertEqual(detector.n_components, 3)
        self.assertEqual(detector.covariance_type, 'full')
        self.assertEqual(detector.contamination, 0.1)
        self.assertFalse(detector.is_fitted)
        
        # Custom initialization
        detector = GMMStatisticalDetector(
            n_components=5,
            covariance_type='diag',
            contamination=0.05,
            threshold_method='mahalanobis'
        )
        self.assertEqual(detector.n_components, 5)
        self.assertEqual(detector.covariance_type, 'diag')
        self.assertEqual(detector.contamination, 0.05)
        self.assertEqual(detector.threshold_method, 'mahalanobis')
    
    def test_fit_with_numpy_array(self):
        """Test fitting with numpy array."""
        detector = GMMStatisticalDetector(n_components=3)
        metrics = detector.fit(self.data[:400], verbose=False)
        
        self.assertTrue(detector.is_fitted)
        self.assertIsNotNone(detector.gmm)
        self.assertIsNotNone(detector.scaler)
        self.assertIn('n_samples', metrics)
        self.assertIn('bic', metrics)
        self.assertIn('aic', metrics)
        self.assertTrue(metrics['converged'])
    
    def test_fit_with_dataframe(self):
        """Test fitting with pandas DataFrame."""
        detector = GMMStatisticalDetector(n_components=3)
        metrics = detector.fit(self.data_df[:400], verbose=False)
        
        self.assertTrue(detector.is_fitted)
        self.assertIn('n_features', metrics)
        self.assertEqual(metrics['n_features'], self.n_features)
    
    def test_fit_with_pca(self):
        """Test fitting with PCA dimensionality reduction."""
        detector = GMMStatisticalDetector(
            n_components=3,
            use_pca=True,
            n_pca_components=3
        )
        metrics = detector.fit(self.data[:400], verbose=False)
        
        self.assertTrue(detector.is_fitted)
        self.assertIsNotNone(detector.pca)
        self.assertEqual(detector.pca.n_components, 3)
    
    def test_predict_probability_method(self):
        """Test prediction using probability threshold method."""
        detector = GMMStatisticalDetector(
            n_components=3,
            contamination=0.1,
            threshold_method='probability'
        )
        detector.fit(self.data[:400], verbose=False)
        
        results = detector.predict(self.data[400:])
        
        self.assertIsInstance(results, GMMDetectionResult)
        self.assertEqual(len(results.anomalies), 100)
        self.assertEqual(len(results.log_probabilities), 100)
        self.assertEqual(len(results.anomaly_scores), 100)
        self.assertIn('n_anomalies', results.metadata)
        self.assertIn('anomaly_rate', results.metadata)
    
    def test_predict_mahalanobis_method(self):
        """Test prediction using Mahalanobis distance method."""
        detector = GMMStatisticalDetector(
            n_components=3,
            contamination=0.1,
            threshold_method='mahalanobis'
        )
        detector.fit(self.data[:400], verbose=False)
        
        results = detector.predict(self.data[400:])
        
        self.assertIsInstance(results, GMMDetectionResult)
        self.assertTrue(np.all(results.mahalanobis_distances >= 0))
    
    def test_predict_combined_method(self):
        """Test prediction using combined threshold method."""
        detector = GMMStatisticalDetector(
            n_components=3,
            contamination=0.1,
            threshold_method='combined'
        )
        detector.fit(self.data[:400], verbose=False)
        
        results = detector.predict(self.data[400:])
        
        self.assertIsInstance(results, GMMDetectionResult)
        self.assertTrue(np.all(results.anomaly_scores >= 0))
        self.assertTrue(np.all(results.anomaly_scores <= 1))
    
    def test_predict_return_proba(self):
        """Test prediction with return_proba=True."""
        detector = GMMStatisticalDetector(n_components=3)
        detector.fit(self.data[:400], verbose=False)
        
        anomalies, scores = detector.predict(self.data[400:], return_proba=True)
        
        self.assertIsInstance(anomalies, np.ndarray)
        self.assertIsInstance(scores, np.ndarray)
        self.assertEqual(len(anomalies), len(scores))
        self.assertEqual(anomalies.dtype, bool)
    
    def test_predict_proba(self):
        """Test predict_proba method."""
        detector = GMMStatisticalDetector(n_components=3)
        detector.fit(self.data[:400], verbose=False)
        
        probas = detector.predict_proba(self.data[400:])
        
        self.assertEqual(probas.shape, (100, 3))  # 100 samples, 3 components
        self.assertTrue(np.allclose(probas.sum(axis=1), 1.0))  # Probabilities sum to 1
        self.assertTrue(np.all(probas >= 0) and np.all(probas <= 1))
    
    def test_cluster_info(self):
        """Test get_cluster_info method."""
        detector = GMMStatisticalDetector(n_components=3, covariance_type='full')
        detector.fit(self.data[:400], verbose=False)
        
        cluster_info = detector.get_cluster_info()
        
        self.assertIsInstance(cluster_info, pd.DataFrame)
        self.assertEqual(len(cluster_info), 3)
        self.assertIn('component', cluster_info.columns)
        self.assertIn('weight', cluster_info.columns)
        self.assertTrue(np.allclose(cluster_info['weight'].sum(), 1.0))
    
    def test_predict_before_fit_raises_error(self):
        """Test that predicting before fitting raises an error."""
        detector = GMMStatisticalDetector()
        
        with self.assertRaises(ValueError):
            detector.predict(self.data)
    
    def test_different_covariance_types(self):
        """Test fitting with different covariance types."""
        covariance_types = ['full', 'tied', 'diag', 'spherical']
        
        for cov_type in covariance_types:
            with self.subTest(covariance_type=cov_type):
                detector = GMMStatisticalDetector(
                    n_components=3,
                    covariance_type=cov_type
                )
                metrics = detector.fit(self.data[:400], verbose=False)
                results = detector.predict(self.data[400:])
                
                self.assertTrue(detector.is_fitted)
                self.assertIsInstance(results, GMMDetectionResult)
    
    def test_cluster_assignments(self):
        """Test that cluster assignments are consistent."""
        detector = GMMStatisticalDetector(n_components=3)
        detector.fit(self.data[:400], verbose=False)
        
        results = detector.predict(self.data[400:])
        
        # Check cluster assignments are valid
        self.assertTrue(np.all(results.cluster_assignments >= 0))
        self.assertTrue(np.all(results.cluster_assignments < 3))
        
        # Check cluster distribution metadata
        cluster_dist = results.metadata['cluster_distribution']
        self.assertEqual(sum(cluster_dist.values()), 100)
    
    def test_anomaly_scores_normalized(self):
        """Test that anomaly scores are properly normalized."""
        detector = GMMStatisticalDetector(
            n_components=3,
            threshold_method='combined'
        )
        detector.fit(self.data[:400], verbose=False)
        
        results = detector.predict(self.data[400:])
        
        # Scores should be in [0, 1]
        self.assertTrue(np.all(results.anomaly_scores >= 0))
        self.assertTrue(np.all(results.anomaly_scores <= 1))
        
        # Anomalies should have higher scores
        if results.metadata['n_anomalies'] > 0:
            anomaly_scores = results.anomaly_scores[results.anomalies]
            normal_scores = results.anomaly_scores[~results.anomalies]
            if len(normal_scores) > 0:
                self.assertGreater(np.mean(anomaly_scores), np.mean(normal_scores))
    
    def test_model_persistence(self):
        """Test saving and loading model."""
        # Create and fit detector
        detector = GMMStatisticalDetector(n_components=3)
        detector.fit(self.data[:400], verbose=False)
        
        # Get predictions before saving
        results_before = detector.predict(self.data[400:])
        
        # Save model
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pkl') as tmp:
            tmp_path = tmp.name
        
        try:
            detector.save_model(tmp_path)
            
            # Load model
            loaded_detector = GMMStatisticalDetector.load_model(tmp_path)
            
            # Get predictions after loading
            results_after = loaded_detector.predict(self.data[400:])
            
            # Compare results
            np.testing.assert_array_equal(results_before.anomalies, results_after.anomalies)
            np.testing.assert_array_almost_equal(
                results_before.anomaly_scores,
                results_after.anomaly_scores,
                decimal=5
            )
            
        finally:
            # Clean up
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
    
    def test_save_unfitted_model_raises_error(self):
        """Test that saving unfitted model raises error."""
        detector = GMMStatisticalDetector()
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pkl') as tmp:
            tmp_path = tmp.name
        
        try:
            with self.assertRaises(ValueError):
                detector.save_model(tmp_path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
    
    def test_contamination_parameter_effect(self):
        """Test that contamination parameter affects detection rate."""
        contaminations = [0.05, 0.1, 0.2]
        detection_rates = []
        
        for cont in contaminations:
            detector = GMMStatisticalDetector(
                n_components=3,
                contamination=cont
            )
            detector.fit(self.data[:400], verbose=False)
            results = detector.predict(self.data[400:])
            detection_rates.append(results.metadata['anomaly_rate'])
        
        # Higher contamination should generally lead to higher detection rate
        # (though not guaranteed for all datasets)
        self.assertGreater(detection_rates[2], detection_rates[0])
    
    def test_metadata_completeness(self):
        """Test that result metadata contains all expected fields."""
        detector = GMMStatisticalDetector(n_components=3)
        detector.fit(self.data[:400], verbose=False)
        results = detector.predict(self.data[400:])
        
        expected_fields = [
            'n_anomalies',
            'anomaly_rate',
            'mean_log_prob',
            'mean_mahal_distance',
            'anomaly_indices',
            'threshold_used',
            'cluster_distribution'
        ]
        
        for field in expected_fields:
            self.assertIn(field, results.metadata)
    
    def test_empty_data_handling(self):
        """Test handling of edge cases."""
        detector = GMMStatisticalDetector(n_components=3)
        
        # Test with very small dataset
        small_data = np.random.randn(20, 5)
        detector.fit(small_data, verbose=False)
        self.assertTrue(detector.is_fitted)
    
    def test_convergence(self):
        """Test that GMM converges."""
        detector = GMMStatisticalDetector(n_components=3)
        metrics = detector.fit(self.data[:400], verbose=False)
        
        self.assertTrue(metrics['converged'])
        self.assertLess(metrics['n_iterations'], 200)  # Should converge before max_iter


class TestGMMShippingInventoryScenarios(unittest.TestCase):
    """Test GMM detector on realistic shipping and inventory scenarios."""
    
    def test_shipping_delay_detection(self):
        """Test detection of shipping delay anomalies."""
        np.random.seed(42)
        
        # Normal shipping times (hours)
        normal = np.random.gamma(10, 3, 400)  # Mean ~30 hours
        
        # Anomalous delays
        delays = np.random.exponential(50, 100) + 100  # Very long delays
        
        # Combine
        shipping_times = np.concatenate([normal, delays]).reshape(-1, 1)
        
        # Create multi-feature dataset
        data = np.column_stack([
            shipping_times,
            shipping_times * 0.8,  # Transit time
            1 - (shipping_times / 200),  # On-time percentage
        ])
        
        # Train and predict
        detector = GMMStatisticalDetector(
            n_components=2,
            contamination=0.15
        )
        detector.fit(data[:300], verbose=False)
        results = detector.predict(data[300:])
        
        # Most delays should be detected
        delay_samples = shipping_times[300:].flatten() > 100
        detected_delays = results.anomalies[delay_samples]
        detection_rate = detected_delays.sum() / delay_samples.sum()
        
        self.assertGreater(detection_rate, 0.5)  # At least 50% detection
    
    def test_inventory_stockout_detection(self):
        """Test detection of inventory stockout risks."""
        np.random.seed(42)
        
        # Normal inventory levels (percentage)
        normal = np.random.normal(70, 15, 400)
        
        # Stockout risks
        stockouts = np.random.uniform(0, 20, 100)
        
        # Combine
        inventory_levels = np.concatenate([normal, stockouts]).reshape(-1, 1)
        
        # Create multi-feature dataset
        data = np.column_stack([
            inventory_levels,
            100 - inventory_levels,  # Stockout risk
            np.abs(inventory_levels - 70),  # Deviation from target
        ])
        
        # Train and predict
        detector = GMMStatisticalDetector(
            n_components=2,
            contamination=0.15
        )
        detector.fit(data[:300], verbose=False)
        results = detector.predict(data[300:])
        
        # Most stockouts should be detected
        stockout_samples = inventory_levels[300:].flatten() < 30
        if stockout_samples.sum() > 0:
            detected_stockouts = results.anomalies[stockout_samples]
            detection_rate = detected_stockouts.sum() / stockout_samples.sum()
            self.assertGreater(detection_rate, 0.3)  # At least 30% detection


if __name__ == '__main__':
    unittest.main(verbosity=2)

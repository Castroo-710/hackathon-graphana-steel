"""
GMM Statistical Anomaly Detection Module

This module provides Gaussian Mixture Model-based anomaly detection
for Phase 2 completion of the supply chain risk scoring system.
"""

from .gmm_detector import GMMStatisticalDetector, GMMDetectionResult

__all__ = ['GMMStatisticalDetector', 'GMMDetectionResult']
__version__ = '1.0.0'

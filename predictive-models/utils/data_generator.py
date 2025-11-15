"""
Data Generation Utilities for Predictive Models
Generates synthetic supply chain data for model training and testing.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PredictiveDataGenerator:
    """Generate synthetic supply chain data for predictive model training."""
    
    def __init__(self, seed: Optional[int] = None):
        """
        Initialize data generator.
        
        Args:
            seed: Random seed for reproducibility
        """
        if seed is not None:
            np.random.seed(seed)
        
    def generate_disruption_timeseries(
        self,
        n_days: int = 365,
        start_date: str = '2024-01-01',
        n_features: int = 10,
        disruption_events: int = 5
    ) -> pd.DataFrame:
        """
        Generate time-series data for disruption forecasting.
        
        Args:
            n_days: Number of days to generate
            start_date: Start date for time series
            n_features: Number of features
            disruption_events: Number of disruption events to inject
            
        Returns:
            DataFrame with time-series features and disruption scores
        """
        logger.info(f"Generating {n_days} days of disruption time-series data...")
        
        dates = pd.date_range(start=start_date, periods=n_days, freq='D')
        
        data = {
            'date': dates,
            'port_congestion_score': np.random.beta(2, 5, n_days) * 100,
            'weather_severity': np.random.exponential(2, n_days),
            'geopolitical_risk': np.random.gamma(2, 2, n_days),
            'fuel_cost_index': 100 + np.cumsum(np.random.randn(n_days) * 2),
            'carrier_capacity_utilization': 0.6 + np.random.beta(3, 2, n_days) * 0.4,
            'seasonal_factor': np.sin(2 * np.pi * np.arange(n_days) / 365) * 0.3 + 0.5,
            'average_delay_hours': np.random.gamma(3, 4, n_days),
            'customs_processing_time': np.random.exponential(5, n_days),
            'inventory_buffer_ratio': 0.2 + np.random.beta(2, 3, n_days) * 0.3,
            'supplier_reliability_index': 0.7 + np.random.beta(5, 2, n_days) * 0.3
        }
        
        df = pd.DataFrame(data)
        
        # Calculate base disruption score
        df['disruption_score'] = (
            0.3 * (df['port_congestion_score'] / 100) +
            0.2 * (df['weather_severity'] / df['weather_severity'].max()) +
            0.2 * (df['geopolitical_risk'] / df['geopolitical_risk'].max()) +
            0.15 * (df['average_delay_hours'] / df['average_delay_hours'].max()) +
            0.15 * (1 - df['supplier_reliability_index'])
        )
        
        # Inject disruption events
        for _ in range(disruption_events):
            start_idx = np.random.randint(0, n_days - 30)
            duration = np.random.randint(7, 21)  # 1-3 weeks
            severity = np.random.uniform(0.6, 0.95)
            
            for i in range(duration):
                if start_idx + i < n_days:
                    df.loc[start_idx + i, 'disruption_score'] = max(
                        df.loc[start_idx + i, 'disruption_score'],
                        severity * np.exp(-i / 10)  # Decay over time
                    )
        
        # Normalize disruption score
        df['disruption_score'] = np.clip(df['disruption_score'], 0, 1)
        
        logger.info(f"Generated disruption data with {disruption_events} events")
        logger.info(f"Mean disruption score: {df['disruption_score'].mean():.3f}")
        
        return df
    
    def generate_stockout_data(
        self,
        n_products: int = 1000,
        stockout_rate: float = 0.15
    ) -> pd.DataFrame:
        """
        Generate product-level data for stockout prediction.
        
        Args:
            n_products: Number of products to generate
            stockout_rate: Proportion of products with stockouts
            
        Returns:
            DataFrame with product features and stockout labels
        """
        logger.info(f"Generating stockout data for {n_products} products...")
        
        # Shipping delay features
        shipping_data = {
            'avg_transit_days': np.random.gamma(3, 2, n_products),
            'port_congestion_index': np.random.beta(2, 5, n_products) * 100,
            'carrier_reliability': 0.7 + np.random.beta(4, 2, n_products) * 0.3,
            'customs_delay_hours': np.random.exponential(8, n_products),
            'route_complexity_score': np.random.uniform(0, 1, n_products)
        }
        
        # Material availability features
        material_data = {
            'raw_material_availability': 0.5 + np.random.beta(3, 2, n_products) * 0.5,
            'supplier_inventory_level': np.random.gamma(4, 25, n_products),
            'material_lead_time_days': np.random.gamma(5, 3, n_products),
            'alternative_supplier_count': np.random.poisson(2, n_products),
            'material_cost_volatility': np.random.exponential(0.15, n_products)
        }
        
        # Supplier performance features
        supplier_data = {
            'supplier_quality_score': 0.6 + np.random.beta(4, 2, n_products) * 0.4,
            'on_time_delivery_rate': 0.7 + np.random.beta(5, 2, n_products) * 0.3,
            'supplier_capacity_utilization': 0.5 + np.random.beta(3, 3, n_products) * 0.5,
            'supplier_financial_health': 0.6 + np.random.beta(3, 2, n_products) * 0.4,
            'communication_responsiveness': 0.5 + np.random.beta(4, 3, n_products) * 0.5
        }
        
        df = pd.DataFrame().assign(
            product_id=[f"PROD_{i:05d}" for i in range(n_products)],
            **shipping_data,
            **material_data,
            **supplier_data
        )
        
        # Calculate stockout probability
        stockout_prob = (
            0.25 * (1 - df['carrier_reliability']) +
            0.20 * (1 - df['raw_material_availability']) +
            0.15 * (1 - df['supplier_quality_score']) +
            0.15 * (1 - df['on_time_delivery_rate']) +
            0.10 * (df['port_congestion_index'] / 100) +
            0.10 * (df['material_lead_time_days'] / df['material_lead_time_days'].max()) +
            0.05 * df['route_complexity_score']
        )
        
        # Generate stockout labels
        threshold = np.percentile(stockout_prob, (1 - stockout_rate) * 100)
        df['stockout'] = (stockout_prob > threshold).astype(int)
        
        logger.info(f"Generated stockout data - {df['stockout'].sum()} stockouts ({df['stockout'].mean():.1%})")
        
        return df
    
    def generate_attention_timeseries(
        self,
        n_days: int = 180,
        start_date: str = '2024-01-01'
    ) -> pd.DataFrame:
        """
        Generate time-series data with distinct patterns for attention analysis.
        
        Args:
            n_days: Number of days to generate
            start_date: Start date for time series
            
        Returns:
            DataFrame with time-series features showing different patterns
        """
        logger.info(f"Generating {n_days} days of attention-focused time-series data...")
        
        dates = pd.date_range(start=start_date, periods=n_days, freq='D')
        t = np.arange(n_days)
        
        # Generate features with different patterns
        data = {
            'date': dates,
            # Strong seasonal pattern (should get high attention at specific times)
            'seasonal_demand': 50 + 30 * np.sin(2 * np.pi * t / 30) + np.random.randn(n_days) * 5,
            # Trending pattern (gradual increase)
            'port_congestion': 30 + 0.2 * t + 10 * np.sin(2 * np.pi * t / 60) + np.random.randn(n_days) * 3,
            # Weekly pattern
            'weekly_shipments': 100 + 20 * np.sin(2 * np.pi * t / 7) + np.random.randn(n_days) * 10,
            # Sudden spikes (should get high attention during spikes)
            'weather_events': np.random.choice([0, 0, 0, 0, 1, 2, 3], n_days, p=[0.7, 0.15, 0.08, 0.04, 0.015, 0.01, 0.005]),
            # Supplier delays (occasional issues)
            'supplier_delays': np.random.exponential(2, n_days),
            # Geopolitical risk (step changes)
            'geopolitical_tension': self._generate_step_function(n_days, n_steps=4),
            # Fuel costs (correlated with port congestion)
            'fuel_cost_index': 100 + 0.15 * t + 0.3 * (30 + 0.2 * t + 10 * np.sin(2 * np.pi * t / 60)) + np.random.randn(n_days) * 5,
            # Inventory levels (inversely related to disruptions)
            'inventory_level': 80 - 0.1 * t + np.random.randn(n_days) * 8,
        }
        
        df = pd.DataFrame(data)
        
        # Calculate disruption risk combining multiple factors
        df['disruption_risk'] = (
            0.25 * (df['port_congestion'] / df['port_congestion'].max()) +
            0.20 * (df['weather_events'] / df['weather_events'].max()) +
            0.20 * (df['supplier_delays'] / df['supplier_delays'].max()) +
            0.15 * (df['geopolitical_tension'] / df['geopolitical_tension'].max()) +
            0.10 * (df['fuel_cost_index'] / df['fuel_cost_index'].max()) +
            0.10 * (1 - df['inventory_level'] / df['inventory_level'].max())
        )
        
        # Add some lag effects (past events influence future risk)
        for lag in [3, 7, 14]:
            df['disruption_risk'] += 0.05 * df['port_congestion'].shift(lag).fillna(0) / df['port_congestion'].max()
        
        df['disruption_risk'] = np.clip(df['disruption_risk'], 0, 1)
        
        logger.info(f"Generated attention data - mean risk: {df['disruption_risk'].mean():.3f}")
        
        return df
    
    def _generate_step_function(self, n_points: int, n_steps: int = 3) -> np.ndarray:
        """Generate a step function with random step heights."""
        steps = np.zeros(n_points)
        step_size = n_points // n_steps
        
        current_value = np.random.uniform(0.2, 0.4)
        for i in range(n_steps):
            start = i * step_size
            end = start + step_size if i < n_steps - 1 else n_points
            steps[start:end] = current_value
            current_value = np.random.uniform(0.2, 0.8)
        
        return steps + np.random.randn(n_points) * 0.05
    
    def generate_combined_dataset(
        self,
        n_days: int = 365,
        n_products: int = 1000,
        save_path: Optional[str] = None
    ) -> Dict[str, pd.DataFrame]:
        """
        Generate complete dataset for all three models.
        
        Args:
            n_days: Number of days for time-series data
            n_products: Number of products
            save_path: Optional path to save generated data
            
        Returns:
            Dictionary with datasets for each model
        """
        logger.info("Generating complete combined dataset...")
        
        datasets = {
            'disruption_forecast': self.generate_disruption_timeseries(n_days=n_days),
            'stockout_prediction': self.generate_stockout_data(n_products=n_products),
            'attention_analysis': self.generate_attention_timeseries(n_days=n_days)
        }
        
        if save_path:
            import os
            os.makedirs(save_path, exist_ok=True)
            
            for name, df in datasets.items():
                filepath = os.path.join(save_path, f'{name}.csv')
                df.to_csv(filepath, index=False)
                logger.info(f"Saved {name} to {filepath}")
        
        return datasets
    
    def add_realistic_noise(
        self,
        df: pd.DataFrame,
        noise_level: float = 0.05
    ) -> pd.DataFrame:
        """
        Add realistic noise to data (missing values, outliers).
        
        Args:
            df: Input DataFrame
            noise_level: Proportion of noise to add
            
        Returns:
            DataFrame with added noise
        """
        df_noisy = df.copy()
        
        # Add missing values randomly
        for col in df_noisy.select_dtypes(include=[np.number]).columns:
            if col not in ['date', 'product_id']:
                mask = np.random.random(len(df_noisy)) < noise_level * 0.5
                df_noisy.loc[mask, col] = np.nan
        
        # Add outliers
        for col in df_noisy.select_dtypes(include=[np.number]).columns:
            if col not in ['date', 'product_id']:
                mask = np.random.random(len(df_noisy)) < noise_level * 0.3
                outlier_values = df_noisy[col].mean() + df_noisy[col].std() * np.random.uniform(3, 5, mask.sum())
                df_noisy.loc[mask, col] = outlier_values
        
        return df_noisy


def create_train_test_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    time_based: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data into training and testing sets.
    
    Args:
        df: Input DataFrame
        test_size: Proportion of data for testing
        time_based: If True, use time-based split; otherwise random
        
    Returns:
        Tuple of (train_df, test_df)
    """
    if time_based and 'date' in df.columns:
        # Time-based split
        split_idx = int(len(df) * (1 - test_size))
        train_df = df.iloc[:split_idx].copy()
        test_df = df.iloc[split_idx:].copy()
    else:
        # Random split
        train_df = df.sample(frac=1-test_size, random_state=42)
        test_df = df.drop(train_df.index)
    
    return train_df, test_df


if __name__ == "__main__":
    # Example usage
    generator = PredictiveDataGenerator(seed=42)
    
    # Generate sample datasets
    datasets = generator.generate_combined_dataset(
        n_days=365,
        n_products=1000,
        save_path='../data'
    )
    
    print("\nDataset Summary:")
    for name, df in datasets.items():
        print(f"\n{name}:")
        print(f"  Shape: {df.shape}")
        print(f"  Columns: {', '.join(df.columns[:5])}...")

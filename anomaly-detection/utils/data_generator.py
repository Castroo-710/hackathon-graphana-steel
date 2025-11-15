"""
Sample Data Generators for Anomaly Detection Systems
Generates synthetic supply chain data for testing and demonstration.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SupplyChainDataGenerator:
    """Generate realistic supply chain data with anomalies."""
    
    @staticmethod
    def generate_shipping_delays(
        n_samples: int = 1000,
        anomaly_ratio: float = 0.1,
        include_timestamps: bool = True,
        seed: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Generate time-series shipping delay data with port congestion metrics.
        
        Args:
            n_samples: Number of samples to generate
            anomaly_ratio: Proportion of samples with anomalies
            include_timestamps: Whether to include timestamp column
            seed: Random seed for reproducibility
            
        Returns:
            DataFrame with shipping delay data
        """
        if seed is not None:
            np.random.seed(seed)
        
        # Time series with seasonal patterns
        t = np.linspace(0, 4 * np.pi, n_samples)
        
        # Base patterns
        base_delay = 5 + 3 * np.sin(t) + np.random.normal(0, 1, n_samples)
        port_congestion = 0.5 + 0.2 * np.cos(t) + np.random.normal(0, 0.1, n_samples)
        weather_severity = np.abs(2 * np.sin(t/2) + np.random.normal(0, 0.5, n_samples))
        fuel_cost = 100 + 20 * np.sin(t/3) + np.random.normal(0, 5, n_samples)
        vessel_utilization = 0.7 + 0.15 * np.cos(t/4) + np.random.normal(0, 0.05, n_samples)
        
        # Add anomalies
        n_anomalies = int(n_samples * anomaly_ratio)
        anomaly_indices = np.random.choice(n_samples, n_anomalies, replace=False)
        
        base_delay[anomaly_indices] += np.random.uniform(10, 30, n_anomalies)
        port_congestion[anomaly_indices] += np.random.uniform(0.3, 0.8, n_anomalies)
        weather_severity[anomaly_indices] += np.random.uniform(3, 8, n_anomalies)
        
        # Clip values to realistic ranges
        port_congestion = np.clip(port_congestion, 0, 1)
        weather_severity = np.clip(weather_severity, 0, 10)
        vessel_utilization = np.clip(vessel_utilization, 0, 1)
        
        data = {
            'delay_hours': base_delay,
            'port_congestion_score': port_congestion,
            'weather_severity': weather_severity,
            'fuel_cost_usd': fuel_cost,
            'vessel_utilization': vessel_utilization
        }
        
        if include_timestamps:
            start_date = datetime.now() - timedelta(days=n_samples)
            timestamps = [start_date + timedelta(hours=i) for i in range(n_samples)]
            data['timestamp'] = timestamps
        
        df = pd.DataFrame(data)
        df['is_anomaly'] = False
        df.loc[anomaly_indices, 'is_anomaly'] = True
        
        logger.info(f"Generated {n_samples} shipping delay samples with {n_anomalies} anomalies")
        return df
    
    @staticmethod
    def generate_supplier_performance(
        n_suppliers: int = 500,
        anomaly_ratio: float = 0.15,
        seed: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Generate supplier performance data with multiple metrics.
        
        Args:
            n_suppliers: Number of supplier records
            anomaly_ratio: Proportion of anomalous suppliers
            seed: Random seed
            
        Returns:
            DataFrame with supplier performance data
        """
        if seed is not None:
            np.random.seed(seed)
        
        # Create three clusters of suppliers
        n_cluster1 = n_suppliers // 3
        n_cluster2 = n_suppliers // 3
        n_cluster3 = n_suppliers - n_cluster1 - n_cluster2
        
        # Cluster 1: High performers
        cluster1 = {
            'order_fill_rate': np.random.normal(0.95, 0.02, n_cluster1),
            'on_time_delivery': np.random.normal(0.93, 0.03, n_cluster1),
            'quality_score': np.random.normal(4.5, 0.3, n_cluster1),
            'cost_variance': np.random.normal(0.02, 0.01, n_cluster1),
            'lead_time_days': np.random.normal(10, 2, n_cluster1),
            'flexibility_score': np.random.normal(0.85, 0.1, n_cluster1),
            'reliability': np.random.normal(0.90, 0.05, n_cluster1),
            'sustainability_score': np.random.normal(0.80, 0.1, n_cluster1)
        }
        
        # Cluster 2: Medium performers
        cluster2 = {
            'order_fill_rate': np.random.normal(0.85, 0.05, n_cluster2),
            'on_time_delivery': np.random.normal(0.80, 0.08, n_cluster2),
            'quality_score': np.random.normal(3.8, 0.5, n_cluster2),
            'cost_variance': np.random.normal(0.05, 0.02, n_cluster2),
            'lead_time_days': np.random.normal(18, 4, n_cluster2),
            'flexibility_score': np.random.normal(0.70, 0.12, n_cluster2),
            'reliability': np.random.normal(0.75, 0.08, n_cluster2),
            'sustainability_score': np.random.normal(0.65, 0.12, n_cluster2)
        }
        
        # Cluster 3: Low performers
        cluster3 = {
            'order_fill_rate': np.random.normal(0.70, 0.08, n_cluster3),
            'on_time_delivery': np.random.normal(0.65, 0.12, n_cluster3),
            'quality_score': np.random.normal(3.0, 0.6, n_cluster3),
            'cost_variance': np.random.normal(0.10, 0.04, n_cluster3),
            'lead_time_days': np.random.normal(28, 6, n_cluster3),
            'flexibility_score': np.random.normal(0.55, 0.15, n_cluster3),
            'reliability': np.random.normal(0.60, 0.12, n_cluster3),
            'sustainability_score': np.random.normal(0.50, 0.15, n_cluster3)
        }
        
        # Combine clusters
        data = {}
        for key in cluster1.keys():
            data[key] = np.concatenate([cluster1[key], cluster2[key], cluster3[key]])
        
        # Add anomalies
        n_anomalies = int(n_suppliers * anomaly_ratio)
        anomaly_indices = np.random.choice(n_suppliers, n_anomalies, replace=False)
        
        for idx in anomaly_indices:
            # Random extreme values
            if np.random.rand() > 0.5:
                # Extremely poor performance
                data['order_fill_rate'][idx] = np.random.uniform(0.3, 0.5)
                data['on_time_delivery'][idx] = np.random.uniform(0.2, 0.4)
                data['quality_score'][idx] = np.random.uniform(1.0, 2.5)
            else:
                # Suspicious good performance
                data['order_fill_rate'][idx] = np.random.uniform(0.98, 1.0)
                data['cost_variance'][idx] = np.random.uniform(-0.2, -0.1)
        
        # Clip values to valid ranges
        data['order_fill_rate'] = np.clip(data['order_fill_rate'], 0, 1)
        data['on_time_delivery'] = np.clip(data['on_time_delivery'], 0, 1)
        data['quality_score'] = np.clip(data['quality_score'], 1, 5)
        data['flexibility_score'] = np.clip(data['flexibility_score'], 0, 1)
        data['reliability'] = np.clip(data['reliability'], 0, 1)
        data['sustainability_score'] = np.clip(data['sustainability_score'], 0, 1)
        
        # Add supplier IDs
        data['supplier_id'] = [f"SUP-{i:04d}" for i in range(n_suppliers)]
        
        df = pd.DataFrame(data)
        df['is_anomaly'] = False
        df.loc[anomaly_indices, 'is_anomaly'] = True
        
        logger.info(f"Generated {n_suppliers} supplier records with {n_anomalies} anomalies")
        return df
    
    @staticmethod
    def generate_route_performance(
        n_routes: int = 300,
        n_features: int = 50,
        sparsity: float = 0.7,
        anomaly_ratio: float = 0.1,
        seed: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Generate high-dimensional sparse route performance data.
        
        Args:
            n_routes: Number of route records
            n_features: Number of features (metrics)
            sparsity: Proportion of zero values (0-1)
            anomaly_ratio: Proportion of anomalous routes
            seed: Random seed
            
        Returns:
            DataFrame with route performance data
        """
        if seed is not None:
            np.random.seed(seed)
        
        # Generate base data
        data = np.random.randn(n_routes, n_features)
        
        # Make sparse by zeroing out values
        mask = np.random.rand(n_routes, n_features) < sparsity
        data[mask] = 0
        
        # Add anomalies
        n_anomalies = int(n_routes * anomaly_ratio)
        anomaly_indices = np.random.choice(n_routes, n_anomalies, replace=False)
        
        # Anomalies have different distribution
        data[anomaly_indices] += np.random.randn(n_anomalies, n_features) * 3
        
        # Create feature names
        feature_names = [
            'transit_time', 'cost_per_km', 'fuel_efficiency', 'on_time_pct',
            'damage_rate', 'carbon_emissions', 'driver_rating', 'vehicle_age',
            'maintenance_cost', 'route_complexity'
        ] + [f'metric_{i}' for i in range(10, n_features)]
        
        df = pd.DataFrame(data, columns=feature_names[:n_features])
        df['route_id'] = [f"ROUTE-{i:04d}" for i in range(n_routes)]
        df['is_anomaly'] = False
        df.loc[anomaly_indices, 'is_anomaly'] = True
        
        logger.info(f"Generated {n_routes} route records with {n_features} features "
                   f"({sparsity:.1%} sparse) and {n_anomalies} anomalies")
        return df
    
    @staticmethod
    def generate_port_congestion_timeseries(
        n_ports: int = 10,
        n_timesteps: int = 1000,
        anomaly_ratio: float = 0.05,
        seed: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Generate multi-port congestion time series data.
        
        Args:
            n_ports: Number of ports to simulate
            n_timesteps: Number of time steps
            anomaly_ratio: Proportion of anomalous measurements
            seed: Random seed
            
        Returns:
            DataFrame with port congestion time series
        """
        if seed is not None:
            np.random.seed(seed)
        
        port_names = [f"Port_{chr(65+i)}" for i in range(n_ports)]
        timestamps = pd.date_range(
            start=datetime.now() - timedelta(hours=n_timesteps),
            periods=n_timesteps,
            freq='H'
        )
        
        data_list = []
        
        for port in port_names:
            # Each port has its own base pattern
            t = np.linspace(0, 4 * np.pi, n_timesteps)
            phase = np.random.uniform(0, 2 * np.pi)
            
            congestion = (
                0.5 +
                0.2 * np.sin(t + phase) +  # Daily pattern
                0.1 * np.sin(t/7 + phase) +  # Weekly pattern
                np.random.normal(0, 0.05, n_timesteps)
            )
            
            vessel_count = np.random.poisson(20, n_timesteps) + \
                          5 * np.sin(t + phase)
            
            wait_time = congestion * 24 + np.random.normal(0, 2, n_timesteps)
            
            berth_occupancy = congestion * 0.9 + np.random.normal(0, 0.05, n_timesteps)
            
            # Add anomalies
            n_anomalies = int(n_timesteps * anomaly_ratio)
            anomaly_indices = np.random.choice(n_timesteps, n_anomalies, replace=False)
            
            congestion[anomaly_indices] += np.random.uniform(0.3, 0.7, n_anomalies)
            vessel_count[anomaly_indices] += np.random.randint(15, 30, n_anomalies)
            wait_time[anomaly_indices] += np.random.uniform(12, 36, n_anomalies)
            
            # Clip to valid ranges
            congestion = np.clip(congestion, 0, 1)
            vessel_count = np.maximum(vessel_count, 0)
            wait_time = np.maximum(wait_time, 0)
            berth_occupancy = np.clip(berth_occupancy, 0, 1)
            
            for i in range(n_timesteps):
                data_list.append({
                    'timestamp': timestamps[i],
                    'port': port,
                    'congestion_score': congestion[i],
                    'vessel_count': int(vessel_count[i]),
                    'wait_time_hours': wait_time[i],
                    'berth_occupancy': berth_occupancy[i],
                    'is_anomaly': i in anomaly_indices
                })
        
        df = pd.DataFrame(data_list)
        
        logger.info(f"Generated time series for {n_ports} ports with {n_timesteps} timesteps each")
        return df


def generate_all_datasets(output_dir: str = "data", seed: int = 42):
    """
    Generate all sample datasets and save to files.
    
    Args:
        output_dir: Directory to save generated data
        seed: Random seed for reproducibility
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    generator = SupplyChainDataGenerator()
    
    # Generate datasets
    logger.info("Generating all sample datasets...")
    
    shipping = generator.generate_shipping_delays(n_samples=2000, seed=seed)
    shipping.to_csv(f"{output_dir}/shipping_delays.csv", index=False)
    logger.info(f"Saved: {output_dir}/shipping_delays.csv")
    
    suppliers = generator.generate_supplier_performance(n_suppliers=800, seed=seed)
    suppliers.to_csv(f"{output_dir}/supplier_performance.csv", index=False)
    logger.info(f"Saved: {output_dir}/supplier_performance.csv")
    
    routes = generator.generate_route_performance(n_routes=500, n_features=50, seed=seed)
    routes.to_csv(f"{output_dir}/route_performance.csv", index=False)
    logger.info(f"Saved: {output_dir}/route_performance.csv")
    
    ports = generator.generate_port_congestion_timeseries(n_ports=15, n_timesteps=1500, seed=seed)
    ports.to_csv(f"{output_dir}/port_congestion.csv", index=False)
    logger.info(f"Saved: {output_dir}/port_congestion.csv")
    
    logger.info(f"All datasets generated and saved to {output_dir}/")


if __name__ == "__main__":
    generate_all_datasets()

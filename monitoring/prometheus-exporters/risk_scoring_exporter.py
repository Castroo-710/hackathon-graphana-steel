"""
Prometheus Metrics Exporter for Risk Scoring System
Phase 5: Integration - Exposes metrics for Grafana dashboards

This exporter collects metrics from:
- Risk scoring engine
- Anomaly detectors (GMM, Isolation Forest, LSTM)
- Supplier performance data
- Carbon footprint calculations
"""

import time
import logging
from prometheus_client import start_http_server, Gauge, Counter, Histogram
from prometheus_client import REGISTRY
from typing import Dict, List
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RiskScoringMetricsExporter:
    """Exports risk scoring metrics to Prometheus."""
    
    def __init__(self, port: int = 8001):
        """
        Initialize the metrics exporter.
        
        Args:
            port: Port to expose metrics on
        """
        self.port = port
        
        # Supply Chain Health Metrics
        self.health_score = Gauge(
            'supply_chain_health_score',
            'Overall supply chain health score (0-100)',
            registry=REGISTRY
        )
        
        # Risk Scoring Metrics
        self.risk_score_supplier = Gauge(
            'risk_score_supplier',
            'Risk score for each supplier',
            ['supplier_id', 'supplier_name', 'risk_level', 'category'],
            registry=REGISTRY
        )
        
        self.critical_alerts = Counter(
            'risk_scoring_critical_alerts_total',
            'Total number of critical alerts',
            ['alert_type'],
            registry=REGISTRY
        )
        
        # Anomaly Detection Metrics
        self.active_anomalies = Gauge(
            'anomaly_detector_active_anomalies',
            'Number of currently active anomalies',
            ['detector_type', 'severity'],
            registry=REGISTRY
        )
        
        self.anomaly_predictions = Counter(
            'anomaly_detector_predictions_total',
            'Total anomaly predictions',
            ['system', 'severity'],
            registry=REGISTRY
        )
        
        self.detection_processing_time = Histogram(
            'anomaly_detector_processing_time_seconds',
            'Time spent processing anomaly detection',
            ['system'],
            registry=REGISTRY
        )
        
        # LSTM Forecasting Metrics
        self.disruption_forecast = Gauge(
            'lstm_disruption_forecast_probability',
            'Probability of disruption in 2-4 weeks',
            ['forecast_horizon_days'],
            registry=REGISTRY
        )
        
        # Shipping Delay Metrics
        self.shipping_delay = Gauge(
            'shipping_delay_hours',
            'Shipping delay in hours',
            ['route', 'carrier', 'anomaly'],
            registry=REGISTRY
        )
        
        # Inventory Metrics
        self.inventory_stockout_risk = Gauge(
            'inventory_stockout_risk',
            'Risk of inventory stockout',
            ['product_id', 'warehouse'],
            registry=REGISTRY
        )
        
        # Alternative Sourcing Metrics
        self.alternative_suppliers = Gauge(
            'supplier_alternative_available',
            'Alternative suppliers available',
            ['status', 'region'],
            registry=REGISTRY
        )
        
        self.sourcing_recommendations = Counter(
            'sourcing_recommendation_total',
            'Sourcing recommendations generated',
            ['action', 'reason'],
            registry=REGISTRY
        )
        
        self.sourcing_risk_reduction = Gauge(
            'sourcing_recommendation_risk_reduction',
            'Potential risk reduction from sourcing changes',
            ['recommendation_id'],
            registry=REGISTRY
        )
        
        self.sourcing_cost_savings = Gauge(
            'sourcing_recommendation_cost_savings',
            'Potential cost savings from sourcing changes',
            ['recommendation_id'],
            registry=REGISTRY
        )
        
        self.switchover_risk = Gauge(
            'sourcing_switchover_risk_score',
            'Risk score for supplier switchover',
            ['current_supplier', 'alternative_supplier'],
            registry=REGISTRY
        )
        
        self.implementation_timeline = Gauge(
            'sourcing_recommendation_implementation_days',
            'Days required to implement sourcing change',
            ['recommendation_id'],
            registry=REGISTRY
        )
        
        self.supplier_diversification = Gauge(
            'supplier_diversification_score',
            'Overall supplier diversification score',
            registry=REGISTRY
        )
        
        # Carbon Footprint Metrics
        self.carbon_emissions = Gauge(
            'supplier_carbon_emissions_tons_co2',
            'Carbon emissions in tons CO2e',
            ['supplier_id', 'supplier_name', 'category', 'region'],
            registry=REGISTRY
        )
        
        self.carbon_scope1 = Gauge(
            'supplier_carbon_scope1_emissions',
            'Scope 1 (Direct) emissions',
            ['supplier_id'],
            registry=REGISTRY
        )
        
        self.carbon_scope2 = Gauge(
            'supplier_carbon_scope2_emissions',
            'Scope 2 (Energy) emissions',
            ['supplier_id'],
            registry=REGISTRY
        )
        
        self.carbon_scope3 = Gauge(
            'supplier_carbon_scope3_emissions',
            'Scope 3 (Supply Chain) emissions',
            ['supplier_id'],
            registry=REGISTRY
        )
        
        self.carbon_intensity = Gauge(
            'supplier_carbon_intensity',
            'Carbon intensity (kg CO2e per dollar)',
            ['supplier_id', 'region', 'country'],
            registry=REGISTRY
        )
        
        self.renewable_energy = Gauge(
            'supplier_renewable_energy_percent',
            'Percentage of renewable energy used',
            ['supplier_id'],
            registry=REGISTRY
        )
        
        self.carbon_certification = Gauge(
            'supplier_carbon_certification',
            'Carbon certification status (1=certified, 0=not)',
            ['supplier_id', 'status'],
            registry=REGISTRY
        )
        
        self.carbon_offset = Gauge(
            'carbon_offset_credits_tons',
            'Carbon offset credits applied',
            ['supplier_id'],
            registry=REGISTRY
        )
        
        self.transport_emissions = Gauge(
            'transportation_carbon_emissions',
            'Transportation emissions by mode',
            ['transport_mode', 'route'],
            registry=REGISTRY
        )
        
        self.carbon_initiative = Gauge(
            'supplier_carbon_initiative',
            'Active carbon reduction initiatives',
            ['supplier_id', 'status'],
            registry=REGISTRY
        )
        
        self.emissions_2030_target = Gauge(
            'supplier_emissions_2030_target',
            'Target emissions reduction by 2030',
            ['supplier_id'],
            registry=REGISTRY
        )
        
        self.carbon_baseline = Gauge(
            'carbon_emissions_baseline',
            'Baseline carbon emissions for comparison',
            registry=REGISTRY
        )
        
        # Supplier Performance Metrics
        self.supplier_performance = Gauge(
            'supplier_performance_score',
            'Overall supplier performance score',
            ['supplier_id', 'supplier_name'],
            registry=REGISTRY
        )
        
        self.supplier_cost = Gauge(
            'supplier_cost_per_unit',
            'Cost per unit from supplier',
            ['supplier_id', 'type'],
            registry=REGISTRY
        )
        
        self.supplier_quality = Gauge(
            'supplier_quality_score',
            'Quality score for supplier',
            ['supplier_id', 'type'],
            registry=REGISTRY
        )
        
        self.supplier_lead_time = Gauge(
            'supplier_lead_time_days',
            'Lead time in days',
            ['supplier_id', 'type'],
            registry=REGISTRY
        )
        
        self.supplier_capacity = Gauge(
            'supplier_capacity_available',
            'Available capacity',
            ['supplier_id', 'type'],
            registry=REGISTRY
        )
        
        self.supplier_annual_spend = Gauge(
            'supplier_annual_spend_usd',
            'Annual spend with supplier in USD',
            ['supplier_id'],
            registry=REGISTRY
        )
        
        self.carbon_threshold = Gauge(
            'supplier_carbon_threshold',
            'Carbon emissions threshold',
            ['supplier_id'],
            registry=REGISTRY
        )
        
        logger.info(f"Metrics exporter initialized on port {port}")
    
    def update_health_score(self, score: float):
        """Update overall supply chain health score."""
        self.health_score.set(score)
    
    def update_supplier_risk(
        self,
        supplier_id: str,
        supplier_name: str,
        risk_score: float,
        risk_level: str,
        category: str
    ):
        """Update risk score for a supplier."""
        self.risk_score_supplier.labels(
            supplier_id=supplier_id,
            supplier_name=supplier_name,
            risk_level=risk_level,
            category=category
        ).set(risk_score)
    
    def record_critical_alert(self, alert_type: str):
        """Record a critical alert."""
        self.critical_alerts.labels(alert_type=alert_type).inc()
    
    def update_anomalies(
        self,
        detector_type: str,
        severity: str,
        count: int
    ):
        """Update active anomaly count."""
        self.active_anomalies.labels(
            detector_type=detector_type,
            severity=severity
        ).set(count)
    
    def record_anomaly_prediction(self, system: str, severity: str):
        """Record an anomaly prediction."""
        self.anomaly_predictions.labels(
            system=system,
            severity=severity
        ).inc()
    
    def update_carbon_emissions(
        self,
        supplier_id: str,
        supplier_name: str,
        emissions: float,
        category: str,
        region: str,
        scope1: float = 0,
        scope2: float = 0,
        scope3: float = 0
    ):
        """Update carbon emissions for a supplier."""
        self.carbon_emissions.labels(
            supplier_id=supplier_id,
            supplier_name=supplier_name,
            category=category,
            region=region
        ).set(emissions)
        
        self.carbon_scope1.labels(supplier_id=supplier_id).set(scope1)
        self.carbon_scope2.labels(supplier_id=supplier_id).set(scope2)
        self.carbon_scope3.labels(supplier_id=supplier_id).set(scope3)
    
    def update_sourcing_recommendation(
        self,
        recommendation_id: str,
        risk_reduction: float,
        cost_savings: float,
        implementation_days: int
    ):
        """Update sourcing recommendation metrics."""
        self.sourcing_risk_reduction.labels(
            recommendation_id=recommendation_id
        ).set(risk_reduction)
        
        self.sourcing_cost_savings.labels(
            recommendation_id=recommendation_id
        ).set(cost_savings)
        
        self.implementation_timeline.labels(
            recommendation_id=recommendation_id
        ).set(implementation_days)
    
    def generate_demo_data(self):
        """Generate demo data for dashboard testing."""
        logger.info("Generating demo metrics data...")
        
        # Overall health score
        self.update_health_score(75.5)
        
        # Sample suppliers
        suppliers = [
            {
                'id': 'SUP-001', 'name': 'Acme Manufacturing', 
                'risk': 0.35, 'level': 'low', 'category': 'electronics',
                'carbon': 450, 'region': 'US-East', 'scope1': 150, 'scope2': 200, 'scope3': 100
            },
            {
                'id': 'SUP-002', 'name': 'Global Logistics Co', 
                'risk': 0.68, 'level': 'medium', 'category': 'transportation',
                'carbon': 1200, 'region': 'EU-West', 'scope1': 400, 'scope2': 500, 'scope3': 300
            },
            {
                'id': 'SUP-003', 'name': 'Asian Components Ltd', 
                'risk': 0.82, 'level': 'high', 'category': 'components',
                'carbon': 2500, 'region': 'APAC', 'scope1': 800, 'scope2': 1000, 'scope3': 700
            },
            {
                'id': 'SUP-004', 'name': 'EcoFriendly Supplies', 
                'risk': 0.25, 'level': 'low', 'category': 'packaging',
                'carbon': 150, 'region': 'US-West', 'scope1': 50, 'scope2': 60, 'scope3': 40
            },
            {
                'id': 'SUP-005', 'name': 'Heavy Industries Inc', 
                'risk': 0.91, 'level': 'critical', 'category': 'raw-materials',
                'carbon': 5000, 'region': 'LATAM', 'scope1': 2000, 'scope2': 2000, 'scope3': 1000
            }
        ]
        
        for sup in suppliers:
            # Risk scores
            self.update_supplier_risk(
                sup['id'], sup['name'], sup['risk'],
                sup['level'], sup['category']
            )
            
            # Carbon emissions
            self.update_carbon_emissions(
                sup['id'], sup['name'], sup['carbon'],
                sup['category'], sup['region'],
                sup['scope1'], sup['scope2'], sup['scope3']
            )
            
            # Supplier performance
            self.supplier_performance.labels(
                supplier_id=sup['id'],
                supplier_name=sup['name']
            ).set(0.85 - sup['risk'] * 0.3)
            
            # Carbon intensity
            annual_spend = np.random.uniform(100000, 1000000)
            self.carbon_intensity.labels(
                supplier_id=sup['id'],
                region=sup['region'],
                country=sup['region'].split('-')[0]
            ).set(sup['carbon'] / annual_spend)
            
            self.supplier_annual_spend.labels(
                supplier_id=sup['id']
            ).set(annual_spend)
            
            # Renewable energy
            self.renewable_energy.labels(
                supplier_id=sup['id']
            ).set(np.random.uniform(0.2, 0.8))
        
        # Anomalies
        self.update_anomalies('gmm', 'high', 5)
        self.update_anomalies('gmm', 'medium', 12)
        self.update_anomalies('isolation_forest', 'high', 3)
        self.update_anomalies('lstm', 'critical', 2)
        
        # Disruption forecast
        self.disruption_forecast.labels(forecast_horizon_days='14').set(0.35)
        self.disruption_forecast.labels(forecast_horizon_days='28').set(0.52)
        
        # Alternative suppliers
        self.alternative_suppliers.labels(status='ready', region='US').set(5)
        self.alternative_suppliers.labels(status='ready', region='EU').set(8)
        self.alternative_suppliers.labels(status='ready', region='APAC').set(12)
        
        # Sourcing recommendations
        self.update_sourcing_recommendation('REC-001', 0.35, 0.12, 45)
        self.update_sourcing_recommendation('REC-002', 0.28, -0.05, 60)
        
        # Diversification
        self.supplier_diversification.set(65.0)
        
        # Carbon baseline
        self.carbon_baseline.set(12000.0)
        
        # Critical alerts
        self.record_critical_alert('high_risk_supplier')
        self.record_critical_alert('stockout_risk')
        
        logger.info("Demo data generated successfully")
    
    def start(self):
        """Start the metrics server."""
        start_http_server(self.port)
        logger.info(f"Metrics server started on port {self.port}")
        logger.info(f"Metrics available at http://localhost:{self.port}/metrics")
        
        # Generate demo data
        self.generate_demo_data()
        
        # Keep updating metrics
        try:
            while True:
                # Periodically refresh demo data
                time.sleep(60)  # Update every minute
                self.generate_demo_data()
        except KeyboardInterrupt:
            logger.info("Shutting down metrics exporter...")


def main():
    """Main entry point."""
    exporter = RiskScoringMetricsExporter(port=8001)
    exporter.start()


if __name__ == '__main__':
    main()

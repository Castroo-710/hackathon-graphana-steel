# Grafana Dashboards for Supply Chain Risk Scoring
## Phase 5: Integration - Visualization Complete ✅

## Overview

This directory contains Grafana dashboard configurations for comprehensive supply chain monitoring, completing Phase 5 visualization requirements. The dashboards provide real-time insights into:

- Supply chain health status
- Risk scoring and anomaly detection
- Alternative sourcing recommendations
- Carbon footprint per supplier

## Dashboards

### 1. Supply Chain Health Dashboard
**File:** `supply-chain-health.json`  
**UID:** `supply-chain-health`  
**Refresh:** 30 seconds

#### Key Metrics
- Overall supply chain health score (0-100)
- Critical alerts count
- Active anomalies by severity
- Suppliers at risk
- 2-4 week disruption forecast
- Risk score distribution
- Detection layer status
- Top 10 high-risk suppliers
- Shipping delays by route
- Inventory stockout risk heatmap

#### Panels (12 total)
1. **Overall Health Score** - Gauge showing supply chain health
2. **Critical Alerts** - Count of active critical alerts
3. **Active Anomalies** - Real-time anomaly count
4. **Suppliers at Risk** - High-risk supplier count
5. **Disruption Forecast** - LSTM-based prediction
6. **Risk Score Distribution** - Pie chart of risk levels
7. **Detection Layer Status** - Health of GMM, Isolation Forest, LSTM, Risk Scorer
8. **Anomaly Detection Rate** - Time series of detections
9. **Risk Score Trend** - Average and max risk over time
10. **Top 10 High-Risk Suppliers** - Table with risk details
11. **Shipping Delays by Route** - Bar gauge of delays
12. **Inventory Stockout Risk** - Heatmap visualization

### 2. Alternative Sourcing Recommendations Dashboard
**File:** `alternative-sourcing.json`  
**UID:** `alternative-sourcing`  
**Refresh:** 1 minute

#### Key Metrics
- Supplier risk assessment matrix
- Alternative suppliers available
- Sourcing switches recommended
- Cost impact analysis
- Risk reduction potential
- Cost savings potential
- Supplier diversification score
- Geographic distribution
- Quality comparisons
- Lead time comparisons

#### Panels (14 total)
1. **Risk Assessment Matrix** - Canvas visualization
2. **Alternative Suppliers Available** - Count by region
3. **Sourcing Switches Recommended** - Action items
4. **Cost Impact Analysis** - Current vs alternative vs recommended
5. **Recommended Supplier Switches** - Detailed comparison table
6. **Supplier Diversification Score** - Gauge (0-100%)
7. **Geographic Distribution** - Pie chart of alternatives by region
8. **Alternative Quality Comparison** - Bar gauge
9. **Lead Time Comparison** - Time series
10. **Capacity Availability** - Bar chart
11. **Risk Reduction Potential** - Percentage metric
12. **Avg Cost Savings Potential** - Percentage metric
13. **Switchover Risk Score** - Risk assessment
14. **Implementation Timeline** - Days required

### 3. Carbon Footprint per Supplier Dashboard
**File:** `carbon-footprint.json`  
**UID:** `carbon-footprint`  
**Refresh:** 5 minutes

#### Key Metrics
- Total supply chain carbon emissions (tons CO₂e)
- Carbon reduction target progress
- Suppliers above carbon threshold
- Carbon intensity per dollar spent
- Emissions by scope (1, 2, 3)
- Renewable energy usage
- Carbon certification status
- Regional carbon intensity
- Transportation emissions by mode

#### Panels (15 total)
1. **Total Supply Chain Carbon Emissions** - Overall tons CO₂e
2. **Carbon Reduction Target Progress** - Gauge showing progress to goal
3. **Suppliers Above Carbon Threshold** - Alert count
4. **Carbon Intensity per Dollar** - kg CO₂e / $
5. **Carbon Emissions by Supplier** - Top 20 bar gauge
6. **Emissions by Scope** - Scope 1, 2, 3 breakdown
7. **Carbon Emissions Trend** - 30-day time series
8. **Supplier Carbon Performance Table** - Detailed metrics
9. **Transportation Emissions by Mode** - Air, sea, rail, truck
10. **Carbon Offset Credits Applied** - Net emissions calculation
11. **Suppliers by Certification Status** - ISO 14001, SBTi counts
12. **Average Renewable Energy Usage** - Gauge (0-100%)
13. **Regional Carbon Intensity** - Geographic heatmap
14. **Carbon Reduction Initiatives** - Active program count
15. **Projected Emissions Reduction by 2030** - Target progress

## Installation

### Prerequisites
- Grafana 9.0+
- Prometheus server running
- Risk scoring metrics exporter running on port 8001

### Setup Instructions

#### 1. Start Prometheus Metrics Exporter

```bash
# Navigate to monitoring directory
cd data-ingestion-architecture/monitoring

# Install dependencies
pip install prometheus-client numpy

# Start the exporter
python prometheus-exporters/risk_scoring_exporter.py
```

The exporter will:
- Start HTTP server on port 8001
- Expose metrics at `http://localhost:8001/metrics`
- Generate demo data automatically
- Update metrics every minute

#### 2. Configure Prometheus

Add the following to your `prometheus.yml`:

```yaml
scrape_configs:
  - job_name: 'risk-scoring'
    static_configs:
      - targets: ['localhost:8001']
    scrape_interval: 15s
```

Restart Prometheus to apply changes.

#### 3. Import Dashboards to Grafana

**Option A: Via Grafana UI**
1. Login to Grafana
2. Navigate to Dashboards → Import
3. Upload JSON files or paste JSON content:
   - `supply-chain-health.json`
   - `alternative-sourcing.json`
   - `carbon-footprint.json`
4. Select Prometheus data source
5. Click Import

**Option B: Via API**

```bash
# Set Grafana credentials
GRAFANA_URL="http://localhost:3000"
GRAFANA_API_KEY="your-api-key"

# Import each dashboard
for dashboard in supply-chain-health alternative-sourcing carbon-footprint; do
  curl -X POST \
    -H "Authorization: Bearer $GRAFANA_API_KEY" \
    -H "Content-Type: application/json" \
    -d @grafana-dashboards/${dashboard}.json \
    "$GRAFANA_URL/api/dashboards/db"
done
```

**Option C: Via Provisioning** (Recommended for production)

Create `grafana/provisioning/dashboards/supply-chain.yaml`:

```yaml
apiVersion: 1

providers:
  - name: 'Supply Chain Risk Scoring'
    orgId: 1
    folder: 'Supply Chain'
    type: file
    disableDeletion: false
    updateIntervalSeconds: 10
    allowUiUpdates: true
    options:
      path: /etc/grafana/provisioning/dashboards/supply-chain
      foldersFromFilesStructure: true
```

Place dashboard JSON files in the provisioning directory.

#### 4. Configure Data Source

Create `grafana/provisioning/datasources/prometheus.yaml`:

```yaml
apiVersion: 1

datasources:
  - name: Prometheus
    type: prometheus
    access: proxy
    url: http://prometheus:9090
    isDefault: true
    jsonData:
      httpMethod: POST
      timeInterval: 15s
```

## Quick Start with Docker Compose

A complete docker-compose setup is provided:

```bash
# Start all services
cd data-ingestion-architecture/monitoring
docker-compose up -d

# Services started:
# - Prometheus (localhost:9090)
# - Grafana (localhost:3000)
# - Metrics Exporter (localhost:8001)

# Access Grafana
# URL: http://localhost:3000
# Default credentials: admin/admin
```

## Dashboard Features

### Common Features Across All Dashboards

1. **Time Range Selection**
   - Default: Last 6 hours (health), 24 hours (sourcing), 30 days (carbon)
   - Customizable via time picker

2. **Auto-refresh**
   - Configurable refresh intervals
   - Real-time updates

3. **Threshold-based Coloring**
   - Green: Good/Low risk
   - Yellow: Warning/Medium risk
   - Orange: Concerning
   - Red: Critical/High risk

4. **Interactive Elements**
   - Click on panels to drill down
   - Hover for detailed tooltips
   - Legend filters

5. **Export Options**
   - PNG, PDF, CSV
   - Share links
   - Snapshots

### Alerting Integration

Dashboards support Grafana alerting:

```yaml
# Example alert rule
- alert: HighSupplyChainRisk
  expr: supply_chain_health_score < 60
  for: 10m
  labels:
    severity: warning
  annotations:
    summary: "Supply chain health declining"
    description: "Health score is {{ $value }}"
```

## Metrics Reference

### Supply Chain Health Metrics

```promql
# Health score (0-100)
supply_chain_health_score

# Risk scores per supplier
risk_score_supplier{supplier_id, supplier_name, risk_level, category}

# Active anomalies
anomaly_detector_active_anomalies{detector_type, severity}

# Critical alerts
risk_scoring_critical_alerts_total{alert_type}

# LSTM forecasts
lstm_disruption_forecast_probability{forecast_horizon_days}
```

### Alternative Sourcing Metrics

```promql
# Available alternatives
supplier_alternative_available{status, region}

# Recommendations
sourcing_recommendation_total{action, reason}
sourcing_recommendation_risk_reduction{recommendation_id}
sourcing_recommendation_cost_savings{recommendation_id}

# Diversification
supplier_diversification_score

# Implementation
sourcing_recommendation_implementation_days{recommendation_id}
```

### Carbon Footprint Metrics

```promql
# Total emissions
supplier_carbon_emissions_tons_co2{supplier_id, supplier_name, category, region}

# Scope breakdown
supplier_carbon_scope1_emissions{supplier_id}
supplier_carbon_scope2_emissions{supplier_id}
supplier_carbon_scope3_emissions{supplier_id}

# Intensity
supplier_carbon_intensity{supplier_id, region, country}

# Renewable energy
supplier_renewable_energy_percent{supplier_id}

# Baseline and targets
carbon_emissions_baseline
supplier_emissions_2030_target{supplier_id}
```

## Customization

### Modifying Thresholds

Edit dashboard JSON and update threshold values:

```json
"thresholds": {
  "mode": "absolute",
  "steps": [
    {"value": 0, "color": "green"},
    {"value": 50, "color": "yellow"},
    {"value": 80, "color": "red"}
  ]
}
```

### Adding Custom Panels

1. Open dashboard in edit mode
2. Click "Add panel"
3. Configure query and visualization
4. Save dashboard
5. Export JSON for version control

### Variables and Templating

Add dashboard variables for filtering:

```json
"templating": {
  "list": [
    {
      "name": "supplier",
      "type": "query",
      "query": "label_values(risk_score_supplier, supplier_name)",
      "multi": true
    },
    {
      "name": "region",
      "type": "query",
      "query": "label_values(supplier_carbon_emissions_tons_co2, region)"
    }
  ]
}
```

## Troubleshooting

### Dashboard Shows "No Data"

1. **Check metrics exporter is running:**
   ```bash
   curl http://localhost:8001/metrics
   ```

2. **Verify Prometheus is scraping:**
   ```bash
   # Check targets
   curl http://localhost:9090/api/v1/targets
   ```

3. **Check Prometheus data source in Grafana:**
   - Settings → Data Sources → Prometheus
   - Click "Save & Test"

### Panels Not Updating

1. Check refresh interval settings
2. Verify time range includes recent data
3. Check browser console for errors
4. Restart Grafana service

### High Memory Usage

1. Reduce retention period in Prometheus
2. Limit dashboard time ranges
3. Reduce number of series per panel
4. Use recording rules for complex queries

## Best Practices

### Performance Optimization

1. **Use recording rules for expensive queries:**
   ```yaml
   groups:
     - name: supply_chain
       interval: 1m
       rules:
         - record: supply_chain:health_score:avg
           expr: avg(supply_chain_health_score)
   ```

2. **Set appropriate refresh intervals:**
   - Real-time: 10-30 seconds
   - Monitoring: 1-5 minutes
   - Analytics: 15-60 minutes

3. **Limit time ranges:**
   - Operational: 6-24 hours
   - Analysis: 7-30 days
   - Historical: Use downsampling

### Dashboard Design

1. **Most important metrics at the top**
2. **Use consistent color schemes**
3. **Group related panels**
4. **Provide context with descriptions**
5. **Enable drill-downs where appropriate**

### Alerting

1. **Configure alert rules for critical metrics**
2. **Set appropriate thresholds**
3. **Use notification channels (Slack, PagerDuty, email)**
4. **Test alerts before production deployment**

## Integration with Risk Scoring System

The dashboards integrate with the complete Phase 2-4 implementation:

- **Phase 2 (GMM):** Z-score and GMM anomaly detection metrics
- **Phase 3 (ML):** Isolation Forest, DBSCAN, LOF, SVM detection
- **Phase 4 (LSTM):** 2-4 week disruption forecasts, confidence intervals
- **Phase 5 (Integration):** Unified risk scoring, recommendations, carbon tracking

## Phase 5 Completion Checklist

✅ **Supply Chain Health Dashboard** - Real-time monitoring  
✅ **Alternative Sourcing Dashboard** - Recommendations & comparisons  
✅ **Carbon Footprint Dashboard** - Sustainability metrics  
✅ **Prometheus Metrics Exporter** - Data collection  
✅ **Demo Data Generation** - Testing and validation  
✅ **Documentation** - Complete usage guide  

**Phase 5 Visualization: COMPLETE** ✓

## Support and Maintenance

### Updating Dashboards

1. Make changes in Grafana UI
2. Export updated dashboard JSON
3. Commit to version control
4. Deploy via provisioning or API

### Monitoring Dashboard Health

```bash
# Check Grafana health
curl http://localhost:3000/api/health

# Check dashboard list
curl -H "Authorization: Bearer $API_KEY" \
  http://localhost:3000/api/search?type=dash-db
```

### Backup and Restore

```bash
# Backup all dashboards
python scripts/backup_dashboards.py

# Restore dashboards
python scripts/restore_dashboards.py
```

## References

- [Grafana Documentation](https://grafana.com/docs/)
- [Prometheus Query Language](https://prometheus.io/docs/prometheus/latest/querying/basics/)
- [Dashboard Best Practices](https://grafana.com/docs/grafana/latest/best-practices/best-practices-for-creating-dashboards/)

## License

MIT License - Part of the supply chain risk scoring system

## Contributing

For improvements or issues:
1. Test changes locally
2. Export dashboard JSON
3. Submit pull request with description
4. Update documentation as needed

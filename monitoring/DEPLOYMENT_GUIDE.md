# Supply Chain Monitoring Stack - Deployment Guide

## 🚀 Quick Start - Get Grafana Running Now

### Prerequisites
- Docker and Docker Compose installed
- Port 3000 (Grafana), 9090 (Prometheus), and 8001 (Metrics Exporter) available

### Step 1: Navigate to Monitoring Directory
```bash
cd data-ingestion-architecture/monitoring
```

### Step 2: Start the Monitoring Stack
```bash
docker-compose up -d
```

This command starts:
- **Prometheus** (metrics collection) - http://localhost:9090
- **Grafana** (visualization) - http://localhost:3000  
- **Risk Scoring Exporter** (metrics generation) - http://localhost:8001

### Step 3: Access Grafana
1. Open browser: http://localhost:3000
2. Login credentials:
   - **Username**: `admin`
   - **Password**: `admin`
3. Skip password change (or set new password)

### Step 4: Verify Dashboards
Dashboards are automatically loaded in the **"Supply Chain Analytics"** folder:
- ✅ **Supply Chain Health** - Overall system health and alerts
- ✅ **Alternative Sourcing** - Supplier risk and recommendations  
- ✅ **Carbon Footprint** - Sustainability metrics

---

## 📊 What You'll See

### Supply Chain Health Dashboard
- Overall health score (0-100)
- Active critical alerts
- Anomaly detection metrics
- Top high-risk suppliers
- Shipping delays by route
- Inventory stockout risk heatmap

### Alternative Sourcing Dashboard
- Supplier risk assessment matrix
- Alternative suppliers by region
- Sourcing switch recommendations
- Cost impact analysis
- Risk reduction potential

### Carbon Footprint Dashboard
- Total supply chain emissions
- Emissions by scope (1, 2, 3)
- Carbon intensity per dollar
- Renewable energy usage
- Regional carbon distribution
- 2030 reduction targets

---

## 🔧 Configuration

### Prometheus Configuration
Location: `prometheus/prometheus.yml`

Key settings:
- **Scrape interval**: 15s (metrics collection frequency)
- **Retention**: 30 days (historical data storage)
- **Targets**: Automatically discovers metrics exporters

### Alert Rules
Location: `prometheus/alerts/supply-chain-alerts.yml`

Configured alerts:
- Supply chain health < 50% (critical)
- High-risk suppliers > threshold
- Stockout risk > 80%
- Disruption forecast probability > 90%
- Carbon emission threshold exceeded
- System component failures

### Grafana Provisioning
Locations:
- Datasources: `grafana/provisioning/datasources/prometheus.yaml`
- Dashboards: `grafana/provisioning/dashboards/supply-chain.yaml`

Both are automatically configured on startup.

---

## 🔄 Management Commands

### View Running Services
```bash
docker-compose ps
```

### View Logs
```bash
# All services
docker-compose logs -f

# Specific service
docker-compose logs -f grafana
docker-compose logs -f prometheus
docker-compose logs -f risk-scoring-exporter
```

### Restart Services
```bash
docker-compose restart
```

### Stop Services
```bash
docker-compose down
```

### Stop and Remove Data
```bash
docker-compose down -v
```

### Rebuild After Changes
```bash
docker-compose up -d --build
```

---

## 📈 Metrics Reference

### Available Metrics

**Supply Chain Health:**
- `supply_chain_health_score` - Overall health (0-100)
- `supply_chain_critical_alerts` - Count of critical alerts
- `supply_chain_active_anomalies` - Active anomaly count

**Supplier Risk:**
- `risk_score_supplier{supplier_id, risk_level}` - Per-supplier risk
- `supplier_performance_score{supplier_id}` - Performance score
- `supplier_on_time_delivery_rate{supplier_id}` - Delivery performance

**Anomaly Detection:**
- `anomaly_detector_predictions_total{method, severity}` - Detection count
- `gmm_anomaly_score` - GMM anomaly scores
- `isolation_forest_anomaly_score` - Isolation Forest scores

**Forecasting:**
- `lstm_disruption_forecast_probability{forecast_horizon_days}` - Disruption probability
- `lstm_forecast_confidence_interval_{lower,upper}` - Confidence bounds

**Inventory:**
- `inventory_stockout_risk{product_id, warehouse_id}` - Stockout probability
- `inventory_level{product_id, warehouse_id}` - Current stock levels

**Carbon Emissions:**
- `supplier_carbon_emissions_tons_co2{supplier_id}` - Total emissions
- `carbon_emissions_scope_{1,2,3}` - Emissions by scope
- `renewable_energy_percentage{supplier_id}` - Renewable energy usage

---

## 🚨 Alert Configuration

### Setting Up Alert Notifications

#### Slack Integration
1. In Grafana, go to **Alerting** → **Contact points**
2. Click **New contact point**
3. Select type: **Slack**
4. Enter your Slack webhook URL
5. Test the connection
6. Save

#### Email Integration  
1. Edit `docker-compose.yml` and add to grafana environment:
```yaml
- GF_SMTP_ENABLED=true
- GF_SMTP_HOST=smtp.gmail.com:587
- GF_SMTP_USER=your-email@gmail.com
- GF_SMTP_PASSWORD=your-app-password
- GF_SMTP_FROM_ADDRESS=your-email@gmail.com
```
2. Restart Grafana: `docker-compose restart grafana`
3. Configure email contact point in Grafana UI

#### PagerDuty Integration
1. In Grafana, go to **Alerting** → **Contact points**
2. Click **New contact point**
3. Select type: **PagerDuty**
4. Enter your integration key
5. Save

### Alert Rules Already Configured

All alert rules are pre-configured in `prometheus/alerts/supply-chain-alerts.yml`:

**Critical Alerts:**
- Supply chain health < 50%
- Multiple high-risk suppliers detected
- Stockout risk > 80%
- 90%+ disruption probability

**Warning Alerts:**
- Supply chain health < 70%
- High anomaly detection rate
- Medium stockout risk > 50%
- Carbon emission thresholds exceeded

---

## 🐛 Troubleshooting

### Dashboards Not Appearing
1. Check if dashboards folder is mounted:
```bash
docker exec supply-chain-grafana ls /etc/grafana/provisioning/dashboards/supply-chain
```

2. Check Grafana logs:
```bash
docker-compose logs grafana | grep -i dashboard
```

3. Manually import if needed:
   - Go to Grafana → Dashboards → Import
   - Upload JSON files from `grafana-dashboards/` directory

### No Metrics in Dashboards
1. Check if Prometheus is scraping metrics:
```bash
curl http://localhost:9090/api/v1/targets
```

2. Check metrics exporter is running:
```bash
curl http://localhost:8001/metrics
```

3. Verify Prometheus datasource in Grafana:
   - Go to Configuration → Data sources
   - Click on Prometheus
   - Click "Test" button (should show "Data source is working")

### Prometheus Can't Reach Exporter
1. Check if exporter container is running:
```bash
docker-compose ps risk-scoring-exporter
```

2. Check exporter logs:
```bash
docker-compose logs risk-scoring-exporter
```

3. Verify network connectivity:
```bash
docker-compose exec prometheus wget -O- http://risk-scoring-exporter:8001/metrics
```

### Alerts Not Firing
1. Check Prometheus alert rules:
   - Open http://localhost:9090/alerts
   - Verify rules are loaded and active

2. Check alert evaluation:
```bash
docker-compose logs prometheus | grep -i alert
```

3. Verify contact points are configured in Grafana

---

## 📊 Demo Data

The metrics exporter automatically generates realistic demo data for testing:
- 10 suppliers with varying risk levels
- Anomaly detection scores
- LSTM disruption forecasts
- Inventory levels across warehouses
- Carbon emission metrics

To disable demo mode (when connecting real data):
- Edit `prometheus-exporters/risk_scoring_exporter.py`
- Set `DEMO_MODE = False`
- Connect to your actual data sources

---

## 🔄 Integration with Real Data

### Connecting Phase 1 Collectors

1. **Start Shipping Collector:**
```bash
cd data-ingestion-architecture/collection-layer
python shipping_collector.py
```

2. **Update Exporter to Read from Kafka:**
Modify `risk_scoring_exporter.py` to consume from Kafka topics:
- `shipping-events`
- `inventory-updates`
- `supplier-performance`

3. **Connect Detection Systems:**
- GMM detector reads from Kafka
- Outputs anomaly scores to metrics exporter
- LSTM forecaster generates predictions
- Risk scoring engine combines all signals

### End-to-End Data Flow

```
Collectors → Kafka → Detection (Phase 2-4) → Risk Scoring → 
Metrics Exporter → Prometheus → Grafana
```

---

## 🎯 Next Steps

### To Reach 100% Integration:

1. **Create Inventory Collector** (similar to shipping_collector.py)
2. **Create Supplier Collector** (similar to shipping_collector.py)
3. **Integrate with Detection Systems:**
   - Connect collectors to GMM detector
   - Feed data to LSTM forecaster
   - Pipeline to risk scoring engine
4. **Configure Production Secrets:**
   - Use Docker secrets for API keys
   - Environment-based configuration
5. **Test End-to-End:**
   - Data flows through entire pipeline
   - Dashboards show real data
   - Alerts trigger appropriately

---

## 📚 Additional Resources

- **Grafana Documentation**: https://grafana.com/docs/
- **Prometheus Documentation**: https://prometheus.io/docs/
- **Dashboard JSON Files**: `grafana-dashboards/`
- **Metrics Exporter Code**: `prometheus-exporters/risk_scoring_exporter.py`
- **Phase Status**: `../PHASE_STATUS_ASSESSMENT.md`

---

## ✅ Success Criteria

You have successfully deployed the monitoring stack when:

1. ✅ Grafana accessible at http://localhost:3000
2. ✅ All 3 dashboards visible in "Supply Chain Analytics" folder
3. ✅ Prometheus showing metrics at http://localhost:9090
4. ✅ Metrics exporter exposing data at http://localhost:8001/metrics
5. ✅ Dashboards populated with demo data
6. ✅ Alert rules loaded in Prometheus
7. ✅ No error logs in any container

Run this quick verification:
```bash
# Check all services are running
docker-compose ps | grep Up

# Verify metrics endpoint
curl -s http://localhost:8001/metrics | head -20

# Check Prometheus targets
curl -s http://localhost:9090/api/v1/targets | grep -i '"health":"up"'
```

If all checks pass: **🎉 Your monitoring stack is fully operational!**

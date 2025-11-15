# Adding Additional Services to Monitoring Stack

## Overview
This guide explains how to add additional services to your monitoring stack. Currently disabled services have been commented out in `prometheus.yml` to prevent DNS resolution errors.

## Currently Active Services
- ✅ **prometheus** - Self-monitoring (localhost:9090)
- ✅ **risk-scoring-exporter** - Risk scoring metrics (risk-scoring-exporter:8001)
- ✅ **grafana** - Visualization dashboard (grafana:3000)

## Available Services to Add

### 1. Node Exporter (System Metrics)
**Purpose**: Collect host system metrics (CPU, memory, disk, network)

Add to `docker-compose.yml`:
```yaml
  node-exporter:
    image: prom/node-exporter:latest
    container_name: supply-chain-node-exporter
    ports:
      - "9100:9100"
    networks:
      - monitoring
    restart: unless-stopped
    command:
      - '--path.procfs=/host/proc'
      - '--path.sysfs=/host/sys'
      - '--collector.filesystem.mount-points-exclude=^/(sys|proc|dev|host|etc)($$|/)'
    volumes:
      - /proc:/host/proc:ro
      - /sys:/host/sys:ro
      - /:/rootfs:ro
```

Then uncomment in `prometheus.yml`:
```yaml
  - job_name: 'node'
    static_configs:
      - targets: ['node-exporter:9100']
    scrape_interval: 30s
```

### 2. Alertmanager (Alert Routing)
**Purpose**: Handle alerts from Prometheus and route them to notification channels

Add to `docker-compose.yml`:
```yaml
  alertmanager:
    image: prom/alertmanager:latest
    container_name: supply-chain-alertmanager
    ports:
      - "9093:9093"
    volumes:
      - ./alertmanager/alertmanager.yml:/etc/alertmanager/alertmanager.yml
      - alertmanager-data:/alertmanager
    networks:
      - monitoring
    restart: unless-stopped
    command:
      - '--config.file=/etc/alertmanager/alertmanager.yml'
      - '--storage.path=/alertmanager'

volumes:
  alertmanager-data:
    driver: local
```

Then uncomment in `prometheus.yml`:
```yaml
alerting:
  alertmanagers:
    - static_configs:
        - targets:
            - 'alertmanager:9093'
```

### 3. GMM Anomaly Detector
**Purpose**: Gaussian Mixture Model based anomaly detection service

Add to `docker-compose.yml`:
```yaml
  gmm-detector:
    build:
      context: ../anomaly-detection
      dockerfile: Dockerfile.gmm
    container_name: supply-chain-gmm-detector
    ports:
      - "8002:8002"
    environment:
      - DETECTOR_PORT=8002
      - LOG_LEVEL=INFO
    networks:
      - monitoring
    restart: unless-stopped
```

Then uncomment in `prometheus.yml`:
```yaml
  - job_name: 'gmm-detector'
    static_configs:
      - targets: ['gmm-detector:8002']
    scrape_interval: 30s
```

### 4. LSTM Forecaster
**Purpose**: Time series forecasting for supply chain predictions

Add to `docker-compose.yml`:
```yaml
  lstm-forecaster:
    build:
      context: ../predictive-models
      dockerfile: Dockerfile.lstm
    container_name: supply-chain-lstm-forecaster
    ports:
      - "8003:8003"
    environment:
      - FORECASTER_PORT=8003
      - LOG_LEVEL=INFO
    networks:
      - monitoring
    restart: unless-stopped
```

Then uncomment in `prometheus.yml`:
```yaml
  - job_name: 'lstm-forecaster'
    static_configs:
      - targets: ['lstm-forecaster:8003']
    scrape_interval: 30s
```

### 5. Isolation Forest Detector
**Purpose**: Another anomaly detection method using Isolation Forest algorithm

Add to `docker-compose.yml`:
```yaml
  isolation-forest-detector:
    build:
      context: ../anomaly-detection
      dockerfile: Dockerfile.isolation_forest
    container_name: supply-chain-isolation-forest
    ports:
      - "8004:8004"
    environment:
      - DETECTOR_PORT=8004
      - LOG_LEVEL=INFO
    networks:
      - monitoring
    restart: unless-stopped
```

Then uncomment in `prometheus.yml`:
```yaml
  - job_name: 'isolation-forest-detector'
    static_configs:
      - targets: ['isolation-forest-detector:8004']
    scrape_interval: 30s
```

### 6. Kafka Exporter (Optional)
**Purpose**: Monitor Kafka metrics if using Kafka for message streaming

Add to `docker-compose.yml`:
```yaml
  kafka-exporter:
    image: danielqsj/kafka-exporter:latest
    container_name: supply-chain-kafka-exporter
    ports:
      - "9308:9308"
    command:
      - '--kafka.server=kafka:9092'
    networks:
      - monitoring
    restart: unless-stopped
    depends_on:
      - kafka
```

Then uncomment in `prometheus.yml`:
```yaml
  - job_name: 'kafka'
    static_configs:
      - targets: ['kafka-exporter:9308']
    scrape_interval: 30s
```

## Steps to Add a Service

1. **Add service to docker-compose.yml** following the examples above
2. **Uncomment corresponding scrape config** in `prometheus/prometheus.yml`
3. **Restart the monitoring stack**:
   ```bash
   cd data-ingestion-architecture/monitoring
   docker-compose down
   docker-compose up -d
   ```
4. **Verify service is running**:
   ```bash
   docker-compose ps
   ```
5. **Check Prometheus targets**: Visit http://localhost:9090/targets to verify the new target is being scraped successfully

## Troubleshooting DNS Issues

If you encounter "dial tcp: lookup [hostname] on 127.0.0.11:53: server misbehaving" errors:

1. **Verify service exists in docker-compose.yml**
2. **Ensure service is on the same network** (monitoring network)
3. **Check service name matches** exactly between docker-compose.yml and prometheus.yml
4. **Restart containers** to refresh DNS cache:
   ```bash
   docker-compose restart prometheus
   ```
5. **Check Docker DNS**:
   ```bash
   docker exec supply-chain-prometheus nslookup <service-name>
   ```

## Best Practices

- Always add services to docker-compose.yml **before** uncommenting in prometheus.yml
- Use consistent service naming across all configuration files
- Ensure all services are on the same Docker network
- Test each service individually before adding multiple services
- Monitor Prometheus logs for scrape errors: `docker-compose logs -f prometheus`

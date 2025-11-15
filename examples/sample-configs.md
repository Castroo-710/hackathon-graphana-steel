# Sample Configurations and Examples

## Environment Variables

### Development Environment (.env.dev)

```bash
# Kafka Configuration
KAFKA_BROKERS=localhost:9092
KAFKA_AUTO_CREATE_TOPICS=true

# Database Configuration
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=logistics_data
POSTGRES_USER=postgres
POSTGRES_PASSWORD=dev_password

# TimescaleDB Configuration
TIMESCALE_HOST=localhost
TIMESCALE_PORT=5433
TIMESCALE_DB=timeseries_data
TIMESCALE_USER=timescale
TIMESCALE_PASSWORD=dev_password

# Redis Configuration
REDIS_HOST=localhost
REDIS_PORT=6379

# AWS Configuration
AWS_REGION=us-east-1
S3_BUCKET=dev-data-ingestion-bucket
AWS_ACCESS_KEY_ID=dev_access_key
AWS_SECRET_ACCESS_KEY=dev_secret_key

# Monitoring Configuration
PROMETHEUS_PORT=9090
GRAFANA_PORT=3000
GRAFANA_PASSWORD=admin

# Log Level
LOG_LEVEL=DEBUG
```

### Production Environment (.env.prod)

```bash
# Kafka Configuration
KAFKA_BROKERS=kafka-0.kafka.svc.cluster.local:9092,kafka-1.kafka.svc.cluster.local:9092,kafka-2.kafka.svc.cluster.local:9092

# Database Configuration (use secrets manager)
POSTGRES_HOST=postgres.production.rds.amazonaws.com
POSTGRES_PORT=5432
POSTGRES_DB=logistics_data
POSTGRES_USER=${SECRET:postgres-user}
POSTGRES_PASSWORD=${SECRET:postgres-password}

# TimescaleDB Configuration
TIMESCALE_HOST=timescale.production.rds.amazonaws.com
TIMESCALE_PORT=5432
TIMESCALE_DB=timeseries_data
TIMESCALE_USER=${SECRET:timescale-user}
TIMESCALE_PASSWORD=${SECRET:timescale-password}

# Redis Configuration
REDIS_HOST=redis-cluster.production.cache.amazonaws.com
REDIS_PORT=6379

# AWS Configuration
AWS_REGION=us-east-1
S3_BUCKET=prod-data-ingestion-bucket
# Use IAM roles instead of access keys in production

# Monitoring Configuration
PROMETHEUS_PORT=9090
GRAFANA_PORT=3000

# Log Level
LOG_LEVEL=INFO
```

## Collector Service Examples

### Shipping Collector Configuration

```yaml
# collection-layer/shipping-collector/config.yaml
service:
  name: shipping-collector
  port: 8080
  workers: 4

sources:
  - name: fedex
    type: rest-api
    enabled: true
    url: https://apis.fedex.com/track/v1
    auth:
      type: oauth2
      token_url: https://apis.fedex.com/oauth/token
      client_id: ${FEDEX_CLIENT_ID}
      client_secret: ${FEDEX_CLIENT_SECRET}
    rate_limit:
      requests_per_second: 100
      burst: 50
    poll_interval: 30s
    timeout: 10s
    
  - name: ups
    type: rest-api
    enabled: true
    url: https://onlinetools.ups.com/track/v1
    auth:
      type: api-key
      header: Authorization
      key: ${UPS_API_KEY}
    rate_limit:
      requests_per_second: 50
      burst: 25
    poll_interval: 30s
    
  - name: webhook-receiver
    type: webhook
    enabled: true
    path: /webhook
    auth:
      type: hmac
      secret: ${WEBHOOK_SECRET}

kafka:
  brokers:
    - kafka-0:9092
    - kafka-1:9092
    - kafka-2:9092
  topic: raw-data-ingestion
  producer:
    acks: all
    compression: snappy
    batch_size: 16384
    linger_ms: 10
    retries: 3

resilience:
  circuit_breaker:
    threshold: 5
    timeout: 60s
    half_open_max_requests: 3
  retry:
    max_attempts: 3
    backoff_multiplier: 2
    initial_delay: 1s
    max_delay: 30s

monitoring:
  metrics_port: 9090
  health_check_interval: 30s
```

### Inventory Collector Configuration

```yaml
# collection-layer/inventory-collector/config.yaml
service:
  name: inventory-collector
  port: 8080

sources:
  - name: main-warehouse-db
    type: jdbc
    enabled: true
    connection:
      url: jdbc:postgresql://postgres:5432/logistics_data
      driver: org.postgresql.Driver
      username: ${DB_USER}
      password: ${DB_PASSWORD}
      pool:
        min_size: 5
        max_size: 20
        max_idle_time: 300s
    query: |
      SELECT 
        product_id,
        sku,
        warehouse_id,
        quantity_available,
        quantity_reserved,
        updated_at
      FROM inventory
      WHERE updated_at > :last_sync_time
      ORDER BY updated_at ASC
      LIMIT 1000
    poll_interval: 60s
    incremental_column: updated_at
    
  - name: cdc-stream
    type: debezium
    enabled: true
    connector: postgresql
    database:
      hostname: postgres
      port: 5432
      user: ${DB_USER}
      password: ${DB_PASSWORD}
      dbname: logistics_data
      server.name: inventory-db
  kafka:
  brokers:
    - kafka-0:9092
  topic: raw-data-ingestion

monitoring:
  metrics_port: 9090
```

## Processing Pipeline Examples

### Validation Rules Example

```yaml
# processing-layer/validation/rules.yaml
schemas:
  shipping_event:
    schema_file: schemas/shipping-event.json
    required_fields:
      - event_id
      - tracking_id
      - timestamp
      - status
      - carrier
    business_rules:
      - name: valid_tracking_id_format
        condition: tracking_id matches "^[A-Z0-9]{10,20}$"
        error_message: "Invalid tracking ID format"
        
      - name: future_timestamp_check
        condition: timestamp <= now()
        error_message: "Timestamp cannot be in the future"
        
      - name: valid_status_transition
        condition: |
          if previous_status == "delivered":
            current_status must be "delivered"
        error_message: "Invalid status transition from delivered"

  inventory_update:
    schema_file: schemas/inventory-update.json
    required_fields:
      - event_id
      - product_id
      - sku
      - quantity
    business_rules:
      - name: non_negative_quantity
        condition: quantity.available >= 0 AND quantity.reserved >= 0
        error_message: "Quantities cannot be negative"
        
      - name: reserved_not_exceed_available
        condition: quantity.reserved <= quantity.available
        error_message: "Reserved quantity cannot exceed available"
```

### Transformation Mappings Example

```yaml
# processing-layer/transformation/mappings.yaml
transformations:
  fedex_to_standard:
    input_source: fedex
    output_format: standard_shipping_event
    mappings:
      - from: trackingNumber
        to: tracking_id
        
      - from: statusDetails.code
        to: status
        transform: |
          {
            "IT": "in_transit",
            "OD": "out_for_delivery", 
            "DL": "delivered",
            "PU": "picked_up"
          }
          
      - from: shipmentDetails.weight
        to: weight_kg
        transform: |
          if unit == "LBS":
            return value * 0.453592
          else:
            return value
            
      - from: estimatedDeliveryTime
        to: estimated_delivery
        transform: parse_iso8601_datetime
        
  ups_to_standard:
    input_source: ups
    output_format: standard_shipping_event
    mappings:
      - from: trackingNumber
        to: tracking_id
        
      - from: status.type
        to: status
        transform: |
          {
            "I": "in_transit",
            "D": "delivered",
            "P": "picked_up",
            "X": "failed"
          }
```

## Storage Router Example

```yaml
# storage-layer/router/routing-rules.yaml
routing_rules:
  - name: time_series_events
    condition: event_type in ["tracking_event", "inventory_snapshot"]
    destinations:
      - backend: timescaledb
        table: shipping_events
        transform: to_timescale_format
        
      - backend: s3
        path: processed/{year}/{month}/{day}/
        format: parquet
        partition_by: [year, month, day, event_type]
        
  - name: state_updates
    condition: event_type in ["shipment_state_change", "inventory_update"]
    destinations:
      - backend: postgres
        table: shipments
        operation: upsert
        key_columns: [tracking_id]
        
      - backend: kafka
        topic: shipping.events.enriched
        key: tracking_id
        
  - name: supplier_feeds
    condition: event_type == "supplier_feed"
    destinations:
      - backend: s3
        path: supplier-feeds/{supplier_id}/{year}/{month}/{day}/
        format: parquet
        
      - backend: kafka
        topic: supplier.feed.processed
        key: supplier_id

batching:
  max_batch_size: 1000
  max_batch_time_ms: 5000
  
parallel_writes: true
error_handling:
  max_retries: 3
  dlq_topic: storage-errors
```

## Query API Example Requests

### Get Shipment State

```bash
curl -X GET \
  'http://localhost:8080/api/v1/shipments/ABC123456789' \
  -H 'Authorization: Bearer YOUR_TOKEN'
```

### Get Shipment History with Time Range

```bash
curl -X GET \
  'http://localhost:8080/api/v1/shipments/ABC123456789/history?start_time=2024-01-15T00:00:00Z&end_time=2024-01-16T00:00:00Z' \
  -H 'Authorization: Bearer YOUR_TOKEN'
```

### Get Inventory Level

```bash
curl -X GET \
  'http://localhost:8080/api/v1/inventory/PROD-12345' \
  -H 'Authorization: Bearer YOUR_TOKEN'
```

### Get Aggregated Metrics

```bash
curl -X GET \
  'http://localhost:8080/api/v1/analytics/shipment-metrics?carrier=fedex&time_bucket=1hour' \
  -H 'Authorization: Bearer YOUR_TOKEN'
```

## Test Data Examples

### Sample Shipping Event

```json
{
  "event_id": "550e8400-e29b-41d4-a716-446655440000",
  "tracking_id": "ABC123456789",
  "timestamp": "2024-01-15T10:30:00Z",
  "status": "in_transit",
  "carrier": "fedex",
  "origin": {
    "address": "123 Main St",
    "city": "New York",
    "state": "NY",
    "postal_code": "10001",
    "country": "USA"
  },
  "destination": {
    "address": "456 Oak Ave",
    "city": "Los Angeles",
    "state": "CA",
    "postal_code": "90001",
    "country": "USA"
  },
  "metadata": {
    "service_type": "ground",
    "weight_kg": 2.5,
    "facility": "MEM Hub"
  }
}
```

### Sample Inventory Update

```json
{
  "event_id": "660f9511-f39c-52e5-b827-557766551111",
  "product_id": "prod-abc-123",
  "sku": "PROD-12345",
  "warehouse_id": "warehouse-main",
  "timestamp": "2024-01-15T10:30:00Z",
  "quantity": {
    "available": 150,
    "reserved": 25,
    "damaged": 2
  },
  "change_type": "stock_in",
  "metadata": {
    "receiving_doc": "RCV-2024-001",
    "location": "Aisle-12-B"
  }
}
```

### Sample Supplier Feed

```json
{
  "feed_id": "770g0622-g40d-63f6-c938-668877662222",
  "supplier_id": "supplier-xyz",
  "timestamp": "2024-01-15T10:00:00Z",
  "products": [
    {
      "product_id": "prod-def-456",
      "sku": "SUPP-XYZ-001",
      "name": "Widget Pro",
      "description": "High-quality widget",
      "price": 49.99,
      "currency": "USD",
      "quantity": 500,
      "lead_time_days": 7
    },
    {
      "product_id": "prod-ghi-789",
      "sku": "SUPP-XYZ-002",
      "name": "Gadget Plus",
      "price": 79.99,
      "currency": "USD",
      "quantity": 300,
      "lead_time_days": 14
    }
  ],
  "metadata": {
    "feed_version": "1.0",
    "feed_format": "json"
  }
}
```

## Docker Compose Quick Start

```bash
# Start all services
cd deployment
docker-compose up -d

# Check service status
docker-compose ps

# View logs
docker-compose logs -f shipping-collector

# Scale a service
docker-compose up -d --scale shipping-collector=3

# Stop all services
docker-compose down

# Stop and remove volumes
docker-compose down -v
```

## Kubernetes Quick Start

```bash
# Create namespace
kubectl apply -f deployment/kubernetes/namespace.yaml

# Deploy infrastructure
kubectl apply -f deployment/kubernetes/kafka-deployment.yaml

# Deploy collectors
kubectl apply -f deployment/kubernetes/collectors-deployment.yaml

# Check deployment status
kubectl get pods -n data-ingestion

# View logs
kubectl logs -f -n data-ingestion deployment/shipping-collector

# Scale deployment
kubectl scale deployment shipping-collector --replicas=5 -n data-ingestion

# Port forward for local access
kubectl port-forward -n data-ingestion svc/query-api 8080:8080
```

## Troubleshooting Examples

### Check Kafka Topics

```bash
# List topics
kafka-topics --bootstrap-server localhost:9092 --list

# Describe topic
kafka-topics --bootstrap-server localhost:9092 --describe --topic raw-data-ingestion

# Consumer group lag
kafka-consumer-groups --bootstrap-server localhost:9092 --describe --group storage-consumers
```

### Check Database Connections

```bash
# PostgreSQL
psql -h localhost -U postgres -d logistics_data -c "SELECT count(*) FROM shipments;"

# TimescaleDB
psql -h localhost -p 5433 -U timescale -d timeseries_data -c "SELECT count(*) FROM shipping_events;"
```

### Check Redis Cache

```bash
# Connect to Redis
redis-cli

# Check keys
KEYS *

# Get cache stats
INFO stats
```

### Query Prometheus Metrics

```bash
# Check collector metrics
curl http://localhost:9090/api/v1/query?query=collector_messages_received_total

# Check processing latency
curl http://localhost:9090/api/v1/query?query=pipeline_processing_duration_seconds
```

## Performance Testing

### Load Test with Apache Bench

```bash
# Test Query API
ab -n 10000 -c 100 -m GET \
  -H "Authorization: Bearer TOKEN" \
  http://localhost:8080/api/v1/shipments/ABC123456789

# Test webhook endpoint
ab -n 1000 -c 50 -m POST \
  -T 'application/json' \
  -p test-event.json \
  http://localhost:8080/webhook
```

### Generate Test Events

```python
# generate-test-events.py
import json
import random
import uuid
from datetime import datetime, timedelta
from kafka import KafkaProducer

producer = KafkaProducer(
    bootstrap_servers=['localhost:9092'],
    value_serializer=lambda v: json.dumps(v).encode('utf-8')
)

carriers = ['fedex', 'ups', 'dhl', 'usps']
statuses = ['pending', 'picked_up', 'in_transit', 'out_for_delivery', 'delivered']

for i in range(10000):
    event = {
        'event_id': str(uuid.uuid4()),
        'tracking_id': f'TEST{random.randint(1000000, 9999999)}',
        'timestamp': (datetime.now() - timedelta(hours=random.randint(0, 24))).isoformat(),
        'status': random.choice(statuses),
        'carrier': random.choice(carriers),
        'metadata': {
            'test': True,
            'batch_id': 'load-test-001'
        }
    }
    
    producer.send('raw-data-ingestion', value=event)
    
    if i % 1000 == 0:
        print(f'Sent {i} events')

producer.flush()
print('Test events sent successfully')

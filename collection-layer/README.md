# Data Collection Layer

## Overview

The data collection layer is responsible for ingesting data from various sources including shipping APIs, inventory systems, and supplier feeds. This layer is designed to be horizontally scalable and fault-tolerant.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                   Data Collection Layer                      │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │   Shipping   │  │  Inventory   │  │   Supplier   │      │
│  │  Collector   │  │  Collector   │  │  Collector   │      │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘      │
│         │                  │                  │              │
│         └──────────────────┴──────────────────┘              │
│                            │                                 │
│                    ┌───────▼────────┐                        │
│                    │  Message Queue │                        │
│                    │  (Kafka Topic) │                        │
│                    └────────────────┘                        │
└─────────────────────────────────────────────────────────────┘
```

## Components

### 1. Shipping Collector Service

**Purpose**: Collects data from shipping provider APIs (FedEx, UPS, DHL, etc.)

**Key Features**:
- RESTful API client with rate limiting
- Webhook receiver for push updates
- Retry mechanism with exponential backoff
- Dead letter queue for failed messages

**Configuration**: See [shipping-collector/config.yaml](./shipping-collector/config.yaml)

### 2. Inventory Collector Service

**Purpose**: Ingests inventory data from warehouse management systems

**Key Features**:
- JDBC/ODBC connectors for database polling
- Change Data Capture (CDC) support
- Batch and streaming modes
- Duplicate detection

**Configuration**: See [inventory-collector/config.yaml](./inventory-collector/config.yaml)

### 3. Supplier Feed Collector

**Purpose**: Processes supplier feeds (CSV, JSON, XML, EDI)

**Key Features**:
- File watcher for SFTP/S3 locations
- Multiple format parsers
- Schema validation
- Compression support

**Configuration**: See [supplier-collector/config.yaml](./supplier-collector/config.yaml)

## Data Flow

1. Each collector independently pulls/receives data from its source
2. Data is immediately validated for basic structure
3. Valid data is published to Kafka topic `raw-data-ingestion`
4. Invalid data is sent to `dead-letter-queue` for analysis
5. Metrics are emitted for monitoring

## Deployment

### Docker Compose (Development)

```bash
cd collection-layer
docker-compose up -d
```

### Kubernetes (Production)

```bash
kubectl apply -f k8s/
```

## Configuration

Each collector service is configured via YAML files and environment variables:

```yaml
# Example configuration structure
service:
  name: shipping-collector
  port: 8080
  
source:
  type: rest-api
  url: https://api.shipping-provider.com
  auth:
    type: oauth2
    credentials_secret: shipping-api-creds
    
kafka:
  brokers: 
    - kafka-broker-1:9092
    - kafka-broker-2:9092
  topic: raw-data-ingestion
  
resilience:
  max_retries: 3
  backoff_multiplier: 2
  circuit_breaker_threshold: 5
```

## API Endpoints

Each collector exposes the following endpoints:

- `GET /health` - Health check
- `GET /metrics` - Prometheus metrics
- `POST /webhook` - Webhook receiver (shipping collector)
- `GET /status` - Service status and statistics

## Monitoring

Metrics exposed:
- `collector_messages_received_total` - Total messages received
- `collector_messages_published_total` - Total messages published to Kafka
- `collector_errors_total` - Total errors encountered
- `collector_processing_duration_seconds` - Message processing duration

## Scalability

Each collector can be scaled independently:

```bash
# Kubernetes scaling
kubectl scale deployment shipping-collector --replicas=5

# Docker Compose scaling
docker-compose up -d --scale shipping-collector=5
```

## Error Handling

1. **Transient Errors**: Automatic retry with exponential backoff
2. **Permanent Errors**: Send to dead letter queue
3. **Schema Errors**: Log and alert, send to validation topic
4. **Rate Limiting**: Implement token bucket algorithm

## Security

- TLS/SSL for all external connections
- API keys and OAuth2 tokens stored in secrets manager
- Network policies to restrict inter-service communication
- Role-based access control (RBAC) for Kubernetes deployments

# Storage/Output Layer

## Overview

The storage/output layer persists processed data and makes it available to downstream consumers. This layer provides multiple storage backends optimized for different access patterns and use cases.

## Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                     Storage/Output Layer                              │
├──────────────────────────────────────────────────────────────────────┤
│                                                                        │
│  ┌─────────────────┐                                                  │
│  │  Kafka Topic    │ (processed-data)                                │
│  │  Input Stream   │                                                  │
│  └────────┬────────┘                                                  │
│           │                                                            │
│           ├─────────────┬──────────────┬───────────────┐             │
│           │             │              │               │             │
│           ▼             ▼              ▼               ▼             │
│  ┌─────────────┐ ┌────────────┐ ┌───────────┐ ┌─────────────┐      │
│  │ TimescaleDB │ │    S3      │ │PostgreSQL │ │  Output     │      │
│  │ (Time-Series│ │ Data Lake  │ │(Relational│ │  Kafka      │      │
│  │   Metrics)  │ │  (Archive) │ │   Data)   │ │  Topics     │      │
│  └─────────────┘ └────────────┘ └───────────┘ └─────────────┘      │
│                                                      │                │
│                                                      ▼                │
│                                              ┌──────────────┐        │
│                                              │  Downstream  │        │
│                                              │  Consumers   │        │
│                                              └──────────────┘        │
│                                                                        │
└──────────────────────────────────────────────────────────────────────┘
```

## Storage Backends

### 1. TimescaleDB (Time-Series Data)

**Purpose**: Store time-series metrics and events for analytics and monitoring

**Use Cases**:
- Shipping tracking events over time
- Inventory level changes
- Performance metrics
- Real-time dashboards

**Configuration**: See [timescaledb/config.yaml](./timescaledb/config.yaml)

### 2. S3 Data Lake (Long-term Storage)

**Purpose**: Archive all raw and processed data for historical analysis and compliance

**Use Cases**:
- Long-term data retention
- Batch analytics
- Data science/ML training datasets
- Compliance and auditing

**Configuration**: See [s3/config.yaml](./s3/config.yaml)

### 3. PostgreSQL (Relational Data)

**Purpose**: Store structured relational data for transactional queries

**Use Cases**:
- Current state of shipments
- Customer and supplier information
- Product catalog
- Business rules and configurations

**Configuration**: See [postgresql/config.yaml](./postgresql/config.yaml)

### 4. Output Kafka Topics (Event Distribution)

**Purpose**: Distribute processed events to downstream consumers

**Configuration**: See [kafka/topics.yaml](./kafka/topics.yaml)

## Data Distribution

The router service routes processed data to appropriate storage backends based on data type and requirements. All events are stored in multiple locations for redundancy and different access patterns.

## API Layer

REST API for querying stored data with connection pooling and caching for optimal performance.

## Deployment

### Docker Compose (Development)

```bash
cd storage-layer
docker-compose up -d
```

### Kubernetes (Production)

```bash
kubectl apply -f k8s/
```

## Monitoring

Key metrics exposed:
- `storage_write_latency_seconds` - Write latency per backend
- `storage_write_errors_total` - Write errors per backend
- `storage_capacity_bytes` - Storage capacity per backend
- `query_api_response_time_seconds` - API response times

## Backup and Recovery

Each storage backend has automated backup procedures and disaster recovery plans:
- Daily backups to S3
- Cross-region replication for S3 data lake
- Point-in-time recovery for databases
- Kafka topic replay capability

## Security

- Encryption at rest for all storage backends
- TLS/SSL for all connections
- Row-level security for PostgreSQL
- IAM roles for S3 access
- Network policies for isolation

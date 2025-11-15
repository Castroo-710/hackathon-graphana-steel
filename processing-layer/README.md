# Processing Pipeline Layer

## Overview

The processing pipeline layer transforms, validates, enriches, and normalizes data flowing from the collection layer. This layer uses stream processing technologies to handle real-time data at scale.

## Architecture

```
┌────────────────────────────────────────────────────────────────────┐
│                    Processing Pipeline Layer                        │
├────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  ┌─────────────────┐                                                │
│  │   Kafka Topic   │ (raw-data-ingestion)                          │
│  │   Input Stream  │                                                │
│  └────────┬────────┘                                                │
│           │                                                          │
│           ▼                                                          │
│  ┌─────────────────┐      ┌──────────────────┐                     │
│  │   Validation    │─────▶│  Dead Letter     │                     │
│  │   Worker        │      │  Queue           │                     │
│  └────────┬────────┘      └──────────────────┘                     │
│           │                                                          │
│           ▼                                                          │
│  ┌─────────────────┐                                                │
│  │ Transformation  │                                                │
│  │   Worker        │                                                │
│  └────────┬────────┘                                                │
│           │                                                          │
│           ▼                                                          │
│  ┌─────────────────┐                                                │
│  │  Enrichment     │                                                │
│  │   Worker        │                                                │
│  └────────┬────────┘                                                │
│           │                                                          │
│           ▼                                                          │
│  ┌─────────────────┐                                                │
│  │  Kafka Topic    │ (processed-data)                              │
│  │  Output Stream  │                                                │
│  └─────────────────┘                                                │
│                                                                      │
└────────────────────────────────────────────────────────────────────┘
```

## Components

### 1. Validation Worker

**Purpose**: Validates incoming data against defined schemas and business rules

**Features**:
- JSON Schema validation
- Custom business rule engine
- Data quality checks
- Anomaly detection

**Schema Examples**:
```json
{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "title": "ShippingEvent",
  "type": "object",
  "required": ["tracking_id", "status", "timestamp"],
  "properties": {
    "tracking_id": {
      "type": "string",
      "pattern": "^[A-Z0-9]{10,20}$"
    },
    "status": {
      "type": "string",
      "enum": ["pending", "in_transit", "delivered", "failed"]
    },
    "timestamp": {
      "type": "string",
      "format": "date-time"
    }
  }
}
```

**Validation Rules**:
- Schema compliance
- Business rule validation (e.g., delivery date must be after pickup date)
- Data completeness checks
- Reference data validation

### 2. Transformation Worker

**Purpose**: Normalizes and transforms data into a unified format

**Features**:
- Field mapping and renaming
- Data type conversion
- Unit standardization
- Format normalization

**Transformation Examples**:
```yaml
transformations:
  - name: normalize_shipping_status
    input_field: raw_status
    output_field: status
    mapping:
      "In Transit": "in_transit"
      "Out for Delivery": "out_for_delivery"
      "Delivered Successfully": "delivered"
      
  - name: standardize_weight
    input_field: weight
    output_field: weight_kg
    conversion: |
      if unit == "lbs":
        return value * 0.453592
      elif unit == "oz":
        return value * 0.0283495
      else:
        return value
```

### 3. Enrichment Worker

**Purpose**: Enhances data with additional context from external sources

**Features**:
- External API lookups (address validation, geocoding)
- Cache layer for frequently accessed data
- Batch enrichment operations
- Fallback mechanisms

**Enrichment Sources**:
- Customer database lookups
- Product catalog integration
- Geographic data services
- Historical analytics

**Example Enrichment Flow**:
```python
def enrich_shipping_event(event):
    # Add customer information
    event['customer'] = customer_db.lookup(event['customer_id'])
    
    # Geocode addresses
    event['origin_coordinates'] = geocoding_api.geocode(event['origin_address'])
    event['destination_coordinates'] = geocoding_api.geocode(event['destination_address'])
    
    # Calculate estimated delivery
    event['estimated_delivery'] = calculate_eta(
        event['origin_coordinates'],
        event['destination_coordinates'],
        event['shipping_method']
    )
    
    return event
```

## Stream Processing Framework

### Apache Flink Implementation

```java
StreamExecutionEnvironment env = StreamExecutionEnvironment.getExecutionEnvironment();

// Configure checkpointing for fault tolerance
env.enableCheckpointing(60000); // checkpoint every 60 seconds
env.getCheckpointConfig().setCheckpointingMode(CheckpointingMode.EXACTLY_ONCE);

// Source: Read from Kafka
FlinkKafkaConsumer<String> kafkaSource = new FlinkKafkaConsumer<>(
    "raw-data-ingestion",
    new SimpleStringSchema(),
    properties
);

DataStream<RawEvent> rawStream = env
    .addSource(kafkaSource)
    .map(new JsonDeserializer());

// Validation
DataStream<ValidatedEvent> validatedStream = rawStream
    .process(new ValidationFunction())
    .filter(event -> event.isValid());

// Transformation
DataStream<TransformedEvent> transformedStream = validatedStream
    .map(new TransformationFunction());

// Enrichment
DataStream<EnrichedEvent> enrichedStream = transformedStream
    .asyncWait(new EnrichmentAsyncFunction(), timeout, TimeUnit.SECONDS);

// Sink: Write to Kafka
FlinkKafkaProducer<EnrichedEvent> kafkaSink = new FlinkKafkaProducer<>(
    "processed-data",
    new EventSerializationSchema(),
    properties
);

enrichedStream.addSink(kafkaSink);

env.execute("Data Processing Pipeline");
```

### Alternative: Apache Spark Streaming

```python
from pyspark.sql import SparkSession
from pyspark.sql.functions import from_json, col, udf

spark = SparkSession.builder \
    .appName("DataProcessingPipeline") \
    .getOrCreate()

# Read from Kafka
df = spark \
    .readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", "localhost:9092") \
    .option("subscribe", "raw-data-ingestion") \
    .load()

# Parse JSON
parsed_df = df.select(from_json(col("value").cast("string"), schema).alias("data"))

# Validation
validated_df = parsed_df.filter(validate_udf(col("data")))

# Transformation
transformed_df = validated_df.select(transform_udf(col("data")).alias("transformed"))

# Enrichment
enriched_df = transformed_df.select(enrich_udf(col("transformed")).alias("final"))

# Write to Kafka
query = enriched_df \
    .writeStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", "localhost:9092") \
    .option("topic", "processed-data") \
    .option("checkpointLocation", "/tmp/checkpoint") \
    .start()

query.awaitTermination()
```

## State Management

The processing layer maintains state for:

1. **Windowing Operations**: Time-based aggregations
2. **Deduplication**: Tracking processed message IDs
3. **Sessionization**: User/entity session tracking
4. **Enrichment Cache**: Frequently accessed reference data

**State Backend Configuration**:
```yaml
state:
  backend: rocksdb
  checkpoints:
    storage: s3://bucket/checkpoints
    interval: 60s
    mode: exactly_once
  
  ttl: 24h  # State time-to-live
```

## Error Handling & Retry Logic

```python
class ProcessingWithRetry:
    def __init__(self, max_retries=3, backoff_multiplier=2):
        self.max_retries = max_retries
        self.backoff_multiplier = backoff_multiplier
    
    def process_with_retry(self, record):
        for attempt in range(self.max_retries):
            try:
                # Process the record
                result = self.process(record)
                return result
            except TransientError as e:
                if attempt < self.max_retries - 1:
                    delay = self.backoff_multiplier ** attempt
                    time.sleep(delay)
                else:
                    # Send to dead letter queue
                    self.send_to_dlq(record, e)
            except PermanentError as e:
                # Immediate dead letter queue
                self.send_to_dlq(record, e)
                break
```

## Performance Optimization

### Parallelism Configuration

```yaml
parallelism:
  validation: 10      # 10 parallel validation tasks
  transformation: 15  # 15 parallel transformation tasks
  enrichment: 20      # 20 parallel enrichment tasks (I/O bound)
  
resources:
  task_manager_memory: 4g
  num_task_managers: 5
```

### Caching Strategy

```python
# Redis cache for enrichment data
cache = Redis(host='redis-cluster', port=6379)

def get_customer_data(customer_id):
    # Check cache first
    cached = cache.get(f"customer:{customer_id}")
    if cached:
        return json.loads(cached)
    
    # Fetch from database
    data = customer_db.query(customer_id)
    
    # Cache for 1 hour
    cache.setex(f"customer:{customer_id}", 3600, json.dumps(data))
    
    return data
```

## Monitoring & Metrics

### Key Metrics

- **Throughput**: Messages processed per second
- **Latency**: End-to-end processing time (p50, p95, p99)
- **Error Rate**: Percentage of failed messages
- **Backpressure**: Input queue depth
- **State Size**: Processing state footprint

### Prometheus Metrics

```yaml
metrics:
  - name: pipeline_messages_processed_total
    type: counter
    labels: [stage, status]
    
  - name: pipeline_processing_duration_seconds
    type: histogram
    labels: [stage]
    buckets: [0.01, 0.05, 0.1, 0.5, 1, 5]
    
  - name: pipeline_enrichment_cache_hits_total
    type: counter
    
  - name: pipeline_validation_failures_total
    type: counter
    labels: [error_type]
```

## Deployment

### Kubernetes Deployment

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: flink-taskmanager
spec:
  replicas: 5
  selector:
    matchLabels:
      app: flink
      component: taskmanager
  template:
    metadata:
      labels:
        app: flink
        component: taskmanager
    spec:
      containers:
      - name: taskmanager
        image: flink:1.17
        resources:
          requests:
            memory: "4Gi"
            cpu: "2"
          limits:
            memory: "8Gi"
            cpu: "4"
        env:
        - name: JOB_MANAGER_RPC_ADDRESS
          value: flink-jobmanager
```

### Auto-scaling

```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: processing-pipeline-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: flink-taskmanager
  minReplicas: 3
  maxReplicas: 20
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
  - type: Pods
    pods:
      metric:
        name: kafka_consumer_lag
      target:
        type: AverageValue
        averageValue: "1000"
```

## Data Quality Checks

Automated quality checks run continuously:

1. **Completeness**: Required fields present
2. **Uniqueness**: No duplicate records within time window
3. **Consistency**: Cross-field validation
4. **Timeliness**: Data freshness checks
5. **Accuracy**: Range and format validation

Failed quality checks generate alerts and are logged for review.

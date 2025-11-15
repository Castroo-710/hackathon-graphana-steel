# Data Schemas and API Contracts

## Overview

This document defines the data schemas and API contracts used across all three layers of the data ingestion architecture.

## Event Schemas

### Shipping Event Schema

```json
{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "title": "ShippingEvent",
  "type": "object",
  "required": ["event_id", "tracking_id", "timestamp", "status", "carrier"],
  "properties": {
    "event_id": {
      "type": "string",
      "format": "uuid",
      "description": "Unique identifier for this event"
    },
    "tracking_id": {
      "type": "string",
      "pattern": "^[A-Z0-9]{10,20}$",
      "description": "Tracking number from carrier"
    },
    "timestamp": {
      "type": "string",
      "format": "date-time",
      "description": "Event timestamp in ISO 8601 format"
    },
    "status": {
      "type": "string",
      "enum": [
        "pending",
        "picked_up",
        "in_transit",
        "out_for_delivery",
        "delivered",
        "failed",
        "returned"
      ],
      "description": "Current shipping status"
    },
    "carrier": {
      "type": "string",
      "enum": ["fedex", "ups", "dhl", "usps", "other"],
      "description": "Shipping carrier"
    },
    "origin": {
      "type": "object",
      "required": ["address", "city", "country"],
      "properties": {
        "address": {"type": "string"},
        "city": {"type": "string"},
        "state": {"type": "string"},
        "postal_code": {"type": "string"},
        "country": {"type": "string"}
      }
    },
    "destination": {
      "type": "object",
      "required": ["address", "city", "country"],
      "properties": {
        "address": {"type": "string"},
        "city": {"type": "string"},
        "state": {"type": "string"},
        "postal_code": {"type": "string"},
        "country": {"type": "string"}
      }
    },
    "metadata": {
      "type": "object",
      "description": "Additional carrier-specific metadata"
    }
  }
}
```

### Inventory Update Schema

```json
{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "title": "InventoryUpdate",
  "type": "object",
  "required": ["event_id", "product_id", "sku", "warehouse_id", "timestamp", "quantity"],
  "properties": {
    "event_id": {
      "type": "string",
      "format": "uuid"
    },
    "product_id": {
      "type": "string",
      "format": "uuid"
    },
    "sku": {
      "type": "string",
      "description": "Stock Keeping Unit"
    },
    "warehouse_id": {
      "type": "string",
      "format": "uuid"
    },
    "timestamp": {
      "type": "string",
      "format": "date-time"
    },
    "quantity": {
      "type": "object",
      "required": ["available", "reserved"],
      "properties": {
        "available": {
          "type": "integer",
          "minimum": 0
        },
        "reserved": {
          "type": "integer",
          "minimum": 0
        },
        "damaged": {
          "type": "integer",
          "minimum": 0
        }
      }
    },
    "change_type": {
      "type": "string",
      "enum": ["stock_in", "stock_out", "adjustment", "transfer"]
    },
    "metadata": {
      "type": "object"
    }
  }
}
```

### Supplier Feed Schema

```json
{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "title": "SupplierFeed",
  "type": "object",
  "required": ["feed_id", "supplier_id", "timestamp", "products"],
  "properties": {
    "feed_id": {
      "type": "string",
      "format": "uuid"
    },
    "supplier_id": {
      "type": "string",
      "format": "uuid"
    },
    "timestamp": {
      "type": "string",
      "format": "date-time"
    },
    "products": {
      "type": "array",
      "items": {
        "type": "object",
        "required": ["product_id", "sku", "price", "quantity"],
        "properties": {
          "product_id": {"type": "string"},
          "sku": {"type": "string"},
          "name": {"type": "string"},
          "description": {"type": "string"},
          "price": {
            "type": "number",
            "minimum": 0
          },
          "currency": {
            "type": "string",
            "pattern": "^[A-Z]{3}$"
          },
          "quantity": {
            "type": "integer",
            "minimum": 0
          },
          "lead_time_days": {
            "type": "integer",
            "minimum": 0
          }
        }
      }
    },
    "metadata": {
      "type": "object"
    }
  }
}
```

## API Contracts

### Collection Layer APIs

#### Health Check Endpoint

```
GET /health
```

**Response (200 OK):**
```json
{
  "status": "healthy",
  "service": "shipping-collector",
  "version": "1.0.0",
  "timestamp": "2024-01-15T10:30:00Z",
  "kafka_connection": "connected",
  "api_connection": "connected"
}
```

#### Metrics Endpoint

```
GET /metrics
```

**Response (200 OK):** Prometheus format metrics

#### Webhook Receiver (Shipping Collector)

```
POST /webhook
Content-Type: application/json
```

**Request Body:**
```json
{
  "tracking_id": "ABC123456789",
  "status": "in_transit",
  "timestamp": "2024-01-15T10:30:00Z",
  "location": "Memphis, TN",
  "carrier": "fedex"
}
```

**Response (202 Accepted):**
```json
{
  "status": "accepted",
  "event_id": "550e8400-e29b-41d4-a716-446655440000"
}
```

### Storage Layer Query API

#### Get Shipment Current State

```
GET /api/v1/shipments/{tracking_id}
```

**Response (200 OK):**
```json
{
  "shipment_id": "550e8400-e29b-41d4-a716-446655440000",
  "tracking_id": "ABC123456789",
  "customer_id": "customer-123",
  "current_status": "in_transit",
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
  "estimated_delivery": "2024-01-18T17:00:00Z",
  "created_at": "2024-01-15T08:00:00Z",
  "updated_at": "2024-01-15T10:30:00Z"
}
```

#### Get Shipment History

```
GET /api/v1/shipments/{tracking_id}/history?start_time={iso8601}&end_time={iso8601}
```

**Response (200 OK):**
```json
{
  "tracking_id": "ABC123456789",
  "events": [
    {
      "timestamp": "2024-01-15T10:30:00Z",
      "status": "in_transit",
      "location": "Memphis, TN",
      "metadata": {
        "facility": "MEM Hub",
        "next_stop": "Los Angeles, CA"
      }
    },
    {
      "timestamp": "2024-01-15T08:00:00Z",
      "status": "picked_up",
      "location": "New York, NY",
      "metadata": {
        "pickup_time": "08:00 AM"
      }
    }
  ]
}
```

#### Get Inventory Level

```
GET /api/v1/inventory/{sku}
```

**Response (200 OK):**
```json
{
  "product_id": "550e8400-e29b-41d4-a716-446655440001",
  "sku": "PROD-12345",
  "warehouse_id": "warehouse-main",
  "quantity_available": 150,
  "quantity_reserved": 25,
  "reorder_level": 50,
  "last_updated": "2024-01-15T10:30:00Z"
}
```

#### Get Aggregated Metrics

```
GET /api/v1/analytics/shipment-metrics?carrier={carrier}&time_bucket={1hour|1day|1week}
```

**Response (200 OK):**
```json
{
  "time_bucket": "1 hour",
  "carrier": "fedex",
  "metrics": [
    {
      "bucket": "2024-01-15T10:00:00Z",
      "status": "in_transit",
      "count": 1250,
      "avg_processing_time_ms": 125.5
    },
    {
      "bucket": "2024-01-15T10:00:00Z",
      "status": "delivered",
      "count": 843,
      "avg_processing_time_ms": 98.2
    }
  ]
}
```

## Kafka Topic Schemas

### Topic: raw-data-ingestion

**Key:** Source system identifier (e.g., "shipping-api", "inventory-db")

**Value Schema:**
```json
{
  "source": "shipping-api",
  "event_type": "tracking_update",
  "timestamp": "2024-01-15T10:30:00Z",
  "data": {
    // Raw event data from source
  }
}
```

### Topic: processed-data

**Key:** Event ID (UUID)

**Value Schema:**
```json
{
  "event_id": "550e8400-e29b-41d4-a716-446655440000",
  "event_type": "shipping_event",
  "timestamp": "2024-01-15T10:30:00Z",
  "processed_at": "2024-01-15T10:30:01.250Z",
  "data": {
    // Validated, transformed, and enriched data
  },
  "metadata": {
    "pipeline_version": "1.0.0",
    "processing_time_ms": 125
  }
}
```

### Topic: shipping.events.enriched

**Key:** Tracking ID

**Value:** See Shipping Event Schema above

### Topic: inventory.updates

**Key:** Product SKU

**Value:** See Inventory Update Schema above

### Topic: supplier.feed.processed

**Key:** Supplier ID

**Value:** See Supplier Feed Schema above

## Error Schemas

### Dead Letter Queue Message

```json
{
  "original_event": {
    // Original event that failed
  },
  "error": {
    "type": "ValidationError",
    "message": "Field 'tracking_id' does not match required pattern",
    "timestamp": "2024-01-15T10:30:00Z",
    "stage": "validation"
  },
  "metadata": {
    "retry_count": 3,
    "source_topic": "raw-data-ingestion",
    "source_partition": 2,
    "source_offset": 12345
  }
}
```

## Versioning

All schemas follow semantic versioning (MAJOR.MINOR.PATCH):

- **MAJOR**: Incompatible API changes
- **MINOR**: Backward-compatible functionality additions
- **PATCH**: Backward-compatible bug fixes

Schema versions are tracked in the `schema_version` field of each message:

```json
{
  "schema_version": "1.2.0",
  "data": {
    // Event data
  }
}
```

## Schema Evolution Rules

1. **Adding Optional Fields**: Always allowed (MINOR version bump)
2. **Removing Fields**: Requires deprecation period (MAJOR version bump)
3. **Changing Field Types**: Not allowed (create new field, MAJOR version bump)
4. **Renaming Fields**: Not allowed (create new field, deprecate old, MAJOR version bump)
5. **Adding Enum Values**: Allowed (MINOR version bump)
6. **Removing Enum Values**: Requires deprecation period (MAJOR version bump)

## Schema Registry

All schemas are stored in a Schema Registry (Confluent Schema Registry or AWS Glue Schema Registry) for:

- Centralized schema management
- Schema validation
- Schema evolution tracking
- Backward/forward compatibility checking

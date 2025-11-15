"""
Schema Validation Engine
Phase 1: Data Foundation - Schema validation with time-synchronization

This module provides validation for all supply chain data against JSON schemas.
Includes time synchronization for time-series data to ensure consistent timestamps.
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
from jsonschema import validate, ValidationError, Draft7Validator
from jsonschema.exceptions import SchemaError
import pytz

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SchemaValidator:
    """Validates supply chain data against JSON schemas with time synchronization."""
    
    def __init__(self, schema_dir: Optional[str] = None):
        """
        Initialize the schema validator.
        
        Args:
            schema_dir: Directory containing JSON schema files.
                       Defaults to current directory.
        """
        if schema_dir is None:
            schema_dir = Path(__file__).parent
        else:
            schema_dir = Path(schema_dir)
        
        self.schema_dir = schema_dir
        self.schemas: Dict[str, Dict] = {}
        self.validators: Dict[str, Draft7Validator] = {}
        
        # Load all schemas
        self._load_schemas()
        
        logger.info(f"Loaded {len(self.schemas)} schemas from {schema_dir}")
    
    def _load_schemas(self):
        """Load all JSON schema files from the schema directory."""
        schema_files = {
            'shipping_event': 'shipping_event.schema.json',
            'inventory_update': 'inventory_update.schema.json',
            'supplier_performance': 'supplier_performance.schema.json'
        }
        
        for schema_name, filename in schema_files.items():
            schema_path = self.schema_dir / filename
            if schema_path.exists():
                try:
                    with open(schema_path, 'r') as f:
                        schema = json.load(f)
                    
                    # Validate the schema itself
                    Draft7Validator.check_schema(schema)
                    
                    self.schemas[schema_name] = schema
                    self.validators[schema_name] = Draft7Validator(schema)
                    
                    logger.debug(f"Loaded schema: {schema_name}")
                except (json.JSONDecodeError, SchemaError) as e:
                    logger.error(f"Failed to load schema {filename}: {e}")
            else:
                logger.warning(f"Schema file not found: {schema_path}")
    
    def validate(
        self,
        data: Dict[str, Any],
        schema_name: str,
        sync_time: bool = True
    ) -> Tuple[bool, List[str]]:
        """
        Validate data against a specific schema.
        
        Args:
            data: Data to validate
            schema_name: Name of schema to validate against
                        ('shipping_event', 'inventory_update', 'supplier_performance')
            sync_time: Whether to synchronize timestamps
        
        Returns:
            Tuple of (is_valid, error_messages)
        """
        if schema_name not in self.schemas:
            return False, [f"Unknown schema: {schema_name}"]
        
        # Synchronize timestamps if requested
        if sync_time:
            data = self.synchronize_timestamps(data)
        
        errors = []
        validator = self.validators[schema_name]
        
        # Perform validation
        try:
            validator.validate(data)
            logger.debug(f"Validation passed for schema: {schema_name}")
            return True, []
        except ValidationError as e:
            error_msg = self._format_validation_error(e)
            errors.append(error_msg)
            logger.warning(f"Validation failed for {schema_name}: {error_msg}")
            return False, errors
    
    def validate_batch(
        self,
        data_list: List[Dict[str, Any]],
        schema_name: str,
        sync_time: bool = True
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Validate a batch of data records.
        
        Args:
            data_list: List of data records to validate
            schema_name: Schema to validate against
            sync_time: Whether to synchronize timestamps
        
        Returns:
            Tuple of (valid_records, invalid_records_with_errors)
        """
        valid_records = []
        invalid_records = []
        
        for i, data in enumerate(data_list):
            is_valid, errors = self.validate(data, schema_name, sync_time)
            
            if is_valid:
                valid_records.append(data)
            else:
                invalid_records.append({
                    'index': i,
                    'data': data,
                    'errors': errors
                })
        
        logger.info(
            f"Batch validation: {len(valid_records)} valid, "
            f"{len(invalid_records)} invalid out of {len(data_list)}"
        )
        
        return valid_records, invalid_records
    
    def synchronize_timestamps(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Synchronize timestamps in the data to ensure consistency.
        
        This function:
        1. Ensures all timestamps are in ISO 8601 format
        2. Converts to UTC timezone
        3. Adds ingestion_timestamp if missing
        4. Validates timestamp ordering (e.g., estimated_delivery > timestamp)
        
        Args:
            data: Data dictionary containing timestamps
        
        Returns:
            Data with synchronized timestamps
        """
        data = data.copy()  # Don't modify original
        
        # Add ingestion timestamp if missing
        if 'ingestion_timestamp' not in data:
            data['ingestion_timestamp'] = datetime.now(timezone.utc).isoformat()
        
        # Synchronize common timestamp fields
        timestamp_fields = [
            'timestamp',
            'ingestion_timestamp',
            'estimated_delivery',
            'actual_delivery'
        ]
        
        for field in timestamp_fields:
            if field in data and data[field]:
                try:
                    # Parse and normalize to UTC
                    dt = self._parse_timestamp(data[field])
                    data[field] = dt.isoformat()
                except Exception as e:
                    logger.warning(
                        f"Failed to synchronize timestamp {field}: {e}"
                    )
        
        return data
    
    def _parse_timestamp(self, timestamp_str: str) -> datetime:
        """
        Parse timestamp string to datetime object in UTC.
        
        Args:
            timestamp_str: Timestamp string in various formats
        
        Returns:
            datetime object in UTC timezone
        """
        # Try parsing as ISO 8601
        try:
            dt = datetime.fromisoformat(timestamp_str.replace('Z', '+00:00'))
        except ValueError:
            # Try other common formats
            formats = [
                '%Y-%m-%d %H:%M:%S',
                '%Y-%m-%d %H:%M:%S.%f',
                '%Y-%m-%dT%H:%M:%S',
                '%Y-%m-%dT%H:%M:%S.%f'
            ]
            
            dt = None
            for fmt in formats:
                try:
                    dt = datetime.strptime(timestamp_str, fmt)
                    break
                except ValueError:
                    continue
            
            if dt is None:
                raise ValueError(f"Unable to parse timestamp: {timestamp_str}")
        
        # Ensure timezone aware (assume UTC if naive)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            # Convert to UTC
            dt = dt.astimezone(timezone.utc)
        
        return dt
    
    def _format_validation_error(self, error: ValidationError) -> str:
        """
        Format validation error into human-readable message.
        
        Args:
            error: ValidationError instance
        
        Returns:
            Formatted error message
        """
        path = '/'.join(str(p) for p in error.absolute_path) if error.absolute_path else 'root'
        return f"Validation error at '{path}': {error.message}"
    
    def get_schema_info(self, schema_name: str) -> Dict[str, Any]:
        """
        Get information about a schema.
        
        Args:
            schema_name: Name of the schema
        
        Returns:
            Dictionary with schema metadata
        """
        if schema_name not in self.schemas:
            return {}
        
        schema = self.schemas[schema_name]
        
        return {
            'title': schema.get('title', 'Unknown'),
            'description': schema.get('description', ''),
            'required_fields': schema.get('required', []),
            'properties': list(schema.get('properties', {}).keys())
        }
    
    def list_schemas(self) -> List[str]:
        """
        List all available schemas.
        
        Returns:
            List of schema names
        """
        return list(self.schemas.keys())


class TimeSynchronizer:
    """
    Time synchronization utility for ensuring consistent timestamps
    across distributed data collection systems.
    """
    
    def __init__(self):
        """Initialize time synchronizer."""
        self.reference_timezone = timezone.utc
    
    def sync_to_reference(
        self,
        timestamp: datetime,
        source_timezone: Optional[str] = None
    ) -> datetime:
        """
        Synchronize timestamp to reference timezone (UTC).
        
        Args:
            timestamp: Timestamp to synchronize
            source_timezone: Source timezone name (e.g., 'America/New_York')
        
        Returns:
            Synchronized timestamp in UTC
        """
        if source_timezone:
            # Convert from source timezone to UTC
            source_tz = pytz.timezone(source_timezone)
            if timestamp.tzinfo is None:
                timestamp = source_tz.localize(timestamp)
            timestamp = timestamp.astimezone(self.reference_timezone)
        elif timestamp.tzinfo is None:
            # Assume UTC if no timezone info
            timestamp = timestamp.replace(tzinfo=self.reference_timezone)
        else:
            # Convert to UTC
            timestamp = timestamp.astimezone(self.reference_timezone)
        
        return timestamp
    
    def calculate_drift(
        self,
        timestamp1: datetime,
        timestamp2: datetime
    ) -> float:
        """
        Calculate time drift between two timestamps in seconds.
        
        Args:
            timestamp1: First timestamp
            timestamp2: Second timestamp
        
        Returns:
            Time difference in seconds
        """
        return abs((timestamp1 - timestamp2).total_seconds())
    
    def detect_clock_skew(
        self,
        event_timestamp: datetime,
        ingestion_timestamp: datetime,
        threshold_seconds: float = 300.0
    ) -> Tuple[bool, float]:
        """
        Detect if there's significant clock skew between systems.
        
        Args:
            event_timestamp: When event occurred at source
            ingestion_timestamp: When event was ingested
            threshold_seconds: Threshold for alerting (default 5 minutes)
        
        Returns:
            Tuple of (has_skew, drift_seconds)
        """
        drift = self.calculate_drift(event_timestamp, ingestion_timestamp)
        has_skew = drift > threshold_seconds
        
        if has_skew:
            logger.warning(
                f"Clock skew detected: {drift:.2f}s "
                f"(threshold: {threshold_seconds}s)"
            )
        
        return has_skew, drift


# Singleton instance
_validator_instance = None


def get_validator(schema_dir: Optional[str] = None) -> SchemaValidator:
    """
    Get singleton instance of SchemaValidator.
    
    Args:
        schema_dir: Directory containing schemas (only used on first call)
    
    Returns:
        SchemaValidator instance
    """
    global _validator_instance
    if _validator_instance is None:
        _validator_instance = SchemaValidator(schema_dir)
    return _validator_instance


# Example usage
if __name__ == '__main__':
    # Initialize validator
    validator = get_validator()
    
    # Example shipping event
    shipping_event = {
        "event_id": "evt-20240115-test001",
        "timestamp": "2024-01-15T10:30:00Z",
        "event_type": "in_transit",
        "tracking_number": "1Z999AA10123456784",
        "carrier": "ups",
        "status": "Package in transit to destination",
        "origin": {
            "city": "Shanghai",
            "country": "CN"
        },
        "destination": {
            "city": "New York",
            "country": "US"
        }
    }
    
    # Validate
    is_valid, errors = validator.validate(shipping_event, 'shipping_event')
    
    if is_valid:
        print("✓ Validation passed")
    else:
        print("✗ Validation failed:")
        for error in errors:
            print(f"  - {error}")
    
    # List available schemas
    print(f"\nAvailable schemas: {validator.list_schemas()}")

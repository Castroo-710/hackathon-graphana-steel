"""
Shipping API Collector
Phase 1: Data Foundation - Collect shipping events from carrier APIs

This collector fetches shipping and tracking data from various carriers (FedEx, UPS, DHL, etc.)
validates against schema, and publishes to Kafka.
"""

import asyncio
import logging
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional
import hashlib
import requests
from kafka import KafkaProducer
from kafka.errors import KafkaError
import json
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from schemas.schema_validator import get_validator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ShippingAPICollector:
    """Collects shipping events from carrier APIs with validation."""
    
    def __init__(
        self,
        kafka_bootstrap_servers: str = 'localhost:9092',
        kafka_topic: str = 'shipping-events',
        poll_interval_seconds: int = 60
    ):
        """
        Initialize the shipping collector.
        
        Args:
            kafka_bootstrap_servers: Kafka broker addresses
            kafka_topic: Topic to publish events to
            poll_interval_seconds: How often to poll APIs
        """
        self.kafka_bootstrap_servers = kafka_bootstrap_servers
        self.kafka_topic = kafka_topic
        self.poll_interval = poll_interval_seconds
        
        # Initialize Kafka producer
        self.producer = self._init_kafka_producer()
        
        # Initialize schema validator
        self.validator = get_validator()
        
        # Carrier API configurations (mock for this example)
        self.carrier_configs = self._load_carrier_configs()
        
        # Metrics
        self.metrics = {
            'events_collected': 0,
            'events_validated': 0,
            'events_published': 0,
            'validation_errors': 0,
            'api_errors': 0
        }
        
        logger.info("Shipping collector initialized")
    
    def _init_kafka_producer(self) -> KafkaProducer:
        """Initialize Kafka producer with retry logic."""
        try:
            producer = KafkaProducer(
                bootstrap_servers=self.kafka_bootstrap_servers,
                value_serializer=lambda v: json.dumps(v).encode('utf-8'),
                key_serializer=lambda k: k.encode('utf-8') if k else None,
                acks='all',  # Wait for all replicas
                retries=3,
                max_in_flight_requests_per_connection=1,  # Ensure ordering
                compression_type='gzip'
            )
            logger.info(f"Connected to Kafka: {self.kafka_bootstrap_servers}")
            return producer
        except Exception as e:
            logger.error(f"Failed to connect to Kafka: {e}")
            raise
    
    def _load_carrier_configs(self) -> Dict[str, Dict[str, Any]]:
        """
        Load carrier API configurations.
        In production, these would come from secure config/secrets management.
        """
        return {
            'fedex': {
                'api_base_url': 'https://api.fedex.com/track/v1',
                'api_key': 'FEDEX_API_KEY',  # Load from env/secrets
                'enabled': True
            },
            'ups': {
                'api_base_url': 'https://onlinetools.ups.com/track/v1',
                'api_key': 'UPS_API_KEY',
                'enabled': True
            },
            'dhl': {
                'api_base_url': 'https://api-eu.dhl.com/track/shipments',
                'api_key': 'DHL_API_KEY',
                'enabled': True
            }
        }
    
    async def collect_from_carrier(
        self,
        carrier: str,
        tracking_numbers: List[str]
    ) -> List[Dict[str, Any]]:
        """
        Collect tracking data from a specific carrier.
        
        Args:
            carrier: Carrier name (fedex, ups, dhl, etc.)
            tracking_numbers: List of tracking numbers to fetch
        
        Returns:
            List of shipping events
        """
        if carrier not in self.carrier_configs:
            logger.error(f"Unknown carrier: {carrier}")
            return []
        
        config = self.carrier_configs[carrier]
        if not config.get('enabled', False):
            logger.debug(f"Carrier {carrier} is disabled")
            return []
        
        events = []
        
        for tracking_number in tracking_numbers:
            try:
                # In production, this would make actual API calls
                # For this implementation, we generate mock data
                event = self._fetch_tracking_data(
                    carrier,
                    tracking_number,
                    config
                )
                
                if event:
                    events.append(event)
                    self.metrics['events_collected'] += 1
                
                # Rate limiting
                await asyncio.sleep(0.1)
                
            except Exception as e:
                logger.error(
                    f"Error fetching {tracking_number} from {carrier}: {e}"
                )
                self.metrics['api_errors'] += 1
        
        return events
    
    def _fetch_tracking_data(
        self,
        carrier: str,
        tracking_number: str,
        config: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """
        Fetch tracking data from carrier API.
        
        In production, this would make actual HTTP requests to carrier APIs.
        For this implementation, returns mock data that conforms to schema.
        
        Args:
            carrier: Carrier name
            tracking_number: Tracking number
            config: Carrier API configuration
        
        Returns:
            Shipping event dictionary or None
        """
        # Mock implementation - in production, make actual API call:
        # response = requests.get(
        #     f"{config['api_base_url']}/track",
        #     headers={'Authorization': f"Bearer {config['api_key']}"},
        #     params={'trackingNumber': tracking_number}
        # )
        # return self._transform_carrier_response(carrier, response.json())
        
        return self._generate_mock_event(carrier, tracking_number)
    
    def _generate_mock_event(
        self,
        carrier: str,
        tracking_number: str
    ) -> Dict[str, Any]:
        """Generate mock shipping event for testing."""
        event_id = self._generate_event_id(carrier, tracking_number)
        
        return {
            "event_id": event_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_type": "in_transit",
            "tracking_number": tracking_number,
            "carrier": carrier,
            "status": f"Package in transit via {carrier.upper()}",
            "origin": {
                "city": "Shanghai",
                "country": "CN"
            },
            "destination": {
                "city": "New York",
                "country": "US"
            },
            "current_location": {
                "city": "Los Angeles",
                "country": "US",
                "facility": "LAX Distribution Center"
            },
            "estimated_delivery": "2024-01-20T15:00:00Z",
            "service_level": "standard",
            "source_system": f"{carrier}-api",
            "metadata": {
                "priority": "normal"
            }
        }
    
    def _generate_event_id(self, carrier: str, tracking_number: str) -> str:
        """Generate unique event ID."""
        timestamp = datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')
        hash_input = f"{carrier}{tracking_number}{timestamp}"
        hash_suffix = hashlib.md5(hash_input.encode()).hexdigest()[:8]
        return f"evt-{timestamp}-{hash_suffix}"
    
    def validate_event(self, event: Dict[str, Any]) -> bool:
        """
        Validate event against schema.
        
        Args:
            event: Event dictionary
        
        Returns:
            True if valid, False otherwise
        """
        is_valid, errors = self.validator.validate(
            event,
            'shipping_event',
            sync_time=True
        )
        
        if is_valid:
            self.metrics['events_validated'] += 1
        else:
            self.metrics['validation_errors'] += 1
            logger.warning(f"Validation failed for event {event.get('event_id')}: {errors}")
        
        return is_valid
    
    def publish_to_kafka(self, event: Dict[str, Any]) -> bool:
        """
        Publish event to Kafka topic.
        
        Args:
            event: Validated event dictionary
        
        Returns:
            True if published successfully
        """
        try:
            # Use tracking number as key for partitioning
            key = event.get('tracking_number')
            
            # Send to Kafka
            future = self.producer.send(
                self.kafka_topic,
                key=key,
                value=event
            )
            
            # Block until sent or timeout
            future.get(timeout=10)
            
            self.metrics['events_published'] += 1
            logger.debug(f"Published event {event.get('event_id')} to Kafka")
            
            return True
            
        except KafkaError as e:
            logger.error(f"Failed to publish event to Kafka: {e}")
            return False
    
    async def collect_and_publish(
        self,
        tracking_numbers_by_carrier: Dict[str, List[str]]
    ):
        """
        Collect events from all carriers and publish to Kafka.
        
        Args:
            tracking_numbers_by_carrier: Dict mapping carrier name to tracking numbers
        """
        logger.info("Starting collection cycle")
        
        # Collect from all carriers concurrently
        tasks = []
        for carrier, tracking_numbers in tracking_numbers_by_carrier.items():
            task = self.collect_from_carrier(carrier, tracking_numbers)
            tasks.append(task)
        
        # Wait for all collections to complete
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Flatten results
        all_events = []
        for result in results:
            if isinstance(result, list):
                all_events.extend(result)
            elif isinstance(result, Exception):
                logger.error(f"Collection error: {result}")
        
        # Validate and publish each event
        for event in all_events:
            if self.validate_event(event):
                self.publish_to_kafka(event)
        
        logger.info(
            f"Collection cycle complete. "
            f"Collected: {self.metrics['events_collected']}, "
            f"Validated: {self.metrics['events_validated']}, "
            f"Published: {self.metrics['events_published']}"
        )
    
    async def run(self, tracking_numbers_by_carrier: Dict[str, List[str]]):
        """
        Run collector in continuous mode.
        
        Args:
            tracking_numbers_by_carrier: Dict mapping carrier name to tracking numbers
        """
        logger.info(f"Starting shipping collector (poll interval: {self.poll_interval}s)")
        
        try:
            while True:
                await self.collect_and_publish(tracking_numbers_by_carrier)
                await asyncio.sleep(self.poll_interval)
                
        except KeyboardInterrupt:
            logger.info("Stopping collector...")
        finally:
            self.close()
    
    def close(self):
        """Clean up resources."""
        if self.producer:
            self.producer.flush()
            self.producer.close()
        logger.info("Collector shutdown complete")
    
    def get_metrics(self) -> Dict[str, int]:
        """Get collector metrics."""
        return self.metrics.copy()


async def main():
    """Example usage of shipping collector."""
    # Example tracking numbers to monitor
    tracking_numbers = {
        'fedex': ['1234567890', '0987654321'],
        'ups': ['1Z999AA10123456784', '1Z999AA10123456785'],
        'dhl': ['DHL123456789', 'DHL987654321']
    }
    
    # Initialize collector
    collector = ShippingAPICollector(
        kafka_bootstrap_servers='localhost:9092',
        kafka_topic='shipping-events',
        poll_interval_seconds=60
    )
    
    # Run collector
    try:
        await collector.run(tracking_numbers)
    except KeyboardInterrupt:
        logger.info("Shutting down...")
        collector.close()


if __name__ == '__main__':
    asyncio.run(main())

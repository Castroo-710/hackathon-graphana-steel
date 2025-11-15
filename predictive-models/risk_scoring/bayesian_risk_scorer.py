"""
Bayesian Network-Based Risk Scoring System

Models probabilistic relationships between supplier reliability, route vulnerability,
carbon footprint, and geopolitical events to generate composite risk scores.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import json
from collections import defaultdict


@dataclass
class RiskNode:
    """Represents a node in the Bayesian network"""
    name: str
    states: List[str]
    parents: List[str]
    cpt: np.ndarray  # Conditional Probability Table
    
    def __post_init__(self):
        """Validate the CPT dimensions"""
        if len(self.parents) == 0:
            expected_shape = (len(self.states),)
        else:
            # For simplicity, assume binary parents
            expected_shape = tuple([2] * len(self.parents) + [len(self.states)])
        
        if self.cpt.shape != expected_shape:
            raise ValueError(f"CPT shape {self.cpt.shape} does not match expected {expected_shape}")


class BayesianRiskScorer:
    """
    Bayesian Network-Based Risk Scoring System
    
    This system models probabilistic relationships between key risk factors:
    - Supplier Reliability
    - Route Vulnerability
    - Carbon Footprint
    - Geopolitical Events
    
    The Bayesian network captures dependencies and uncertainties to generate
    composite risk scores with confidence measures.
    
    Example:
        >>> scorer = BayesianRiskScorer()
        >>> scorer.build_network()
        >>> evidence = {
        ...     'geopolitical_tension': 'high',
        ...     'supplier_financial_health': 'weak',
        ...     'route_congestion': 'severe'
        ... }
        >>> risk_score = scorer.calculate_risk(evidence)
        >>> print(f"Risk Score: {risk_score['composite_score']:.2f}")
    """
    
    def __init__(self, custom_network: Optional[Dict] = None):
        """
        Initialize the Bayesian Risk Scorer
        
        Args:
            custom_network: Optional custom network structure
        """
        self.nodes: Dict[str, RiskNode] = {}
        self.risk_thresholds = {
            'low': (0, 0.3),
            'moderate': (0.3, 0.6),
            'high': (0.6, 0.8),
            'critical': (0.8, 1.0)
        }
        
        if custom_network:
            self.load_network(custom_network)
        else:
            self.build_default_network()
    
    def build_default_network(self):
        """
        Build the default Bayesian network structure for supply chain risk
        
        Network Structure:
        - Geopolitical Events (root)
        - Supplier Reliability (depends on geopolitical events)
        - Route Vulnerability (depends on geopolitical events)
        - Carbon Footprint (depends on route choice)
        - Composite Risk (depends on all factors)
        """
        
        # 1. Geopolitical Events (root node)
        geopolitical = RiskNode(
            name='geopolitical_events',
            states=['low', 'medium', 'high'],
            parents=[],
            cpt=np.array([0.5, 0.35, 0.15])  # Prior probabilities
        )
        
        # 2. Supplier Financial Health (root node)
        supplier_health = RiskNode(
            name='supplier_financial_health',
            states=['strong', 'moderate', 'weak'],
            parents=[],
            cpt=np.array([0.4, 0.45, 0.15])
        )
        
        # 3. Route Congestion (root node)
        route_congestion = RiskNode(
            name='route_congestion',
            states=['low', 'moderate', 'severe'],
            parents=[],
            cpt=np.array([0.45, 0.40, 0.15])
        )
        
        # 4. Supplier Reliability (depends on geopolitical events and financial health)
        # Simplified: binary for geopolitical (low/not_low) and health (strong/not_strong)
        supplier_reliability = RiskNode(
            name='supplier_reliability',
            states=['reliable', 'unreliable'],
            parents=['geopolitical_events', 'supplier_financial_health'],
            # CPT: [geo_low, health_strong] -> [geo_high, health_weak]
            cpt=np.array([
                [[0.9, 0.1], [0.7, 0.3]],  # geo_low
                [[0.5, 0.5], [0.2, 0.8]]   # geo_high
            ])
        )
        
        # 5. Route Vulnerability (depends on geopolitical events and congestion)
        route_vulnerability = RiskNode(
            name='route_vulnerability',
            states=['secure', 'vulnerable'],
            parents=['geopolitical_events', 'route_congestion'],
            cpt=np.array([
                [[0.85, 0.15], [0.6, 0.4]],  # geo_low
                [[0.5, 0.5], [0.2, 0.8]]     # geo_high
            ])
        )
        
        # 6. Carbon Footprint (depends on route vulnerability)
        carbon_footprint = RiskNode(
            name='carbon_footprint',
            states=['low', 'medium', 'high'],
            parents=['route_vulnerability'],
            # CPT: secure route -> lower carbon, vulnerable route -> higher carbon
            cpt=np.array([
                [0.6, 0.3, 0.1],  # secure route
                [0.2, 0.4, 0.4]   # vulnerable route
            ])
        )
        
        # 7. Composite Risk (depends on all key factors)
        composite_risk = RiskNode(
            name='composite_risk',
            states=['low', 'moderate', 'high', 'critical'],
            parents=['supplier_reliability', 'route_vulnerability', 'carbon_footprint'],
            # Simplified CPT for demonstration
            cpt=np.array([
                # supplier_reliable
                [
                    # route_secure
                    [[0.7, 0.2, 0.08, 0.02],   # carbon_low
                     [0.5, 0.3, 0.15, 0.05],   # carbon_medium
                     [0.3, 0.4, 0.2, 0.1]],    # carbon_high
                    # route_vulnerable
                    [[0.4, 0.35, 0.2, 0.05],
                     [0.2, 0.4, 0.3, 0.1],
                     [0.1, 0.3, 0.4, 0.2]]
                ],
                # supplier_unreliable
                [
                    # route_secure
                    [[0.4, 0.35, 0.2, 0.05],
                     [0.2, 0.4, 0.3, 0.1],
                     [0.1, 0.3, 0.4, 0.2]],
                    # route_vulnerable
                    [[0.2, 0.3, 0.35, 0.15],
                     [0.1, 0.2, 0.4, 0.3],
                     [0.05, 0.15, 0.35, 0.45]]
                ]
            ])
        )
        
        # Add all nodes to the network
        self.nodes = {
            'geopolitical_events': geopolitical,
            'supplier_financial_health': supplier_health,
            'route_congestion': route_congestion,
            'supplier_reliability': supplier_reliability,
            'route_vulnerability': route_vulnerability,
            'carbon_footprint': carbon_footprint,
            'composite_risk': composite_risk
        }
    
    def _discretize_evidence(self, evidence: Dict[str, Any]) -> Dict[str, str]:
        """
        Convert continuous evidence values to discrete states
        
        Args:
            evidence: Dictionary of evidence variables and values
            
        Returns:
            Dictionary with discretized states
        """
        discretized = {}
        
        for key, value in evidence.items():
            if isinstance(value, str):
                discretized[key] = value
            elif isinstance(value, (int, float)):
                # Discretize based on thresholds
                if 'score' in key or 'reliability' in key:
                    if value < 0.4:
                        discretized[key] = 'weak' if 'health' in key else 'unreliable'
                    elif value < 0.7:
                        discretized[key] = 'moderate'
                    else:
                        discretized[key] = 'strong' if 'health' in key else 'reliable'
                elif 'tension' in key or 'geopolitical' in key:
                    if value < 0.3:
                        discretized[key] = 'low'
                    elif value < 0.7:
                        discretized[key] = 'medium'
                    else:
                        discretized[key] = 'high'
                elif 'congestion' in key:
                    if value < 0.4:
                        discretized[key] = 'low'
                    elif value < 0.7:
                        discretized[key] = 'moderate'
                    else:
                        discretized[key] = 'severe'
                else:
                    # Default discretization
                    if value < 0.33:
                        discretized[key] = 'low'
                    elif value < 0.67:
                        discretized[key] = 'medium'
                    else:
                        discretized[key] = 'high'
        
        return discretized
    
    def _inference(self, target: str, evidence: Dict[str, str]) -> np.ndarray:
        """
        Perform probabilistic inference using variable elimination
        
        Args:
            target: Target variable to query
            evidence: Dictionary of observed evidence
            
        Returns:
            Probability distribution over target states
        """
        if target not in self.nodes:
            raise ValueError(f"Unknown target node: {target}")
        
        node = self.nodes[target]
        
        # If target is observed, return deterministic distribution
        if target in evidence:
            state_idx = node.states.index(evidence[target])
            probs = np.zeros(len(node.states))
            probs[state_idx] = 1.0
            return probs
        
        # If no parents, return prior
        if not node.parents:
            return node.cpt.copy()
        
        # Get parent values (simplified inference)
        parent_probs = []
        for parent in node.parents:
            if parent in evidence:
                # Parent is observed
                parent_node = self.nodes[parent]
                state_idx = parent_node.states.index(evidence[parent])
                probs = np.zeros(len(parent_node.states))
                probs[state_idx] = 1.0
                parent_probs.append(probs)
            else:
                # Recursively infer parent
                parent_probs.append(self._inference(parent, evidence))
        
        # Compute marginal for target (simplified)
        if len(node.parents) == 0:
            return node.cpt
        
        # For binary parents (simplified implementation)
        result_probs = np.zeros(len(node.states))
        
        if len(node.parents) == 1:
            parent_dist = parent_probs[0]
            for p_idx in range(len(parent_dist)):
                result_probs += parent_dist[p_idx] * node.cpt[p_idx]
        
        elif len(node.parents) == 2:
            parent1_dist = parent_probs[0]
            parent2_dist = parent_probs[1]
            
            # Map states to binary indices (simplified)
            for p1_idx in range(min(2, len(parent1_dist))):
                for p2_idx in range(min(2, len(parent2_dist))):
                    prob = parent1_dist[p1_idx] * parent2_dist[p2_idx]
                    p1_bin = 0 if p1_idx == 0 else 1
                    p2_bin = 0 if p2_idx == 0 else 1
                    result_probs += prob * node.cpt[p1_bin, p2_bin]
        
        elif len(node.parents) == 3:
            parent1_dist = parent_probs[0]
            parent2_dist = parent_probs[1]
            parent3_dist = parent_probs[2]
            
            for p1_idx in range(min(2, len(parent1_dist))):
                for p2_idx in range(min(2, len(parent2_dist))):
                    for p3_idx in range(min(3, len(parent3_dist))):
                        prob = (parent1_dist[p1_idx] * 
                               parent2_dist[p2_idx] * 
                               parent3_dist[p3_idx])
                        p1_bin = 0 if p1_idx == 0 else 1
                        p2_bin = 0 if p2_idx == 0 else 1
                        result_probs += prob * node.cpt[p1_bin, p2_bin, p3_idx]
        
        # Normalize
        total = np.sum(result_probs)
        if total > 0:
            result_probs /= total
        
        return result_probs
    
    def calculate_risk(self, evidence: Dict[str, Any],
                      return_detailed: bool = True) -> Dict[str, Any]:
        """
        Calculate composite risk score based on evidence
        
        Args:
            evidence: Dictionary of observed variables and their values
            return_detailed: Whether to return detailed breakdown
            
        Returns:
            Dictionary containing:
                - composite_score: Overall risk score [0-1]
                - risk_level: Categorical risk level
                - confidence: Confidence in the assessment
                - factor_contributions: Individual factor risk scores
                - probabilities: Probability distribution over risk states
        """
        # Discretize evidence
        disc_evidence = self._discretize_evidence(evidence)
        
        # Infer composite risk
        risk_probs = self._inference('composite_risk', disc_evidence)
        
        # Calculate weighted risk score
        risk_weights = {'low': 0.1, 'moderate': 0.4, 'high': 0.7, 'critical': 0.95}
        composite_score = sum(
            risk_probs[i] * risk_weights[state]
            for i, state in enumerate(self.nodes['composite_risk'].states)
        )
        
        # Determine risk level
        risk_level = 'low'
        for level, (low, high) in self.risk_thresholds.items():
            if low <= composite_score < high:
                risk_level = level
                break
        
        # Calculate confidence (entropy-based)
        entropy = -sum(p * np.log(p + 1e-10) for p in risk_probs if p > 0)
        max_entropy = np.log(len(risk_probs))
        confidence = 1.0 - (entropy / max_entropy)
        
        result = {
            'composite_score': float(composite_score),
            'risk_level': risk_level,
            'confidence': float(confidence),
            'probabilities': {
                state: float(prob)
                for state, prob in zip(self.nodes['composite_risk'].states, risk_probs)
            }
        }
        
        if return_detailed:
            # Calculate individual factor contributions
            factor_contributions = {}
            
            for factor in ['supplier_reliability', 'route_vulnerability', 'carbon_footprint']:
                if factor in self.nodes:
                    factor_probs = self._inference(factor, disc_evidence)
                    
                    # Calculate risk score based on factor states
                    if factor == 'supplier_reliability':
                        # unreliable is higher risk
                        factor_score = factor_probs[1] if len(factor_probs) > 1 else 0.0
                    elif factor == 'route_vulnerability':
                        # vulnerable is higher risk
                        factor_score = factor_probs[1] if len(factor_probs) > 1 else 0.0
                    elif factor == 'carbon_footprint':
                        # high carbon is higher risk
                        weights = [0.1, 0.5, 0.9]
                        factor_score = sum(p * w for p, w in zip(factor_probs, weights))
                    else:
                        factor_score = 0.5
                    
                    factor_contributions[factor] = {
                        'score': float(factor_score),
                        'probabilities': {
                            state: float(prob)
                            for state, prob in zip(self.nodes[factor].states, factor_probs)
                        }
                    }
            
            result['factor_contributions'] = factor_contributions
            
            # Add recommendations
            result['recommendations'] = self._generate_recommendations(
                disc_evidence, factor_contributions, risk_level
            )
        
        return result
    
    def _generate_recommendations(self, evidence: Dict[str, str],
                                 contributions: Dict[str, Dict],
                                 risk_level: str) -> List[str]:
        """Generate actionable recommendations based on risk analysis"""
        recommendations = []
        
        if risk_level in ['high', 'critical']:
            recommendations.append("URGENT: Immediate action required to mitigate supply chain risks")
        
        # Check supplier reliability
        if 'supplier_reliability' in contributions:
            score = contributions['supplier_reliability']['score']
            if score > 0.6:
                recommendations.append(
                    "Consider diversifying supplier base or engaging backup suppliers"
                )
                recommendations.append(
                    "Increase monitoring frequency for current suppliers"
                )
        
        # Check route vulnerability
        if 'route_vulnerability' in contributions:
            score = contributions['route_vulnerability']['score']
            if score > 0.6:
                recommendations.append(
                    "Evaluate alternative shipping routes or transportation modes"
                )
                recommendations.append(
                    "Increase safety stock levels to buffer against route disruptions"
                )
        
        # Check carbon footprint
        if 'carbon_footprint' in contributions:
            score = contributions['carbon_footprint']['score']
            if score > 0.6:
                recommendations.append(
                    "Assess lower-carbon transportation alternatives"
                )
                recommendations.append(
                    "Consider carbon offset programs or sustainability initiatives"
                )
        
        # Geopolitical considerations
        if evidence.get('geopolitical_events') in ['medium', 'high']:
            recommendations.append(
                "Monitor geopolitical developments closely and prepare contingency plans"
            )
        
        if not recommendations:
            recommendations.append("Continue standard monitoring procedures")
        
        return recommendations
    
    def batch_calculate_risk(self, evidence_batch: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate risk scores for multiple suppliers/routes simultaneously
        
        Args:
            evidence_batch: DataFrame with evidence variables as columns
            
        Returns:
            DataFrame with risk scores and levels
        """
        results = []
        
        for idx, row in evidence_batch.iterrows():
            evidence = row.to_dict()
            risk_result = self.calculate_risk(evidence, return_detailed=False)
            results.append({
                'index': idx,
                'composite_score': risk_result['composite_score'],
                'risk_level': risk_result['risk_level'],
                'confidence': risk_result['confidence']
            })
        
        return pd.DataFrame(results)
    
    def sensitivity_analysis(self, base_evidence: Dict[str, Any],
                           variable: str,
                           values: List[Any]) -> pd.DataFrame:
        """
        Perform sensitivity analysis by varying a single variable
        
        Args:
            base_evidence: Base evidence dictionary
            variable: Variable to vary
            values: List of values to test
            
        Returns:
            DataFrame with sensitivity results
        """
        results = []
        
        for value in values:
            test_evidence = base_evidence.copy()
            test_evidence[variable] = value
            risk = self.calculate_risk(test_evidence, return_detailed=False)
            results.append({
                variable: value,
                'composite_score': risk['composite_score'],
                'risk_level': risk['risk_level'],
                'confidence': risk['confidence']
            })
        
        return pd.DataFrame(results)
    
    def export_network(self, filepath: str):
        """Export network structure to JSON"""
        network_data = {
            'nodes': {
                name: {
                    'states': node.states,
                    'parents': node.parents,
                    'cpt': node.cpt.tolist()
                }
                for name, node in self.nodes.items()
            },
            'thresholds': self.risk_thresholds
        }
        
        with open(filepath, 'w') as f:
            json.dump(network_data, f, indent=2)
    
    def load_network(self, network_data: Dict):
        """Load network structure from dictionary"""
        self.nodes = {}
        
        for name, data in network_data.get('nodes', {}).items():
            self.nodes[name] = RiskNode(
                name=name,
                states=data['states'],
                parents=data['parents'],
                cpt=np.array(data['cpt'])
            )
        
        if 'thresholds' in network_data:
            self.risk_thresholds = network_data['thresholds']
    
    def visualize_network(self) -> str:
        """
        Generate a text-based visualization of the network structure
        
        Returns:
            String representation of the network
        """
        lines = ["Bayesian Network Structure:", "=" * 50]
        
        # Group nodes by level (root, intermediate, leaf)
        root_nodes = [n for n, node in self.nodes.items() if not node.parents]
        intermediate_nodes = [
            n for n, node in self.nodes.items()
            if node.parents and n != 'composite_risk'
        ]
        leaf_nodes = ['composite_risk'] if 'composite_risk' in self.nodes else []
        
        lines.append("\nRoot Nodes (Prior Probabilities):")
        for node_name in root_nodes:
            node = self.nodes[node_name]
            lines.append(f"  • {node_name}: {node.states}")
        
        lines.append("\nIntermediate Nodes:")
        for node_name in intermediate_nodes:
            node = self.nodes[node_name]
            lines.append(f"  • {node_name}: {node.states}")
            lines.append(f"    Parents: {', '.join(node.parents)}")
        
        lines.append("\nLeaf Nodes (Target):")
        for node_name in leaf_nodes:
            node = self.nodes[node_name]
            lines.append(f"  • {node_name}: {node.states}")
            lines.append(f"    Parents: {', '.join(node.parents)}")
        
        return "\n".join(lines)

"""
Multi-Input Neural Network for Stockout Probability Prediction
Correlates shipping delays, raw material availability, and supplier performance
to predict stockout probability across 1,000+ product lines.
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import json
from typing import Dict, List, Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class StockoutPredictor:
    """
    Multi-input neural network to predict stockout probability.
    
    Integrates three input streams:
    1. Shipping delay metrics (port congestion, transit times, carrier performance)
    2. Raw material availability (supplier status, inventory levels, lead times)
    3. Supplier performance (quality scores, reliability, delivery history)
    """
    
    def __init__(
        self,
        shipping_layers: List[int] = [64, 32],
        material_layers: List[int] = [64, 32],
        supplier_layers: List[int] = [64, 32],
        combined_layers: List[int] = [128, 64, 32],
        dropout_rate: float = 0.3,
        learning_rate: float = 0.001
    ):
        """
        Initialize the stockout predictor.
        
        Args:
            shipping_layers: Hidden layer sizes for shipping delay branch
            material_layers: Hidden layer sizes for material availability branch
            supplier_layers: Hidden layer sizes for supplier performance branch
            combined_layers: Hidden layer sizes after combining all branches
            dropout_rate: Dropout rate for regularization
            learning_rate: Learning rate for optimizer
        """
        self.shipping_layers = shipping_layers
        self.material_layers = material_layers
        self.supplier_layers = supplier_layers
        self.combined_layers = combined_layers
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        
        self.model = None
        self.scaler_shipping = StandardScaler()
        self.scaler_material = StandardScaler()
        self.scaler_supplier = StandardScaler()
        self.product_encoder = LabelEncoder()
        
        self.shipping_features = None
        self.material_features = None
        self.supplier_features = None
        self.is_fitted = False
        self.history = None
        
    def _build_branch(
        self,
        input_shape: int,
        layer_sizes: List[int],
        name: str
    ) -> Tuple[layers.Input, layers.Layer]:
        """Build a processing branch for one input stream."""
        inputs = layers.Input(shape=(input_shape,), name=f'{name}_input')
        
        x = inputs
        for i, units in enumerate(layer_sizes):
            x = layers.Dense(units, activation='relu', name=f'{name}_dense_{i}')(x)
            x = layers.BatchNormalization(name=f'{name}_bn_{i}')(x)
            x = layers.Dropout(self.dropout_rate, name=f'{name}_dropout_{i}')(x)
        
        return inputs, x
    
    def _build_model(
        self,
        n_shipping_features: int,
        n_material_features: int,
        n_supplier_features: int
    ) -> Model:
        """Build the multi-input neural network architecture."""
        
        # Build three separate branches
        shipping_input, shipping_branch = self._build_branch(
            n_shipping_features, self.shipping_layers, 'shipping'
        )
        
        material_input, material_branch = self._build_branch(
            n_material_features, self.material_layers, 'material'
        )
        
        supplier_input, supplier_branch = self._build_branch(
            n_supplier_features, self.supplier_layers, 'supplier'
        )
        
        # Concatenate all branches
        combined = layers.Concatenate(name='combine')([
            shipping_branch,
            material_branch,
            supplier_branch
        ])
        
        # Combined processing layers
        x = combined
        for i, units in enumerate(self.combined_layers):
            x = layers.Dense(units, activation='relu', name=f'combined_dense_{i}')(x)
            x = layers.BatchNormalization(name=f'combined_bn_{i}')(x)
            x = layers.Dropout(self.dropout_rate, name=f'combined_dropout_{i}')(x)
        
        # Output layer: stockout probability
        output = layers.Dense(1, activation='sigmoid', name='stockout_probability')(x)
        
        # Create model
        model = Model(
            inputs=[shipping_input, material_input, supplier_input],
            outputs=output,
            name='StockoutPredictor'
        )
        
        # Compile
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='binary_crossentropy',
            metrics=[
                'accuracy',
                keras.metrics.AUC(name='auc'),
                keras.metrics.Precision(name='precision'),
                keras.metrics.Recall(name='recall')
            ]
        )
        
        return model
    
    def fit(
        self,
        df: pd.DataFrame,
        shipping_cols: List[str],
        material_cols: List[str],
        supplier_cols: List[str],
        target_col: str = 'stockout',
        product_id_col: Optional[str] = None,
        epochs: int = 50,
        batch_size: int = 64,
        validation_split: float = 0.2,
        class_weight: Optional[Dict] = None,
        verbose: int = 1
    ) -> Dict:
        """
        Train the multi-input stockout predictor.
        
        Args:
            df: DataFrame with all input data
            shipping_cols: Column names for shipping delay features
            material_cols: Column names for material availability features
            supplier_cols: Column names for supplier performance features
            target_col: Column name for stockout binary target
            product_id_col: Optional product ID for tracking
            epochs: Number of training epochs
            batch_size: Batch size for training
            validation_split: Validation data proportion
            class_weight: Optional class weights for imbalanced data
            verbose: Verbosity level
            
        Returns:
            Training history and metrics
        """
        logger.info("Preparing multi-input data...")
        
        # Store feature names
        self.shipping_features = shipping_cols
        self.material_features = material_cols
        self.supplier_features = supplier_cols
        
        # Prepare input data
        X_shipping = df[shipping_cols].values
        X_material = df[material_cols].values
        X_supplier = df[supplier_cols].values
        y = df[target_col].values
        
        # Scale each input stream
        X_shipping_scaled = self.scaler_shipping.fit_transform(X_shipping)
        X_material_scaled = self.scaler_material.fit_transform(X_material)
        X_supplier_scaled = self.scaler_supplier.fit_transform(X_supplier)
        
        # Handle class imbalance if not provided
        if class_weight is None:
            n_samples = len(y)
            n_stockouts = np.sum(y == 1)
            n_normal = n_samples - n_stockouts
            class_weight = {
                0: 1.0,
                1: n_normal / n_stockouts if n_stockouts > 0 else 1.0
            }
            logger.info(f"Auto-computed class weights: {class_weight}")
        
        logger.info(f"Training samples: {len(y)}")
        logger.info(f"Stockout rate: {np.mean(y):.2%}")
        logger.info(f"Shipping features: {len(shipping_cols)}")
        logger.info(f"Material features: {len(material_cols)}")
        logger.info(f"Supplier features: {len(supplier_cols)}")
        
        # Build model
        self.model = self._build_model(
            n_shipping_features=len(shipping_cols),
            n_material_features=len(material_cols),
            n_supplier_features=len(supplier_cols)
        )
        
        logger.info(f"Model architecture:\n{self.model.summary()}")
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=7,
                min_lr=1e-6
            )
        ]
        
        # Train
        logger.info("Training multi-input model...")
        self.history = self.model.fit(
            [X_shipping_scaled, X_material_scaled, X_supplier_scaled],
            y,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            class_weight=class_weight,
            callbacks=callbacks,
            verbose=verbose
        )
        
        self.is_fitted = True
        
        # Evaluate on full dataset
        y_pred_proba = self.model.predict(
            [X_shipping_scaled, X_material_scaled, X_supplier_scaled],
            verbose=0
        ).flatten()
        
        y_pred = (y_pred_proba > 0.5).astype(int)
        
        # Calculate metrics
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score,
            f1_score, roc_auc_score, confusion_matrix
        )
        
        accuracy = accuracy_score(y, y_pred)
        precision = precision_score(y, y_pred, zero_division=0)
        recall = recall_score(y, y_pred, zero_division=0)
        f1 = f1_score(y, y_pred, zero_division=0)
        auc = roc_auc_score(y, y_pred_proba)
        cm = confusion_matrix(y, y_pred)
        
        results = {
            'final_train_loss': float(self.history.history['loss'][-1]),
            'final_val_loss': float(self.history.history['val_loss'][-1]),
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'auc': float(auc),
            'confusion_matrix': cm.tolist(),
            'n_samples': len(y),
            'stockout_rate': float(np.mean(y))
        }
        
        logger.info(f"Training complete:")
        logger.info(f"  Accuracy: {accuracy:.4f}")
        logger.info(f"  Precision: {precision:.4f}")
        logger.info(f"  Recall: {recall:.4f}")
        logger.info(f"  F1-Score: {f1:.4f}")
        logger.info(f"  AUC: {auc:.4f}")
        
        return results
    
    def predict(
        self,
        df: pd.DataFrame,
        return_probabilities: bool = True,
        threshold: float = 0.5
    ) -> Dict:
        """
        Predict stockout probability for products.
        
        Args:
            df: DataFrame with input features
            return_probabilities: Whether to return probability scores
            threshold: Classification threshold
            
        Returns:
            Dictionary with predictions and risk assessments
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        # Prepare inputs
        X_shipping = self.scaler_shipping.transform(df[self.shipping_features].values)
        X_material = self.scaler_material.transform(df[self.material_features].values)
        X_supplier = self.scaler_supplier.transform(df[self.supplier_features].values)
        
        # Predict
        probabilities = self.model.predict(
            [X_shipping, X_material, X_supplier],
            verbose=0
        ).flatten()
        
        predictions = (probabilities >= threshold).astype(int)
        
        # Risk categorization
        risk_levels = []
        for prob in probabilities:
            if prob >= 0.8:
                risk_levels.append('CRITICAL')
            elif prob >= 0.6:
                risk_levels.append('HIGH')
            elif prob >= 0.4:
                risk_levels.append('MODERATE')
            elif prob >= 0.2:
                risk_levels.append('LOW')
            else:
                risk_levels.append('MINIMAL')
        
        results = {
            'predictions': predictions.tolist(),
            'n_predicted_stockouts': int(np.sum(predictions)),
            'stockout_rate': float(np.mean(predictions)),
            'risk_levels': risk_levels
        }
        
        if return_probabilities:
            results['probabilities'] = probabilities.tolist()
            results['mean_probability'] = float(np.mean(probabilities))
            results['max_probability'] = float(np.max(probabilities))
            
            # Identify high-risk products
            high_risk_indices = np.where(probabilities >= 0.6)[0]
            results['high_risk_products'] = {
                'indices': high_risk_indices.tolist(),
                'count': len(high_risk_indices),
                'probabilities': probabilities[high_risk_indices].tolist()
            }
        
        return results
    
    def predict_by_product_line(
        self,
        df: pd.DataFrame,
        product_id_col: str,
        top_n: int = 20
    ) -> pd.DataFrame:
        """
        Predict stockout risk aggregated by product line.
        
        Args:
            df: DataFrame with product data
            product_id_col: Column name for product IDs
            top_n: Number of top risky products to return
            
        Returns:
            DataFrame with product-level risk scores
        """
        predictions = self.predict(df, return_probabilities=True)
        
        product_risk_df = pd.DataFrame({
            'product_id': df[product_id_col],
            'stockout_probability': predictions['probabilities'],
            'predicted_stockout': predictions['predictions'],
            'risk_level': predictions['risk_levels']
        })
        
        # Sort by risk
        product_risk_df = product_risk_df.sort_values(
            'stockout_probability',
            ascending=False
        ).head(top_n)
        
        return product_risk_df
    
    def get_feature_importance(
        self,
        df: pd.DataFrame,
        n_samples: int = 500
    ) -> pd.DataFrame:
        """
        Calculate feature importance using permutation method.
        
        Args:
            df: DataFrame with input data
            n_samples: Number of samples for importance estimation
            
        Returns:
            DataFrame with feature importance by input stream
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before feature importance calculation")
        
        # Sample data
        if len(df) > n_samples:
            df_sample = df.sample(n=n_samples, random_state=42)
        else:
            df_sample = df
        
        # Prepare scaled inputs
        X_shipping = self.scaler_shipping.transform(
            df_sample[self.shipping_features].values
        )
        X_material = self.scaler_material.transform(
            df_sample[self.material_features].values
        )
        X_supplier = self.scaler_supplier.transform(
            df_sample[self.supplier_features].values
        )
        
        # Baseline predictions
        baseline_pred = self.model.predict(
            [X_shipping, X_material, X_supplier],
            verbose=0
        ).flatten()
        
        importance_results = []
        
        # Test shipping features
        logger.info("Computing importance for shipping features...")
        for i, feature in enumerate(self.shipping_features):
            X_shipping_perm = X_shipping.copy()
            X_shipping_perm[:, i] = np.random.permutation(X_shipping_perm[:, i])
            
            perm_pred = self.model.predict(
                [X_shipping_perm, X_material, X_supplier],
                verbose=0
            ).flatten()
            
            importance = np.mean(np.abs(baseline_pred - perm_pred))
            importance_results.append({
                'feature': feature,
                'stream': 'shipping',
                'importance': importance
            })
        
        # Test material features
        logger.info("Computing importance for material features...")
        for i, feature in enumerate(self.material_features):
            X_material_perm = X_material.copy()
            X_material_perm[:, i] = np.random.permutation(X_material_perm[:, i])
            
            perm_pred = self.model.predict(
                [X_shipping, X_material_perm, X_supplier],
                verbose=0
            ).flatten()
            
            importance = np.mean(np.abs(baseline_pred - perm_pred))
            importance_results.append({
                'feature': feature,
                'stream': 'material',
                'importance': importance
            })
        
        # Test supplier features
        logger.info("Computing importance for supplier features...")
        for i, feature in enumerate(self.supplier_features):
            X_supplier_perm = X_supplier.copy()
            X_supplier_perm[:, i] = np.random.permutation(X_supplier_perm[:, i])
            
            perm_pred = self.model.predict(
                [X_shipping, X_material, X_supplier_perm],
                verbose=0
            ).flatten()
            
            importance = np.mean(np.abs(baseline_pred - perm_pred))
            importance_results.append({
                'feature': feature,
                'stream': 'supplier',
                'importance': importance
            })
        
        importance_df = pd.DataFrame(importance_results).sort_values(
            'importance',
            ascending=False
        )
        
        return importance_df
    
    def save(self, filepath: str):
        """Save model and scalers."""
        import os
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save model
        self.model.save(f"{filepath}_model.keras")
        
        # Save scalers
        joblib.dump(self.scaler_shipping, f"{filepath}_scaler_shipping.pkl")
        joblib.dump(self.scaler_material, f"{filepath}_scaler_material.pkl")
        joblib.dump(self.scaler_supplier, f"{filepath}_scaler_supplier.pkl")
        
        # Save config
        config = {
            'shipping_layers': self.shipping_layers,
            'material_layers': self.material_layers,
            'supplier_layers': self.supplier_layers,
            'combined_layers': self.combined_layers,
            'dropout_rate': self.dropout_rate,
            'learning_rate': self.learning_rate,
            'shipping_features': self.shipping_features,
            'material_features': self.material_features,
            'supplier_features': self.supplier_features,
            'is_fitted': self.is_fitted
        }
        
        with open(f"{filepath}_config.json", 'w') as f:
            json.dump(config, f, indent=2)
        
        logger.info(f"Model saved to {filepath}")
    
    @classmethod
    def load(cls, filepath: str):
        """Load model and scalers."""
        # Load config
        with open(f"{filepath}_config.json", 'r') as f:
            config = json.load(f)
        
        # Create instance
        instance = cls(
            shipping_layers=config['shipping_layers'],
            material_layers=config['material_layers'],
            supplier_layers=config['supplier_layers'],
            combined_layers=config['combined_layers'],
            dropout_rate=config['dropout_rate'],
            learning_rate=config['learning_rate']
        )
        
        # Load model and scalers
        instance.model = keras.models.load_model(f"{filepath}_model.keras")
        instance.scaler_shipping = joblib.load(f"{filepath}_scaler_shipping.pkl")
        instance.scaler_material = joblib.load(f"{filepath}_scaler_material.pkl")
        instance.scaler_supplier = joblib.load(f"{filepath}_scaler_supplier.pkl")
        instance.shipping_features = config['shipping_features']
        instance.material_features = config['material_features']
        instance.supplier_features = config['supplier_features']
        instance.is_fitted = config['is_fitted']
        
        logger.info(f"Model loaded from {filepath}")
        
        return instance

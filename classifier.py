"""
Classifier: XGBoost-based classification with calibration.

Provides:
- Training with cross-validation
- Probability calibration
- Prediction interface
- Feature importance analysis
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class ClassificationResult:
    """Result from classifier."""
    probability: float  # P(consistent)
    label: int         # 1=consistent, 0=contradict
    confidence: float  # How confident is the prediction


class ConsistencyClassifier:
    """
    XGBoost classifier for backstory consistency detection.
    
    Features:
    - Probability calibration
    - Cross-validation
    - Feature importance
    """
    
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 3,
        learning_rate: float = 0.1,
        calibrate: bool = True,
    ):
        """
        Args:
            n_estimators: Number of boosting rounds
            max_depth: Maximum tree depth
            learning_rate: Boosting learning rate
            calibrate: Whether to apply probability calibration
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.do_calibrate = calibrate
        
        self.model = None
        self.calibrator = None
        self.feature_names: Optional[List[str]] = None
    
    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
        cv_folds: int = 5,
    ) -> Dict[str, float]:
        """
        Train SVM classifier with cross-validation.
        
        Note: XGBoost and RandomForest were tested as ablations (see REPORT.md)
        but SVM (RBF) is used for the final submission due to consistent performance.
        
        Args:
            X: Feature matrix [N, F]
            y: Labels [N]
            feature_names: Optional list of feature names
            cv_folds: Number of CV folds
            
        Returns:
            Dict with training metrics
        """
        try:
            from sklearn.model_selection import cross_val_score, StratifiedKFold
            from sklearn.calibration import CalibratedClassifierCV
            from sklearn.svm import SVC
            from sklearn.preprocessing import StandardScaler
        except ImportError:
            print("Warning: sklearn not available, using fallback")
            return self._train_fallback(X, y)
        
        self.feature_names = feature_names
        
        # Setup CV strategy
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        print(f"  Validation Strategy: {cv_folds}-fold CV")
        
        # Scale features for SVM
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Use SVM (RBF) - chosen after ablation study
        # Ablations showed: XGBoost ~56-61%, RandomForest ~61-69%, SVM ~60-65%
        # SVM selected for lower variance and interpretability
        self.model = SVC(kernel='rbf', C=1.0, probability=True, random_state=42)
        
        # Cross-validation
        scores = cross_val_score(self.model, X_scaled, y, cv=cv, scoring='accuracy')
        mean_score, std_score = np.mean(scores), np.std(scores)
        print(f"\n  SVM (RBF): {mean_score:.3f} ± {std_score:.3f}")
        
        # Train final model
        self.model.fit(X_scaled, y)
        self._scaler = scaler
        
        # Calibration for probability estimates
        if self.do_calibrate and len(X) >= 50:
            self.calibrator = CalibratedClassifierCV(self.model, method='sigmoid', cv=3)
            try:
                self.calibrator.fit(X_scaled, y)
            except Exception as e:
                print(f"Calibration failed: {e}")
                self.calibrator = None
        
        return {
            'cv_accuracy_mean': mean_score,
            'cv_accuracy_std': std_score,
            'train_accuracy': self.model.score(X_scaled, y),
            'best_classifier': 'SVM',
        }
    
    def _train_fallback(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Fallback training using simple logistic regression."""
        from sklearn.linear_model import LogisticRegression
        
        self.model = LogisticRegression(max_iter=1000, random_state=42)
        self.model.fit(X, y)
        
        return {
            'train_accuracy': self.model.score(X, y),
        }
    
    def predict(self, X: np.ndarray) -> List[ClassificationResult]:
        """
        Predict consistency for feature vectors.
        
        Args:
            X: Feature matrix [N, F]
            
        Returns:
            List of ClassificationResult
        """
        if self.model is None:
            raise RuntimeError("Model not trained")
        
        # Apply scaler if SVM was used (scaler was saved)
        X_use = X
        if self._scaler is not None:
            X_use = self._scaler.transform(X)
        
        # Get predictions - use predict() directly, not predict_proba()
        # because SVM's Platt scaling can disagree with the decision function
        if self.calibrator is not None:
            labels = self.calibrator.predict(X_use)
            probs = self.calibrator.predict_proba(X_use)[:, 1]
        else:
            labels = self.model.predict(X_use)
            probs = self.model.predict_proba(X_use)[:, 1]
        
        results = []
        for label, prob in zip(labels, probs):
            confidence = abs(prob - 0.5) * 2  # 0 at 0.5, 1 at 0 or 1
            results.append(ClassificationResult(
                probability=prob,
                label=int(label),
                confidence=confidence,
            ))
        
        return results
    
    def predict_single(self, features: np.ndarray) -> ClassificationResult:
        """Predict for a single example."""
        results = self.predict(features.reshape(1, -1))
        return results[0]
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get feature importances.
        
        Returns:
            Dict mapping feature names to importance scores
        """
        if self.model is None:
            return {}
        
        # Check if model has feature_importances_ (XGBoost, RF do, SVM doesn't)
        if not hasattr(self.model, 'feature_importances_'):
            return {}
        
        importances = self.model.feature_importances_
        
        if self.feature_names:
            return dict(zip(self.feature_names, importances))
        else:
            return {f'feature_{i}': imp for i, imp in enumerate(importances)}
    
    def save(self, path: str):
        """Save model to file."""
        import pickle
        with open(path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'calibrator': self.calibrator,
                'feature_names': self.feature_names,
                'scaler': getattr(self, '_scaler', None),
            }, f)
    
    def load(self, path: str):
        """Load model from file."""
        import pickle
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.model = data['model']
        self.calibrator = data['calibrator']
        self.feature_names = data['feature_names']
        self._scaler = data.get('scaler', None)


def evaluate_classifier(
    classifier: ConsistencyClassifier,
    X: np.ndarray,
    y: np.ndarray,
) -> Dict[str, float]:
    """
    Evaluate classifier on test data.
    
    Args:
        classifier: Trained classifier
        X: Feature matrix
        y: True labels
        
    Returns:
        Dict with evaluation metrics
    """
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    results = classifier.predict(X)
    predictions = [r.label for r in results]
    probabilities = [r.probability for r in results]
    
    return {
        'accuracy': accuracy_score(y, predictions),
        'precision': precision_score(y, predictions, zero_division=0),
        'recall': recall_score(y, predictions, zero_division=0),
        'f1': f1_score(y, predictions, zero_division=0),
    }

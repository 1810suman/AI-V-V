"""
================================================================================
DRDO TRAINING PROCESS VALIDATION MODULE - V&V COMPLIANT
================================================================================
Purpose: Validate model training effectiveness per DRDO AI V&V Guidelines

DRDO References (VERIFIED against source document):
- Chapter 3, Table 1: Criticality Levels Assessment (CL1-CL5)
- Chapter 3, Table 2: Criticality of AI Module (AICL_H/M/L)
- Chapter 3, Table 3: Suggested V&V Levels (AIVV_N/E/C)
- Chapter 3, Table 4: Rigor of V&V (AIVV_N/E/C descriptions)
- Chapter 3, Table 16: Training Process Verification and Validation
  - Activity 1: Cross-Validation (k-fold for model stability)
  - Activity 2: Scenario coverage and edge cases (stratified tests)
  - Activity 3: Loss curves and convergence analysis
  - Activity 4: Hyperparameter validation and documentation
  - Activity 5: Generalization (train vs test performance gap)
- Chapter 4, Table 11: Requirements Verification (Traceability)
- Appendix F: V&V and Anomaly Report Format

SCOPE NOTE:
This module performs TRAINING-TIME validation of a model, requiring access
to training data, training history, and hyperparameter configurations.

DRDO Table 16 (Training Process V&V) - implemented:
- Activity 1: k-fold Cross-Validation for model stability
- Activity 2: Scenario coverage and edge cases (requires scenario metadata)
- Activity 3: Loss curves and convergence analysis
- Activity 4: Hyperparameter validation and documentation
- Activity 5: Generalization (train vs test performance gap)

Note on Activity 6 (Human operator training modules):
This activity is about SOP/HFI documentation for human operators, not
model training effectiveness. It is NOT implemented in this module as it
falls outside the scope of training effectiveness validation.

DATA SOURCE EVALUATION:
This module supports evaluation on:
- Real datasets: User-provided data (data_is_real flag - trust-based)
- Mixed datasets: Combination of real and synthetic data sources
- Per-source performance tracking via data_source_labels (trust-based)

CALIBRATION NOTE:
The thresholds used for CV stability, convergence detection, and overfitting
are author-defined calibration choices, NOT DRDO-specified. They are designed
to provide reasonable discrimination but should be reviewed per policy.

DATA PROVENANCE:
The `data_is_real` flag and `data_source_labels` are trust-based declarations.
This module does not independently verify data provenance.

Usage:
    validator = TrainingValidator(
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        training_history=history,
        hyperparameters=hyperparameters,
        data_source_labels=['real', 'synthetic'],  # Per-sample source tracking
        system_criticality="CL2",
        ai_module_criticality="AICL_H"
    )
    results, anomalies, verdict = validator.run_full_validation()
================================================================================
"""

import numpy as np
import pandas as pd
import time
import warnings
import json
import logging
import traceback
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional, Union, Callable
from dataclasses import dataclass, field
from enum import Enum

from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report, roc_auc_score,
    mean_squared_error, mean_absolute_error, r2_score
)
from sklearn.model_selection import cross_val_score, KFold, StratifiedKFold
from sklearn.base import clone
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt
import seaborn as sns

# Set up logging for exception tracking
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

warnings.filterwarnings('ignore')

__all__ = ['TrainingValidator', 'CriticalityMapper', 'TrainingReport']


# ============================================================================
# DRDO CRITICALITY MAPPING (Table 1, 2, 3)
# ============================================================================

class CriticalityMapper:
    """Map system criticality and AI module criticality to V&V rigor level per DRDO Table 3"""
    
    # Table 1: Criticality Levels Assessment
    CRITICALITY_LEVELS = {
        'CL1': {
            'name': 'Unacceptable',
            'description': 'Failure can result in death, permanent total disability, irreversible significant environmental impact, monetary loss of very high value or highest impact on security.'
        },
        'CL2': {
            'name': 'High Risk',
            'description': 'Failure can result in mission/operation failure, permanent partial disability, reversible significant environmental impact, monetary loss of high value or significant impact on security.'
        },
        'CL3': {
            'name': 'Limited Risk',
            'description': 'Failure can result in reduced mission effectiveness, injury or occupational illness, significant user discomfort, reversible moderate environmental impact, monetary loss of moderate value or moderate impact on security.'
        },
        'CL4': {
            'name': 'Minimal Risk',
            'description': 'Failure can result in user discomfort, monetary loss of low value or negligible impact on security.'
        },
        'CL5': {
            'name': 'No Risk',
            'description': 'Failure can result in no user discomfort, no monetary loss and no impact on security.'
        }
    }
    
    # Table 2: Criticality of AI Module
    AI_MODULE_CRITICALITY = {
        'AICL_H': {
            'name': 'High',
            'description': 'The AI module is in the critical/direct path affecting the outcome. Its functioning majorly affects the mission outcome.'
        },
        'AICL_M': {
            'name': 'Medium',
            'description': 'The AI module might or might not be in the direct path affecting the outcome. However, it does not have major effect on the outcome.'
        },
        'AICL_L': {
            'name': 'Low',
            'description': 'The AI module does not affect the mission output. Its presence might only be contributing to better user experience.'
        }
    }
    
    # Table 3: Suggested V&V Levels
    # NOTE: CL5/AICL_H = AIVV_E is reproduced from the source document.
    # This cell has NOT been independently verified against the original table image.
    VV_MATRIX = {
        'CL1': {'AICL_H': 'AIVV_C', 'AICL_M': 'AIVV_C', 'AICL_L': 'AIVV_C'},
        'CL2': {'AICL_H': 'AIVV_C', 'AICL_M': 'AIVV_E', 'AICL_L': 'AIVV_E'},
        'CL3': {'AICL_H': 'AIVV_E', 'AICL_M': 'AIVV_E', 'AICL_L': 'AIVV_N'},
        'CL4': {'AICL_H': 'AIVV_E', 'AICL_M': 'AIVV_N', 'AICL_L': 'AIVV_N'},
        'CL5': {'AICL_H': 'AIVV_E', 'AICL_M': 'AIVV_N', 'AICL_L': 'AIVV_N'}  # UNVERIFIED
    }
    
    UNVERIFIED_CELLS = {
        ('CL5', 'AICL_H'): 'CL5/AICL_H = AIVV_E - Not independently verified against source image'
    }
    _warned_cells = set()
    
    # Table 4: Rigor of V&V
    VV_RIGOR = {
        'AIVV_N': {
            'name': 'Normal',
            'description': 'All-important V&V and test cases verified with real data. Focus on functionality, performance, and usability.',
            'real_data_required': True,
            'synthetic_allowed': True
        },
        'AIVV_E': {
            'name': 'Extensive',
            'description': 'Exhaustive V&V including robustness, fairness, bias detection, and adversarial testing.',
            'real_data_required': True,
            'synthetic_allowed': True
        },
        'AIVV_C': {
            'name': 'Complete',
            'description': 'Extensive V&V plus explainability, regulatory compliance, security, reliability under various conditions, and fail-safe mechanisms.',
            'real_data_required': True,
            'synthetic_allowed': False,
            'synthetic_sparingly': True
        }
    }
    
    @classmethod
    def get_vv_level(cls, system_criticality: str, ai_module_criticality: str) -> str:
        """Get V&V rigor level from Table 3 matrix"""
        system_criticality = system_criticality.upper()
        ai_module_criticality = ai_module_criticality.upper()
        
        if system_criticality not in cls.VV_MATRIX:
            raise ValueError(f"Invalid system criticality: {system_criticality}")
        if ai_module_criticality not in cls.VV_MATRIX[system_criticality]:
            raise ValueError(f"Invalid AI module criticality: {ai_module_criticality}")
        
        cell_key = (system_criticality, ai_module_criticality)
        if cell_key in cls.UNVERIFIED_CELLS and cell_key not in cls._warned_cells:
            cls._warned_cells.add(cell_key)
            warnings.warn(
                f"[UNVERIFIED TABLE 3 CELL] {cls.UNVERIFIED_CELLS[cell_key]}. "
                f"Confirm against official DRDO document.",
                UserWarning, stacklevel=2
            )
            print(f"\n   ⚠️ [UNVERIFIED TABLE 3 CELL] {cls.UNVERIFIED_CELLS[cell_key]}")
            print(f"      Confirm against official DRDO document.")
        
        return cls.VV_MATRIX[system_criticality][ai_module_criticality]
    
    @classmethod
    def get_rigor_description(cls, vv_level: str) -> Dict[str, Any]:
        """Get rigor level description from Table 4"""
        return cls.VV_RIGOR.get(vv_level, {})


# ============================================================================
# REPORT CLASS
# ============================================================================

class TrainingReport:
    """DRDO-compliant training process validation report generator"""
    
    def __init__(self):
        self.timestamp = datetime.now().isoformat()
        self.report_data = {
            'title': 'DRDO Training Process Validation Report',
            'timestamp': self.timestamp,
            'source': 'DRDO AI V&V Guidelines, Chapter 3, Table 16 (Training Process V&V)',
            'criticality': {},
            'vv_rigor': {},
            'training_validation': {},
            'cross_validation': {},
            'loss_convergence': {},
            'hyperparameter_validation': {},
            'generalization': {},
            'edge_cases': {},
            'performance_metrics': {},
            'dataset_composition': {},
            'anomalies': [],
            'recommendations': [],
            'traceability': [],
            'conclusion': {},
            'scope_notes': {
                'robustness': 'NOT PERFORMED - Use RobustnessValidator (Table 19)',
                'security': 'NOT PERFORMED - Use SecurityValidator (Table 21)',
                'safety': 'NOT PERFORMED - Use SafetyValidator (Table 20)',
                'explainability': 'NOT PERFORMED - Use XAI module',
                'activity_6': 'NOT IMPLEMENTED - Human operator SOPs (out of scope)',
                'data_provenance': 'TRUST-BASED - data_is_real and data_source_labels are not verified'
            }
        }
    
    def set_criticality(self, system_cl: str, ai_module_cl: str, vv_level: str):
        self.report_data['criticality'] = {
            'system_criticality': system_cl,
            'system_criticality_name': CriticalityMapper.CRITICALITY_LEVELS.get(system_cl, {}).get('name', 'Unknown'),
            'system_criticality_description': CriticalityMapper.CRITICALITY_LEVELS.get(system_cl, {}).get('description', ''),
            'ai_module_criticality': ai_module_cl,
            'ai_module_criticality_name': CriticalityMapper.AI_MODULE_CRITICALITY.get(ai_module_cl, {}).get('name', 'Unknown'),
            'ai_module_criticality_description': CriticalityMapper.AI_MODULE_CRITICALITY.get(ai_module_cl, {}).get('description', ''),
            'vv_rigor_level': vv_level,
            'vv_rigor_name': CriticalityMapper.VV_RIGOR.get(vv_level, {}).get('name', 'Unknown'),
            'vv_rigor_description': CriticalityMapper.VV_RIGOR.get(vv_level, {}).get('description', '')
        }
    
    def set_cross_validation(self, results: Dict):
        self.report_data['cross_validation'] = results
    
    def set_loss_convergence(self, results: Dict):
        self.report_data['loss_convergence'] = results
    
    def set_hyperparameter_validation(self, results: Dict):
        self.report_data['hyperparameter_validation'] = results
    
    def set_generalization(self, results: Dict):
        self.report_data['generalization'] = results
    
    def set_edge_cases(self, results: Dict):
        self.report_data['edge_cases'] = results
    
    def set_performance_metrics(self, metrics: Dict):
        self.report_data['performance_metrics'] = metrics
    
    def set_dataset_composition(self, composition: Dict):
        self.report_data['dataset_composition'] = composition
    
    def set_anomalies(self, anomalies: List[Dict]):
        self.report_data['anomalies'] = anomalies
    
    def set_recommendations(self, recommendations: List[Dict]):
        self.report_data['recommendations'] = recommendations
    
    def set_traceability(self, traceability: List[Dict]):
        self.report_data['traceability'] = traceability
    
    def set_conclusion(self, conclusion: Dict):
        self.report_data['conclusion'] = conclusion
    
    def generate(self) -> Dict:
        return self.report_data
    
    def save_json(self, filepath: str = None) -> str:
        if filepath is None:
            filepath = f"training_validation_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.report_data, f, indent=2, default=str)
        return filepath
    
    def save_text(self, filepath: str = None) -> str:
        if filepath is None:
            filepath = f"training_validation_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        with open(filepath, 'w', encoding='utf-8') as f:
            self._write_text_report(f)
        return filepath
    
    def _write_text_report(self, f):
        f.write("=" * 80 + "\n")
        f.write(f"  {self.report_data['title']}\n")
        f.write(f"  Generated: {self.report_data['timestamp']}\n")
        f.write(f"  Source: {self.report_data['source']}\n")
        f.write("=" * 80 + "\n\n")
        
        crit = self.report_data.get('criticality', {})
        if crit:
            f.write("CRITICALITY ASSESSMENT (Table 1, 2, 3):\n")
            f.write(f"  System Criticality: {crit.get('system_criticality', '')}\n")
            f.write(f"  AI Module Criticality: {crit.get('ai_module_criticality', '')}\n")
            f.write(f"  V&V Rigor Level: {crit.get('vv_rigor_level', '')}\n\n")
        
        # Dataset Composition
        comp = self.report_data.get('dataset_composition', {})
        if comp:
            f.write("DATASET COMPOSITION (Real/Mixed Evaluation - Trust-based):\n")
            f.write(f"  Train Data Sources: {comp.get('train_sources', [])}\n")
            f.write(f"  Test Data Sources: {comp.get('test_sources', [])}\n")
            f.write(f"  Real Data Ratio: {comp.get('real_data_ratio', 0):.1%}\n")
            f.write(f"  data_is_real Declaration: {comp.get('data_is_real', False)}\n")
            if comp.get('per_source_performance'):
                f.write("  Per-Source Performance:\n")
                for source, metrics in comp.get('per_source_performance', {}).items():
                    f.write(f"    {source}: {metrics}\n")
            f.write(f"  Data Provenance: TRUST-BASED (not verified)\n\n")
        
        # Cross-validation results
        cv = self.report_data.get('cross_validation', {})
        if cv:
            f.write("CROSS-VALIDATION (Table 16, Activity 1):\n")
            f.write(f"  Folds: {cv.get('n_folds', 0)}\n")
            f.write(f"  Mean Score: {cv.get('mean_score', 0):.4f}\n")
            f.write(f"  Std Score: {cv.get('std_score', 0):.4f}\n")
            f.write(f"  Stability: {cv.get('stability', 'UNKNOWN')}\n")
            f.write(f"  Thresholds: CV ratio <0.1=HIGH, <0.2=MEDIUM (author-calibrated)\n\n")
        
        # Loss convergence
        loss = self.report_data.get('loss_convergence', {})
        if loss:
            f.write("LOSS CONVERGENCE (Table 16, Activity 3):\n")
            f.write(f"  Final Training Loss: {loss.get('final_train_loss', 'N/A')}\n")
            f.write(f"  Final Validation Loss: {loss.get('final_val_loss', 'N/A')}\n")
            f.write(f"  Convergence Status: {loss.get('convergence_status', 'UNKNOWN')}\n")
            if loss.get('convergence_issues'):
                f.write(f"  Issues: {', '.join(loss.get('convergence_issues', []))}\n")
            f.write("  Thresholds: loss_change <0.01=CONVERGED, <0.05=PARTIAL (author-calibrated)\n\n")
        
        # Hyperparameter validation
        hp = self.report_data.get('hyperparameter_validation', {})
        if hp:
            f.write("HYPERPARAMETER VALIDATION (Table 16, Activity 4):\n")
            f.write(f"  Parameters Validated: {hp.get('params_validated', 0)}\n")
            f.write(f"  Status: {hp.get('status', 'UNKNOWN')}\n\n")
        
        # Generalization
        gen = self.report_data.get('generalization', {})
        if gen:
            f.write("GENERALIZATION (Table 16, Activity 5):\n")
            f.write(f"  Train Score: {gen.get('train_score', 0):.4f}\n")
            f.write(f"  Test Score: {gen.get('test_score', 0):.4f}\n")
            f.write(f"  Gap: {gen.get('gap', 0):.4f}\n")
            f.write(f"  Status: {gen.get('status', 'UNKNOWN')}\n")
            f.write(f"  Test Data Type: {gen.get('test_data_type', 'UNKNOWN')}\n")
            f.write("  Thresholds: gap<0.05=PASSED, <0.10=PARTIAL (author-calibrated)\n\n")
        
        # Performance metrics
        perf = self.report_data.get('performance_metrics', {})
        if perf:
            f.write("PERFORMANCE METRICS:\n")
            for key, value in perf.items():
                if isinstance(value, float):
                    if 'accuracy' in key or 'precision' in key or 'recall' in key or 'f1' in key:
                        f.write(f"  {key}: {value*100:.2f}%\n")
                    else:
                        f.write(f"  {key}: {value:.4f}\n")
                else:
                    f.write(f"  {key}: {value}\n")
            f.write("\n")
        
        # Anomalies
        anomalies = self.report_data.get('anomalies', [])
        if anomalies:
            f.write("ANOMALIES (Appendix F):\n")
            for anomaly in anomalies:
                f.write(f"  [{anomaly.get('severity', 'INFO')}] {anomaly.get('check', '')}\n")
                f.write(f"    {anomaly.get('message', '')}\n")
                f.write(f"    Recommendation: {anomaly.get('recommendation', '')}\n")
            f.write("\n")
        
        # Conclusion
        conclusion = self.report_data.get('conclusion', {})
        if conclusion:
            f.write("CONCLUSION:\n")
            f.write(f"  Verdict: {conclusion.get('verdict', 'UNKNOWN')}\n")
            f.write(f"  Summary: {conclusion.get('summary', '')}\n")


# ============================================================================
# TRAINING VALIDATOR CLASS
# ============================================================================

class TrainingValidator:
    """
    DRDO-Compliant Training Process Validation Module (Table 16)
    
    Validates model training effectiveness requiring access to:
    - Training data (X_train, y_train)
    - Training history (loss curves, convergence data)
    - Hyperparameter configuration
    
    DATA SOURCE EVALUATION:
    Supports evaluation on real datasets, mixed datasets (real + synthetic),
    and tracks per-source performance via data_source_labels.
    
    DATA PROVENANCE:
    The `data_is_real` flag and `data_source_labels` are trust-based declarations.
    This module does NOT independently verify data provenance.
    
    DRDO Table 16 (Training Process V&V) implemented:
    - Activity 1: k-fold Cross-Validation for model stability
    - Activity 2: Scenario coverage and edge cases (with scenario metadata)
    - Activity 3: Loss curves and convergence analysis
    - Activity 4: Hyperparameter validation and documentation
    - Activity 5: Generalization (train vs test performance gap)
    
    CALIBRATION NOTE:
    All threshold values are author-calibrated, NOT DRDO-specified.
    """
    
    def __init__(
        self,
        model=None,
        X_train: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        y_train: Optional[Union[np.ndarray, pd.Series]] = None,
        X_test: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        y_test: Optional[Union[np.ndarray, pd.Series]] = None,
        model_path: Optional[str] = None,
        training_history: Optional[Dict[str, List[float]]] = None,
        hyperparameters: Optional[Dict[str, Any]] = None,
        scenario_metadata: Optional[pd.DataFrame] = None,
        data_source_labels: Optional[List[str]] = None,
        data_is_real: bool = False,
        system_criticality: str = "CL3",
        ai_module_criticality: str = "AICL_M",
        application_domain: str = "general",
        feature_names: Optional[List[str]] = None,
        n_folds: int = 5,
        confidence_threshold: float = 0.7,
        strict_criticality: bool = True,
        log_exceptions: bool = True
    ):
        """
        Initialize Training Validator with DRDO-compliant parameters
        
        Parameters:
        -----------
        model : sklearn model or compatible
            Trained model (REQUIRED)
        X_train, y_train : array-like or DataFrame
            Training data (REQUIRED for CV and generalization)
        X_test, y_test : array-like or DataFrame
            Test data (REQUIRED for generalization - if not provided, fallback split)
        model_path : str
            Path to saved model
        training_history : dict
            Training history with 'loss', 'val_loss', 'accuracy', 'val_accuracy' keys
        hyperparameters : dict
            Model hyperparameters (learning_rate, batch_size, epochs, etc.)
        scenario_metadata : DataFrame
            Scenario/condition metadata for edge case coverage analysis
        data_source_labels : list
            Per-sample source labels for real/mixed dataset evaluation (trust-based)
        data_is_real : bool
            Trust-based declaration that data is real (not verified)
        system_criticality : str
            CL1-CL5 per Table 1
        ai_module_criticality : str
            AICL_H/M/L per Table 2
        application_domain : str
            'automotive', 'medical', 'finance', 'general'
        feature_names : list
            Feature names for visualization
        n_folds : int
            Number of folds for cross-validation
        confidence_threshold : float
            Minimum confidence for predictions
        strict_criticality : bool
            If True, raise ValueError on invalid criticality
        log_exceptions : bool
            If True, log exceptions with traceback
        """
        print("=" * 80)
        print("  DRDO TRAINING PROCESS VALIDATION MODULE")
        print("  Reference: DRDO AI V&V Guidelines, Chapter 3, Table 16")
        print("=" * 80)
        
        self.log_exceptions = log_exceptions
        self._exception_log = []
        self.confidence_threshold = confidence_threshold
        self.application_domain = application_domain
        self.feature_names = feature_names
        self.n_folds = n_folds
        self.data_is_real = data_is_real  # Trust-based, not verified
        
        # Store training history and hyperparameters
        self.training_history = training_history or {}
        self.hyperparameters = hyperparameters or {}
        self.scenario_metadata = scenario_metadata
        self.data_source_labels = data_source_labels
        
        # Handle criticality
        try:
            self.system_criticality = system_criticality.upper()
            self.ai_module_criticality = ai_module_criticality.upper()
            
            if self.system_criticality not in CriticalityMapper.VV_MATRIX:
                raise ValueError(f"Invalid system criticality: {system_criticality}")
            if self.ai_module_criticality not in CriticalityMapper.VV_MATRIX[self.system_criticality]:
                raise ValueError(f"Invalid AI module criticality: {ai_module_criticality}")
            
            self.vv_level = CriticalityMapper.get_vv_level(self.system_criticality, self.ai_module_criticality)
            
        except ValueError as e:
            if strict_criticality:
                raise
            else:
                print(f"[WARNING] {e}. Defaulting to CL3/AICL_M.")
                self.system_criticality = "CL3"
                self.ai_module_criticality = "AICL_M"
                self.vv_level = CriticalityMapper.get_vv_level(self.system_criticality, self.ai_module_criticality)
        
        self.rigor_info = CriticalityMapper.get_rigor_description(self.vv_level)
        
        print(f"\n[CRITICALITY] System: {self.system_criticality}, AI Module: {self.ai_module_criticality}")
        print(f"[V&V RIGOR] Level: {self.vv_level} - {self.rigor_info.get('name', '')}")
        print(f"[DOMAIN] {application_domain}")
        print(f"[FOLDS] Cross-validation: {n_folds}")
        print(f"[DATA PROVENANCE] Trust-based: data_is_real={data_is_real} (NOT verified)")
        
        # Load model
        self.model = model
        if model_path and not model:
            self.model = self._load_model(model_path)
        
        if self.model is None:
            raise ValueError("Model is required for training validation")
        
        # Store training and test data
        self.X_train = self._ensure_numpy(X_train)
        self.y_train = self._ensure_numpy(y_train)
        self.X_test = self._ensure_numpy(X_test)
        self.y_test = self._ensure_numpy(y_test)
        
        # Validate data availability
        if self.X_train is None or self.y_train is None:
            raise ValueError("Training data (X_train, y_train) is required for Table 16 validation")
        
        # Check if test data is available for generalization
        self.has_test_data = self.X_test is not None and self.y_test is not None
        
        # Validate data
        if self.X_train is not None:
            self._validate_data()
            self._detect_problem_type()
        
        # Initialize report
        self.report = TrainingReport()
        self.anomalies = []
        self.results = {}
        self.traceability = []
        self.recommendations = []
        
        # Set criticality in report
        self.report.set_criticality(self.system_criticality, self.ai_module_criticality, self.vv_level)
        
        print(f"\n[INIT] Training Validator ready")
        print(f"[TRAINING] Samples: {len(self.X_train) if self.X_train is not None else 0}")
        if self.has_test_data:
            print(f"[TEST] Samples: {len(self.X_test)} (real held-out data)")
        else:
            print("[TEST] No test data provided - generalization will use training data split (degraded)")
        print(f"[HISTORY] {'Available' if self.training_history else 'Not provided'}")
        print(f"[HYPERPARAMETERS] {'Available' if self.hyperparameters else 'Not provided'}")
        print(f"[DATA SOURCES] {'Tracked' if data_source_labels else 'Not tracked'} (trust-based)")
        print(f"[AIVV_C WARNING] Synthetic data is NOT allowed for AIVV_C rigor level (Table 4)")
    
    def _ensure_numpy(self, data):
        """Convert pandas DataFrame/Series to numpy array"""
        if data is None:
            return None
        if isinstance(data, pd.DataFrame):
            return data.values
        if isinstance(data, pd.Series):
            return data.values
        return data
    
    def _log_exception(self, context: str, e: Exception):
        msg = f"[EXCEPTION] {context}: {str(e)}"
        print(f"   ⚠️ {msg}")
        if self.log_exceptions:
            logger.error(msg)
            logger.error(traceback.format_exc())
        self._exception_log.append({
            'context': context,
            'message': str(e),
            'timestamp': datetime.now().isoformat()
        })
    
    def _safe_compute(self, func, default, context: str):
        try:
            return func()
        except Exception as e:
            self._log_exception(context, e)
            return default
    
    def _detect_problem_type(self):
        def _compute():
            if self.y_train is not None:
                y_train = self._ensure_numpy(self.y_train)
                unique_values = np.unique(y_train)
                self.n_classes = len(unique_values)
                
                if y_train.dtype in [np.float64, np.float32] or self.n_classes > 20:
                    self.problem_type = 'regression'
                    self.is_regression = True
                    self.is_multi_class = False
                else:
                    self.problem_type = 'classification'
                    self.is_regression = False
                    self.is_multi_class = self.n_classes > 2
        
        self._safe_compute(_compute, None, "Problem type detection")
        if not hasattr(self, 'n_classes'):
            self.n_classes = 2
            self.is_multi_class = False
            self.problem_type = 'classification'
            self.is_regression = False
    
    def _validate_data(self):
        def _compute():
            if self.X_train is not None:
                self.X_train = self._ensure_numpy(self.X_train)
                if np.isnan(self.X_train).any():
                    print("[WARNING] NaN values detected in training data. Replacing with 0.")
                    self.X_train = np.nan_to_num(self.X_train)
                if np.isinf(self.X_train).any():
                    print("[WARNING] Infinity values detected in training data. Replacing with 0.")
                    self.X_train = np.nan_to_num(self.X_train)
            
            if self.X_test is not None:
                self.X_test = self._ensure_numpy(self.X_test)
                if np.isnan(self.X_test).any():
                    print("[WARNING] NaN values detected in test data. Replacing with 0.")
                    self.X_test = np.nan_to_num(self.X_test)
                if np.isinf(self.X_test).any():
                    print("[WARNING] Infinity values detected in test data. Replacing with 0.")
                    self.X_test = np.nan_to_num(self.X_test)
        self._safe_compute(_compute, None, "Data validation")
    
    def _load_model(self, model_path):
        def _compute():
            import joblib
            model = joblib.load(model_path)
            print(f"[LOAD] Model loaded: {model_path}")
            return model
        return self._safe_compute(_compute, None, f"Model loading from {model_path}")
    
    # ========================================================================
    # DATASET COMPOSITION ANALYSIS (Real/Mixed Evaluation)
    # ========================================================================
    
    def analyze_dataset_composition(self):
        """
        Evaluate model performance on real and mixed datasets.
        
        Tracks data sources and computes per-source performance metrics.
        
        NOTE: data_source_labels are trust-based - not verified.
        """
        print("\n" + "=" * 70)
        print("  DATASET COMPOSITION & REAL/MIXED EVALUATION")
        print("  Track performance across data sources (trust-based)")
        print("=" * 70)
        
        def _compute():
            results = {
                'train_sources': [],
                'test_sources': [],
                'per_source_performance': {},
                'is_mixed': False,
                'real_data_ratio': 0.0,
                'data_is_real': self.data_is_real,
                'data_provenance': 'TRUST-BASED',
                'note': 'Data source labels are trust-based, not verified'
            }
            
            # Check if we have source labels
            if self.data_source_labels is not None:
                results['train_sources'] = list(set(self.data_source_labels))
                results['is_mixed'] = len(results['train_sources']) > 1
                results['real_data_ratio'] = self.data_source_labels.count('real') / len(self.data_source_labels) if self.data_source_labels else 0
                
                print(f"\n   Sources: {results['train_sources']}")
                print(f"   Mixed dataset: {results['is_mixed']}")
                print(f"   Real data ratio: {results['real_data_ratio']:.1%}")
                print(f"   data_is_real declaration: {self.data_is_real}")
                print(f"   Data provenance: TRUST-BASED (not verified)")
                
                # FIX: Reconcile data_is_real with data_source_labels
                if self.data_is_real and results['real_data_ratio'] < 1.0:
                    self.anomalies.append({
                        'check': 'Data Provenance Inconsistency',
                        'severity': 'HIGH',
                        'message': f'data_is_real=True but real_data_ratio={results["real_data_ratio"]:.1%} (trust-based)',
                        'recommendation': 'Either set data_is_real=False or ensure all data_source_labels are "real"',
                        'reference': 'Dataset Composition'
                    })
                
                # Check if mixed evaluation is meaningful
                if results['is_mixed'] and results['real_data_ratio'] < 0.01:
                    self.anomalies.append({
                        'check': 'Mixed Dataset Evaluation',
                        'severity': 'MEDIUM',
                        'message': f'Declared mixed dataset but real data ratio is {results["real_data_ratio"]:.1%} (trust-based)',
                        'recommendation': 'Verify data source labels or increase real data proportion',
                        'reference': 'Dataset Composition'
                    })
                
                # AIVV_C check: real data required
                if self.vv_level == 'AIVV_C' and results['real_data_ratio'] < 1.0:
                    self.anomalies.append({
                        'check': 'Data Provenance (AIVV_C)',
                        'severity': 'HIGH',
                        'message': f'AIVV_C requires real data, but real_data_ratio is {results["real_data_ratio"]:.1%} (trust-based)',
                        'recommendation': 'Use only real data for AIVV_C rigor level per Table 4',
                        'reference': 'Table 4 - AIVV_C'
                    })
            else:
                print("\n   [INFO] No data source labels provided")
                print("   For real/mixed evaluation, provide data_source_labels")
                print(f"   data_is_real declaration: {self.data_is_real} (unused without labels)")
                print("   Data provenance: TRUST-BASED (not verified)")
                results['note'] = 'No source labels provided'
                
                # If data_is_real=True but no labels, warn but don't enforce
                if self.data_is_real:
                    self.anomalies.append({
                        'check': 'Data Provenance',
                        'severity': 'MEDIUM',
                        'message': 'data_is_real=True but no data_source_labels provided',
                        'recommendation': 'Provide data_source_labels to verify real data claim',
                        'reference': 'Dataset Composition'
                    })
            
            # Compute per-source performance if test data available
            if self.has_test_data and self.data_source_labels is not None:
                self._compute_per_source_performance(results)
            
            self.results['dataset_composition'] = results
            self.report.set_dataset_composition(results)
            return results
        
        return self._safe_compute(_compute, {}, "Dataset composition analysis")
    
    def _compute_per_source_performance(self, results):
        """Compute performance per data source"""
        try:
            X_test = self._ensure_numpy(self.X_test)
            y_test = self._ensure_numpy(self.y_test)
            
            # Group by source if labels match test data length
            if len(self.data_source_labels) == len(X_test):
                unique_sources = set(self.data_source_labels)
                results['test_sources'] = list(unique_sources)
                
                for source in unique_sources:
                    mask = [s == source for s in self.data_source_labels]
                    if sum(mask) > 0:
                        X_sub = X_test[mask]
                        y_sub = y_test[mask]
                        y_pred = self.model.predict(X_sub)
                        
                        if self.is_regression:
                            score = r2_score(y_sub, y_pred)
                        else:
                            score = accuracy_score(y_sub, y_pred)
                        
                        results['per_source_performance'][source] = {
                            'score': float(score),
                            'samples': sum(mask),
                            'metric': 'R²' if self.is_regression else 'Accuracy'
                        }
                        
                        print(f"\n   Source '{source}':")
                        print(f"      Samples: {sum(mask)}")
                        print(f"      Score: {score:.4f}")
            else:
                print("\n   [WARNING] Source labels length doesn't match test data")
                results['note'] = 'Source labels length mismatch'
                
        except Exception as e:
            self._log_exception("Per-source performance", e)
    
    # ========================================================================
    # DRDO Table 16, Activity 1: Cross-Validation
    # ========================================================================
    
    def validate_cross_validation(self):
        """
        DRDO Table 16, Activity 1: Cross-Validation
        
        Use k-fold cross-validation to assess model stability.
        
        CALIBRATION NOTE: CV ratio thresholds (0.1/0.2) are author-defined.
        """
        print("\n" + "=" * 70)
        print("  DRDO Table 16, Activity 1: CROSS-VALIDATION")
        print("  k-fold cross-validation for model stability")
        print("  NOTE: Thresholds are author-calibrated (0.1/0.2)")
        print("=" * 70)
        
        def _compute():
            if self.X_train is None or self.y_train is None:
                print("   [ERROR] Training data not available")
                self._add_traceability_anomaly('REQ-001', 'Training data not available for CV', severity='HIGH')
                return {'status': 'ERROR', 'message': 'Training data required'}
            
            X_train = self._ensure_numpy(self.X_train)
            y_train = self._ensure_numpy(self.y_train)
            
            # Check class count for StratifiedKFold
            if not self.is_regression:
                unique_classes = np.unique(y_train)
                if len(unique_classes) < self.n_folds:
                    actual_folds = len(unique_classes)
                    print(f"   [WARNING] Only {len(unique_classes)} classes, reducing folds to {actual_folds}")
                    n_folds_actual = actual_folds
                    cv = StratifiedKFold(n_splits=n_folds_actual, shuffle=True, random_state=42)
                else:
                    n_folds_actual = self.n_folds
                    cv = StratifiedKFold(n_splits=n_folds_actual, shuffle=True, random_state=42)
            else:
                n_folds_actual = self.n_folds
                cv = KFold(n_splits=n_folds_actual, shuffle=True, random_state=42)
            
            try:
                from sklearn.base import clone
                model_clone = clone(self.model)
                cv_scores = cross_val_score(model_clone, X_train, y_train, cv=cv, scoring='accuracy' if not self.is_regression else 'neg_mean_squared_error')
                
                mean_score = np.mean(cv_scores)
                std_score = np.std(cv_scores)
                cv_ratio = std_score / (abs(mean_score) + 1e-8)
                
                # Author-defined thresholds
                if cv_ratio < 0.1:
                    stability = "HIGH"
                    stability_msg = "Model is stable across folds"
                elif cv_ratio < 0.2:
                    stability = "MEDIUM"
                    stability_msg = "Moderate variation across folds"
                    self.anomalies.append({
                        'check': 'Cross-Validation (Table 16, Activity 1)',
                        'severity': 'MEDIUM',
                        'message': f'Cross-validation variance: {cv_ratio:.2f} (threshold: 0.1-0.2)',
                        'recommendation': 'Consider more stable model or data augmentation',
                        'reference': 'Table 16, Activity 1'
                    })
                else:
                    stability = "LOW"
                    stability_msg = "High variation across folds"
                    self.anomalies.append({
                        'check': 'Cross-Validation (Table 16, Activity 1)',
                        'severity': 'HIGH',
                        'message': f'High cross-validation variance: {cv_ratio:.2f} (threshold: >0.2)',
                        'recommendation': 'Model is unstable. Consider regularization or more data.',
                        'reference': 'Table 16, Activity 1'
                    })
                
                results = {
                    'n_folds': n_folds_actual,
                    'original_n_folds': self.n_folds,
                    'mean_score': float(mean_score),
                    'std_score': float(std_score),
                    'cv_ratio': float(cv_ratio),
                    'stability': stability,
                    'stability_message': stability_msg,
                    'scores': cv_scores.tolist(),
                    'scoring': 'accuracy' if not self.is_regression else 'neg_mean_squared_error',
                    'thresholds': 'CV ratio <0.1=HIGH, <0.2=MEDIUM (author-calibrated)'
                }
                
                print(f"\n[CROSS-VALIDATION RESULTS]")
                print(f"   Folds: {n_folds_actual} (original: {self.n_folds})")
                print(f"   Mean score: {mean_score:.4f}")
                print(f"   Std score: {std_score:.4f}")
                print(f"   CV ratio: {cv_ratio:.2f}")
                print(f"   Stability: {stability}")
                print(f"   Thresholds: {results['thresholds']}")
                
                self.results['cross_validation'] = results
                self.report.set_cross_validation(results)
                return results
                
            except Exception as e:
                self._log_exception("Cross-validation", e)
                self._add_traceability_anomaly('REQ-001', f'Cross-validation failed: {str(e)}', severity='HIGH')
                return {'status': 'ERROR', 'message': str(e)}
        
        return self._safe_compute(_compute, {'status': 'ERROR'}, "Cross-validation")
    
    def _add_traceability_anomaly(self, req_id: str, message: str, severity: str = 'MEDIUM'):
        """
        Add a traceability anomaly when a required metric is missing
        
        Args:
            req_id: Requirement ID
            message: Anomaly message
            severity: 'HIGH' or 'MEDIUM' (default: 'MEDIUM')
        """
        self.anomalies.append({
            'check': f'Traceability: {req_id}',
            'severity': severity,
            'message': message,
            'recommendation': f'Check model and data compatibility for {req_id}',
            'reference': 'Table 11, Item 7 - Traceability Matrix'
        })
    
    # ========================================================================
    # DRDO Table 16, Activity 2: Scenario Coverage / Edge Cases
    # ========================================================================
    
    def validate_edge_cases(self):
        """
        DRDO Table 16, Activity 2: Scenario coverage and edge cases
        
        Validate if training is done for scenario coverage and edge cases.
        Requires scenario_metadata for proper validation.
        
        NOTE: Without metadata, this uses an outlier proxy (partial coverage).
        """
        print("\n" + "=" * 70)
        print("  DRDO Table 16, Activity 2: SCENARIO COVERAGE & EDGE CASES")
        print("  Validate training coverage for edge cases and rare events")
        print("  NOTE: Requires scenario_metadata for full validation")
        print("=" * 70)
        
        def _compute():
            results = {
                'edge_case_coverage': 'UNKNOWN',
                'rare_event_coverage': 'UNKNOWN',
                'scenario_coverage': [],
                'issues': [],
                'method': 'none',
                'note': ''
            }
            
            # Check if scenario metadata is available
            if self.scenario_metadata is not None:
                print("\n   [SCENARIO METADATA] Available - performing full analysis")
                self._analyze_scenario_coverage(results)
                results['method'] = 'scenario_metadata'
                results['note'] = 'Full scenario coverage analysis'
            else:
                print("\n   [SCENARIO METADATA] Not provided - using outlier proxy")
                print("   NOTE: For full Activity 2 compliance, provide scenario_metadata")
                self._analyze_outlier_coverage(results)
                results['method'] = 'outlier_proxy'
                results['note'] = 'Proxy: statistical outlier detection (not full scenario coverage)'
            
            # Add scope note to report
            if results['method'] == 'outlier_proxy':
                self.anomalies.append({
                    'check': 'Scenario Coverage (Table 16, Activity 2)',
                    'severity': 'MEDIUM',
                    'message': 'Using outlier proxy - scenario_metadata not provided',
                    'recommendation': 'Provide scenario_metadata for full edge case coverage analysis',
                    'reference': 'Table 16, Activity 2'
                })
            
            # Ensure status is set
            if results['edge_case_coverage'] == 'UNKNOWN':
                results['edge_case_coverage'] = 'NOT_PERFORMED'
            
            print(f"\n[EDGE CASE RESULTS]")
            print(f"   Method: {results.get('method', 'unknown')}")
            print(f"   Edge case coverage: {results.get('edge_case_coverage', 'UNKNOWN')}")
            print(f"   Rare event coverage: {results.get('rare_event_coverage', 'UNKNOWN')}")
            print(f"   Note: {results.get('note', '')}")
            
            self.results['edge_cases'] = results
            self.report.set_edge_cases(results)
            return results
        
        return self._safe_compute(_compute, {'status': 'ERROR'}, "Edge case validation")
    
    def _analyze_scenario_coverage(self, results):
        """Analyze scenario coverage using metadata"""
        try:
            df = self.scenario_metadata
            if df is None:
                results['edge_case_coverage'] = 'PARTIAL'
                results['note'] = 'No metadata provided'
                return
            
            # Check for scenario columns
            scenario_cols = [col for col in df.columns if 'scenario' in col.lower() or 'condition' in col.lower()]
            if scenario_cols:
                for col in scenario_cols:
                    unique_scenarios = df[col].nunique()
                    coverage = unique_scenarios / len(df)
                    results['scenario_coverage'].append({
                        'column': col,
                        'unique_values': unique_scenarios,
                        'coverage': coverage
                    })
                results['edge_case_coverage'] = 'PASSED' if len(results['scenario_coverage']) > 0 else 'PARTIAL'
            
            # Check for rare events (low frequency classes)
            rare_events_found = False
            for col in df.select_dtypes(include=['object', 'category']).columns:
                value_counts = df[col].value_counts()
                rare_threshold = len(df) * 0.05
                rare_values = value_counts[value_counts < rare_threshold]
                if len(rare_values) > 0:
                    rare_events_found = True
                    results['issues'].append(f"Rare events in '{col}': {len(rare_values)} values with <5% frequency")
            
            if rare_events_found:
                results['rare_event_coverage'] = 'PARTIAL'
                self.anomalies.append({
                    'check': 'Scenario Coverage (Table 16, Activity 2)',
                    'severity': 'MEDIUM',
                    'message': f"Rare events detected - coverage may be insufficient",
                    'recommendation': 'Ensure training covers rare event scenarios',
                    'reference': 'Table 16, Activity 2'
                })
            else:
                results['rare_event_coverage'] = 'PASSED'
            
        except Exception as e:
            self._log_exception("Scenario coverage analysis", e)
            results['edge_case_coverage'] = 'ERROR'
            results['note'] = f'Analysis failed: {str(e)}'
    
    def _analyze_outlier_coverage(self, results):
        """Analyze edge case coverage using outlier detection (proxy)"""
        try:
            if self.X_train is None:
                results['edge_case_coverage'] = 'UNKNOWN'
                return
            
            X_train = self._ensure_numpy(self.X_train)
            iso_forest = IsolationForest(contamination=0.05, random_state=42)
            predictions = iso_forest.fit_predict(X_train)
            outlier_ratio = np.sum(predictions == -1) / len(predictions)
            
            results['outlier_ratio'] = outlier_ratio
            
            if outlier_ratio > 0.05:
                results['edge_case_coverage'] = 'PARTIAL'
                results['rare_event_coverage'] = 'PARTIAL'
                results['issues'].append(f"Training data contains {outlier_ratio*100:.1f}% outliers")
            else:
                results['edge_case_coverage'] = 'PASSED'
                results['rare_event_coverage'] = 'PASSED'
            
            print(f"\n   [OUTLIER PROXY] Outlier ratio: {outlier_ratio*100:.1f}%")
            print(f"   NOTE: This is a proxy - scenario_metadata provides better coverage analysis")
            
        except Exception as e:
            self._log_exception("Outlier coverage analysis", e)
            results['edge_case_coverage'] = 'ERROR'
    
    # ========================================================================
    # DRDO Table 16, Activity 3: Loss Curves and Convergence
    # ========================================================================
    
    def validate_loss_convergence(self):
        """
        DRDO Table 16, Activity 3: Loss curves and convergence analysis
        
        Validate training via loss curves and performance convergence plots.
        Requires training_history with loss and validation loss.
        
        CALIBRATION NOTE: Convergence thresholds (0.01/0.05) are author-defined.
        """
        print("\n" + "=" * 70)
        print("  DRDO Table 16, Activity 3: LOSS CONVERGENCE ANALYSIS")
        print("  Validate training convergence via loss curves")
        print("  NOTE: Thresholds are author-calibrated (0.01/0.05)")
        print("=" * 70)
        
        def _compute():
            results = {
                'convergence_status': 'UNKNOWN',
                'convergence_issues': [],
                'final_train_loss': None,
                'final_val_loss': None,
                'epochs': 0,
                'overfitting_warning': False,
                'thresholds': 'loss_change <0.01=CONVERGED, <0.05=PARTIAL (author-calibrated)'
            }
            
            if not self.training_history:
                print("\n   [ERROR] Training history not provided")
                results['convergence_status'] = 'NOT_AVAILABLE'
                self._add_traceability_anomaly('REQ-003', 'Training history not provided', severity='HIGH')
                self.results['loss_convergence'] = results
                self.report.set_loss_convergence(results)
                return results
            
            # Check for required keys
            has_loss = 'loss' in self.training_history
            
            if not has_loss:
                results['convergence_status'] = 'PARTIAL'
                results['convergence_issues'].append('Training loss not available')
                self._add_traceability_anomaly('REQ-003', 'Training loss not in history', severity='HIGH')
                self.results['loss_convergence'] = results
                self.report.set_loss_convergence(results)
                return results
            
            # Define has_val_loss before using it
            has_val_loss = 'val_loss' in self.training_history
            
            # Analyze loss curves
            loss = self.training_history['loss']
            val_loss = self.training_history.get('val_loss', [])
            results['epochs'] = len(loss)
            
            # Safely get final loss values
            if loss and len(loss) > 0:
                results['final_train_loss'] = float(loss[-1])
            else:
                results['final_train_loss'] = None
                
            if val_loss and len(val_loss) > 0:
                results['final_val_loss'] = float(val_loss[-1])
            else:
                results['final_val_loss'] = None
            
            # Check convergence (author-defined thresholds)
            if len(loss) > 10:
                recent_loss = loss[-10:]
                if recent_loss:
                    loss_change = (recent_loss[0] - recent_loss[-1]) / (recent_loss[0] + 1e-8)
                    if loss_change < 0.01:
                        results['convergence_status'] = 'CONVERGED'
                    elif loss_change < 0.05:
                        results['convergence_status'] = 'PARTIAL_CONVERGENCE'
                    else:
                        results['convergence_status'] = 'NOT_CONVERGED'
                        results['convergence_issues'].append('Loss still decreasing')
            else:
                # If not enough epochs to check convergence
                if len(loss) > 0:
                    results['convergence_status'] = 'INSUFFICIENT_EPOCHS'
            
            # Check for overfitting (validation loss increasing)
            if has_val_loss and len(val_loss) > 5:
                if val_loss[-1] > val_loss[-3] * 1.05:
                    results['overfitting_warning'] = True
                    results['convergence_issues'].append('Validation loss increasing - possible overfitting')
                    self.anomalies.append({
                        'check': 'Loss Convergence (Table 16, Activity 3)',
                        'severity': 'HIGH',
                        'message': 'Validation loss increasing - overfitting detected',
                        'recommendation': 'Add regularization, early stopping, or more data',
                        'reference': 'Table 16, Activity 3'
                    })
            
            # Safe printing with None check
            print(f"\n[LOSS CONVERGENCE RESULTS]")
            print(f"   Epochs: {results['epochs']}")
            if results['final_train_loss'] is not None:
                print(f"   Final train loss: {results['final_train_loss']:.4f}")
            else:
                print(f"   Final train loss: N/A")
            if results['final_val_loss'] is not None:
                print(f"   Final val loss: {results['final_val_loss']:.4f}")
            else:
                print(f"   Final val loss: N/A")
            print(f"   Convergence status: {results['convergence_status']}")
            print(f"   Thresholds: {results['thresholds']}")
            if results['overfitting_warning']:
                print(f"   ⚠️ Overfitting detected")
            
            # Generate convergence plot
            self._generate_convergence_plot()
            
            self.results['loss_convergence'] = results
            self.report.set_loss_convergence(results)
            return results
        
        return self._safe_compute(_compute, {'status': 'ERROR'}, "Loss convergence")
    
    def _generate_convergence_plot(self):
        """Generate convergence plot for report"""
        try:
            if not self.training_history:
                return
            
            loss = self.training_history.get('loss', [])
            val_loss = self.training_history.get('val_loss', [])
            accuracy = self.training_history.get('accuracy', [])
            val_accuracy = self.training_history.get('val_accuracy', [])
            
            if not loss:
                return
            
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            
            # Loss plot
            ax = axes[0]
            ax.plot(loss, label='Training Loss', linewidth=2)
            if val_loss:
                ax.plot(val_loss, label='Validation Loss', linewidth=2)
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Loss')
            ax.set_title('Loss Convergence')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            # Accuracy plot (if available)
            ax = axes[1]
            if accuracy:
                ax.plot(accuracy, label='Training Accuracy', linewidth=2)
            if val_accuracy:
                ax.plot(val_accuracy, label='Validation Accuracy', linewidth=2)
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Accuracy')
            ax.set_title('Accuracy Convergence')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plot_path = f'convergence_plot_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            print(f"[PLOT] Convergence plot saved: {plot_path}")
            plt.close()
            
        except Exception as e:
            self._log_exception("Convergence plot generation", e)
    
    # ========================================================================
    # DRDO Table 16, Activity 4: Hyperparameter Validation
    # ========================================================================
    
    def validate_hyperparameters(self):
        """
        DRDO Table 16, Activity 4: Hyperparameter validation
        
        Validate and document final hyperparameters (learning rate, batch size,
        dropout, regularization, early-stopping criteria).
        """
        print("\n" + "=" * 70)
        print("  DRDO Table 16, Activity 4: HYPERPARAMETER VALIDATION")
        print("  Validate and document final hyperparameters")
        print("=" * 70)
        
        def _compute():
            results = {
                'params_validated': 0,
                'params_missing': [],
                'status': 'UNKNOWN',
                'parameters': {}
            }
            
            if not self.hyperparameters:
                print("\n   [ERROR] Hyperparameters not provided")
                results['status'] = 'NOT_AVAILABLE'
                self._add_traceability_anomaly('REQ-004', 'Hyperparameters not provided', severity='HIGH')
                self.results['hyperparameters'] = results
                self.report.set_hyperparameter_validation(results)
                return results
            
            # Define required hyperparameters
            required_params = ['learning_rate', 'batch_size', 'epochs']
            recommended_params = ['dropout', 'regularization', 'optimizer', 'early_stopping']
            
            results['parameters'] = self.hyperparameters.copy()
            
            # Check required parameters
            for param in required_params:
                if param in self.hyperparameters:
                    results['params_validated'] += 1
                else:
                    results['params_missing'].append(param)
                    self._add_traceability_anomaly('REQ-004', f'Required hyperparameter missing: {param}', severity='MEDIUM')
            
            # Check recommended parameters
            for param in recommended_params:
                if param not in self.hyperparameters:
                    results['params_missing'].append(param)
            
            # Determine status
            if len(results['params_missing']) == 0:
                results['status'] = 'PASSED'
            elif len(results['params_missing']) <= len(required_params):
                results['status'] = 'PARTIAL'
            else:
                results['status'] = 'FAILED'
            
            # Check for compute resource sufficiency (heuristic)
            if 'epochs' in self.hyperparameters:
                epochs = self.hyperparameters['epochs']
                if epochs < 10:
                    results['compute_sufficiency'] = 'WARNING: Low epochs may indicate insufficient training'
                    self.anomalies.append({
                        'check': 'Hyperparameter Validation (Table 16, Activity 4)',
                        'severity': 'MEDIUM',
                        'message': f'Low epochs: {epochs}',
                        'recommendation': 'Consider more epochs for better convergence',
                        'reference': 'Table 16, Activity 4'
                    })
            
            print(f"\n[HYPERPARAMETER VALIDATION RESULTS]")
            print(f"   Parameters validated: {results['params_validated']}")
            print(f"   Missing parameters: {results['params_missing']}")
            print(f"   Status: {results['status']}")
            
            for key, value in self.hyperparameters.items():
                print(f"   {key}: {value}")
            
            self.results['hyperparameters'] = results
            self.report.set_hyperparameter_validation(results)
            return results
        
        return self._safe_compute(_compute, {'status': 'ERROR'}, "Hyperparameter validation")
    
    # ========================================================================
    # DRDO Table 16, Activity 5: Generalization
    # ========================================================================
    
    def validate_generalization(self):
        """
        DRDO Table 16, Activity 5: Generalization
        
        Evaluate for generalization (overfitting and underfitting detection)
        using actual train vs test performance comparison.
        
        CALIBRATION NOTE: Gap thresholds (0.05/0.10) are author-defined.
        """
        print("\n" + "=" * 70)
        print("  DRDO Table 16, Activity 5: GENERALIZATION")
        print("  Train vs Test performance comparison")
        print("  NOTE: Thresholds are author-calibrated (0.05/0.10)")
        print("=" * 70)
        
        def _compute():
            if self.X_train is None or self.y_train is None:
                print("   [ERROR] Training data not available")
                self._add_traceability_anomaly('REQ-005', 'Training data not available', severity='HIGH')
                return {'status': 'ERROR', 'message': 'Training data required'}
            
            X_train = self._ensure_numpy(self.X_train)
            y_train = self._ensure_numpy(self.y_train)
            
            try:
                train_pred = self.model.predict(X_train)
            except Exception as e:
                self._log_exception("Training prediction", e)
                self._add_traceability_anomaly('REQ-005', f'Prediction failed: {str(e)}', severity='HIGH')
                return {'status': 'ERROR', 'message': str(e)}
            
            # Check if test data is available
            has_test_data = self.X_test is not None and self.y_test is not None
            
            if has_test_data:
                X_test = self._ensure_numpy(self.X_test)
                y_test = self._ensure_numpy(self.y_test)
                try:
                    test_pred = self.model.predict(X_test)
                except Exception as e:
                    self._log_exception("Test prediction", e)
                    self._add_traceability_anomaly('REQ-005', f'Test prediction failed: {str(e)}', severity='HIGH')
                    return {'status': 'ERROR', 'message': str(e)}
                results = self._compute_generalization_metrics(
                    y_train, train_pred, y_test, test_pred, 
                    has_test_data=True, test_data_type="real_held_out"
                )
            else:
                print("   [WARNING] No test data provided - using training data split (DEGRADED)")
                print("   NOTE: This is a degraded fallback. True generalization requires held-out test data.")
                split_idx = int(len(X_train) * 0.8)
                X_train_sub = X_train[:split_idx]
                y_train_sub = y_train[:split_idx]
                X_test_sub = X_train[split_idx:]
                y_test_sub = y_train[split_idx:]
                
                train_pred = self.model.predict(X_train_sub)
                test_pred = self.model.predict(X_test_sub)
                results = self._compute_generalization_metrics(
                    y_train_sub, train_pred, y_test_sub, test_pred, 
                    has_test_data=False, test_data_type="training_data_split"
                )
                
                # Add anomaly for degraded fallback
                self.anomalies.append({
                    'check': 'Generalization (Table 16, Activity 5)',
                    'severity': 'MEDIUM',
                    'message': 'No test data provided - using training data split (degraded validation)',
                    'recommendation': 'Provide real held-out test data for proper generalization validation',
                    'reference': 'Table 16, Activity 5'
                })
            
            self.results['generalization'] = results
            self.report.set_generalization(results)
            return results
        
        return self._safe_compute(_compute, {'status': 'ERROR'}, "Generalization")
    
    def _compute_generalization_metrics(self, y_train, train_pred, y_test, test_pred, 
                                        has_test_data, test_data_type):
        """Compute generalization metrics"""
        results = {}
        
        if self.is_regression:
            train_score = r2_score(y_train, train_pred)
            test_score = r2_score(y_test, test_pred)
            gap = train_score - test_score
            results['metric'] = 'R²'
        else:
            train_score = accuracy_score(y_train, train_pred)
            test_score = accuracy_score(y_test, test_pred)
            gap = train_score - test_score
            results['metric'] = 'Accuracy'
        
        results['train_score'] = float(train_score)
        results['test_score'] = float(test_score)
        results['gap'] = float(gap)
        results['has_test_data'] = has_test_data
        results['test_data_type'] = test_data_type
        results['thresholds'] = 'gap <0.05=PASSED, <0.10=PARTIAL (author-calibrated)'
        
        # Determine status (author-defined thresholds)
        if gap < 0.05:
            results['status'] = 'PASSED'
            results['message'] = 'Model generalizes well'
        elif gap < 0.10:
            results['status'] = 'PARTIAL'
            results['message'] = 'Moderate overfitting detected'
            self.anomalies.append({
                'check': 'Generalization (Table 16, Activity 5)',
                'severity': 'MEDIUM',
                'message': f'Moderate train-test gap: {gap*100:.1f}% (threshold: 0.05-0.10)',
                'recommendation': 'Consider adding regularization or more training data',
                'reference': 'Table 16, Activity 5'
            })
        else:
            results['status'] = 'FAILED'
            results['message'] = 'Significant overfitting detected'
            self.anomalies.append({
                'check': 'Generalization (Table 16, Activity 5)',
                'severity': 'HIGH',
                'message': f'Large train-test gap: {gap*100:.1f}% (threshold: >0.10)',
                'recommendation': 'Reduce model complexity, add regularization, or increase data',
                'reference': 'Table 16, Activity 5'
            })
        
        print(f"\n[GENERALIZATION RESULTS]")
        print(f"   Metric: {results['metric']}")
        print(f"   Train Score: {train_score*100:.2f}%")
        print(f"   Test Score: {test_score*100:.2f}%")
        print(f"   Gap: {gap*100:.2f}%")
        print(f"   Status: {results['status']}")
        print(f"   Test Data Type: {test_data_type}")
        print(f"   Thresholds: {results['thresholds']}")
        print(f"   Message: {results['message']}")
        
        return results
    
    # ========================================================================
    # Model Performance (Supporting Check with Anomaly Generation)
    # ========================================================================
    
    def check_performance(self):
        """
        Supporting check: Model performance on test data
        
        Performance metrics DO influence the deployment verdict via anomalies.
        """
        print("\n" + "=" * 70)
        print("  SUPPORTING CHECK: MODEL PERFORMANCE")
        print("  Performance metrics influence deployment verdict")
        print("=" * 70)
        
        def _compute():
            if not self.has_test_data:
                print("   [INFO] No test data - skipping performance check")
                return {}
            
            X_test = self._ensure_numpy(self.X_test)
            y_test = self._ensure_numpy(self.y_test)
            
            try:
                y_pred = self.model.predict(X_test)
            except Exception as e:
                self._log_exception("Performance prediction", e)
                return {}
            
            if self.is_regression:
                mse = mean_squared_error(y_test, y_pred)
                mae = mean_absolute_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                
                metrics = {'mse': float(mse), 'mae': float(mae), 'r2': float(r2)}
                print(f"\n   MSE: {mse:.4f}")
                print(f"   MAE: {mae:.4f}")
                print(f"   R²: {r2:.4f}")
                
                # Performance anomaly
                if r2 < 0.3:
                    self.anomalies.append({
                        'check': 'Model Performance (R²)',
                        'severity': 'HIGH',
                        'message': f'Very poor R² score: {r2:.3f}',
                        'recommendation': 'Model needs improvement or different architecture',
                        'reference': 'Performance Check'
                    })
                elif r2 < 0.5:
                    self.anomalies.append({
                        'check': 'Model Performance (R²)',
                        'severity': 'MEDIUM',
                        'message': f'Low R² score: {r2:.3f}',
                        'recommendation': 'Consider feature engineering or model tuning',
                        'reference': 'Performance Check'
                    })
            else:
                acc = accuracy_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
                
                metrics = {'accuracy': float(acc), 'f1': float(f1)}
                print(f"\n   Accuracy: {acc*100:.2f}%")
                print(f"   F1-Score: {f1*100:.2f}%")
                
                # Performance anomaly
                if f1 < 0.4:
                    self.anomalies.append({
                        'check': 'Model Performance (F1)',
                        'severity': 'HIGH',
                        'message': f'Very poor F1 score: {f1:.3f}',
                        'recommendation': 'Model needs improvement or different architecture',
                        'reference': 'Performance Check'
                    })
                elif f1 < 0.6:
                    self.anomalies.append({
                        'check': 'Model Performance (F1)',
                        'severity': 'MEDIUM',
                        'message': f'Low F1 score: {f1:.3f}',
                        'recommendation': 'Consider feature engineering or model tuning',
                        'reference': 'Performance Check'
                    })
            
            self.results['performance'] = metrics
            self.report.set_performance_metrics(metrics)
            return metrics
        
        return self._safe_compute(_compute, {}, "Performance check")
    
    # ========================================================================
    # Cross-Validate Generalization (Reconcile CV and Generalization)
    # ========================================================================
    
    def cross_validate_generalization(self):
        """
        Cross-check CV stability and generalization gap for consistent signals.
        
        A model with HIGH CV stability but FAILED generalization indicates
        systematic bias or data distribution shift between train and test.
        """
        print("\n" + "=" * 70)
        print("  RECONCILIATION: CV vs GENERALIZATION SIGNAL")
        print("  Cross-check stability and overfitting indicators")
        print("=" * 70)
        
        def _compute():
            cv_results = self.results.get('cross_validation', {})
            gen_results = self.results.get('generalization', {})
            
            if not cv_results or not gen_results:
                print("   [INFO] CV or generalization results not available")
                return {'status': 'UNKNOWN', 'message': 'Data insufficient'}
            
            cv_stability = cv_results.get('stability', 'UNKNOWN')
            gen_status = gen_results.get('status', 'UNKNOWN')
            gen_gap = gen_results.get('gap', 0)
            
            results = {
                'cv_stability': cv_stability,
                'gen_status': gen_status,
                'gen_gap': gen_gap,
                'status': 'PASSED',
                'message': ''
            }
            
            # Cross-check signals
            if cv_stability == 'HIGH' and gen_status == 'FAILED':
                results['status'] = 'WARNING'
                results['message'] = 'High CV stability but large generalization gap - data distribution shift possible'
                self.anomalies.append({
                    'check': 'CV vs Generalization Cross-Check',
                    'severity': 'HIGH',
                    'message': f'CV: {cv_stability}, Generalization: {gen_status} (gap: {gen_gap*100:.1f}%)',
                    'recommendation': 'Check for train/test distribution shift or data leakage',
                    'reference': 'Table 16, Activity 1 & 5'
                })
            elif cv_stability == 'LOW' and gen_status == 'PASSED':
                results['status'] = 'WARNING'
                results['message'] = 'Low CV stability but good generalization - model may be underfitting'
                self.anomalies.append({
                    'check': 'CV vs Generalization Cross-Check',
                    'severity': 'MEDIUM',
                    'message': f'CV: {cv_stability}, Generalization: {gen_status}',
                    'recommendation': 'Model may be underfitting - consider increasing complexity',
                    'reference': 'Table 16, Activity 1 & 5'
                })
            else:
                results['message'] = f'CV stability ({cv_stability}) aligns with generalization ({gen_status})'
            
            print(f"\n[CROSS-CHECK RESULTS]")
            print(f"   CV Stability: {cv_stability}")
            print(f"   Generalization Status: {gen_status}")
            print(f"   Generalization Gap: {gen_gap*100:.2f}%")
            print(f"   Status: {results['status']}")
            print(f"   Message: {results['message']}")
            
            self.results['cv_gen_crosscheck'] = results
            return results
        
        return self._safe_compute(_compute, {'status': 'UNKNOWN'}, "CV/Gen cross-check")
    
    # ========================================================================
    # DRDO Traceability Matrix (Table 11, Item 7)
    # ========================================================================
    
    def generate_traceability_matrix(self):
        """
        Generate Bi-Directional Traceability Matrix per DRDO requirements
        
        Maps Requirements → Design → Test Cases → Validation Results
        Reference: Chapter 4, Table 11, Item 7: Traceability Analysis
        """
        print("\n" + "=" * 70)
        print("  TRACEABILITY MATRIX (Table 11, Item 7)")
        print("  Requirements → Design → Test Cases → Validation")
        print("=" * 70)
        
        def _compute():
            traceability = []
            
            requirements = [
                {'id': 'REQ-001', 'description': 'Cross-validation for model stability', 'source': 'Table 16, Activity 1'},
                {'id': 'REQ-002', 'description': 'Scenario coverage and edge cases', 'source': 'Table 16, Activity 2'},
                {'id': 'REQ-003', 'description': 'Loss convergence analysis', 'source': 'Table 16, Activity 3'},
                {'id': 'REQ-004', 'description': 'Hyperparameter validation', 'source': 'Table 16, Activity 4'},
                {'id': 'REQ-005', 'description': 'Generalization performance', 'source': 'Table 16, Activity 5'},
                {'id': 'REQ-006', 'description': 'Real/mixed dataset evaluation', 'source': 'Dataset Composition'}
            ]
            
            for req in requirements:
                req_id = req['id']
                traceability.append({
                    'id': req_id,
                    'description': req['description'],
                    'source': req.get('source', 'DRDO V&V Guidelines'),
                    'requirements': [req['description']],
                    'design_elements': self._get_design_elements(req_id),
                    'test_cases': self._get_test_cases(req_id),
                    'validation_status': self._get_validation_status(req_id),
                    'evidence': self._get_validation_evidence(req_id)
                })
            
            self.traceability = traceability
            
            print(f"\n[TRACEABILITY MATRIX GENERATED]")
            print(f"   Requirements: {len(traceability)}")
            for item in traceability:
                print(f"\n   [{item['id']}] {item['description']}")
                print(f"      Source: {item['source']}")
                print(f"      Status: {item['validation_status']}")
                print(f"      Evidence: {item['evidence']}")
            
            return traceability
        
        return self._safe_compute(_compute, [], "Traceability matrix generation")
    
    def _get_design_elements(self, req_id: str) -> List[str]:
        design_map = {
            'REQ-001': ['Model architecture', 'CV strategy', 'Data splitting'],
            'REQ-002': ['Scenario metadata', 'Edge case detection', 'Data augmentation'],
            'REQ-003': ['Training loop', 'Loss monitoring', 'Early stopping'],
            'REQ-004': ['Hyperparameter configuration', 'Search strategy', 'Compute resources'],
            'REQ-005': ['Regularization', 'Model selection', 'Validation strategy'],
            'REQ-006': ['Data source tracking', 'Mixed dataset evaluation', 'Real data validation']
        }
        return design_map.get(req_id, ['Design review', 'Implementation'])
    
    def _get_test_cases(self, req_id: str) -> List[str]:
        test_map = {
            'REQ-001': ['k-fold CV', 'Stability analysis'],
            'REQ-002': ['Scenario coverage test', 'Edge case validation'],
            'REQ-003': ['Convergence plot', 'Loss curve analysis'],
            'REQ-004': ['Parameter validation', 'Documentation review'],
            'REQ-005': ['Train/test gap analysis', 'Overfitting detection'],
            'REQ-006': ['Per-source performance', 'Mixed dataset evaluation']
        }
        return test_map.get(req_id, ['Basic test', 'Validation'])
    
    def _get_validation_status(self, req_id: str) -> str:
        # Use None-check pattern for all requirements
        if req_id == 'REQ-001':
            cv = self.results.get('cross_validation', {})
            if cv.get('status') == 'ERROR':
                return 'ERROR'
            return cv.get('stability', 'UNKNOWN')
        
        if req_id == 'REQ-002':
            edge = self.results.get('edge_cases', {})
            return edge.get('edge_case_coverage', 'UNKNOWN')
        
        if req_id == 'REQ-003':
            loss = self.results.get('loss_convergence', {})
            return loss.get('convergence_status', 'UNKNOWN')
        
        if req_id == 'REQ-004':
            hp = self.results.get('hyperparameters', {})
            return hp.get('status', 'UNKNOWN')
        
        if req_id == 'REQ-005':
            gen = self.results.get('generalization', {})
            return gen.get('status', 'UNKNOWN')
        
        if req_id == 'REQ-006':
            comp = self.results.get('dataset_composition', {})
            # Check if source labels were provided
            if self.data_source_labels is None:
                return 'NOT_PERFORMED'
            # Check if evaluation is meaningful
            is_mixed = comp.get('is_mixed', False)
            real_ratio = comp.get('real_data_ratio', 0)
            has_sources = len(comp.get('train_sources', [])) > 0
            if not has_sources:
                return 'NOT_PERFORMED'
            # PASSED for single-source real data, PARTIAL for mixed with low real ratio
            if is_mixed and real_ratio > 0.01:
                return 'PASSED'  # Genuinely mixed with sufficient real data
            elif is_mixed:
                return 'PARTIAL'  # Mixed but real data ratio is too low
            elif 'real' in comp.get('train_sources', []) and real_ratio > 0.9:
                return 'PASSED'  # Single real source - fully satisfies real dataset evaluation
            else:
                return 'PARTIAL'  # Single non-real source or insufficient real data
        
        return 'PENDING'
    
    def _get_validation_evidence(self, req_id: str) -> str:
        evidence_map = {
            'REQ-001': self._get_cv_evidence(),
            'REQ-002': self._get_edge_evidence(),
            'REQ-003': self._get_loss_evidence(),
            'REQ-004': self._get_hp_evidence(),
            'REQ-005': self._get_gen_evidence(),
            'REQ-006': self._get_dataset_evidence()
        }
        return evidence_map.get(req_id, 'Evidence documented')
    
    def _get_cv_evidence(self) -> str:
        cv = self.results.get('cross_validation', {})
        if cv:
            return f"Mean: {cv.get('mean_score', 0):.4f}, Std: {cv.get('std_score', 0):.4f}, Stability: {cv.get('stability', 'UNKNOWN')}"
        return "Not performed"
    
    def _get_edge_evidence(self) -> str:
        edge = self.results.get('edge_cases', {})
        if edge:
            return f"Coverage: {edge.get('edge_case_coverage', 'UNKNOWN')}, Method: {edge.get('method', 'none')}"
        return "Not performed"
    
    def _get_loss_evidence(self) -> str:
        loss = self.results.get('loss_convergence', {})
        if loss:
            return f"Status: {loss.get('convergence_status', 'UNKNOWN')}, Epochs: {loss.get('epochs', 0)}"
        return "Not available"
    
    def _get_hp_evidence(self) -> str:
        hp = self.results.get('hyperparameters', {})
        if hp:
            return f"Params: {hp.get('params_validated', 0)}, Status: {hp.get('status', 'UNKNOWN')}"
        return "Not provided"
    
    def _get_gen_evidence(self) -> str:
        gen = self.results.get('generalization', {})
        if gen:
            test_data_type = gen.get('test_data_type', 'UNKNOWN')
            return f"Gap: {gen.get('gap', 0):.4f}, Status: {gen.get('status', 'UNKNOWN')}, Test Data: {test_data_type}"
        return "Not performed"
    
    def _get_dataset_evidence(self) -> str:
        comp = self.results.get('dataset_composition', {})
        if comp:
            sources = comp.get('train_sources', [])
            return f"Sources: {sources}, Mixed: {comp.get('is_mixed', False)} (trust-based)"
        return "Not tracked"
    
    # ========================================================================
    # Deployment Assessment
    # ========================================================================
    
    def generate_deployment_assessment(self):
        """
        Generate deployment readiness assessment
        
        Note: Acceptance criteria should be documented and approved per project SRS/ATP.
        """
        print("\n" + "=" * 70)
        print("  DEPLOYMENT ASSESSMENT")
        print("  Note: Final acceptance criteria must be documented per project SRS/ATP")
        print("=" * 70)
        
        def _compute():
            high = sum(1 for a in self.anomalies if a['severity'] == 'HIGH')
            medium = sum(1 for a in self.anomalies if a['severity'] == 'MEDIUM')
            low = sum(1 for a in self.anomalies if a['severity'] == 'LOW')
            
            print(f"\n   V&V Rigor Level: {self.vv_level} - {self.rigor_info.get('name', '')}")
            print(f"   High Severity Issues: {high}")
            print(f"   Medium Severity Issues: {medium}")
            print(f"   Low Severity Issues: {low}")
            print(f"   Note: This is a GUIDELINE only - final approval requires documented SRS/ATP")
            
            if high > 0:
                verdict = "DO NOT DEPLOY"
                reason = f"Critical issues detected ({high} HIGH severity)"
                action = "Must resolve all HIGH severity issues before deployment"
            elif medium > 2:
                verdict = "DEPLOY WITH CAUTION"
                reason = f"Multiple moderate issues ({medium})"
                action = "Implement monitoring and have rollback plan ready"
            elif medium > 0:
                verdict = "CAN DEPLOY - WITH MONITORING"
                reason = "Minor issues detected"
                action = "Deploy with enhanced monitoring"
            else:
                verdict = "READY FOR DEPLOYMENT"
                reason = "No critical or moderate issues detected"
                action = "Proceed with standard deployment per project SRS/ATP"
            
            print(f"\n   Verdict: {verdict} (guideline only)")
            print(f"   Reason: {reason}")
            print(f"   Action: {action}")
            
            return verdict, reason, action
        
        return self._safe_compute(_compute, ("ERROR", "Assessment failed", "Review required"), "Deployment assessment")
    
    # ========================================================================
    # Main Entry Point
    # ========================================================================
    
    def run_full_validation(self) -> Tuple[Dict, List[Dict], str]:
        """
        Run complete DRDO-compliant training process validation
        
        Returns:
            tuple: (results_dict, anomalies_list, deployment_verdict)
        """
        print("\n" + "📊" * 35)
        print("  DRDO TRAINING PROCESS VALIDATION")
        print("  Reference: DRDO AI V&V Guidelines, Chapter 3, Table 16")
        print("📊" * 35)
        
        t0 = time.perf_counter()
        
        # 1. Dataset Composition (Real/Mixed evaluation)
        self.analyze_dataset_composition()
        
        # 2. Cross-Validation (Table 16, Activity 1)
        self.validate_cross_validation()
        
        # 3. Scenario Coverage / Edge Cases (Table 16, Activity 2)
        self.validate_edge_cases()
        
        # 4. Loss Convergence (Table 16, Activity 3)
        self.validate_loss_convergence()
        
        # 5. Hyperparameter Validation (Table 16, Activity 4)
        self.validate_hyperparameters()
        
        # 6. Generalization (Table 16, Activity 5)
        self.validate_generalization()
        
        # 7. Performance (Supporting check with anomalies)
        self.check_performance()
        
        # 8. CV vs Generalization Cross-Check
        self.cross_validate_generalization()
        
        # 9. Traceability Matrix (Table 11, Item 7)
        self.generate_traceability_matrix()
        
        # 10. Deployment Assessment
        verdict, reason, action = self.generate_deployment_assessment()
        
        elapsed = time.perf_counter() - t0
        self.results['total_validation_time_s'] = elapsed
        
        # Set report data
        self.report.set_anomalies(self.anomalies)
        self.report.set_traceability(self.traceability)
        self.report.set_conclusion({
            'verdict': verdict,
            'reason': reason,
            'action': action,
            'summary': f"Training validation completed in {elapsed:.1f}s with {len(self.anomalies)} anomalies"
        })
        
        # Generate recommendations
        self._generate_recommendations()
        self.report.set_recommendations(self.recommendations)
        
        # Save reports
        json_path = self.report.save_json()
        text_path = self.report.save_text()
        
        print(f"\n[REPORTS SAVED]")
        print(f"   JSON: {json_path}")
        print(f"   Text: {text_path}")
        
        print(f"\n📊 TRAINING VALIDATION COMPLETE  ({elapsed:.1f}s)")
        print("📊" * 35)
        
        return self.results, self.anomalies, verdict
    
    def _generate_recommendations(self):
        """Generate actionable recommendations based on findings"""
        recommendations = []
        
        for anomaly in self.anomalies:
            recommendations.append({
                'action': anomaly.get('recommendation', ''),
                'priority': anomaly.get('severity', 'MEDIUM'),
                'reference': anomaly.get('reference', 'DRDO V&V Guidelines'),
                'source_check': anomaly.get('check', '')
            })
        
        self.recommendations = recommendations


# ============================================================================
# QUICK START EXAMPLE
# ============================================================================

def quick_start_example():
    """Quick start example with synthetic data"""
    print("\n" + "=" * 70)
    print("  QUICK START EXAMPLE - DRDO Training Process Validation")
    print("=" * 70)
    
    try:
        from sklearn.datasets import make_classification
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import train_test_split
        
        # Generate data with source labels
        X, y = make_classification(
            n_samples=1000, n_features=10, n_informative=8,
            n_redundant=2, random_state=42, n_classes=2
        )
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train model
        model = RandomForestClassifier(random_state=42, n_estimators=50)
        model.fit(X_train, y_train)
        
        # Create training history (simulated)
        history = {
            'loss': [0.5, 0.3, 0.2, 0.15, 0.12, 0.10, 0.09, 0.08, 0.07, 0.06],
            'val_loss': [0.6, 0.4, 0.3, 0.25, 0.22, 0.20, 0.19, 0.18, 0.17, 0.16],
            'accuracy': [0.7, 0.8, 0.85, 0.88, 0.90, 0.91, 0.92, 0.93, 0.94, 0.95],
            'val_accuracy': [0.65, 0.75, 0.80, 0.83, 0.85, 0.86, 0.87, 0.88, 0.89, 0.90]
        }
        
        # Hyperparameters
        hyperparameters = {
            'learning_rate': 0.001,
            'batch_size': 32,
            'epochs': 100,
            'dropout': 0.2,
            'regularization': 0.001,
            'optimizer': 'adam',
            'early_stopping': True
        }
        
        # Data source labels - all real for the example
        source_labels = ['real'] * len(X_train)
        
        # Run training validation
        validator = TrainingValidator(
            model=model,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            training_history=history,
            hyperparameters=hyperparameters,
            data_source_labels=source_labels,
            data_is_real=True,
            system_criticality="CL2",
            ai_module_criticality="AICL_H",
            application_domain="general",
            n_folds=5,
            strict_criticality=False
        )
        
        results, anomalies, verdict = validator.run_full_validation()
        
        print(f"\n[RESULTS] Verdict: {verdict}")
        print(f"[ANOMALIES] {len(anomalies)} issues identified")
        
        return validator
        
    except Exception as e:
        print(f"[ERROR] Quick start failed: {e}")
        traceback.print_exc()
        return None


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║           DRDO TRAINING PROCESS VALIDATION MODULE - V&V COMPLIANT            ║
║                     Reference: DRDO AI V&V Guidelines                       ║
║                                                                              ║
║  DRDO Requirements Implemented (Table 16):                                   ║
║  ✓ Activity 1: Cross-Validation for model stability                         ║
║  ✓ Activity 2: Scenario coverage and edge cases                             ║
║  ✓ Activity 3: Loss curves and convergence analysis                         ║
║  ✓ Activity 4: Hyperparameter validation and documentation                  ║
║  ✓ Activity 5: Generalization (train vs test performance gap)              ║
║  ✓ Real/Mixed Dataset Evaluation (per-source performance - trust-based)    ║
║  ✓ CV vs Generalization Cross-Check                                         ║
║                                                                              ║
║  CALIBRATION NOTE:                                                          ║
║  All thresholds (CV ratio 0.1/0.2, gap 0.05/0.10, convergence 0.01/0.05)  ║
║  are author-calibrated, NOT DRDO-specified.                                ║
║                                                                              ║
║  DATA PROVENANCE:                                                           ║
║  data_is_real and data_source_labels are trust-based, NOT verified.        ║
║                                                                              ║
║  Outputs:                                                                   ║
║  ✓ Dataset Composition Analysis                                             ║
║  ✓ Cross-Validation Results                                                 ║
║  ✓ Loss Convergence Plots                                                   ║
║  ✓ Hyperparameter Validation                                                ║
║  ✓ Generalization Analysis                                                  ║
║  ✓ Training Validation Report (JSON/TXT)                                   ║
║  ✓ Traceability Matrix                                                      ║
║  ✓ Anomaly Reports                                                          ║
║  ✓ Deployment Assessment (Guideline)                                        ║
╚══════════════════════════════════════════════════════════════════════════════╝
    """)
    
    quick_start_example()
    
    print("\n" + "=" * 70)
    print("  PRODUCTION USAGE GUIDE")
    print("=" * 70)
    print("""
    1. Basic training process validation:
       from training_validator import TrainingValidator
       
       validator = TrainingValidator(
           model=your_model,
           X_train=train_data,
           y_train=train_labels,
           X_test=test_data,
           y_test=test_labels,
           training_history=history,       # Dict with loss, val_loss, etc.
           hyperparameters={               # Model hyperparameters
               'learning_rate': 0.001,
               'batch_size': 32,
               'epochs': 100,
               'dropout': 0.2,
               'regularization': 0.001
           },
           data_source_labels=['real'] * len(X_train),  # Per-source tracking
           system_criticality="CL2",
           ai_module_criticality="AICL_H",
           n_folds=5
       )
       
       results, anomalies, verdict = validator.run_full_validation()
    
    2. Required inputs for Table 16 compliance:
       - X_train, y_train: Training data (for CV and generalization)
       - training_history: loss, val_loss arrays (for convergence)
       - hyperparameters: learning_rate, batch_size, epochs, etc.
       - X_test, y_test: Test data (for generalization - if not provided, fallback split)
    
    3. Optional inputs:
       - scenario_metadata: For edge case coverage analysis
       - data_source_labels: For real/mixed dataset evaluation (trust-based)
    
    4. Data Provenance:
       - data_is_real and data_source_labels are trust-based
       - NOT verified by this module
    
    5. Check deployment readiness:
       if verdict == "READY FOR DEPLOYMENT":
           print("Training validated - Ready for deployment")
       else:
           print("Issues must be resolved before deployment")
    
    6. Generalization Test Data:
       - If X_test/y_test provided: Validation uses real held-out data (full strength)
       - If not provided: Validation uses training data split (degraded - flagged in report)
    """)
    
    print("\n[SUCCESS] DRDO Training Process Validation Module ready for production use!")

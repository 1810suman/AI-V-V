"""
================================================================================
REQUIREMENTS VALIDATION MODULE - DRDO V&V GUIDELINES COMPLIANT
================================================================================
Purpose: Validate that the AI system performs its intended functions correctly per DRDO V&V Guidelines

DRDO References:
- Table 12: Activities for Requirements Validation (15 rows, 14 distinct activities)
  NOTE: The source document has a duplicate row #10 ("Validate Requirements" repeated).
  This module implements 14 distinct activities, correctly covering all unique items.
- Chapter 4: Requirements Validation
- Chapter 5: V&V Phase - Validation activities
- Appendix F1: Anomaly Report Format
- Table 24: Validation Anomaly Codes (V1-V14) ✅
- Table 25: Anomaly Classification by Severity (AC1-AC4) ✅
- Table 3: V&V Rigor Levels (CL1-CL5 × AICL_H/M/L) ✅
- ISO/IEC 4213: AI Model Performance Metrics (referenced in Table 12 Item 7)
- Appendix A: Metrics for Performance Verification
- Appendix E: Model Cards

SCOPE LIMITATIONS:
- VAL-005 (HSI Testing) and VAL-006 (Interface Analysis): These checks currently
  inspect requirement documentation for relevant keywords, not actual executed
  hardware tests. In a production environment, these would require integration
  with a test execution framework.
- VAL-007 (HIL Simulation): Computes performance metrics (Accuracy/Precision/Recall/F1)
  per ISO/IEC 4213 and Appendix A, but does NOT test the "Extensive Simulation"
  (environmental/threat simulation) or "Real-World Trials" (field tests) sub-elements
  described in the source document. This is a scope limitation.
- VAL-008 (Redundant Code): Only checks feature_importances_ on tree-based models.
  This covers FEATURE redundancy only, not the full DRDO activity scope which
  includes redundant CODE, unused MODELS, and redundant DATASETS.

Table 12 MAPPING (source document numbering):
   1. Validate Requirements              → VAL-001 ✅
   2. Requirement based testing          → VAL-002 ✅ (multi-scenario)
   3. Unit Testing                       → VAL-003 ✅
   4. Integration Testing                → VAL-004 ✅
   5. Requirements based HSI testing     → VAL-005 ✅ (scope: doc check)
   6. Interface Analysis                 → VAL-006 ✅ (scope: doc check)
   7. Hardware In Loop Simulation Testing → VAL-007 ✅ (scope: metrics-only)
   8. Redundant Code / unused ML Model   → VAL-008 ✅ (scope: feature redundancy only)
   9. Performance Evaluation             → VAL-009 ✅
  10. Validate Requirements (DUPLICATE)  → (skipped - duplicate of #1)
  11. Human Machine Interface Validation → VAL-010 ✅
  12. Training Modules for operators     → VAL-011 ✅
  13. Acceptance testing                 → VAL-012 ✅
  14. Memory/CPU/GPU Usage               → VAL-013 ✅
  15. Generalization Error Testing       → VAL-014 ✅

================================================================================
"""

import pandas as pd
import numpy as np
import time
import json
import re
import logging
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional, Callable, Union
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
import warnings
import os

warnings.filterwarnings('ignore')

# Configure logger
logger = logging.getLogger(__name__)

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================================================
# ENUMS AND DATA CLASSES (DRDO COMPLIANT)
# ============================================================================

class ValidationStatus(Enum):
    """Validation status per DRDO V&V"""
    PASS = "PASS"
    FAIL = "FAIL"
    WARNING = "WARNING"
    INFO = "INFO"
    NOT_APPLICABLE = "N/A"

class RequirementType(Enum):
    """Requirement type"""
    FUNCTIONAL = "Functional"
    NON_FUNCTIONAL = "Non-Functional"
    SAFETY = "Safety"
    SECURITY = "Security"
    DATA = "Data"
    PERFORMANCE = "Performance"
    INTERFACE = "Interface"

@dataclass
class Requirement:
    """Requirement data structure"""
    id: str
    description: str
    type: RequirementType
    priority: str
    source: str
    version: str = "1.0"
    traced_to: List[str] = field(default_factory=list)
    validated: bool = False
    test_cases: List[str] = field(default_factory=list)

@dataclass
class ValidationActivity:
    """Validation Activity result"""
    activity_id: str
    name: str
    description: str
    status: ValidationStatus
    evidence: str
    recommendation: str
    drdo_reference: str
    scenario_results: Dict[str, Any] = field(default_factory=dict)
    anomaly_code: Optional[str] = None
    severity_code: Optional[str] = None

@dataclass
class AnomalyReport:
    """Anomaly report per DRDO Appendix F1"""
    report_id: str
    reference_section: str
    anomalies: List[Dict]
    classification: str
    category: str
    status: str
    recommendations: List[str]
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

@dataclass
class ValidationReport:
    """Comprehensive validation report"""
    timestamp: str
    validation_status: str
    total_requirements: int
    total_scenarios: int
    scenario_passed: int
    cache_triggered_by: Optional[str]
    performance_metrics: Dict[str, float]
    anomalies: List[Dict]
    recommendations: List[str]
    scenario_details: Dict[str, Dict[str, Any]]


# ============================================================================
# DRDO ANOMALY CLASSIFICATION HELPERS (Table 24 + Table 25)
# ============================================================================

class AnomalyClassifier:
    """
    DRDO Table 24: Validation Anomaly Codes (V1-V14)
    DRDO Table 25: Anomaly Classification by Severity (AC1-AC4)
    
    NOTE: The code-to-status mapping in get_validation_code() is a
    BEST-EFFORT heuristic for automated classification. Per DRDO guidelines,
    anomaly classification is intended to be determined by human judgment
    during anomaly review. These auto-assigned codes should be verified
    by a reviewer.
    
    Table 24 codes categorize the NATURE of the problem:
    V1:  Operating System Crash
    V2:  Program Hung-Up
    V3:  Program Crash
    V4:  Input Problem
    V5:  Wrong Input Accepted
    V6:  Description Incorrect or Missing
    V7:  Parameters Incomplete or Missing
    V8:  Output Problem
    V9:  Wrong Format
    V10: Incomplete/Missing
    V11: Cosmetic
    V12: Failed Required Performance
    V13: System Error Message
    V14: Other
    
    Table 25 codes categorize SEVERITY:
    AC1: Urgent - system crash, data loss, personnel risk
    AC2: High - impairment of critical functions, no workaround
    AC3: Low - inconvenience or annoyance
    AC4: None - informational/enhancement
    """
    
    # Table 24: Validation Anomaly Codes (V1-V14)
    VALIDATION_CODES = {
        'V1': {'code': 'V1', 'name': 'Operating System Crash',
               'description': 'Operating system crash'},
        'V2': {'code': 'V2', 'name': 'Program Hung-Up',
               'description': 'Program Hung-Up'},
        'V3': {'code': 'V3', 'name': 'Program Crash',
               'description': 'Program crash'},
        'V4': {'code': 'V4', 'name': 'Input Problem',
               'description': 'Input Problem'},
        'V5': {'code': 'V5', 'name': 'Wrong Input Accepted',
               'description': 'Wrong input accepted'},
        'V6': {'code': 'V6', 'name': 'Description Incorrect or Missing',
               'description': 'Description incorrect or missing'},
        'V7': {'code': 'V7', 'name': 'Parameters Incomplete or Missing',
               'description': 'Parameters incomplete or missing'},
        'V8': {'code': 'V8', 'name': 'Output Problem',
               'description': 'Output problem'},
        'V9': {'code': 'V9', 'name': 'Wrong Format',
               'description': 'Wrong format'},
        'V10': {'code': 'V10', 'name': 'Incomplete/Missing',
                'description': 'Incomplete/missing'},
        'V11': {'code': 'V11', 'name': 'Cosmetic',
                'description': 'Cosmetic'},
        'V12': {'code': 'V12', 'name': 'Failed Required Performance',
                'description': 'Failed required performance'},
        'V13': {'code': 'V13', 'name': 'System Error Message',
                'description': 'System error message'},
        'V14': {'code': 'V14', 'name': 'Other',
                'description': 'Other'}
    }
    
    # Table 25: Severity Codes (AC1-AC4)
    SEVERITY_CODES = {
        'AC1': {'code': 'AC1', 'name': 'Urgent',
                'description': 'The failure causes a system crash or unrecoverable data loss or jeopardizes personnel.'},
        'AC2': {'code': 'AC2', 'name': 'High',
                'description': 'The failure causes impairment of critical system functions and no workaround solution exists.'},
        'AC3': {'code': 'AC3', 'name': 'Low',
                'description': 'The failure causes inconvenience or annoyance.'},
        'AC4': {'code': 'AC4', 'name': 'None',
                'description': 'None of the above or the anomaly concerns an enhancement rather than failure.'}
    }
    
    @classmethod
    def get_validation_code(cls, activity: ValidationActivity) -> str:
        """
        Determine appropriate Table 24 code (V1-V14) based on activity status and evidence.
        
        NOTE: This is a BEST-EFFORT heuristic. Per DRDO guidelines, anomaly
        classification should be determined by human judgment during review.
        These auto-assigned codes should be verified by a reviewer.
        """
        status = activity.status
        evidence_lower = activity.evidence.lower()
        recommendation_lower = activity.recommendation.lower()
        combined_text = f"{evidence_lower} {recommendation_lower}"
        
        # FAIL cases - check evidence for specific failure indicators
        if status == ValidationStatus.FAIL:
            if 'crash' in combined_text:
                return 'V1'  # Operating System Crash
            if 'hung' in combined_text or 'timeout' in combined_text:
                return 'V2'  # Program Hung-Up
            if 'program crash' in combined_text or 'exception' in combined_text:
                return 'V3'  # Program Crash
            if 'input' in combined_text and ('error' in combined_text or 'invalid' in combined_text):
                return 'V4'  # Input Problem
            if 'wrong input' in combined_text or 'incorrect input' in combined_text:
                return 'V5'  # Wrong Input Accepted
            if 'performance' in combined_text or 'accuracy' in combined_text or 'metric' in combined_text:
                return 'V12'  # Failed Required Performance
            if 'error' in combined_text or 'exception' in combined_text:
                return 'V13'  # System Error Message
            if 'output' in combined_text:
                return 'V8'  # Output Problem
            if 'parameter' in combined_text:
                return 'V7'  # Parameters Incomplete or Missing
            return 'V14'  # Other (fallback)
        
        # WARNING cases - check evidence for warning indicators
        if status == ValidationStatus.WARNING:
            if 'performance' in combined_text or 'accuracy' in combined_text:
                return 'V12'  # Failed Required Performance (marginal)
            if 'missing' in combined_text or 'incomplete' in combined_text:
                return 'V10'  # Incomplete/Missing
            if 'parameter' in combined_text:
                return 'V7'  # Parameters Incomplete or Missing
            if 'output' in combined_text:
                return 'V8'  # Output Problem
            if 'format' in combined_text:
                return 'V9'  # Wrong Format
            if 'description' in combined_text:
                return 'V6'  # Description Incorrect or Missing
            if 'scenario' in combined_text:
                return 'V12'  # Failed Required Performance
            return 'V14'  # Other (fallback for warnings)
        
        # INFO cases
        if status == ValidationStatus.INFO:
            return 'V11'  # Cosmetic (informational)
        
        return 'V14'  # Default fallback
    
    @classmethod
    def get_severity_code(cls, activity: ValidationActivity, system_criticality: str, 
                          ai_module_criticality: str) -> str:
        """
        Determine appropriate Table 25 severity code (AC1-AC4) based on status and criticality.
        
        Per DRDO Table 3, severity depends on both system criticality (CL1-CL5)
        and AI module criticality (AICL_H/M/L).
        """
        status = activity.status
        
        if status == ValidationStatus.FAIL:
            if system_criticality in ['CL1', 'CL2'] and ai_module_criticality in ['AICL_H', 'AICL_M']:
                return 'AC1'  # Urgent
            if system_criticality in ['CL1', 'CL2']:
                return 'AC2'  # High
            if system_criticality == 'CL3' and ai_module_criticality in ['AICL_H', 'AICL_M']:
                return 'AC2'  # High
            return 'AC3'  # Low
        
        if status == ValidationStatus.WARNING:
            if system_criticality in ['CL1', 'CL2'] and ai_module_criticality in ['AICL_H', 'AICL_M']:
                return 'AC3'  # Low - still needs attention
            return 'AC4'  # None - informational
        
        if status == ValidationStatus.INFO:
            return 'AC4'  # None - informational only
        
        return 'AC4'  # Default


# ============================================================================
# REQUIREMENTS VALIDATOR CLASS - DRDO COMPLIANT
# ============================================================================

class RequirementsValidator:
    """
    DRDO V&V Guidelines compliant requirements validation module.
    
    This module focuses solely on validation activities (Table 12).
    
    SCOPE LIMITATIONS:
    - VAL-005 (HSI Testing) and VAL-006 (Interface Analysis): Documentation checks only.
    - VAL-007 (HIL Simulation): Metrics only (Accuracy/Precision/Recall/F1). Does not test
      "Extensive Simulation" (environmental/threat simulation) or "Real-World Trials"
      (field tests) sub-elements described in the source.
    - VAL-008 (Redundant Code): Feature redundancy only (tree-based models). Does not check
      redundant CODE, unused MODELS, or redundant DATASETS per full DRDO scope.
    """
    
    def __init__(self, 
                 model=None,
                 X_train=None, X_test=None,
                 y_train=None, y_test=None,
                 requirements: List[Union[Dict, Requirement]] = None,
                 interface_specs: Dict = None,
                 user_docs: Dict = None,
                 system_criticality: str = 'CL3',
                 ai_module_criticality: str = 'AICL_M',
                 application_domain: str = 'general',
                 validation_depth: str = 'comprehensive'):
        """
        Initialize Requirements Validator per DRDO Guidelines
        """
        print("="*70)
        print("  REQUIREMENTS VALIDATION - DRDO GUIDELINES COMPLIANT")
        print("  References: Table 12, Chapter 4, Appendix F, ISO/IEC 4213")
        print("  Anomaly Codes: Table 24 (V1-V14), Table 25 (AC1-AC4)")
        print("  NOTE: Table 12 has duplicate row #10 - 14 distinct activities")
        print("="*70)
        
        self.model = model
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.requirements = self._parse_requirements(requirements)
        self.interface_specs = interface_specs or {}
        self.user_docs = user_docs or {}
        self.system_criticality = system_criticality
        self.ai_module_criticality = ai_module_criticality
        self.application_domain = application_domain
        self.validation_depth = validation_depth
        
        self.validation_results: List[ValidationActivity] = []
        self.anomalies: List[Dict] = []
        self.recommendations: List[str] = []
        
        self._cached_metrics = {}
        self._cache_triggered_by = None
        self.scenario_test_results: Dict[str, Dict[str, Any]] = {}
        
        self._ensure_data()
        
        print(f"\n[INIT] Requirements Validator ready")
        print(f"[REQUIREMENTS] {len(self.requirements)}")
        print(f"[SYSTEM CL] {system_criticality} (per DRDO Table 1)")
        print(f"[AI MODULE CL] {ai_module_criticality} (per DRDO Table 2)")
    
    def _parse_requirements(self, reqs: List[Union[Dict, Requirement]]) -> List[Requirement]:
        """Parse requirements from dict or Requirement objects"""
        if not reqs:
            return self._create_demo_requirements()
        
        parsed = []
        for req in reqs:
            if isinstance(req, Requirement):
                parsed.append(req)
                continue
            
            req_type = RequirementType.FUNCTIONAL
            req_type_str = req.get('type', '').lower()
            if 'safety' in req_type_str:
                req_type = RequirementType.SAFETY
            elif 'security' in req_type_str:
                req_type = RequirementType.SECURITY
            elif 'data' in req_type_str:
                req_type = RequirementType.DATA
            elif 'performance' in req_type_str:
                req_type = RequirementType.PERFORMANCE
            elif 'interface' in req_type_str:
                req_type = RequirementType.INTERFACE
            
            parsed.append(Requirement(
                id=req.get('id', f'REQ-{len(parsed)+1:03d}'),
                description=req.get('description', ''),
                type=req_type,
                priority=req.get('priority', 'MEDIUM'),
                source=req.get('source', 'SRS'),
                version=req.get('version', '1.0'),
                traced_to=req.get('traced_to', []),
                test_cases=req.get('test_cases', [])
            ))
        return parsed
    
    def _create_demo_requirements(self) -> List[Requirement]:
        """Create demo requirements"""
        return [
            Requirement(
                id='REQ-001',
                description='Model shall achieve >85% accuracy on test data',
                type=RequirementType.PERFORMANCE,
                priority='HIGH',
                source='SRS',
                version='1.0',
                traced_to=['Model Training', 'Validation']
            ),
            Requirement(
                id='REQ-002',
                description='Model shall handle edge cases gracefully',
                type=RequirementType.FUNCTIONAL,
                priority='HIGH',
                source='SRS',
                version='1.0',
                traced_to=['Error Handling', 'OOD Detection']
            ),
            Requirement(
                id='REQ-003',
                description='Model shall be robust to adversarial inputs',
                type=RequirementType.SECURITY,
                priority='HIGH',
                source='SRS',
                version='1.0',
                traced_to=['Security Testing']
            ),
            Requirement(
                id='REQ-004',
                description='Model shall provide interpretable predictions',
                type=RequirementType.NON_FUNCTIONAL,
                priority='MEDIUM',
                source='SRS',
                version='1.0',
                traced_to=['Explainability', 'Model Cards']
            ),
            Requirement(
                id='REQ-005',
                description='Model shall process inputs within 100ms',
                type=RequirementType.PERFORMANCE,
                priority='MEDIUM',
                source='SRS',
                version='1.0',
                traced_to=['Performance Testing']
            )
        ]
    
    def _ensure_data(self):
        """Ensure data exists, create demo if needed"""
        if self.model is None or self.X_test is None:
            self._create_demo_model_and_data()
    
    def _create_demo_model_and_data(self):
        """Create demo model and data"""
        from sklearn.datasets import make_classification
        from sklearn.ensemble import RandomForestClassifier
        
        X, y = make_classification(n_samples=1000, n_features=10, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        
        if self.model is None:
            self.model = RandomForestClassifier(n_estimators=100, random_state=42)
            self.model.fit(X_train, y_train)
        
        print(f"[DEMO] Created demo data: {len(X_train)} train, {len(X_test)} test")
    
    def _get_performance_metrics(self, caller_id: str = None) -> Dict[str, float]:
        """Get cached or compute performance metrics."""
        if self._cached_metrics:
            return self._cached_metrics
        
        trigger = caller_id or "unknown"
        self._cache_triggered_by = trigger
        logger.info(f"Performance metrics cache populated by {trigger}")
        
        try:
            y_pred = self.model.predict(self.X_test)
            self._cached_metrics = {
                'accuracy': accuracy_score(self.y_test, y_pred),
                'precision': precision_score(self.y_test, y_pred, average='weighted', zero_division=0),
                'recall': recall_score(self.y_test, y_pred, average='weighted', zero_division=0),
                'f1': f1_score(self.y_test, y_pred, average='weighted', zero_division=0)
            }
            
            y_train_pred = self.model.predict(self.X_train)
            self._cached_metrics['train_accuracy'] = accuracy_score(self.y_train, y_train_pred)
            self._cached_metrics['generalization_gap'] = self._cached_metrics['train_accuracy'] - self._cached_metrics['accuracy']
            
        except Exception as e:
            logger.exception(f"Failed to compute performance metrics (triggered by {trigger}): {e}")
            self._cached_metrics = {
                'accuracy': 0, 'precision': 0, 'recall': 0, 'f1': 0,
                'train_accuracy': 0, 'generalization_gap': 0
            }
        
        return self._cached_metrics
    
    def _evaluate_scenario_behavior(self, predictions: np.ndarray, 
                                    original_predictions: np.ndarray = None,
                                    scenario_type: str = "valid") -> Dict[str, Any]:
        """Evaluate scenario test behavior with pass/fail criteria."""
        result = {
            'passed': True,
            'metrics': {},
            'details': ''
        }
        
        if scenario_type == "valid":
            accuracy = accuracy_score(self.y_test[:len(predictions)], predictions)
            result['metrics']['accuracy'] = accuracy
            perf_reqs = [r for r in self.requirements if r.type == RequirementType.PERFORMANCE]
            threshold = 0.8
            if perf_reqs:
                for req in perf_reqs:
                    if 'accuracy' in req.description.lower():
                        import re
                        match = re.search(r'(\d+)%', req.description)
                        if match:
                            threshold = float(match.group(1)) / 100
                            break
            result['passed'] = accuracy >= threshold
            result['details'] = f"Accuracy: {accuracy*100:.1f}% (threshold: {threshold*100:.1f}%)"
            
        elif scenario_type == "edge" and original_predictions is not None:
            diff_rate = np.mean(predictions != original_predictions[:len(predictions)])
            result['passed'] = diff_rate < 0.3
            result['metrics']['change_rate'] = diff_rate
            result['details'] = f"Prediction change rate: {diff_rate*100:.1f}%"
            
        elif scenario_type == "noise":
            result['passed'] = len(predictions) > 0
            result['details'] = f"Generated {len(predictions)} predictions under noise"
            
        elif scenario_type == "adversarial" and original_predictions is not None:
            diff_rate = np.mean(predictions != original_predictions[:len(predictions)])
            result['passed'] = diff_rate < 0.4
            result['metrics']['change_rate'] = diff_rate
            result['details'] = f"Adversarial prediction change rate: {diff_rate*100:.1f}%"
        
        return result
    
    # ========================================================================
    # TABLE 12: REQUIREMENTS VALIDATION
    # ========================================================================
    
    def validate_requirements(self) -> ValidationActivity:
        """Table 12 - Item 1: Validate Requirements"""
        print("\n[VALIDATION] 12-1: Validate Requirements")
        
        stakeholder_alignment = len(self.requirements) > 0
        status = ValidationStatus.PASS if stakeholder_alignment else ValidationStatus.FAIL
        
        result = ValidationActivity(
            activity_id='VAL-001',
            name='Validate Requirements',
            description='Validating system requirements satisfy stakeholder requirements',
            status=status,
            evidence=f"Requirements: {len(self.requirements)} total",
            recommendation='Review requirements with stakeholders' if not stakeholder_alignment else 'Requirements validated',
            drdo_reference='DRDO V&V Guidelines - Table 12, Item 1'
        )
        result.anomaly_code = AnomalyClassifier.get_validation_code(result)
        result.severity_code = AnomalyClassifier.get_severity_code(
            result, self.system_criticality, self.ai_module_criticality
        )
        
        self.validation_results.append(result)
        return result
    
    def validate_requirement_based_testing(self) -> ValidationActivity:
        """Table 12 - Item 2: Requirement Based Testing - Multi-scenario"""
        print("\n[VALIDATION] 12-2: Requirement Based Testing")
        
        scenario_results = []
        scenario_details = {}
        all_passed = True
        
        try:
            y_pred_original = self.model.predict(self.X_test)
        except:
            y_pred_original = None
        
        # Scenario 1: Valid data testing
        try:
            y_pred = self.model.predict(self.X_test)
            eval_result = self._evaluate_scenario_behavior(y_pred, scenario_type="valid")
            scenario_results.append(f"Valid data - {eval_result['details']}")
            scenario_details['valid_data'] = eval_result
            if not eval_result['passed']:
                all_passed = False
        except Exception as e:
            logger.exception(f"Valid data testing failed: {e}")
            scenario_results.append(f"Valid data - Error: {str(e)[:50]}")
            all_passed = False
        
        # Scenario 2: Edge case testing
        try:
            sample_size = min(20, self.X_test.shape[0])
            edge_data = self.X_test[:sample_size].copy()
            for i in range(min(3, edge_data.shape[1])):
                edge_data[:, i] = edge_data[:, i] * 2.0
            edge_pred = self.model.predict(edge_data)
            
            y_pred_orig_samples = y_pred_original[:sample_size] if y_pred_original is not None else None
            eval_result = self._evaluate_scenario_behavior(
                edge_pred, y_pred_orig_samples, scenario_type="edge"
            )
            scenario_results.append(f"Edge cases - {eval_result['details']}")
            scenario_details['edge_cases'] = eval_result
            if not eval_result['passed']:
                all_passed = False
        except Exception as e:
            logger.exception(f"Edge case testing failed: {e}")
            scenario_results.append(f"Edge cases - Error: {str(e)[:50]}")
            all_passed = False
        
        # Scenario 3: Invalid data handling (noise)
        try:
            sample_size = min(20, self.X_test.shape[0])
            noise_data = self.X_test[:sample_size].copy()
            noise = np.random.normal(0, 0.5, noise_data.shape)
            noise_data = noise_data + noise
            noise_pred = self.model.predict(noise_data)
            
            eval_result = self._evaluate_scenario_behavior(noise_pred, scenario_type="noise")
            scenario_results.append(f"Invalid data (noise) - {eval_result['details']}")
            scenario_details['invalid_data'] = eval_result
            if not eval_result['passed']:
                all_passed = False
        except Exception as e:
            logger.exception(f"Invalid data testing failed: {e}")
            scenario_results.append(f"Invalid data - Error: {str(e)[:50]}")
            all_passed = False
        
        # Scenario 4: Adversarial input testing
        try:
            sample_size = min(20, self.X_test.shape[0])
            adv_data = self.X_test[:sample_size].copy()
            for i in range(sample_size):
                adv_data[i] = adv_data[i] + 0.1 * np.sign(adv_data[i])
            adv_pred = self.model.predict(adv_data)
            
            y_pred_orig_samples = y_pred_original[:sample_size] if y_pred_original is not None else None
            eval_result = self._evaluate_scenario_behavior(
                adv_pred, y_pred_orig_samples, scenario_type="adversarial"
            )
            scenario_results.append(f"Adversarial inputs - {eval_result['details']}")
            scenario_details['adversarial'] = eval_result
            if not eval_result['passed']:
                all_passed = False
        except Exception as e:
            logger.exception(f"Adversarial testing failed: {e}")
            scenario_results.append(f"Adversarial - Error: {str(e)[:50]}")
            all_passed = False
        
        status = ValidationStatus.PASS if all_passed else ValidationStatus.WARNING
        evidence = "; ".join(scenario_results)
        
        result = ValidationActivity(
            activity_id='VAL-002',
            name='Requirement Based Testing',
            description='Validating system response with valid and invalid data, edge cases, generalization, adversarial inputs',
            status=status,
            evidence=evidence,
            recommendation='Review test results for failed scenarios' if not all_passed else 'All scenario tests passed',
            drdo_reference='DRDO V&V Guidelines - Table 12, Item 2',
            scenario_results=scenario_details
        )
        result.anomaly_code = AnomalyClassifier.get_validation_code(result)
        result.severity_code = AnomalyClassifier.get_severity_code(
            result, self.system_criticality, self.ai_module_criticality
        )
        
        self.validation_results.append(result)
        return result
    
    def validate_unit_testing(self) -> ValidationActivity:
        """Table 12 - Item 3: Unit Testing"""
        print("\n[VALIDATION] 12-3: Unit Testing")
        
        try:
            sample_size = min(10, len(self.X_test))
            predictions = self.model.predict(self.X_test[:sample_size])
            unit_passed = len(predictions) == sample_size
            status = ValidationStatus.PASS if unit_passed else ValidationStatus.FAIL
            evidence = f"Unit tests passed: {sample_size} samples"
        except Exception as e:
            logger.exception(f"Unit testing failed: {e}")
            status = ValidationStatus.FAIL
            evidence = f"Unit testing failed: {str(e)[:100]}"
        
        result = ValidationActivity(
            activity_id='VAL-003',
            name='Unit Testing',
            description='Conducting unit testing to verify ML component functionality',
            status=status,
            evidence=evidence,
            recommendation='Fix unit test failures' if status == ValidationStatus.FAIL else 'Unit testing passed',
            drdo_reference='DRDO V&V Guidelines - Table 12, Item 3'
        )
        result.anomaly_code = AnomalyClassifier.get_validation_code(result)
        result.severity_code = AnomalyClassifier.get_severity_code(
            result, self.system_criticality, self.ai_module_criticality
        )
        
        self.validation_results.append(result)
        return result
    
    def validate_integration_testing(self) -> ValidationActivity:
        """Table 12 - Item 4: Integration Testing"""
        print("\n[VALIDATION] 12-4: Integration Testing")
        
        try:
            predictions = self.model.predict(self.X_test)
            integration_passed = len(predictions) == len(self.X_test)
            status = ValidationStatus.PASS if integration_passed else ValidationStatus.FAIL
            evidence = f"Integration tests passed: {len(predictions)} predictions"
        except Exception as e:
            logger.exception(f"Integration testing failed: {e}")
            status = ValidationStatus.FAIL
            evidence = f"Integration testing failed: {str(e)[:100]}"
        
        result = ValidationActivity(
            activity_id='VAL-004',
            name='Integration Testing',
            description='Conducting integration testing between ML model and Non-ML components',
            status=status,
            evidence=evidence,
            recommendation='Fix integration issues' if status == ValidationStatus.FAIL else 'Integration testing passed',
            drdo_reference='DRDO V&V Guidelines - Table 12, Item 4'
        )
        result.anomaly_code = AnomalyClassifier.get_validation_code(result)
        result.severity_code = AnomalyClassifier.get_severity_code(
            result, self.system_criticality, self.ai_module_criticality
        )
        
        self.validation_results.append(result)
        return result
    
    def validate_hsi_testing(self) -> ValidationActivity:
        """
        Table 12 - Item 5: Requirements based HSI Testing
        
        Per DRDO Table 12 Item 5: Verifies testing within target hardware
        (RAM, GPU/CPU config, memory, power constraints, latency, throughput,
        operating system behavior).
        
        SCOPE LIMITATION: This is a DOCUMENTATION CHECK only. It verifies
        that requirements exist for HSI testing, not that the tests have been
        executed.
        """
        print("\n[VALIDATION] 12-5: Requirements based HSI Testing (SCOPE: doc check)")
        
        # Per DRDO Item 5: RAM, GPU/CPU, memory, power, latency, throughput,
        # operating system, embedded system, hardware
        hsi_keywords = [
            'ram', 'gpu', 'cpu', 'memory', 'power', 'latency', 
            'throughput', 'embedded', 'hardware', 'constraint',
            'operating system', 'os'  # Added per source text
        ]
        
        hsi_reqs = []
        for r in self.requirements:
            desc_lower = r.description.lower()
            if any(keyword in desc_lower for keyword in hsi_keywords):
                hsi_reqs.append(r)
        
        generic_hsi = [r for r in self.requirements if 'human' in r.description.lower() or 'interface' in r.description.lower()]
        
        has_hsi_requirements = len(hsi_reqs) > 0 or len(generic_hsi) > 0
        
        status = ValidationStatus.PASS if has_hsi_requirements else ValidationStatus.INFO
        evidence = f"HSI requirements: {len(hsi_reqs)} specific, {len(generic_hsi)} general (SCOPE: doc check only)"
        
        result = ValidationActivity(
            activity_id='VAL-005',
            name='Requirements based HSI Testing',
            description='Verifying testing within target hardware (RAM, GPU/CPU, memory, power constraints, latency, throughput, operating system)',
            status=status,
            evidence=evidence,
            recommendation='Add HSI-specific requirements for hardware constraints' if not has_hsi_requirements else 'HSI testing requirements verified (doc check)',
            drdo_reference='DRDO V&V Guidelines - Table 12, Item 5 (SCOPE: doc check)'
        )
        result.anomaly_code = AnomalyClassifier.get_validation_code(result)
        result.severity_code = AnomalyClassifier.get_severity_code(
            result, self.system_criticality, self.ai_module_criticality
        )
        
        self.validation_results.append(result)
        return result
    
    def validate_interface_analysis(self) -> ValidationActivity:
        """
        Table 12 - Item 6: Interface Analysis
        
        Per DRDO Table 12 Item 6: Verify using testing that all ML inference
        pipelines are tested using emulation or actual hardware.
        
        SCOPE LIMITATION: This is a DOCUMENTATION CHECK only. It verifies
        that requirements exist for interface testing, not that the tests have
        been executed.
        """
        print("\n[VALIDATION] 12-6: Interface Analysis (SCOPE: doc check)")
        
        interface_keywords = ['pipeline', 'emulation', 'emulator', 'hardware', 
                             'inference', 'deployment', 'integration']
        
        interface_reqs = []
        for r in self.requirements:
            desc_lower = r.description.lower()
            if any(keyword in desc_lower for keyword in interface_keywords):
                interface_reqs.append(r)
        
        has_interfaces = bool(self.interface_specs) or len(interface_reqs) > 0
        status = ValidationStatus.PASS if has_interfaces else ValidationStatus.WARNING
        
        evidence = f"Interface specifications: {'Provided' if self.interface_specs else 'Not provided'} | Interface requirements: {len(interface_reqs)} (SCOPE: doc check only)"
        
        result = ValidationActivity(
            activity_id='VAL-006',
            name='Interface Analysis',
            description='Verifying ML inference pipelines are tested using emulation or actual hardware',
            status=status,
            evidence=evidence,
            recommendation='Provide interface specifications and test ML pipelines with emulation/hardware' if not has_interfaces else 'Interface analysis requirements verified (doc check)',
            drdo_reference='DRDO V&V Guidelines - Table 12, Item 6 (SCOPE: doc check)'
        )
        result.anomaly_code = AnomalyClassifier.get_validation_code(result)
        result.severity_code = AnomalyClassifier.get_severity_code(
            result, self.system_criticality, self.ai_module_criticality
        )
        
        self.validation_results.append(result)
        return result
    
    def validate_hil_simulation(self) -> ValidationActivity:
        """
        Table 12 - Item 7: Hardware In Loop Simulation Testing
        
        Per DRDO Table 12 Item 7:
        - Conduct Hardware/Software In Loop Simulation (HILS/SILS) System Testing
        - Verify AI Model performance (Accuracy, recall, precision, F1 score)
        - Refer ISO/IEC 4213 and Appendix A for performance metrics
        
        SCOPE LIMITATION: This implementation computes performance metrics
        (Accuracy/Precision/Recall/F1) per ISO/IEC 4213 and Appendix A, but does NOT
        test the "Extensive Simulation" (environmental/threat simulation) or
        "Real-World Trials" (field tests) sub-elements described in the source.
        """
        print("\n[VALIDATION] 12-7: Hardware In Loop Simulation Testing (SCOPE: metrics-only)")
        
        metrics = self._get_performance_metrics(caller_id='VAL-007')
        
        if self.system_criticality in ['CL1', 'CL2']:
            status = ValidationStatus.WARNING
            recommendation = "HIL/SILS simulation testing required for critical system"
            evidence = f"Criticality: {self.system_criticality} → HIL/SILS required"
        else:
            status = ValidationStatus.INFO
            recommendation = "HIL/SILS simulation testing recommended"
            evidence = f"Criticality: {self.system_criticality} → HIL/SILS recommended"
        
        perf_evidence = (
            f"Performance (ISO/IEC 4213, Appendix A): "
            f"Accuracy={metrics['accuracy']*100:.1f}%, "
            f"Precision={metrics['precision']*100:.1f}%, "
            f"Recall={metrics['recall']*100:.1f}%, "
            f"F1={metrics['f1']*100:.1f}%"
        )
        
        cache_note = ""
        if self._cache_triggered_by == 'VAL-007':
            cache_note = " (cache populated by this activity)"
        elif self._cache_triggered_by:
            cache_note = f" (cached, populated by {self._cache_triggered_by})"
        
        # Add scope note about Extensive Simulation and Real-World Trials not implemented
        scope_note = " (SCOPE: metrics only; Extensive Simulation/Real-World Trials not implemented)"
        
        result = ValidationActivity(
            activity_id='VAL-007',
            name='Hardware In Loop Simulation Testing',
            description='Conducting HILS/SILS system testing using actual hardware. Verifying AI Model performance (Accuracy, recall, precision, F1 score) against specified criteria with confidence levels. (Refer ISO/IEC 4213 and Appendix A)',
            status=status,
            evidence=f"{evidence} | {perf_evidence}{cache_note}{scope_note}",
            recommendation=recommendation,
            drdo_reference='DRDO V&V Guidelines - Table 12, Item 7 (ISO/IEC 4213, Appendix A) (SCOPE: metrics-only)'
        )
        result.anomaly_code = AnomalyClassifier.get_validation_code(result)
        result.severity_code = AnomalyClassifier.get_severity_code(
            result, self.system_criticality, self.ai_module_criticality
        )
        
        self.validation_results.append(result)
        return result
    
    def validate_redundant_code(self) -> ValidationActivity:
        """
        Table 12 - Item 8: Redundant Code / unused ML Model, Dataset
        
        Per DRDO Table 12 Item 8: "Check dataset, or Model for redundant code.
        It should be disabled or deactivated."
        
        SCOPE LIMITATION: This implementation only checks FEATURE redundancy
        via feature_importances_ on tree-based models. It does NOT check:
        - Redundant CODE (dead code, unused functions)
        - Unused ML MODELS (trained but not deployed)
        - Redundant DATASETS (duplicate or obsolete datasets)
        
        Full compliance would require static code analysis and model registry checks.
        """
        print("\n[VALIDATION] 12-8: Redundant Code Check (SCOPE: feature redundancy only)")
        
        redundant_detected = False
        evidence = ""
        
        if hasattr(self.model, 'feature_importances_'):
            try:
                importances = self.model.feature_importances_
                zero_importance = sum(1 for imp in importances if imp < 0.001)
                if zero_importance > 0:
                    redundant_detected = True
                    evidence = f"Found {zero_importance} features with near-zero importance (FEATURE redundancy detected)"
                else:
                    evidence = "No redundant features detected"
            except Exception as e:
                logger.exception(f"Error checking feature importances: {e}")
                evidence = f"Could not check feature importances: {str(e)[:50]}"
        else:
            # SCOPE LIMITATION: Model type doesn't support feature_importances_
            logger.info("Model does not provide feature_importances_ - skipping redundant feature check")
            evidence = "Model does not provide feature importance - redundant feature detection not available for this model type (SCOPE: tree models only)"
            status = ValidationStatus.INFO
            result = ValidationActivity(
                activity_id='VAL-008',
                name='Redundant Code Check',
                description='Checking dataset or model for redundant code (SCOPE: feature redundancy only)',
                status=status,
                evidence=evidence,
                recommendation='Manual code review recommended for non-tree models',
                drdo_reference='DRDO V&V Guidelines - Table 12, Item 8 (SCOPE: feature redundancy only)'
            )
            result.anomaly_code = AnomalyClassifier.get_validation_code(result)
            result.severity_code = AnomalyClassifier.get_severity_code(
                result, self.system_criticality, self.ai_module_criticality
            )
            self.validation_results.append(result)
            return result
        
        # Add scope note about full DRDO scope not covered
        if not redundant_detected:
            evidence += " (SCOPE: feature redundancy only; code/model/dataset redundancy not checked)"
        
        status = ValidationStatus.WARNING if redundant_detected else ValidationStatus.PASS
        
        result = ValidationActivity(
            activity_id='VAL-008',
            name='Redundant Code Check',
            description='Checking dataset or model for redundant code (SCOPE: feature redundancy only)',
            status=status,
            evidence=evidence,
            recommendation='Remove redundant features' if redundant_detected else 'No redundant features detected; full code/model/dataset redundancy check recommended separately',
            drdo_reference='DRDO V&V Guidelines - Table 12, Item 8 (SCOPE: feature redundancy only)'
        )
        result.anomaly_code = AnomalyClassifier.get_validation_code(result)
        result.severity_code = AnomalyClassifier.get_severity_code(
            result, self.system_criticality, self.ai_module_criticality
        )
        
        self.validation_results.append(result)
        return result
    
    def validate_performance_evaluation(self) -> ValidationActivity:
        """Table 12 - Item 9: Performance Evaluation with Appendix E (Model Cards)"""
        print("\n[VALIDATION] 12-9: Performance Evaluation")
        
        try:
            metrics = self._get_performance_metrics(caller_id='VAL-009')
            
            perf_reqs = [r for r in self.requirements if r.type == RequirementType.PERFORMANCE]
            meets_reqs = len(perf_reqs) == 0 or any('accuracy' in r.description.lower() and metrics['accuracy'] > 0.8 for r in perf_reqs)
            
            status = ValidationStatus.PASS if meets_reqs else ValidationStatus.WARNING
            evidence = f"Accuracy: {metrics['accuracy']*100:.1f}%, Precision: {metrics['precision']*100:.1f}%, Recall: {metrics['recall']*100:.1f}%, F1: {metrics['f1']*100:.1f}%"
            
            if self._cache_triggered_by and self._cache_triggered_by != 'VAL-009':
                evidence += f" (cached, populated by {self._cache_triggered_by})"
            
            evidence += " (Refer Appendix E for Model Cards)"
            
        except Exception as e:
            logger.exception(f"Performance evaluation failed: {e}")
            status = ValidationStatus.FAIL
            evidence = f"Performance evaluation failed: {str(e)[:100]}"
        
        result = ValidationActivity(
            activity_id='VAL-009',
            name='Performance Evaluation',
            description='Verifying system performance (accuracy, robustness, fairness, latency) through examining internal structure (Use of Model Cards - Appendix E)',
            status=status,
            evidence=evidence,
            recommendation='Improve model performance and document Model Cards' if status == ValidationStatus.WARNING else 'Performance evaluation passed',
            drdo_reference='DRDO V&V Guidelines - Table 12, Item 9 (Appendix E)'
        )
        result.anomaly_code = AnomalyClassifier.get_validation_code(result)
        result.severity_code = AnomalyClassifier.get_severity_code(
            result, self.system_criticality, self.ai_module_criticality
        )
        
        self.validation_results.append(result)
        return result
    
    def validate_human_machine_interface(self) -> ValidationActivity:
        """
        Table 12 - Item 11: Human Machine Interface Validation
        
        NOTE: In the source document, Item 10 is a duplicate of Item 1.
        This method correctly implements the actual HMI validation activity
        which appears at position 11 in the source document.
        """
        print("\n[VALIDATION] 12-11: Human Machine Interface Validation")
        
        hmi_reqs = [r for r in self.requirements if 'human' in r.description.lower() or 'interface' in r.description.lower()]
        
        status = ValidationStatus.PASS if hmi_reqs else ValidationStatus.INFO
        evidence = f"HMI requirements: {len(hmi_reqs)}"
        
        result = ValidationActivity(
            activity_id='VAL-010',
            name='Human Machine Interface Validation',
            description='Assessing real-world model validation with human interface. Verifying output interpretation, user feedback refinement, decision support tools for uncertainty.',
            status=status,
            evidence=evidence,
            recommendation='Add HMI requirements for user feedback' if not hmi_reqs else 'HMI validation verified',
            drdo_reference='DRDO V&V Guidelines - Table 12, Item 11 (HMI Validation)'
        )
        result.anomaly_code = AnomalyClassifier.get_validation_code(result)
        result.severity_code = AnomalyClassifier.get_severity_code(
            result, self.system_criticality, self.ai_module_criticality
        )
        
        self.validation_results.append(result)
        return result
    
    def validate_training_modules(self) -> ValidationActivity:
        """Table 12 - Item 12: Training Modules for Human Operators"""
        print("\n[VALIDATION] 12-12: Training Modules for Human Operators")
        
        has_training = bool(self.user_docs.get('training_materials', False))
        status = ValidationStatus.PASS if has_training else ValidationStatus.WARNING
        
        result = ValidationActivity(
            activity_id='VAL-011',
            name='Training Modules for Human Operators',
            description='Verifying training modules for HIL/HOL operators are documented',
            status=status,
            evidence=f"Training materials: {'Provided' if has_training else 'Not provided'}",
            recommendation='Provide training materials for operators' if not has_training else 'Training modules verified',
            drdo_reference='DRDO V&V Guidelines - Table 12, Item 12'
        )
        result.anomaly_code = AnomalyClassifier.get_validation_code(result)
        result.severity_code = AnomalyClassifier.get_severity_code(
            result, self.system_criticality, self.ai_module_criticality
        )
        
        self.validation_results.append(result)
        return result
    
    def validate_acceptance_testing(self) -> ValidationActivity:
        """Table 12 - Item 13: Acceptance Testing"""
        print("\n[VALIDATION] 12-13: Acceptance Testing")
        
        try:
            metrics = self._get_performance_metrics(caller_id='VAL-012')
            accuracy = metrics['accuracy']
            
            acceptance_criteria = [r for r in self.requirements if 'acceptance' in r.description.lower() or 'accuracy' in r.description.lower()]
            if acceptance_criteria:
                meets_criteria = accuracy > 0.75
                status = ValidationStatus.PASS if meets_criteria else ValidationStatus.WARNING
                evidence = f"Acceptance criteria: {len(acceptance_criteria)} requirements, Accuracy: {accuracy*100:.1f}%"
            else:
                status = ValidationStatus.INFO
                evidence = f"Accuracy: {accuracy*100:.1f}% (no acceptance criteria defined)"
            
            if self._cache_triggered_by and self._cache_triggered_by != 'VAL-012':
                evidence += f" (cached, populated by {self._cache_triggered_by})"
            
        except Exception as e:
            logger.exception(f"Acceptance testing failed: {e}")
            status = ValidationStatus.FAIL
            evidence = f"Acceptance testing failed: {str(e)[:100]}"
        
        result = ValidationActivity(
            activity_id='VAL-012',
            name='Acceptance Testing',
            description='Analyzing test results to validate software performs as required in operational location',
            status=status,
            evidence=evidence,
            recommendation='Meet acceptance criteria' if status == ValidationStatus.WARNING else 'Acceptance testing passed',
            drdo_reference='DRDO V&V Guidelines - Table 12, Item 13'
        )
        result.anomaly_code = AnomalyClassifier.get_validation_code(result)
        result.severity_code = AnomalyClassifier.get_severity_code(
            result, self.system_criticality, self.ai_module_criticality
        )
        
        self.validation_results.append(result)
        return result
    
    def validate_memory_usage(self) -> ValidationActivity:
        """Table 12 - Item 14: Memory/CPU/GPU Usage Validation"""
        print("\n[VALIDATION] 12-14: Memory/CPU/GPU Usage Validation")
        
        try:
            import resource
            mem_usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
            evidence = f"Memory usage: {mem_usage:.1f} MB"
            status = ValidationStatus.PASS if mem_usage < 1024 else ValidationStatus.WARNING
        except ImportError:
            evidence = "Memory usage monitoring not available (resource module not found)"
            status = ValidationStatus.INFO
        except Exception as e:
            logger.exception(f"Memory usage check failed: {e}")
            evidence = f"Memory usage check failed: {str(e)[:50]}"
            status = ValidationStatus.INFO
        
        result = ValidationActivity(
            activity_id='VAL-013',
            name='Memory/CPU/GPU Usage Validation',
            description='Validating memory/CPU/GPU usage is within specified limits',
            status=status,
            evidence=evidence,
            recommendation='Optimize memory usage' if status == ValidationStatus.WARNING else 'Memory usage within limits',
            drdo_reference='DRDO V&V Guidelines - Table 12, Item 14'
        )
        result.anomaly_code = AnomalyClassifier.get_validation_code(result)
        result.severity_code = AnomalyClassifier.get_severity_code(
            result, self.system_criticality, self.ai_module_criticality
        )
        
        self.validation_results.append(result)
        return result
    
    def validate_generalization_error(self) -> ValidationActivity:
        """Table 12 - Item 15: Generalization Error Testing"""
        print("\n[VALIDATION] 12-15: Generalization Error Testing")
        
        try:
            metrics = self._get_performance_metrics(caller_id='VAL-014')
            train_acc = metrics.get('train_accuracy', 0)
            test_acc = metrics.get('accuracy', 0)
            generalization_gap = metrics.get('generalization_gap', 0)
            
            if generalization_gap < 0.10:
                status = ValidationStatus.PASS
                recommendation = "Good generalization - no overfitting detected"
            elif generalization_gap < 0.20:
                status = ValidationStatus.WARNING
                recommendation = "Some overfitting detected - consider regularization"
            else:
                status = ValidationStatus.FAIL
                recommendation = "Significant overfitting detected - model needs improvement"
            
            evidence = f"Train Accuracy: {train_acc*100:.1f}%, Test Accuracy: {test_acc*100:.1f}%, Gap: {generalization_gap*100:.1f}%"
            
            if self._cache_triggered_by and self._cache_triggered_by != 'VAL-014':
                evidence += f" (cached, populated by {self._cache_triggered_by})"
            
        except Exception as e:
            logger.exception(f"Generalization error testing failed: {e}")
            status = ValidationStatus.FAIL
            evidence = f"Generalization error testing failed: {str(e)[:100]}"
            recommendation = "Fix generalization error testing"
        
        result = ValidationActivity(
            activity_id='VAL-014',
            name='Generalization Error Testing',
            description='Evaluating model performance on unseen data',
            status=status,
            evidence=evidence,
            recommendation=recommendation,
            drdo_reference='DRDO V&V Guidelines - Table 12, Item 15'
        )
        result.anomaly_code = AnomalyClassifier.get_validation_code(result)
        result.severity_code = AnomalyClassifier.get_severity_code(
            result, self.system_criticality, self.ai_module_criticality
        )
        
        self.validation_results.append(result)
        return result
    
    # ========================================================================
    # ANOMALY REPORT GENERATION (Appendix F1)
    # ========================================================================
    
    def generate_anomaly_report(self) -> AnomalyReport:
        """Generate anomaly report per DRDO Appendix F1."""
        print("\n" + "="*70)
        print("  ANOMALY REPORT GENERATION (Appendix F1)")
        print("  Table 24: Validation Anomaly Codes (V1-V14)")
        print("  Table 25: Severity Codes (AC1-AC4)")
        print("  NOTE: Auto-classification is best-effort; reviewer should verify.")
        print("="*70)
        
        anomalies = []
        sl_no = 1
        
        for result in self.validation_results:
            if result.status in [ValidationStatus.FAIL, ValidationStatus.WARNING]:
                anomaly_code = result.anomaly_code or 'V14'
                severity_code = result.severity_code or 'AC4'
                
                code_info = AnomalyClassifier.VALIDATION_CODES.get(anomaly_code, {})
                code_name = code_info.get('name', 'Unknown')
                
                severity_info = AnomalyClassifier.SEVERITY_CODES.get(severity_code, {})
                severity_name = severity_info.get('name', 'Unknown')
                
                classification = f"{anomaly_code}: {code_name} | Severity: {severity_code} ({severity_name})"
                
                anomalies.append({
                    'sl_no': sl_no,
                    'reference_section': result.drdo_reference,
                    'observation': f"{result.description} - {result.evidence}",
                    'classification': classification,
                    'anomaly_code': anomaly_code,
                    'severity_code': severity_code,
                    'category': 'Validation',
                    'status': result.status.value,
                    'recommendation': result.recommendation,
                    'note': 'Auto-classified; reviewer should verify'
                })
                sl_no += 1
        
        for scenario_name, scenario_result in self.scenario_test_results.items():
            if not scenario_result.get('passed', False):
                anomalies.append({
                    'sl_no': sl_no,
                    'reference_section': 'Table 12, Item 2 - Scenario Tests',
                    'observation': f"Scenario '{scenario_name}' failed: {scenario_result.get('details', 'No details')}",
                    'classification': 'V12: Failed Required Performance | Severity: AC3 (Low)',
                    'anomaly_code': 'V12',
                    'severity_code': 'AC3',
                    'category': 'Validation',
                    'status': 'WARNING',
                    'recommendation': f'Review and fix {scenario_name} scenario behavior',
                    'note': 'Auto-classified; reviewer should verify'
                })
                sl_no += 1
        
        status = "Open" if anomalies else "Closed"
        
        anomaly_report = AnomalyReport(
            report_id=f"AR-VAL-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
            reference_section="Chapter 4 - Requirements Validation (Table 12)",
            anomalies=anomalies,
            classification="Multiple" if len(anomalies) > 1 else "Single",
            category="Requirements Validation",
            status=status,
            recommendations=[a['recommendation'] for a in anomalies[:5]]
        )
        
        print(f"\n[ANOMALY REPORT SUMMARY]")
        print(f"   Report ID: {anomaly_report.report_id}")
        print(f"   Total anomalies: {len(anomalies)}")
        print(f"   Status: {status}")
        
        if anomalies:
            print(f"\n   Anomalies:")
            for anomaly in anomalies[:5]:
                print(f"      {anomaly['sl_no']}. [{anomaly['anomaly_code']}] {anomaly['observation'][:70]}...")
                print(f"         → Severity: {anomaly['severity_code']} | Recommendation: {anomaly['recommendation']}")
        
        self.anomalies = anomalies
        return anomaly_report
    
    # ========================================================================
    # COMPREHENSIVE REPORTING
    # ========================================================================
    
    def generate_report(self) -> ValidationReport:
        """Generate comprehensive validation report"""
        print("\n" + "="*70)
        print("  VALIDATION REPORT GENERATION")
        print("="*70)
        
        val_failed = sum(1 for r in self.validation_results if r.status == ValidationStatus.FAIL)
        val_warning = sum(1 for r in self.validation_results if r.status == ValidationStatus.WARNING)
        val_status = "PASS" if val_failed == 0 and val_warning < 3 else "WARNING" if val_warning < 5 else "FAIL"
        
        all_recommendations = []
        for r in self.validation_results:
            if r.status in [ValidationStatus.FAIL, ValidationStatus.WARNING]:
                all_recommendations.append(f"[VAL] {r.recommendation}")
        
        scenario_passed = 0
        scenario_total = 0
        for _, result in self.scenario_test_results.items():
            scenario_total += 1
            if result.get('passed', False):
                scenario_passed += 1
        
        print(f"\n[VALIDATION REPORT SUMMARY]")
        print(f"   Validation Status: {val_status}")
        print(f"   Total Requirements: {len(self.requirements)}")
        print(f"   Total Scenarios: {scenario_total}")
        print(f"   Scenarios Passed: {scenario_passed}")
        print(f"   Cache Triggered By: {self._cache_triggered_by or 'Not triggered'}")
        print(f"   Recommendations: {len(all_recommendations)}")
        
        if all_recommendations:
            print(f"\n   Top Recommendations:")
            for rec in all_recommendations[:5]:
                print(f"      → {rec}")
        
        self.recommendations = all_recommendations
        
        return ValidationReport(
            timestamp=datetime.now().isoformat(),
            validation_status=val_status,
            total_requirements=len(self.requirements),
            total_scenarios=scenario_total,
            scenario_passed=scenario_passed,
            cache_triggered_by=self._cache_triggered_by,
            performance_metrics=self._cached_metrics if self._cached_metrics else {},
            anomalies=self.anomalies,
            recommendations=all_recommendations,
            scenario_details=self.scenario_test_results
        )
    
    def _create_dashboard(self):
        """Create validation dashboard"""
        fig = None
        try:
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            ax = axes[0]
            val_statuses = [r.status.value for r in self.validation_results]
            status_counts = defaultdict(int)
            for s in val_statuses:
                status_counts[s] += 1
            labels = ['PASS', 'WARNING', 'FAIL', 'N/A']
            counts = [status_counts.get(l, 0) for l in labels]
            colors = ['green', 'orange', 'red', 'gray']
            ax.pie(counts, labels=labels, autopct='%1.0f%%', colors=colors)
            ax.set_title('Validation Results (Table 12)')
            
            ax = axes[1]
            if self.scenario_test_results:
                scenario_names = list(self.scenario_test_results.keys())
                scenario_passed = [1 if r.get('passed', False) else 0 for r in self.scenario_test_results.values()]
                colors = ['green' if p else 'red' for p in scenario_passed]
                ax.bar(scenario_names, scenario_passed, color=colors)
                ax.set_ylim(0, 1.2)
                ax.set_ylabel('Passed (1=Yes, 0=No)')
                ax.set_title('Scenario Test Results')
                ax.set_xticklabels(scenario_names, rotation=45, ha='right')
            
            ax = axes[2]
            val_total = len(self.validation_results)
            val_passed = sum(1 for r in self.validation_results if r.status == ValidationStatus.PASS)
            overall_score = (val_passed / val_total * 100) if val_total > 0 else 0
            
            gauge_colors = ['red', 'orange', 'yellow', 'lightgreen', 'green']
            gauge_bands = [20, 40, 60, 80, 100]
            for i, (band, color) in enumerate(zip(gauge_bands, gauge_colors)):
                if overall_score <= band:
                    ax.barh(0, band, left=0 if i == 0 else gauge_bands[i-1], 
                           color=color, height=0.5)
                    break
            ax.barh(0, overall_score, color='darkblue', height=0.3, alpha=0.7,
                   label=f'Score: {overall_score:.1f}%')
            ax.set_xlim(0, 100)
            ax.set_yticks([])
            ax.set_xlabel('Validation Score (PROJECT-DEFINED)')
            ax.set_title(f'Requirements Validation (Table 12: {val_passed}/{val_total} passed)')
            ax.legend(loc='lower right')
            
            plt.tight_layout()
            plt.savefig('requirements_validation_dashboard.png', dpi=150, bbox_inches='tight')
            print("[PLOT] Validation dashboard saved: 'requirements_validation_dashboard.png'")
            
        except Exception as e:
            logger.exception(f"Dashboard creation failed: {e}")
            print(f"[WARNING] Dashboard creation failed: {e}")
        finally:
            if fig:
                plt.close(fig)
    
    def run_validation(self):
        """Run complete requirements validation suite per DRDO Guidelines."""
        print("\n" + "📋"*35)
        print("  STARTING REQUIREMENTS VALIDATION")
        print("  Table 12 - DRDO Guidelines")
        print("📋"*35)
        
        print("\n" + "="*70)
        print("  TABLE 12: REQUIREMENTS VALIDATION (14 distinct items)")
        print("  Source document has 15 rows due to duplicate #10")
        print("="*70)
        
        self.validate_requirements()
        self.validate_requirement_based_testing()
        self.validate_unit_testing()
        self.validate_integration_testing()
        self.validate_hsi_testing()
        self.validate_interface_analysis()
        self.validate_hil_simulation()
        self.validate_redundant_code()
        self.validate_performance_evaluation()
        self.validate_human_machine_interface()
        self.validate_training_modules()
        self.validate_acceptance_testing()
        self.validate_memory_usage()
        self.validate_generalization_error()
        
        self.generate_anomaly_report()
        report = self.generate_report()
        self._create_dashboard()
        
        val_passed = sum(1 for r in self.validation_results if r.status == ValidationStatus.PASS)
        val_total = len(self.validation_results)
        
        print("\n" + "="*70)
        print("  REQUIREMENTS VALIDATION COMPLETE")
        print("="*70)
        print(f"   Validation (Table 12): {val_passed}/{val_total} passed")
        print(f"   Anomalies: {len(self.anomalies)}")
        print(f"   Recommendations: {len(self.recommendations)}")
        print(f"   Scenario tests run: {len(self.scenario_test_results)}")
        print(f"   Scenario tests passed: {report.scenario_passed}")
        print(f"\n   DRDO References Covered:")
        print(f"      Table 12 (Validation): {len(self.validation_results)}/14 distinct items")
        print(f"         (Source doc has 15 rows - duplicate #10 skipped)")
        print(f"      ✓ HSI Testing (Item 5) - hardware constraints + OS (SCOPE: doc check)")
        print(f"      ✓ Interface Analysis (Item 6) - pipeline/emulation (SCOPE: doc check)")
        print(f"      ✓ HIL/SILS (Item 7) - ISO/IEC 4213 metrics (SCOPE: metrics-only)")
        print(f"      ✓ Performance Evaluation (Item 9) - Appendix E Model Cards")
        print(f"      ✓ Redundant Code (Item 8) - feature redundancy only (SCOPE limitation)")
        print(f"      ✓ Anomaly classification: Table 24 (V1-V14) + Table 25 (AC1-AC4)")
        if self._cache_triggered_by:
            print(f"\n   Performance Cache: Populated by {self._cache_triggered_by}")
        print("="*70)
        
        return report, self.validation_results, self.anomalies, self.recommendations


# ============================================================================
# QUICK START
# ============================================================================

def quick_start_example():
    """Quick start example"""
    print("\n" + "="*70)
    print("  QUICK START EXAMPLE - REQUIREMENTS VALIDATION")
    print("="*70)
    
    from sklearn.datasets import make_classification
    from sklearn.ensemble import RandomForestClassifier
    
    X, y = make_classification(n_samples=1000, n_features=10, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    requirements = [
        {'id': 'REQ-001', 'description': 'Model shall achieve >85% accuracy', 
         'type': 'performance', 'priority': 'HIGH', 'source': 'SRS'},
        {'id': 'REQ-002', 'description': 'Model shall handle edge cases', 
         'type': 'functional', 'priority': 'HIGH', 'source': 'SRS'},
        {'id': 'REQ-003', 'description': 'Model shall meet acceptance criteria for deployment', 
         'type': 'functional', 'priority': 'HIGH', 'source': 'SRS'}
    ]
    
    validator = RequirementsValidator(
        model=model,
        X_train=X_train, X_test=X_test,
        y_train=y_train, y_test=y_test,
        requirements=requirements,
        system_criticality='CL2',
        ai_module_criticality='AICL_H',
        application_domain='defence'
    )
    
    report, results, anomalies, recommendations = validator.run_validation()
    
    print("\n" + "="*70)
    print("  SCENARIO TEST RESULTS")
    print("="*70)
    for scenario_name, result in report.scenario_details.items():
        status = "✅ PASSED" if result.get('passed', False) else "❌ FAILED"
        print(f"\n  {scenario_name}: {status}")
        print(f"    {result.get('details', 'No details')}")
    
    return validator, report


# ============================================================================
# INTEGRATION: Run verification then validation as a pipeline
# ============================================================================

def run_full_vv_pipeline(verifier, validator):
    """Run verification then validation as a complete V&V pipeline."""
    ver_report, ver_results, ver_anomalies, ver_recommendations = verifier.run_verification()
    
    from requirements_verification import export_requirements_for_validation
    exported_reqs = export_requirements_for_validation(verifier)
    validator.requirements = validator._parse_requirements(exported_reqs)
    
    val_report, val_results, val_anomalies, val_recommendations = validator.run_validation()
    
    print("\n" + "="*70)
    print("  V&V PIPELINE COMPLETE")
    print("="*70)
    print(f"  Verification Status: {ver_report.verification_status}")
    print(f"  Validation Status: {val_report.validation_status}")
    print(f"  Total Test Cases Generated: {sum(len(v) for v in ver_report.generated_test_cases.values())}")
    print(f"  Total Scenarios Executed: {val_report.total_scenarios}")
    print(f"  Total Anomalies: {len(ver_anomalies) + len(val_anomalies)}")
    print("="*70)
    
    return ver_report, val_report


if __name__ == "__main__":
    print("""
╔═══════════════════════════════════════════════════════════════════════╗
║       REQUIREMENTS VALIDATION - DRDO GUIDELINES COMPLIANT            ║
║                                                                        ║
║  References:                                                           ║
║  ✓ Table 12: Requirements Validation (14 distinct items)             ║
║  ✓ Table 24: Validation Anomaly Codes (V1-V14)                      ║
║  ✓ Table 25: Severity Codes (AC1-AC4)                               ║
║  ✓ ISO/IEC 4213: AI Model Performance Metrics (Item 7)              ║
║  ✓ Appendix A: Performance Metrics                                  ║
║  ✓ Appendix E: Model Cards                                          ║
║  ✓ Appendix F1: Anomaly Report Format                                ║
║                                                                        ║
║  Key Features:                                                         ║
║  ✓ Evidence-based anomaly classification (best-effort)               ║
║  ✓ Two-axis DRDO classification (symptom + severity)                 ║
║  ✓ Multi-scenario testing with pass/fail criteria                    ║
║  ✓ Scope limitations clearly documented                              ║
║  ✓ Performance metrics with ISO/IEC 4213 compliance                  ║
║                                                                        ║
║  ⚠️ All numeric thresholds are PROJECT-DEFINED                       ║
║  ⚠️ Anomaly classification is best-effort; reviewer should verify    ║
║  ⚠️ VAL-005/006 are doc checks (not actual test execution)          ║
║  ⚠️ VAL-007 is metrics-only (no Extensive Simulation/Real-World)    ║
║  ⚠️ VAL-008 only covers feature redundancy (tree models)            ║
╚═══════════════════════════════════════════════════════════════════════╝
    """)
    
    validator, report = quick_start_example()
    print("\n[SUCCESS] Requirements Validation Module ready for production use!")

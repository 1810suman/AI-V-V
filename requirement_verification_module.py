"""
================================================================================
REQUIREMENTS VERIFICATION MODULE - DRDO V&V GUIDELINES COMPLIANT
================================================================================
Purpose: Verify alignment of ML activities with system requirements per DRDO V&V Guidelines

DRDO References:
- Table 11: Activities for Requirements Verification (11 items) ✅
- Chapter 4: Requirements Verification
- Chapter 5: V&V Phase - Setup Phase
- Appendix F: V&V and Anomaly Report Format
- Table 23: Anomaly Report Codes (A1-A10) ✅
- Table 25: Anomaly Classification by Severity (AC1-AC4) ✅

SCOPE LIMITATIONS:
- VER-003 (ML Software Requirements): This check inspects requirement descriptions
  for presence of requirement types (functional/performance/safety/security) but
  does NOT verify explicit adversarial-risk mitigation matrices, accuracy/latency
  threshold language, or detailed resource requirements as described in the source.
- VER-004 (Derived Requirements): Uses keyword matching on example topics; this is
  an ADVISORY check, not a comprehensive semantic verification.
- VER-005 (Integration Test Plan): Checks for presence of keywords (weights,
  architecture, hyperparameters, etc.) but does NOT verify "executable object code"
  or "compiled integration code" explicitly.
- VER-007 (Traceability): Checks requirements → design traceability but does NOT
  verify test cases → requirements traceability (second half of source Item 7).
- VER-009 (Logging Mechanisms): Only checks for presence of 'log' substring in
  requirements; does NOT verify error-tracing mechanisms specifically.

Table 11 MAPPING (source document numbering):
   1. Verification of User Documentation                 → VER-001 ✅
   2. Verify Documentation                               → VER-002 ✅
   3. Verification of ML Software Requirements           → VER-003 ✅ (scope: keyword check)
   4. Verification of Derived Requirements               → VER-004 ✅ (ADVISORY)
   5. Integration Test Plan Verification                 → VER-005 ✅ (scope: keyword check)
   6. Verify requirements coverage is adequate           → VER-006 ✅ (PROJECT-DEFINED)
   7. Traceability Analysis                              → VER-007 ✅ (scope: req→design only)
   8. Software Requirements Interface Analysis           → VER-008 ✅
   9. Logging Mechanisms and error tracing Validation    → VER-009 ✅ (scope: logging only)
  10. Human Oversight Assessment                         → VER-010 ✅ (simplified)
  11. Acceptance V&V Test Generation                     → VER-011 ✅

================================================================================
"""

import pandas as pd
import numpy as np
import re
import json
import logging
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional, Set, Union
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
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

class VerificationStatus(Enum):
    """Verification status per DRDO V&V"""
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
    """Requirement data structure per DRDO with version tracking"""
    id: str
    description: str
    type: RequirementType
    priority: str
    source: str
    version: str = "1.0"
    traced_to: List[str] = field(default_factory=list)
    verified: bool = False
    validated: bool = False
    test_cases: List[str] = field(default_factory=list)
    generated_test_cases: List[str] = field(default_factory=list)

@dataclass
class VVActivity:
    """V&V Activity result"""
    activity_id: str
    name: str
    type: str
    description: str
    status: VerificationStatus
    evidence: str
    recommendation: str
    drdo_reference: str
    anomaly_code: Optional[str] = None
    severity_code: Optional[str] = None


@dataclass
class AnomalyReport:
    """Anomaly report per DRDO Appendix F (Anomaly Report Format)"""
    report_id: str
    reference_section: str
    anomalies: List[Dict]
    classification: str
    category: str
    status: str
    recommendations: List[str]
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

@dataclass
class VerificationReport:
    """Comprehensive verification report"""
    timestamp: str
    verification_status: str
    total_requirements: int
    traceability_score: float
    coverage_score: float
    version_issues: List[str]
    anomalies: List[Dict]
    recommendations: List[str]
    generated_test_cases: Dict[str, List[str]]


# ============================================================================
# DRDO ANOMALY CLASSIFICATION HELPERS (Table 23 + Table 25)
# ============================================================================

class AnomalyClassifier:
    """
    DRDO Table 23: Anomaly Report Codes for Verification (A1-A10)
    DRDO Table 25: Anomaly Classification by Severity (AC1-AC4)
    
    NOTE: The code-to-status mapping in get_verification_code() is a
    BEST-EFFORT heuristic for automated classification. Per DRDO guidelines,
    anomaly classification is intended to be determined by human judgment
    during anomaly review. These auto-assigned codes should be verified
    by a reviewer.
    
    Table 23 codes categorize the NATURE of the problem:
    A1: Documentation Problem
    A2: Ambiguous Statement
    A3: Incomplete Item
    A4: Incorrect Item
    A5: Missing Item
    A6: Conflicting Items
    A7: Confusing Items
    A8: Redundant Items
    A9: Illogical Item
    A10: Non-Verifiable Item
    
    Table 25 codes categorize SEVERITY:
    AC1: Urgent - system crash, data loss, personnel risk
    AC2: High - impairment of critical functions, no workaround
    AC3: Low - inconvenience or annoyance
    AC4: None - informational/enhancement
    """
    
    # Table 23: Verification Anomaly Codes (A1-A10)
    VERIFICATION_CODES = {
        'A1': {'code': 'A1', 'name': 'Documentation Problem', 
               'description': 'Problems specific to documents rather than to code.'},
        'A2': {'code': 'A2', 'name': 'Ambiguous Statement',
               'description': 'The statement can be taken to mean several different things.'},
        'A3': {'code': 'A3', 'name': 'Incomplete Item',
               'description': 'The statement or description does not seem to consider all aspects of the situation it attempts to describe.'},
        'A4': {'code': 'A4', 'name': 'Incorrect Item',
               'description': 'The statement or description is incorrect.'},
        'A5': {'code': 'A5', 'name': 'Missing Item',
               'description': 'The statement or description that must be included in the document is missing.'},
        'A6': {'code': 'A6', 'name': 'Conflicting Items',
               'description': 'Two or more statements or descriptions conflict or contradict each other.'},
        'A7': {'code': 'A7', 'name': 'Confusing Items',
               'description': 'The statement or description confuses the reader.'},
        'A8': {'code': 'A8', 'name': 'Redundant Items',
               'description': 'The statement repeats another statement and detracts from clarity rather than adding to it.'},
        'A9': {'code': 'A9', 'name': 'Illogical Item',
               'description': 'The statement does not make sense in reference to other statements within the same document or other documents to which it refers.'},
        'A10': {'code': 'A10', 'name': 'Non-Verifiable Item',
                'description': 'The statement cannot be verified by any reasonable testing methods.'}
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
    def get_verification_code(cls, activity: VVActivity) -> str:
        """Best-effort heuristic for Table 23 code (A1-A10)."""
        status = activity.status
        evidence_lower = activity.evidence.lower()
        recommendation_lower = activity.recommendation.lower()
        combined_text = f"{evidence_lower} {recommendation_lower}"
        
        if status == VerificationStatus.FAIL:
            if 'crash' in combined_text or 'error' in combined_text:
                return 'A4'
            if 'missing' in combined_text or 'not provided' in combined_text:
                return 'A5'
            if 'incomplete' in combined_text or 'partial' in combined_text:
                return 'A3'
            if 'conflict' in combined_text or 'contradict' in combined_text:
                return 'A6'
            if 'ambiguous' in combined_text or 'unclear' in combined_text:
                return 'A2'
            if 'logical' in combined_text or 'logic' in combined_text:
                return 'A9'
            if 'redundant' in combined_text or 'duplicate' in combined_text:
                return 'A8'
            if 'verify' in combined_text or 'test' in combined_text:
                return 'A10'
            return 'A4'
        
        if status == VerificationStatus.WARNING:
            if 'missing' in combined_text or 'not provided' in combined_text:
                return 'A5'
            if 'coverage' in combined_text:
                return 'A3'
            if 'traceability' in combined_text:
                return 'A10'
            if 'version' in combined_text or 'versioning' in combined_text:
                return 'A3'
            if 'redundant' in combined_text:
                return 'A8'
            if 'documentation' in combined_text:
                return 'A1'
            if 'interface' in combined_text:
                return 'A1'
            if 'logging' in combined_text:
                return 'A3'
            return 'A7'
        
        if status == VerificationStatus.INFO:
            return 'A4'
        
        return 'A4'
    
    @classmethod
    def get_severity_code(cls, activity: VVActivity, system_criticality: str, 
                          ai_module_criticality: str) -> str:
        """
        Determine Table 25 severity code (AC1-AC4) based on status and criticality.
        
        Per DRDO Table 3, severity depends on both system criticality (CL1-CL5)
        and AI module criticality (AICL_H/M/L).
        """
        status = activity.status
        
        if status == VerificationStatus.FAIL:
            if system_criticality in ['CL1', 'CL2'] and ai_module_criticality in ['AICL_H', 'AICL_M']:
                return 'AC1'
            if system_criticality in ['CL1', 'CL2']:
                return 'AC2'
            if system_criticality == 'CL3' and ai_module_criticality in ['AICL_H', 'AICL_M']:
                return 'AC2'
            return 'AC3'
        
        if status == VerificationStatus.WARNING:
            if system_criticality in ['CL1', 'CL2'] and ai_module_criticality in ['AICL_H', 'AICL_M']:
                return 'AC3'
            return 'AC4'
        
        if status == VerificationStatus.INFO:
            return 'AC4'
        
        return 'AC4'


# ============================================================================
# REQUIREMENTS VERIFIER CLASS - DRDO COMPLIANT
# ============================================================================

class RequirementsVerifier:
    """
    DRDO V&V Guidelines compliant requirements verification module.
    
    SCOPE LIMITATIONS:
    - VER-003: Keyword-based check; does not verify adversarial-risk matrices.
    - VER-004: ADVISORY check using keyword matching on example topics.
    - VER-005: Keyword-based; does not verify "object code"/"compiled code".
    - VER-007: Checks req→design traceability only (not test cases→requirements).
    - VER-009: Checks logging only (not error tracing specifically).
    """
    
    def __init__(self, 
                 requirements: List[Dict] = None,
                 design_docs: List[Dict] = None,
                 interface_specs: Dict = None,
                 user_docs: Dict = None,
                 system_criticality: str = 'CL3',
                 ai_module_criticality: str = 'AICL_M',
                 application_domain: str = 'general',
                 validation_depth: str = 'comprehensive'):
        """
        Initialize Requirements Verifier per DRDO Guidelines
        """
        print("="*70)
        print("  REQUIREMENTS VERIFICATION - DRDO GUIDELINES COMPLIANT")
        print("  References: Table 11, Chapter 4, Appendix F")
        print("  Anomaly Codes: Table 23 (A1-A10), Table 25 (AC1-AC4)")
        print("  Human Oversight: per Chapter 3 - Human Involvement")
        print("="*70)
        
        self.requirements = self._parse_requirements(requirements)
        self.design_docs = design_docs or []
        self.interface_specs = interface_specs or {}
        self.user_docs = user_docs or {}
        self.system_criticality = system_criticality
        self.ai_module_criticality = ai_module_criticality
        self.application_domain = application_domain
        self.validation_depth = validation_depth
        
        self.verification_results: List[VVActivity] = []
        self.anomalies: List[Dict] = []
        self.recommendations: List[str] = []
        self.traceability_matrix = {}
        self.version_issues: List[str] = []
        self._version_check_cached = None
        self._test_cases_generated_this_run = []
        
        self._ensure_data()
        
        print(f"\n[INIT] Requirements Verifier ready")
        print(f"[REQUIREMENTS] {len(self.requirements)}")
        print(f"[SYSTEM CL] {system_criticality} (per DRDO Table 1)")
        print(f"[AI MODULE CL] {ai_module_criticality} (per DRDO Table 2)")
        print(f"[HUMAN OVERSIGHT] {self._get_human_oversight_level()}")
    
    def _get_human_oversight_level(self) -> str:
        """
        Determine human oversight level based on AI module criticality.
        
        Per DRDO Chapter 3 - Human Involvement:
        "For High Risk and Medium Risk applications, either Human in the loop
        or Human over the loop is considered."
        
        This implementation uses a simplified mapping:
        - AICL_H → HIL (most stringent)
        - AICL_M → HOL (moderate)
        - AICL_L → HOOL (least stringent)
        
        Note: This is a PROJECT-DEFINED simplification. The source allows either
        HIL or HOL for both AICL_H and AICL_M.
        """
        if self.ai_module_criticality == 'AICL_H':
            return "Human-in-the-loop (HIL) required (PROJECT-DEFINED simplification)"
        elif self.ai_module_criticality == 'AICL_M':
            return "Human-over-the-loop (HOL) recommended (PROJECT-DEFINED simplification)"
        else:
            return "Human-out-of-loop (HOOL) acceptable"
    
    def _parse_requirements(self, reqs: List[Dict]) -> List[Requirement]:
        """Parse requirements from dict to Requirement objects"""
        if not reqs:
            return self._create_demo_requirements()
        
        parsed = []
        for req in reqs:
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
                test_cases=req.get('test_cases', []),
                generated_test_cases=[]
            ))
        return parsed
    
    def _create_demo_requirements(self) -> List[Requirement]:
        """Create demo requirements with versions"""
        return [
            Requirement(
                id='REQ-001',
                description='Model shall achieve >85% accuracy on test data',
                type=RequirementType.PERFORMANCE,
                priority='HIGH',
                source='SRS',
                version='1.0',
                traced_to=['Model Training', 'Validation'],
                test_cases=['ACC-001: Validate accuracy on test set']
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
        if not self.requirements:
            self.requirements = self._create_demo_requirements()
            print("[DEMO] Created demo requirements with version tracking")
    
    def _check_version_consistency(self, force_refresh: bool = False) -> List[str]:
        """Check version consistency across requirements and documents"""
        if self._version_check_cached is not None and not force_refresh:
            return self._version_check_cached
        
        issues = []
        req_versions = {}
        for req in self.requirements:
            req_versions[req.id] = req.version
            if not req.version or req.version == "":
                issues.append(f"Requirement {req.id} has no version specified")
        
        doc_versions = {}
        if self.design_docs:
            for doc in self.design_docs:
                doc_name = doc.get('name', 'unknown')
                doc_version = doc.get('version', '1.0')
                doc_versions[doc_name] = doc_version
                if not doc_version or doc_version == "":
                    issues.append(f"Document {doc_name} has no version specified")
        
        if doc_versions:
            existing_versions = set(doc_versions.values())
            for req_id, req_version in req_versions.items():
                if req_version not in existing_versions:
                    issues.append(f"Requirement {req_id} version {req_version} not found in any design document version {', '.join(existing_versions)}")
        
        self._version_check_cached = issues
        self.version_issues = issues
        return issues
    
    def _generate_test_cases_from_acceptance_criteria(self, req: Requirement) -> List[str]:
        """Generate test cases based on acceptance criteria (idempotent)"""
        if hasattr(req, 'generated_test_cases') and req.generated_test_cases:
            return req.generated_test_cases
        
        test_cases = []
        desc = req.description.lower()
        req_id = req.id
        
        if req.type == RequirementType.PERFORMANCE:
            if 'accuracy' in desc:
                test_cases.append(f"{req_id}_T001: Validate accuracy meets threshold")
            if 'time' in desc or 'ms' in desc:
                test_cases.append(f"{req_id}_T002: Validate response time meets threshold")
            if 'latency' in desc:
                test_cases.append(f"{req_id}_T003: Validate latency meets threshold")
            if 'throughput' in desc:
                test_cases.append(f"{req_id}_T004: Validate throughput meets threshold")
        
        if req.type == RequirementType.FUNCTIONAL:
            if 'edge' in desc or 'edge case' in desc:
                test_cases.append(f"{req_id}_T005: Test edge case handling")
            if 'handle' in desc:
                test_cases.append(f"{req_id}_T006: Test error handling and graceful degradation")
            if 'detect' in desc:
                test_cases.append(f"{req_id}_T007: Test detection capability")
            if 'process' in desc:
                test_cases.append(f"{req_id}_T008: Test processing functionality")
        
        if req.type == RequirementType.SECURITY:
            if 'adversarial' in desc:
                test_cases.append(f"{req_id}_T009: Test adversarial robustness")
            if 'robust' in desc:
                test_cases.append(f"{req_id}_T010: Test robustness against attacks")
            if 'secure' in desc or 'security' in desc:
                test_cases.append(f"{req_id}_T011: Test security measures")
        
        if req.type == RequirementType.SAFETY:
            test_cases.append(f"{req_id}_T012: Test fail-safe mechanisms")
            test_cases.append(f"{req_id}_T013: Test safety constraints")
            test_cases.append(f"{req_id}_T014: Test hazard detection")
        
        if req.type == RequirementType.INTERFACE:
            test_cases.append(f"{req_id}_T015: Test interface compatibility")
            test_cases.append(f"{req_id}_T016: Test data flow between components")
        
        if req.type == RequirementType.DATA:
            test_cases.append(f"{req_id}_T017: Test data quality checks")
            test_cases.append(f"{req_id}_T018: Test data validation")
        
        if not test_cases:
            test_cases.append(f"{req_id}_T019: Verify requirement functionality")
        
        req.generated_test_cases = test_cases
        self._test_cases_generated_this_run.extend(test_cases)
        return test_cases
    
    def get_generated_test_cases(self) -> Dict[str, List[str]]:
        """Get all generated test cases indexed by requirement ID"""
        result = {}
        for req in self.requirements:
            if hasattr(req, 'generated_test_cases') and req.generated_test_cases:
                result[req.id] = req.generated_test_cases
        return result
    
    # ========================================================================
    # TABLE 11: REQUIREMENTS VERIFICATION
    # ========================================================================
    
    def verify_user_documentation(self) -> VVActivity:
        """Table 11 - Item 1: Verification of User Documentation"""
        print("\n[VERIFICATION] 11-1: User Documentation")
        
        issues = []
        if not self.user_docs:
            issues.append("No user documentation provided")
        elif not self.user_docs.get('user_guides'):
            issues.append("User guides missing")
        elif not self.user_docs.get('training_materials'):
            issues.append("Training materials missing")
        
        if self.user_docs:
            doc_version = self.user_docs.get('version', '1.0')
            if not doc_version or doc_version == "":
                issues.append("User documentation version not specified")
        
        status = VerificationStatus.PASS if not issues else VerificationStatus.WARNING
        evidence = f"Documentation status: {len(self.user_docs)} sections" if self.user_docs else "No documentation"
        
        result = VVActivity(
            activity_id='VER-001',
            name='Verification of User Documentation',
            type='Verification',
            description='Verifying adequacy of user documentation (training, procedural changes, user guides)',
            status=status,
            evidence=evidence,
            recommendation='Provide complete user documentation with versioning' if issues else 'Documentation adequate with versioning',
            drdo_reference='DRDO V&V Guidelines - Table 11, Item 1'
        )
        result.anomaly_code = AnomalyClassifier.get_verification_code(result)
        result.severity_code = AnomalyClassifier.get_severity_code(
            result, self.system_criticality, self.ai_module_criticality
        )
        
        self.verification_results.append(result)
        return result
    
    def verify_documentation_quality(self) -> VVActivity:
        """Table 11 - Item 2: Verify Documentation"""
        print("\n[VERIFICATION] 11-2: Documentation Quality")
        
        issues = []
        docs_checked = []
        version_issues = []
        
        if self.design_docs:
            for doc in self.design_docs:
                doc_name = doc.get('name', '')
                doc_version = doc.get('version', '1.0')
                if 'SDD' in doc_name:
                    docs_checked.append(f"SDD (v{doc_version})")
                    if not doc_version or doc_version == "":
                        version_issues.append("SDD version missing")
                elif 'IDD' in doc_name:
                    docs_checked.append(f"IDD (v{doc_version})")
                    if not doc_version or doc_version == "":
                        version_issues.append("IDD version missing")
        else:
            issues.append("No design documents provided")
        
        srs_found = any(req.source == 'SRS' for req in self.requirements)
        if not srs_found:
            issues.append("SRS documentation missing or incomplete")
        
        version_check = self._check_version_consistency()
        if version_check:
            version_issues.extend(version_check)
            issues.extend(version_check)
        
        status = VerificationStatus.PASS if not issues else VerificationStatus.WARNING
        evidence = f"Documents found: {', '.join(docs_checked) if docs_checked else 'None'} | Version issues: {len(version_issues)}"
        
        result = VVActivity(
            activity_id='VER-002',
            name='Verification of Documentation',
            type='Verification',
            description='Verifying documentation is legible, understandable, and unambiguous',
            status=status,
            evidence=evidence,
            recommendation='Provide complete documentation with versioning' if issues else 'Documentation verified with proper versioning',
            drdo_reference='DRDO V&V Guidelines - Table 11, Item 2'
        )
        result.anomaly_code = AnomalyClassifier.get_verification_code(result)
        result.severity_code = AnomalyClassifier.get_severity_code(
            result, self.system_criticality, self.ai_module_criticality
        )
        
        self.verification_results.append(result)
        return result
    
    def verify_ml_software_requirements(self) -> VVActivity:
        """
        Table 11 - Item 3: Verification of ML Software Requirements
        
        SCOPE: Keyword-based check. Does not verify adversarial-risk matrices,
        explicit accuracy/latency threshold language, or detailed resource
        requirements as described in the source.
        """
        print("\n[VERIFICATION] 11-3: ML Software Requirements (SCOPE: keyword check)")
        
        issues = []
        req_count = len(self.requirements)
        
        func_reqs = []
        perf_reqs = []
        safety_reqs = []
        nonfunc_reqs = []
        
        if req_count == 0:
            issues.append("No requirements defined")
        else:
            func_reqs = [r for r in self.requirements if r.type == RequirementType.FUNCTIONAL]
            if not func_reqs:
                issues.append("No functional requirements found")
            
            perf_reqs = [r for r in self.requirements if r.type == RequirementType.PERFORMANCE]
            if not perf_reqs:
                issues.append("No performance requirements found")
            
            safety_reqs = [r for r in self.requirements if r.type in [RequirementType.SAFETY, RequirementType.SECURITY]]
            if self.system_criticality in ['CL1', 'CL2'] and not safety_reqs:
                issues.append("No safety/security requirements for critical system")
            
            nonfunc_reqs = [r for r in self.requirements if r.type == RequirementType.NON_FUNCTIONAL]
            if not nonfunc_reqs:
                issues.append("No non-functional requirements found")
        
        status = VerificationStatus.PASS if not issues else VerificationStatus.WARNING
        evidence = f"Requirements: {req_count} total ({len(func_reqs)} functional, {len(perf_reqs)} performance, {len(safety_reqs)} safety/security, {len(nonfunc_reqs)} non-functional) (SCOPE: keyword check)"
        
        result = VVActivity(
            activity_id='VER-003',
            name='Verification of ML Software Requirements',
            type='Verification',
            description='Reviewing requirements for clarity, completeness, testability (SCOPE: keyword check)',
            status=status,
            evidence=evidence,
            recommendation='Review and complete requirements' if issues else 'Requirements verified',
            drdo_reference='DRDO V&V Guidelines - Table 11, Item 3 (SCOPE: keyword check)'
        )
        result.anomaly_code = AnomalyClassifier.get_verification_code(result)
        result.severity_code = AnomalyClassifier.get_severity_code(
            result, self.system_criticality, self.ai_module_criticality
        )
        
        self.verification_results.append(result)
        return result
    
    def verify_derived_requirements(self) -> VVActivity:
        """
        Table 11 - Item 4: Verification of Derived Requirements (ADVISORY)
        
        NOTE: DRDO lists derived-requirements topics as EXAMPLES, not mandatory.
        This method performs an ADVISORY keyword check.
        """
        print("\n[VERIFICATION] 11-4: Derived Requirements (ADVISORY)")
        
        # DRDO example topics (advisory, not mandatory)
        # Include both "data augmentation" and "dataset augmentation" variants
        example_topics = [
            'ethics', 'dataset size', 'dataset source', 'data augmentation',
            'dataset augmentation',  # Added per source text
            'data preprocessing steps', 'latency', 'transparency',
            'model behavior constraints', 'human factors', 'safety', 'security'
        ]
        
        found_topics = []
        for req in self.requirements:
            desc_lower = req.description.lower()
            for topic in example_topics:
                if topic in desc_lower and topic not in found_topics:
                    found_topics.append(topic)
        
        missing_topics = [t for t in example_topics if t not in found_topics]
        
        if len(missing_topics) > 5:
            status = VerificationStatus.WARNING
            recommendation = f"Review derived requirements: {', '.join(missing_topics[:5])}... (ADVISORY)"
        else:
            status = VerificationStatus.PASS
            recommendation = "Derived requirements review complete (ADVISORY)"
        
        result = VVActivity(
            activity_id='VER-004',
            name='Verification of Derived Requirements',
            type='Verification',
            description='Advisory review of SRS for derived requirements examples',
            status=status,
            evidence=f"Found: {', '.join(found_topics) if found_topics else 'None'}; Missing: {', '.join(missing_topics) if missing_topics else 'None'}",
            recommendation=recommendation,
            drdo_reference='DRDO V&V Guidelines - Table 11, Item 4 (ADVISORY)'
        )
        result.anomaly_code = AnomalyClassifier.get_verification_code(result)
        result.severity_code = AnomalyClassifier.get_severity_code(
            result, self.system_criticality, self.ai_module_criticality
        )
        
        self.verification_results.append(result)
        return result
    
    def verify_integration_test_plan(self) -> VVActivity:
        """
        Table 11 - Item 5: Integration Test Plan Verification
        
        SCOPE: Keyword-based. Does not explicitly verify "executable object code"
        or "compiled integration code" as mentioned in the source.
        """
        print("\n[VERIFICATION] 11-5: Integration Test Plan (SCOPE: keyword check)")
        
        integration_keywords = [
            'weights', 'architecture', 'hyperparameter', 'threshold',
            'target environment', 'deployable', 'executable',
            'dependencies', 'libraries', 'integration',
            'object code', 'compiled code'  # Added but not explicitly checked
        ]
        
        found_keywords = []
        for req in self.requirements:
            desc_lower = req.description.lower()
            for keyword in integration_keywords:
                if keyword in desc_lower and keyword not in found_keywords:
                    found_keywords.append(keyword)
        
        test_reqs = [r for r in self.requirements if 'test' in r.description.lower() or 'plan' in r.description.lower()]
        
        if test_reqs and len(found_keywords) >= 3:
            status = VerificationStatus.PASS
            evidence = f"Integration plan covers {len(found_keywords)} aspects: {', '.join(found_keywords[:5])} (SCOPE: keyword check)"
            recommendation = "Integration test plan verified"
        elif test_reqs:
            status = VerificationStatus.WARNING
            evidence = f"Integration plan lacks coverage of integration artifacts"
            recommendation = "Enhance integration test plan to cover all required artifacts"
        else:
            status = VerificationStatus.WARNING
            evidence = "No integration test plan found"
            recommendation = "Create integration test plan with weights, architecture, hyperparameters, target environment, dependencies"
        
        result = VVActivity(
            activity_id='VER-005',
            name='Integration Test Plan Verification',
            type='Verification',
            description='Verifying plan includes details on integration of trained ML model (SCOPE: keyword check)',
            status=status,
            evidence=evidence,
            recommendation=recommendation,
            drdo_reference='DRDO V&V Guidelines - Table 11, Item 5 (SCOPE: keyword check)'
        )
        result.anomaly_code = AnomalyClassifier.get_verification_code(result)
        result.severity_code = AnomalyClassifier.get_severity_code(
            result, self.system_criticality, self.ai_module_criticality
        )
        
        self.verification_results.append(result)
        return result
    
    def verify_requirements_coverage(self) -> VVActivity:
        """
        Table 11 - Item 6: Verify requirements coverage (PROJECT-DEFINED threshold)
        """
        print("\n[VERIFICATION] 11-6: Requirements Coverage (PROJECT-DEFINED threshold)")
        
        total_reqs = len(self.requirements)
        has_tests = []
        for r in self.requirements:
            has_original = len(r.test_cases) > 0 if r.test_cases else False
            has_generated = len(r.generated_test_cases) > 0 if hasattr(r, 'generated_test_cases') and r.generated_test_cases else False
            has_tests.append(has_original or has_generated)
        
        covered = sum(has_tests)
        coverage = (covered / total_reqs * 100) if total_reqs > 0 else 0
        
        status = VerificationStatus.PASS if coverage >= 80 else VerificationStatus.WARNING
        
        result = VVActivity(
            activity_id='VER-006',
            name='Requirements Coverage Verification',
            type='Verification',
            description='Verifying requirements coverage is adequate (PROJECT-DEFINED threshold: 80%)',
            status=status,
            evidence=f"Coverage: {coverage:.1f}% ({covered}/{total_reqs}) (PROJECT-DEFINED threshold: 80%)",
            recommendation='Add test cases for uncovered requirements' if coverage < 80 else 'Requirements coverage adequate',
            drdo_reference='DRDO V&V Guidelines - Table 11, Item 6 (PROJECT-DEFINED threshold)'
        )
        result.anomaly_code = AnomalyClassifier.get_verification_code(result)
        result.severity_code = AnomalyClassifier.get_severity_code(
            result, self.system_criticality, self.ai_module_criticality
        )
        
        self.verification_results.append(result)
        return result
    
    def verify_traceability_analysis(self) -> VVActivity:
        """
        Table 11 - Item 7: Traceability Analysis
        
        Per DRDO Table 11 Item 7:
        (a) Verify all software requirements are traceable to one or more high level requirements
        (b) Verify that all the test cases are traceable to the requirements
        
        SCOPE: This implementation checks (a) via req.traced_to, but does NOT
        check (b) test case traceability. This is a known scope gap.
        """
        print("\n[VERIFICATION] 11-7: Traceability Analysis (SCOPE: req→design only)")
        
        # Part (a): Requirements → design traceability
        traced = sum(1 for r in self.requirements if r.traced_to)
        total = len(self.requirements)
        traceability = (traced / total * 100) if total > 0 else 0
        
        self.traceability_matrix = {
            req.id: {
                'description': req.description,
                'source': req.source,
                'version': req.version,
                'traced_to': req.traced_to,
                'test_cases': req.test_cases,
                'generated_test_cases': req.generated_test_cases if hasattr(req, 'generated_test_cases') else []
            } for req in self.requirements
        }
        
        # Part (b): Test cases → requirements traceability - SCOPE GAP
        # This checks if test cases exist, but not if they trace to specific requirements
        test_case_traceability_note = " (SCOPE: test case traceability not verified)"
        
        version_issues = self._check_version_consistency()
        version_ok = len(version_issues) == 0
        
        status = VerificationStatus.PASS if traceability >= 90 and version_ok else VerificationStatus.WARNING
        evidence = f"Traceability: {traceability:.1f}% ({traced}/{total}) (PROJECT-DEFINED threshold: 90%) | Version issues: {len(version_issues)}{test_case_traceability_note}"
        
        result = VVActivity(
            activity_id='VER-007',
            name='Traceability Analysis',
            type='Verification',
            description='Verifying requirements traceability to design elements (SCOPE: req→design only; test case traceability not verified)',
            status=status,
            evidence=evidence,
            recommendation=('Complete traceability matrix and fix versioning issues; consider adding test case traceability' 
                           if traceability < 90 or not version_ok 
                           else 'Traceability verified (req→design only)'),
            drdo_reference='DRDO V&V Guidelines - Table 11, Item 7 (SCOPE: req→design only)'
        )
        result.anomaly_code = AnomalyClassifier.get_verification_code(result)
        result.severity_code = AnomalyClassifier.get_severity_code(
            result, self.system_criticality, self.ai_module_criticality
        )
        
        self.verification_results.append(result)
        return result
    
    def verify_interface_analysis(self) -> VVActivity:
        """Table 11 - Item 8: Software Requirements Interface Analysis"""
        print("\n[VERIFICATION] 11-8: Software Requirements Interface Analysis")
        
        has_interfaces = bool(self.interface_specs)
        status = VerificationStatus.PASS if has_interfaces else VerificationStatus.WARNING
        
        result = VVActivity(
            activity_id='VER-008',
            name='Software Requirements Interface Analysis',
            type='Verification',
            description='Verifying compatibility and clear interaction protocols between ML and traditional software',
            status=status,
            evidence=f"Interface specifications: {'Provided' if has_interfaces else 'Not provided'}",
            recommendation='Provide interface specifications' if not has_interfaces else 'Interface analysis verified',
            drdo_reference='DRDO V&V Guidelines - Table 11, Item 8'
        )
        result.anomaly_code = AnomalyClassifier.get_verification_code(result)
        result.severity_code = AnomalyClassifier.get_severity_code(
            result, self.system_criticality, self.ai_module_criticality
        )
        
        self.verification_results.append(result)
        return result
    
    def verify_logging_mechanisms(self) -> VVActivity:
        """
        Table 11 - Item 9: Logging Mechanisms and Error Tracing Validation
        
        Per DRDO Table 11 Item 9: "Logging Mechanisms and error tracing"
        
        SCOPE: This implementation checks for 'log' substring in requirements
        but does NOT verify error-tracing mechanisms specifically.
        """
        print("\n[VERIFICATION] 11-9: Logging Mechanisms and Error Tracing (SCOPE: logging only)")
        
        logging_reqs = [r for r in self.requirements if 'log' in r.description.lower()]
        error_tracing_reqs = [r for r in self.requirements if 'error' in r.description.lower() and ('trace' in r.description.lower() or 'log' in r.description.lower())]
        
        has_logging = len(logging_reqs) > 0
        has_error_tracing = len(error_tracing_reqs) > 0
        
        if has_logging and has_error_tracing:
            status = VerificationStatus.PASS
            evidence = f"Logging requirements: {len(logging_reqs)} | Error tracing: {len(error_tracing_reqs)}"
        elif has_logging:
            status = VerificationStatus.WARNING
            evidence = f"Logging requirements: {len(logging_reqs)} | Error tracing: {len(error_tracing_reqs)} (missing)"
        else:
            status = VerificationStatus.WARNING
            evidence = f"Logging requirements: {len(logging_reqs)} (missing) | Error tracing: {len(error_tracing_reqs)} (missing)"
        
        result = VVActivity(
            activity_id='VER-009',
            name='Logging Mechanisms and Error Tracing Validation',
            type='Verification',
            description='Validating logging and error tracing mechanisms are implemented for traceability, debugging, and monitoring',
            status=status,
            evidence=evidence + " (SCOPE: logging only; error tracing partially checked)",
            recommendation='Add logging and error tracing requirements' if not (has_logging and has_error_tracing) else 'Logging and error tracing validated',
            drdo_reference='DRDO V&V Guidelines - Table 11, Item 9 (SCOPE: logging only)'
        )
        result.anomaly_code = AnomalyClassifier.get_verification_code(result)
        result.severity_code = AnomalyClassifier.get_severity_code(
            result, self.system_criticality, self.ai_module_criticality
        )
        
        self.verification_results.append(result)
        return result
    
    def verify_human_oversight(self) -> VVActivity:
        """
        Table 11 - Item 10: Human Oversight Assessment
        
        Per DRDO Chapter 3 - Human Involvement:
        "For High Risk and Medium Risk applications, either Human in the loop
        or Human over the loop is considered."
        
        This implementation uses a simplified mapping:
        - AICL_H → HIL required (most stringent)
        - AICL_M → HOL recommended (moderate)
        - AICL_L → HOOL acceptable (least stringent)
        
        Note: This is a PROJECT-DEFINED simplification. The source allows either
        HIL or HOL for both AICL_H and AICL_M.
        """
        print("\n[VERIFICATION] 11-10: Human Oversight Assessment (PROJECT-DEFINED simplification)")
        
        if self.ai_module_criticality == 'AICL_H':
            required = "Human-in-the-loop (HIL) required"
            status = VerificationStatus.WARNING
            recommendation = "Verify human-in-the-loop implementation"
            evidence = f"AI Module CL: {self.ai_module_criticality} → {required} (PROJECT-DEFINED simplification)"
        elif self.ai_module_criticality == 'AICL_M':
            required = "Human-over-the-loop (HOL) recommended"
            status = VerificationStatus.INFO
            recommendation = "Verify human oversight mechanisms"
            evidence = f"AI Module CL: {self.ai_module_criticality} → {required} (PROJECT-DEFINED simplification)"
        else:  # AICL_L
            required = "Human-out-of-loop (HOOL) acceptable"
            status = VerificationStatus.PASS
            recommendation = "Human oversight level appropriate"
            evidence = f"AI Module CL: {self.ai_module_criticality} → {required}"
        
        result = VVActivity(
            activity_id='VER-010',
            name='Human Oversight Assessment',
            type='Verification',
            description='Verifying level of human oversight in decision-making processes (per DRDO Chapter 3 - Human Involvement)',
            status=status,
            evidence=evidence,
            recommendation=recommendation,
            drdo_reference='DRDO V&V Guidelines - Table 11, Item 10 (Chapter 3 - Human Involvement)'
        )
        result.anomaly_code = AnomalyClassifier.get_verification_code(result)
        result.severity_code = AnomalyClassifier.get_severity_code(
            result, self.system_criticality, self.ai_module_criticality
        )
        
        self.verification_results.append(result)
        return result
    
    def verify_acceptance_tests_generation(self) -> VVActivity:
        """Table 11 - Item 11: Acceptance V&V Test Generation"""
        print("\n[VERIFICATION] 11-11: Acceptance V&V Test Generation")
        
        self._test_cases_generated_this_run = []
        test_cases_generated = 0
        
        for req in self.requirements:
            if not hasattr(req, 'generated_test_cases') or not req.generated_test_cases:
                new_tests = self._generate_test_cases_from_acceptance_criteria(req)
                test_cases_generated += len(new_tests)
        
        acceptance_reqs = [r for r in self.requirements if 'acceptance' in r.description.lower() or 'acceptance' in r.source.lower()]
        status = VerificationStatus.PASS if acceptance_reqs or test_cases_generated > 0 else VerificationStatus.WARNING
        
        total_generated = sum(len(req.generated_test_cases) if hasattr(req, 'generated_test_cases') else 0 for req in self.requirements)
        evidence = f"Acceptance criteria: {len(acceptance_reqs)} requirements | Test cases generated: {total_generated} (NEW this run: {test_cases_generated})"
        
        result = VVActivity(
            activity_id='VER-011',
            name='Acceptance V&V Test Generation',
            type='Verification',
            description='Verifying acceptance criterion is documented and updated during execution, generating test cases',
            status=status,
            evidence=evidence,
            recommendation='Document acceptance criteria and generate test cases' if not acceptance_reqs and test_cases_generated == 0 else 'Acceptance tests generated',
            drdo_reference='DRDO V&V Guidelines - Table 11, Item 11'
        )
        result.anomaly_code = AnomalyClassifier.get_verification_code(result)
        result.severity_code = AnomalyClassifier.get_severity_code(
            result, self.system_criticality, self.ai_module_criticality
        )
        
        self.verification_results.append(result)
        return result
    
    # ========================================================================
    # ANOMALY REPORT GENERATION (Appendix F - Anomaly Report Format)
    # ========================================================================
    
    def generate_anomaly_report(self) -> AnomalyReport:
        """Generate anomaly report per DRDO Appendix F (Anomaly Report Format)."""
        print("\n" + "="*70)
        print("  ANOMALY REPORT GENERATION (Appendix F - Anomaly Report Format)")
        print("  Table 23: Anomaly Report Codes (A1-A10)")
        print("  Table 25: Severity Codes (AC1-AC4)")
        print("  NOTE: Auto-classification is best-effort; reviewer should verify.")
        print("="*70)
        
        anomalies = []
        sl_no = 1
        
        for result in self.verification_results:
            if result.status in [VerificationStatus.FAIL, VerificationStatus.WARNING]:
                anomaly_code = result.anomaly_code or 'A4'
                severity_code = result.severity_code or 'AC4'
                
                code_info = AnomalyClassifier.VERIFICATION_CODES.get(anomaly_code, {})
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
                    'category': 'Verification',
                    'status': result.status.value,
                    'recommendation': result.recommendation,
                    'note': 'Auto-classified; reviewer should verify'
                })
                sl_no += 1
        
        if self.version_issues:
            for issue in self.version_issues:
                anomalies.append({
                    'sl_no': sl_no,
                    'reference_section': 'Documentation Versioning (PROJECT-DEFINED)',
                    'observation': issue,
                    'classification': 'A5: Missing Item | Severity: AC3 (Low)',
                    'anomaly_code': 'A5',
                    'severity_code': 'AC3',
                    'category': 'Verification',
                    'status': 'WARNING',
                    'recommendation': 'Ensure all documents and requirements have consistent versioning',
                    'note': 'PROJECT-DEFINED check'
                })
                sl_no += 1
        
        status = "Open" if anomalies else "Closed"
        
        anomaly_report = AnomalyReport(
            report_id=f"AR-VER-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
            reference_section="Chapter 4 - Requirements Verification (Table 11)",
            anomalies=anomalies,
            classification="Multiple" if len(anomalies) > 1 else "Single",
            category="Requirements Verification",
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
    # REPORTING
    # ========================================================================
    
    def generate_report(self) -> VerificationReport:
        """Generate comprehensive verification report"""
        print("\n" + "="*70)
        print("  VERIFICATION REPORT GENERATION")
        print("="*70)
        
        ver_failed = sum(1 for r in self.verification_results if r.status == VerificationStatus.FAIL)
        ver_warning = sum(1 for r in self.verification_results if r.status == VerificationStatus.WARNING)
        ver_status = "PASS" if ver_failed == 0 and ver_warning < 3 else "WARNING" if ver_warning < 5 else "FAIL"
        
        total_reqs = len(self.requirements)
        traced = sum(1 for r in self.requirements if r.traced_to)
        traceability_score = (traced / total_reqs * 100) if total_reqs > 0 else 0
        
        has_tests = []
        for r in self.requirements:
            has_original = len(r.test_cases) > 0 if r.test_cases else False
            has_generated = len(r.generated_test_cases) > 0 if hasattr(r, 'generated_test_cases') and r.generated_test_cases else False
            has_tests.append(has_original or has_generated)
        coverage_score = (sum(has_tests) / total_reqs * 100) if total_reqs > 0 else 0
        
        all_recommendations = []
        for r in self.verification_results:
            if r.status in [VerificationStatus.FAIL, VerificationStatus.WARNING]:
                all_recommendations.append(f"[VER] {r.recommendation}")
        
        generated_tests = self.get_generated_test_cases()
        
        print(f"\n[VERIFICATION REPORT SUMMARY]")
        print(f"   Verification Status: {ver_status}")
        print(f"   Total Requirements: {total_reqs}")
        print(f"   Traceability Score: {traceability_score:.1f}% (SCOPE: req→design only)")
        print(f"   Coverage Score: {coverage_score:.1f}%")
        print(f"   Version Issues: {len(self.version_issues)}")
        print(f"   Generated Test Cases: {sum(len(v) for v in generated_tests.values())}")
        print(f"   Recommendations: {len(all_recommendations)}")
        
        if all_recommendations:
            print(f"\n   Top Recommendations:")
            for rec in all_recommendations[:5]:
                print(f"      → {rec}")
        
        self.recommendations = all_recommendations
        
        return VerificationReport(
            timestamp=datetime.now().isoformat(),
            verification_status=ver_status,
            total_requirements=total_reqs,
            traceability_score=traceability_score,
            coverage_score=coverage_score,
            version_issues=self.version_issues,
            anomalies=self.anomalies,
            recommendations=all_recommendations,
            generated_test_cases=generated_tests
        )
    
    def _create_dashboard(self):
        """Create verification dashboard"""
        fig = None
        try:
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            ax = axes[0]
            ver_statuses = [r.status.value for r in self.verification_results]
            status_counts = defaultdict(int)
            for s in ver_statuses:
                status_counts[s] += 1
            labels = ['PASS', 'WARNING', 'FAIL', 'N/A']
            counts = [status_counts.get(l, 0) for l in labels]
            colors = ['green', 'orange', 'red', 'gray']
            ax.pie(counts, labels=labels, autopct='%1.0f%%', colors=colors)
            ax.set_title('Verification Results (Table 11)')
            
            ax = axes[1]
            total_reqs = len(self.requirements)
            traced = sum(1 for r in self.requirements if r.traced_to)
            traceability = (traced / total_reqs * 100) if total_reqs > 0 else 0
            
            has_tests = []
            for r in self.requirements:
                has_original = len(r.test_cases) > 0 if r.test_cases else False
                has_generated = len(r.generated_test_cases) > 0 if hasattr(r, 'generated_test_cases') and r.generated_test_cases else False
                has_tests.append(has_original or has_generated)
            coverage = (sum(has_tests) / total_reqs * 100) if total_reqs > 0 else 0
            
            bars = ['Traceability', 'Coverage']
            values = [traceability, coverage]
            colors = ['#2E86AB', '#A23B72']
            ax.bar(bars, values, color=colors)
            ax.axhline(y=80, color='red', linestyle='--', label='Threshold (80%)')
            ax.set_ylabel('Percentage')
            ax.set_title('Traceability vs Coverage')
            ax.legend()
            
            ax = axes[2]
            ver_total = len(self.verification_results)
            ver_passed = sum(1 for r in self.verification_results if r.status == VerificationStatus.PASS)
            overall_score = (ver_passed / ver_total * 100) if ver_total > 0 else 0
            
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
            ax.set_xlabel('Verification Score (PROJECT-DEFINED)')
            ax.set_title(f'Requirements Verification (Table 11: {ver_passed}/{ver_total} passed)')
            ax.legend(loc='lower right')
            
            plt.tight_layout()
            plt.savefig('requirements_verification_dashboard.png', dpi=150, bbox_inches='tight')
            print("[PLOT] Verification dashboard saved: 'requirements_verification_dashboard.png'")
            
        except Exception as e:
            logger.exception(f"Dashboard creation failed: {e}")
            print(f"[WARNING] Dashboard creation failed: {e}")
        finally:
            if fig:
                plt.close(fig)
    
    def run_verification(self):
        """Run complete requirements verification suite per DRDO Guidelines."""
        print("\n" + "📋"*35)
        print("  STARTING REQUIREMENTS VERIFICATION")
        print("  Table 11 - DRDO Guidelines")
        print("📋"*35)
        
        self._version_check_cached = None
        
        print("\n" + "="*70)
        print("  TABLE 11: REQUIREMENTS VERIFICATION (11 items)")
        print("="*70)
        
        self.verify_user_documentation()
        self.verify_documentation_quality()
        self.verify_ml_software_requirements()
        self.verify_derived_requirements()
        self.verify_integration_test_plan()
        self.verify_requirements_coverage()
        self.verify_traceability_analysis()
        self.verify_interface_analysis()
        self.verify_logging_mechanisms()
        self.verify_human_oversight()
        self.verify_acceptance_tests_generation()
        
        self.generate_anomaly_report()
        report = self.generate_report()
        self._create_dashboard()
        
        ver_passed = sum(1 for r in self.verification_results if r.status == VerificationStatus.PASS)
        ver_total = len(self.verification_results)
        
        print("\n" + "="*70)
        print("  REQUIREMENTS VERIFICATION COMPLETE")
        print("="*70)
        print(f"   Verification (Table 11): {ver_passed}/{ver_total} passed")
        print(f"   Anomalies: {len(self.anomalies)}")
        print(f"   Recommendations: {len(self.recommendations)}")
        print(f"   Version issues: {len(self.version_issues)}")
        print(f"   Generated test cases: {sum(len(v) for v in report.generated_test_cases.values())}")
        print(f"\n   DRDO References Covered:")
        print(f"      Table 11 (Verification): {len(self.verification_results)}/11 items")
        print(f"      ✓ Human Oversight: per Chapter 3 - Human Involvement (PROJECT-DEFINED simplification)")
        print(f"      ✓ Derived Requirements: ADVISORY check")
        print(f"      ✓ Anomaly classification: Table 23 (A1-A10) + Table 25 (AC1-AC4)")
        print(f"      ✓ Scope limitations documented")
        print("="*70)
        
        return report, self.verification_results, self.anomalies, self.recommendations


# ============================================================================
# HELPER: Export requirements for validation module
# ============================================================================

def export_requirements_for_validation(verifier: RequirementsVerifier) -> List[Dict]:
    """Export requirements from the verifier for use in the validation module."""
    exported = []
    for req in verifier.requirements:
        all_tests = list(req.test_cases) if req.test_cases else []
        if hasattr(req, 'generated_test_cases') and req.generated_test_cases:
            all_tests.extend(req.generated_test_cases)
        
        exported.append({
            'id': req.id,
            'description': req.description,
            'type': req.type.value,
            'priority': req.priority,
            'source': req.source,
            'version': req.version,
            'traced_to': req.traced_to,
            'test_cases': all_tests
        })
    return exported


# ============================================================================
# QUICK START
# ============================================================================

def quick_start_example():
    """Quick start example"""
    print("\n" + "="*70)
    print("  QUICK START EXAMPLE - REQUIREMENTS VERIFICATION")
    print("="*70)
    
    requirements = [
        {'id': 'REQ-001', 'description': 'Model shall achieve >85% accuracy', 
         'type': 'performance', 'priority': 'HIGH', 'source': 'SRS', 'version': '1.0'},
        {'id': 'REQ-002', 'description': 'Model shall handle edge cases gracefully', 
         'type': 'functional', 'priority': 'HIGH', 'source': 'SRS', 'version': '1.0'},
        {'id': 'REQ-003', 'description': 'Model shall meet acceptance criteria for deployment', 
         'type': 'functional', 'priority': 'HIGH', 'source': 'SRS', 'version': '1.0'},
        {'id': 'REQ-004', 'description': 'Model shall be robust to adversarial attacks', 
         'type': 'security', 'priority': 'HIGH', 'source': 'SRS', 'version': '1.0'}
    ]
    
    design_docs = [
        {'name': 'SDD_v1.0', 'version': '1.0'},
        {'name': 'IDD_v1.0', 'version': '1.0'}
    ]
    
    verifier = RequirementsVerifier(
        requirements=requirements,
        design_docs=design_docs,
        system_criticality='CL2',
        ai_module_criticality='AICL_H',
        application_domain='defence'
    )
    
    report, results, anomalies, recommendations = verifier.run_verification()
    
    print("\n" + "="*70)
    print("  GENERATED TEST CASES")
    print("="*70)
    for req_id, tests in report.generated_test_cases.items():
        print(f"\n  {req_id}:")
        for test in tests:
            print(f"    - {test}")
    
    return verifier, report


if __name__ == "__main__":
    print("""
╔═══════════════════════════════════════════════════════════════════════╗
║     REQUIREMENTS VERIFICATION - DRDO GUIDELINES COMPLIANT            ║
║                                                                        ║
║  References:                                                           ║
║  ✓ Table 11: Requirements Verification (11 items)                    ║
║  ✓ Table 23: Anomaly Report Codes (A1-A10)                          ║
║  ✓ Table 25: Severity Codes (AC1-AC4)                               ║
║  ✓ Appendix F: Anomaly Report Format                                 ║
║  ✓ Chapter 3 - Human Involvement                                    ║
║                                                                        ║
║  Key Features:                                                         ║
║  ✓ Evidence-based anomaly classification (best-effort)               ║
║  ✓ Two-axis DRDO classification (symptom + severity)                 ║
║  ✓ Human Oversight per Chapter 3 (PROJECT-DEFINED simplification)    ║
║  ✓ Derived Requirements: ADVISORY check                              ║
║  ✓ Scope limitations documented                                     ║
║                                                                        ║
║  ⚠️ All numeric thresholds are PROJECT-DEFINED                       ║
║  ⚠️ Anomaly classification is best-effort; reviewer should verify    ║
║  ⚠️ Scope limitations documented in module docstring                 ║
╚═══════════════════════════════════════════════════════════════════════╝
    """)
    
    verifier, report = quick_start_example()
    print("\n[SUCCESS] Requirements Verification Module ready for production use!")

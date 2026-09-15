"""
================================================================================
DRDO V&V RIGOR LEVELS MODULE - TABLE 3 COMPLIANT
================================================================================
Purpose: Map V&V rigor levels to criticality per DRDO Table 3

DRDO References (VERIFIED against source document):
- Table 1: Criticality Levels Assessment (CL1-CL5)
- Table 2: Criticality of AI Module (AICL_H/M/L)
- Table 3: Suggested V&V Levels (AIVV_C/E/N) - VERBATIM
- Table 4: Rigor of V&V (AIVV_N/E/C descriptions) - VERBATIM

DRDO Table 3 Mapping (VERIFIED):
| CL | AICL_H | AICL_M | AICL_L |
|---|---|---|---|
| CL1 | AIVV_C | AIVV_C | AIVV_C |
| CL2 | AIVV_C | AIVV_E | AIVV_E |
| CL3 | AIVV_E | AIVV_E | AIVV_N |
| CL4 | AIVV_E | AIVV_N | AIVV_N |
| CL5 | AIVV_E | AIVV_N | AIVV_N |

DRDO Table 4 - Rigor of V&V (VERBATIM from source, bullet-by-bullet):

AIVV_N (Normal):
• All-important V&V and test cases will be verified with real data and if required
  can be supplemented with relevant data and synthetic data where real data is
  not available. It is desirable to have as much real data possible.
• Normal Testing shall be repeated for major update of AI model because of either
  change in architecture or major change in data, etc.
• It is desirable to repeat the tests and verification process for any slight
  changes in data or architecture.
• The tests focus on functionality, performance, and usability.
• Ensures the AI meets expected behavior but does not require deep validation.

AIVV_E (Extensive):
• The V&V shall be exhaustive and test data can have relevant data and synthetic
  data where real data is not available. However, for important test cases,
  real data shall also be made available.
• Extensive Verification is mandatory for every update of AI model.
• Over and above V&V level of Normal, it includes robustness, fairness, bias
  detection, and adversarial testing.
• Ensures reliability under different conditions.

AIVV_C (Complete):
• The V&V should not only be extensive but should also ensure testing with real
  data samples covering all the specified scenarios along with relevant data.
• Synthetic data can only be used sparingly.
• Over and Above Extensive, this level of V&V involves explainability, regulatory
  compliance, security, reliability under various conditions and fail-safe
  mechanisms.
• Complete verification is mandatory for every update of AI model.

Rigor Levels (Author-defined enrichment, NOT DRDO-specified):
- R5: Maximum Rigor (AIVV_C)
- R4: High Rigor (AIVV_C) - Alias for R5, included for completeness
- R3: Standard Rigor (AIVV_E)
- R2: Basic Rigor (AIVV_N)
- R1: Minimal Rigor (AIVV_N) - Alias for R2, included for completeness

Usage:
    assessor = VnVRigorAssessor(
        criticality_level="CL2",
        ai_module_criticality="AICL_H"
    )
    level, requirements = assessor.determine_rigor_level()
================================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict
import json
import warnings

warnings.filterwarnings('ignore')

__all__ = ['Table3VnVRigorLevel', 'VnVRigorLevel', 'VnVRequirement', 'VnVActivity', 'VnVRigorAssessor']

# Set style for better plots
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except:
    plt.style.use('default')
sns.set_palette("husl")

# ============================================================================
# DRDO TABLE 3 - SUGGESTED V&V LEVELS (VERBATIM)
# ============================================================================

class Table3VnVRigorLevel(Enum):
    """
    DRDO Table 3 - Suggested V&V levels (VERBATIM from source)
    
    This is the AUTHORITATIVE DRDO V&V rigor classification.
    """
    AIVV_C = "AIVV_C - Complete V&V"
    AIVV_E = "AIVV_E - Extensive V&V"
    AIVV_N = "AIVV_N - Normal V&V"

    @classmethod
    def from_matrix(cls, cl: str, aicl: str) -> 'Table3VnVRigorLevel':
        """
        Get V&V rigor level from DRDO Table 3 matrix.
        
        This implements the verbatim Table 3 mapping from the DRDO document.
        
        Table 3 Mapping (VERIFIED):
        CL1: All AICL levels → AIVV_C
        CL2: AICL_H → AIVV_C, AICL_M/L → AIVV_E
        CL3: AICL_H/M → AIVV_E, AICL_L → AIVV_N
        CL4: AICL_H → AIVV_E, AICL_M/L → AIVV_N
        CL5: AICL_H → AIVV_E, AICL_M/L → AIVV_N
        
        Args:
            cl: Criticality level (CL1-CL5)
            aicl: AI module criticality (AICL_H, AICL_M, AICL_L)
            
        Returns:
            Table3VnVRigorLevel: AIVV_C, AIVV_E, or AIVV_N
        """
        cl_norm = str(cl).upper().strip()
        aicl_norm = str(aicl).upper().strip()
        
        # Table 3: Suggested V&V Levels (DRDO Guidelines - VERBATIM)
        if cl_norm == 'CL1':
            return cls.AIVV_C
        elif cl_norm == 'CL2':
            return cls.AIVV_C if aicl_norm == 'AICL_H' else cls.AIVV_E
        elif cl_norm == 'CL3':
            return cls.AIVV_E if aicl_norm in ['AICL_H', 'AICL_M'] else cls.AIVV_N
        elif cl_norm == 'CL4':
            return cls.AIVV_E if aicl_norm == 'AICL_H' else cls.AIVV_N
        elif cl_norm == 'CL5':
            return cls.AIVV_E if aicl_norm == 'AICL_H' else cls.AIVV_N
        else:
            # Default fallback (should not happen with valid inputs)
            return cls.AIVV_E
    
    def get_rigor_description(self) -> str:
        """
        Get DRDO Table 4 rigor description (VERBATIM from source).
        
        Returns:
            Bullet-formatted string with all bullets from Table 4.
        """
        bullets = self.get_rigor_description_bullets()
        return "\n".join(f"• {b}" for b in bullets)
    
    def get_rigor_description_bullets(self) -> List[str]:
        """
        Get DRDO Table 4 rigor description as individual bullet points (VERBATIM).
        
        Returns:
            List of bullet point strings for the rigor level, exactly as in source.
        """
        bullets = {
            'AIVV_C': [
                "The V&V should not only be extensive but should also ensure testing "
                "with real data samples covering all the specified scenarios along with "
                "relevant data.",
                "Synthetic data can only be used sparingly.",
                "Over and Above Extensive, this level of V&V involves explainability, "
                "regulatory compliance, security, reliability under various conditions "
                "and fail-safe mechanisms.",
                "Complete verification is mandatory for every update of AI model."
            ],
            'AIVV_E': [
                "The V&V shall be exhaustive and test data can have relevant data and "
                "synthetic data where real data is not available. However, for important "
                "test cases, real data shall also be made available.",
                "Extensive Verification is mandatory for every update of AI model.",
                "Over and above V&V level of Normal, it includes robustness, fairness, "
                "bias detection, and adversarial testing.",
                "Ensures reliability under different conditions."
            ],
            'AIVV_N': [
                "All-important V&V and test cases will be verified with real data and "
                "if required can be supplemented with relevant data and synthetic data "
                "where real data is not available. It is desirable to have as much real "
                "data possible.",
                "Normal Testing shall be repeated for major update of AI model because "
                "of either change in architecture or major change in data, etc.",
                "It is desirable to repeat the tests and verification process for any "
                "slight changes in data or architecture.",
                "The tests focus on functionality, performance, and usability.",
                "Ensures the AI meets expected behavior but does not require deep "
                "validation."
            ]
        }
        return bullets.get(self.name, [])


# ============================================================================
# V&V RIGOR LEVEL (AUTHOR-DEFINED ENRICHMENT)
# ============================================================================

class VnVRigorLevel(Enum):
    """
    V&V Rigor levels with additional context (AUTHOR-DEFINED ENRICHMENT).
    
    NOTE: The authoritative DRDO classification is Table3VnVRigorLevel (AIVV_C/E/N).
    This enum provides additional context (effort, independence, etc.) but the
    actual rigor level MUST be determined via Table3VnVRigorLevel.from_matrix().
    
    Mapping to DRDO Table 3 (author-defined):
    - AIVV_C → R5 (Maximum Rigor)
    - AIVV_E → R3 (Standard Rigor)
    - AIVV_N → R2 (Basic Rigor)
    
    Note: R1 (Minimal Rigor) and R4 (High Rigor) are included for completeness
    but are not reachable from the current mapping. They may be used if the
    mapping is extended in the future.
    """
    R5_MAXIMUM = "R5 - Maximum Rigor"
    R4_HIGH = "R4 - High Rigor"      # Unreachable from current mapping - included for completeness
    R3_STANDARD = "R3 - Standard Rigor"
    R2_BASIC = "R2 - Basic Rigor"
    R1_MINIMAL = "R1 - Minimal Rigor"  # Unreachable from current mapping - included for completeness
    
    @classmethod
    def from_table3(cls, table3_level: Table3VnVRigorLevel) -> 'VnVRigorLevel':
        """
        Map DRDO Table 3 level to internal rigor level.
        
        This mapping is AUTHOR-DEFINED for convenience, NOT DRDO-specified.
        
        Args:
            table3_level: DRDO Table 3 AIVV level
            
        Returns:
            VnVRigorLevel: Internal rigor level
        """
        mapping = {
            Table3VnVRigorLevel.AIVV_C: cls.R5_MAXIMUM,
            Table3VnVRigorLevel.AIVV_E: cls.R3_STANDARD,
            Table3VnVRigorLevel.AIVV_N: cls.R2_BASIC
        }
        return mapping.get(table3_level, cls.R3_STANDARD)
    
    def get_color(self) -> str:
        """Get color for visualization"""
        colors = {
            "R5 - Maximum Rigor": "#8B0000",
            "R4 - High Rigor": "#DC143C",
            "R3 - Standard Rigor": "#FFA500",
            "R2 - Basic Rigor": "#FFD700",
            "R1 - Minimal Rigor": "#90EE90"
        }
        return colors.get(self.value, "#808080")
    
    def get_effort(self) -> str:
        """Get estimated effort level (Author-defined, not DRDO-specified)"""
        efforts = {
            "R5 - Maximum Rigor": "Very High (500-1000+ hours)",
            "R4 - High Rigor": "High (200-500 hours)",
            "R3 - Standard Rigor": "Medium (50-200 hours)",
            "R2 - Basic Rigor": "Low (10-50 hours)",
            "R1 - Minimal Rigor": "Minimal (1-10 hours)"
        }
        return efforts.get(self.value, "Unknown")
    
    def get_independence(self) -> str:
        """Get required independence level (Author-defined, not DRDO-specified)"""
        independence = {
            "R5 - Maximum Rigor": "Independent Third-Party V&V",
            "R4 - High Rigor": "Independent Team within Organization",
            "R3 - Standard Rigor": "Peer Review within Team",
            "R2 - Basic Rigor": "Developer Self-Check",
            "R1 - Minimal Rigor": "No Independence Required"
        }
        return independence.get(self.value, "Unknown")


@dataclass
class VnVRequirement:
    """V&V requirements for a rigor level"""
    level: VnVRigorLevel
    drdo_level: Table3VnVRigorLevel
    testing_requirements: List[str]
    documentation_requirements: List[str]
    review_requirements: List[str]
    tools_required: List[str]
    acceptance_criteria: List[str]
    effort_estimate: str
    independence_level: str
    deliverables: List[str]


@dataclass
class VnVActivity:
    """Specific V&V activity (Author-defined enrichment)"""
    activity_id: str
    name: str
    description: str
    rigor_levels: List[VnVRigorLevel]
    mandatory: bool
    estimated_duration: str
    tools: List[str]
    deliverables: List[str]


# ============================================================================
# V&V ACTIVITIES DATABASE (Author-defined enrichment, not DRDO-specified)
# ============================================================================

VnV_ACTIVITIES = [
    VnVActivity(
        activity_id="VV-001",
        name="Requirements Verification",
        description="Verify requirements are complete, consistent, and testable",
        rigor_levels=[VnVRigorLevel.R5_MAXIMUM, VnVRigorLevel.R4_HIGH, 
                     VnVRigorLevel.R3_STANDARD, VnVRigorLevel.R2_BASIC],
        mandatory=True,
        estimated_duration="1-4 weeks",
        tools=["Requirements Management Tool", "Traceability Matrix"],
        deliverables=["Verified Requirements Document", "Traceability Report"]
    ),
    VnVActivity(
        activity_id="VV-002",
        name="Unit Testing",
        description="Test individual components and functions",
        rigor_levels=[VnVRigorLevel.R5_MAXIMUM, VnVRigorLevel.R4_HIGH, 
                     VnVRigorLevel.R3_STANDARD, VnVRigorLevel.R2_BASIC],
        mandatory=True,
        estimated_duration="1-3 weeks",
        tools=["Unit Testing Framework", "Code Coverage Tool"],
        deliverables=["Unit Test Suite", "Coverage Report"]
    ),
    VnVActivity(
        activity_id="VV-003",
        name="Integration Testing",
        description="Test interactions between components",
        rigor_levels=[VnVRigorLevel.R5_MAXIMUM, VnVRigorLevel.R4_HIGH, 
                     VnVRigorLevel.R3_STANDARD],
        mandatory=True,
        estimated_duration="1-4 weeks",
        tools=["Integration Test Framework", "API Testing Tool"],
        deliverables=["Integration Test Suite", "Interface Test Report"]
    ),
    VnVActivity(
        activity_id="VV-004",
        name="System Testing",
        description="End-to-end system validation",
        rigor_levels=[VnVRigorLevel.R5_MAXIMUM, VnVRigorLevel.R4_HIGH, 
                     VnVRigorLevel.R3_STANDARD],
        mandatory=True,
        estimated_duration="2-6 weeks",
        tools=["System Test Framework", "Performance Testing Tool"],
        deliverables=["System Test Suite", "Validation Report"]
    ),
    VnVActivity(
        activity_id="VV-005",
        name="Security Testing",
        description="Penetration testing, vulnerability assessment",
        rigor_levels=[VnVRigorLevel.R5_MAXIMUM, VnVRigorLevel.R4_HIGH, 
                     VnVRigorLevel.R3_STANDARD],
        mandatory=False,
        estimated_duration="1-4 weeks",
        tools=["Security Scanner", "Penetration Testing Tools"],
        deliverables=["Security Assessment Report", "Vulnerability List"]
    ),
    VnVActivity(
        activity_id="VV-006",
        name="Performance Testing",
        description="Load testing, stress testing, scalability validation",
        rigor_levels=[VnVRigorLevel.R5_MAXIMUM, VnVRigorLevel.R4_HIGH, 
                     VnVRigorLevel.R3_STANDARD],
        mandatory=False,
        estimated_duration="1-3 weeks",
        tools=["Load Testing Tool", "Performance Monitor"],
        deliverables=["Performance Test Report", "Benchmark Results"]
    ),
    VnVActivity(
        activity_id="VV-007",
        name="Safety Analysis",
        description="FMEA, FTA, hazard analysis",
        rigor_levels=[VnVRigorLevel.R5_MAXIMUM, VnVRigorLevel.R4_HIGH],
        mandatory=False,
        estimated_duration="2-5 weeks",
        tools=["Safety Analysis Tool", "FMEA Software"],
        deliverables=["Safety Case", "Hazard Log", "FMEA Report"]
    ),
    VnVActivity(
        activity_id="VV-008",
        name="Formal Verification",
        description="Mathematical proof of correctness",
        rigor_levels=[VnVRigorLevel.R5_MAXIMUM],
        mandatory=False,
        estimated_duration="4-12 weeks",
        tools=["Theorem Prover", "Model Checker"],
        deliverables=["Formal Proof", "Verification Report"]
    ),
    VnVActivity(
        activity_id="VV-009",
        name="User Acceptance Testing",
        description="End-user validation of requirements",
        rigor_levels=[VnVRigorLevel.R5_MAXIMUM, VnVRigorLevel.R4_HIGH, 
                     VnVRigorLevel.R3_STANDARD, VnVRigorLevel.R2_BASIC],
        mandatory=True,
        estimated_duration="1-3 weeks",
        tools=["UAT Environment", "Issue Tracker"],
        deliverables=["UAT Sign-off", "User Feedback Report"]
    ),
    VnVActivity(
        activity_id="VV-010",
        name="Regression Testing",
        description="Validate no new defects introduced",
        rigor_levels=[VnVRigorLevel.R5_MAXIMUM, VnVRigorLevel.R4_HIGH, 
                     VnVRigorLevel.R3_STANDARD, VnVRigorLevel.R2_BASIC],
        mandatory=True,
        estimated_duration="0.5-2 weeks",
        tools=["Automated Regression Suite", "CI/CD Pipeline"],
        deliverables=["Regression Test Report"]
    )
]


# ============================================================================
# V&V RIGOR ASSESSOR CLASS
# ============================================================================

class VnVRigorAssessor:
    """
    Determines V&V rigor requirements based on DRDO Table 3.
    
    The rigor level is determined EXCLUSIVELY from CL (Criticality Level)
    and AICL (AI Module Criticality) using DRDO Table 3's verbatim mapping.
    
    Additional context (effort estimates, activities, etc.) is author-defined
    enrichment for practical use, NOT DRDO-specified.
    
    Usage:
        assessor = VnVRigorAssessor(
            criticality_level="CL2",
            ai_module_criticality="AICL_H"
        )
        level, requirements = assessor.determine_rigor_level()
    """
    
    def __init__(
        self,
        system_name: str = "AI System",
        criticality_level: str = 'CL3',
        ai_module_criticality: str = 'AICL_M',
        application_domain: str = 'general'
    ):
        """
        Initialize V&V Rigor Assessor
        
        Parameters:
        -----------
        system_name : str
            Name of the system
        criticality_level : str
            'CL1', 'CL2', 'CL3', 'CL4', 'CL5' (DRDO Table 1)
        ai_module_criticality : str
            'AICL_H', 'AICL_M', 'AICL_L' (DRDO Table 2)
        application_domain : str
            'medical', 'automotive', 'aerospace', 'financial', 'general'
            (Used only for context, does NOT affect rigor level per DRDO Table 3)
        """
        print("=" * 80)
        print("  DRDO V&V RIGOR LEVELS MODULE")
        print("  Reference: DRDO AI V&V Guidelines, Chapter 3, Table 3")
        print("=" * 80)
        
        self.system_name = system_name
        self.application_domain = application_domain
        self.criticality_level = criticality_level.upper()
        self.ai_module_criticality = ai_module_criticality.upper()
        
        # Validate inputs
        valid_cls = ['CL1', 'CL2', 'CL3', 'CL4', 'CL5']
        valid_aicl = ['AICL_H', 'AICL_M', 'AICL_L']
        
        if self.criticality_level not in valid_cls:
            raise ValueError(f"Invalid criticality_level: {self.criticality_level}. Must be one of {valid_cls}")
        if self.ai_module_criticality not in valid_aicl:
            raise ValueError(f"Invalid ai_module_criticality: {self.ai_module_criticality}. Must be one of {valid_aicl}")
        
        # Determine DRDO Table 3 rigor level
        self.table3_level = Table3VnVRigorLevel.from_matrix(
            self.criticality_level, 
            self.ai_module_criticality
        )
        
        # Map to internal rigor level (author-defined enrichment)
        self.rigor_level = VnVRigorLevel.from_table3(self.table3_level)
        
        # Get DRDO Table 4 description (verbatim bullet-by-bullet)
        self.rigor_description = self.table3_level.get_rigor_description()
        self.rigor_description_bullets = self.table3_level.get_rigor_description_bullets()
        
        # Generate requirements
        self.rigor_requirements = self._generate_rigor_requirements()
        
        # Select activities
        self.selected_activities = self._select_activities()
        
        print(f"\n[DRDO TABLE 3 MAPPING]")
        print(f"   Criticality Level (CL): {self.criticality_level}")
        print(f"   AI Module Criticality (AICL): {self.ai_module_criticality}")
        print(f"   → V&V Rigor Level: {self.table3_level.name} ({self.table3_level.value})")
        print(f"\n[DRDO TABLE 4 - RIGOR DESCRIPTION] (VERBATIM, bullet-by-bullet)")
        for bullet in self.rigor_description_bullets:
            print(f"   • {bullet}")
        print(f"\n[SYSTEM] {system_name}")
        print(f"[DOMAIN] {application_domain.upper()} (context only)")
        print(f"[INTERNAL RIGOR] {self.rigor_level.value}")
        print(f"[NOTE] R1/R4 in VnVRigorLevel are included for completeness but not reachable")
    
    def _generate_rigor_requirements(self) -> VnVRequirement:
        """
        Generate detailed V&V requirements based on DRDO Table 3 level.
        
        NOTE: Requirements are author-defined enrichment based on DRDO Table 4
        descriptions, NOT a DRDO-specified requirements list.
        """
        
        # Base requirements by DRDO Table 3 level
        if self.table3_level == Table3VnVRigorLevel.AIVV_C:
            return VnVRequirement(
                level=self.rigor_level,
                drdo_level=self.table3_level,
                testing_requirements=[
                    "Exhaustive testing with real data samples covering all scenarios",
                    "Robustness testing - resilience to natural disturbances and adversarial inputs",
                    "Fairness and bias detection testing",
                    "Adversarial testing - resilience against crafted inputs",
                    "Explainability and interpretability validation",
                    "Regulatory compliance verification (see Appendix D)",
                    "Security testing - resilience against attacks",
                    "Reliability testing under various conditions",
                    "Fail-safe mechanism verification"
                ],
                documentation_requirements=[
                    "Complete V&V plan (Appendix B)",
                    "Comprehensive traceability matrix (Table 11, Item 7)",
                    "Safety Assessment Report (SAR)",
                    "Hazard Analysis Report",
                    "FMEA Report",
                    "Security Assessment Report",
                    "Compliance documentation",
                    "Model cards for validation (Appendix E)"
                ],
                review_requirements=[
                    "Independent V&V team review",
                    "Technical review",
                    "Management review",
                    "Safety board review"
                ],
                tools_required=[
                    "Adversarial robustness testing tools",
                    "Bias and fairness testing tools",
                    "Explainability tools (SHAP/LIME)",
                    "Security testing tools",
                    "Formal verification tools (if applicable)"
                ],
                acceptance_criteria=[
                    "All requirements verified",
                    "No critical/high severity defects",
                    "Independent sign-off obtained",
                    "Safety case approved",
                    "All regulatory requirements met"
                ],
                effort_estimate=self.rigor_level.get_effort(),
                independence_level=self.rigor_level.get_independence(),
                deliverables=[
                    "V&V Complete Report",
                    "Safety Case",
                    "Traceability Matrix",
                    "Audit Report",
                    "Certification Package"
                ]
            )
        
        elif self.table3_level == Table3VnVRigorLevel.AIVV_E:
            return VnVRequirement(
                level=self.rigor_level,
                drdo_level=self.table3_level,
                testing_requirements=[
                    "Exhaustive V&V with real data and relevant data",
                    "Robustness testing",
                    "Fairness and bias detection testing",
                    "Adversarial testing",
                    "Performance and load testing",
                    "Regression test suite",
                    "Security penetration testing"
                ],
                documentation_requirements=[
                    "V&V plan (Appendix B)",
                    "Traceability matrix (Table 11, Item 7)",
                    "Test specifications and reports",
                    "Defect tracking report",
                    "Safety Assessment Report"
                ],
                review_requirements=[
                    "Peer review of test plans",
                    "Technical review",
                    "Management review"
                ],
                tools_required=[
                    "Test automation framework",
                    "Security scanning tools",
                    "Performance testing tools",
                    "Defect tracking system",
                    "Robustness testing tools"
                ],
                acceptance_criteria=[
                    "All test cases executed",
                    "No high severity defects",
                    "Performance requirements met",
                    "Security requirements met",
                    "Fairness and bias requirements met"
                ],
                effort_estimate=self.rigor_level.get_effort(),
                independence_level=self.rigor_level.get_independence(),
                deliverables=[
                    "Test Plan",
                    "Test Reports",
                    "Defect Report",
                    "V&V Summary",
                    "Security Assessment Report"
                ]
            )
        
        else:  # AIVV_N
            return VnVRequirement(
                level=self.rigor_level,
                drdo_level=self.table3_level,
                testing_requirements=[
                    "All-important V&V and test cases verified with real data",
                    "Functional testing",
                    "Performance testing",
                    "Usability testing",
                    "Regression testing"
                ],
                documentation_requirements=[
                    "V&V plan (Appendix B)",
                    "Traceability matrix (Table 11, Item 7)",
                    "Test cases",
                    "Test summary report"
                ],
                review_requirements=[
                    "Peer review of test results",
                    "Technical review"
                ],
                tools_required=[
                    "Unit test framework",
                    "Integration test framework",
                    "Defect tracking"
                ],
                acceptance_criteria=[
                    "All test cases passed",
                    "No critical defects",
                    "Functional requirements met",
                    "Performance requirements met"
                ],
                effort_estimate=self.rigor_level.get_effort(),
                independence_level=self.rigor_level.get_independence(),
                deliverables=[
                    "Test Plan",
                    "Test Results",
                    "Defect Log",
                    "V&V Summary Report"
                ]
            )
    
    def _select_activities(self) -> List[VnVActivity]:
        """Select appropriate V&V activities for rigor level"""
        selected = []
        
        # Define numeric mapping for rigor levels
        rigor_numeric = {
            VnVRigorLevel.R5_MAXIMUM: 5,
            VnVRigorLevel.R4_HIGH: 4,
            VnVRigorLevel.R3_STANDARD: 3,
            VnVRigorLevel.R2_BASIC: 2,
            VnVRigorLevel.R1_MINIMAL: 1
        }
        
        current_rigor_numeric = rigor_numeric.get(self.rigor_level, 3)
        
        for activity in VnV_ACTIVITIES:
            # Check if activity supports this rigor level
            activity_rigor_numeric = max(
                rigor_numeric.get(rl, 1) for rl in activity.rigor_levels
            )
            if activity_rigor_numeric >= current_rigor_numeric:
                selected.append(activity)
        
        return selected
    
    # ========================================================================
    # RESOURCE ESTIMATION (Author-defined, not DRDO-specified)
    # ========================================================================
    
    def estimate_resources(self) -> Dict[str, Any]:
        """
        Estimate resources needed for V&V.
        
        NOTE: This is author-defined enrichment, NOT DRDO-specified.
        """
        
        rigor_numeric = {
            VnVRigorLevel.R5_MAXIMUM: 5,
            VnVRigorLevel.R4_HIGH: 4,
            VnVRigorLevel.R3_STANDARD: 3,
            VnVRigorLevel.R2_BASIC: 2,
            VnVRigorLevel.R1_MINIMAL: 1
        }.get(self.rigor_level, 3)
        
        # Base effort multipliers (author-defined)
        effort_multipliers = {
            5: 1.0,
            4: 0.7,
            3: 0.4,
            2: 0.15,
            1: 0.05
        }
        
        base_effort_hours = 500  # Base effort for R5
        estimated_hours = base_effort_hours * effort_multipliers.get(rigor_numeric, 0.4)
        
        # Domain multipliers (author-defined)
        domain_multipliers = {
            'aerospace': 1.5,
            'medical': 1.3,
            'automotive': 1.2,
            'financial': 1.1,
            'general': 1.0
        }
        domain_mult = domain_multipliers.get(self.application_domain, 1.0)
        estimated_hours *= domain_mult
        
        weeks = 4
        team_size = max(1, int(estimated_hours / (weeks * 40)))
        
        return {
            'estimated_hours': int(estimated_hours),
            'estimated_weeks': weeks,
            'recommended_team_size': team_size,
            'effort_level': self.rigor_level.get_effort(),
            'independence_level': self.rigor_level.get_independence(),
            'note': 'Effort estimates are author-defined, not DRDO-specified'
        }
    
    # ========================================================================
    # REPORTING AND VISUALIZATION
    # ========================================================================
    
    def generate_report(self) -> Dict[str, Any]:
        """Generate comprehensive V&V rigor report"""
        
        print("\n" + "=" * 70)
        print("  DRDO V&V RIGOR ASSESSMENT REPORT")
        print("  Reference: DRDO AI V&V Guidelines, Chapter 3, Tables 3 and 4")
        print("=" * 70)
        
        resources = self.estimate_resources()
        
        print(f"\n[DRDO TABLE 3 - V&V RIGOR LEVEL]")
        print(f"   Criticality Level: {self.criticality_level} (Table 1)")
        print(f"   AI Module Criticality: {self.ai_module_criticality} (Table 2)")
        print(f"   V&V Rigor Level: {self.table3_level.name} ({self.table3_level.value})")
        
        print(f"\n[DRDO TABLE 4 - RIGOR DESCRIPTION] (VERBATIM, bullet-by-bullet)")
        for bullet in self.rigor_description_bullets:
            print(f"   • {bullet}")
        
        print(f"\n[SYSTEM INFORMATION]")
        print(f"   System Name: {self.system_name}")
        print(f"   Domain: {self.application_domain.upper()}")
        
        print(f"\n[V&V REQUIREMENTS SUMMARY]")
        print(f"   Testing Requirements: {len(self.rigor_requirements.testing_requirements)}")
        print(f"   Documentation Requirements: {len(self.rigor_requirements.documentation_requirements)}")
        print(f"   Review Requirements: {len(self.rigor_requirements.review_requirements)}")
        print(f"   Deliverables: {len(self.rigor_requirements.deliverables)}")
        
        print(f"\n[TESTING REQUIREMENTS]")
        for req in self.rigor_requirements.testing_requirements:
            print(f"   • {req}")
        
        print(f"\n[DOCUMENTATION REQUIREMENTS]")
        for doc in self.rigor_requirements.documentation_requirements:
            print(f"   • {doc}")
        
        print(f"\n[V&V ACTIVITIES]")
        for activity in self.selected_activities[:8]:
            print(f"   • {activity.name} ({activity.estimated_duration})")
        
        print(f"\n[RESOURCE ESTIMATES (Author-defined)]")
        print(f"   Estimated Hours: {resources['estimated_hours']} hours")
        print(f"   Estimated Weeks: {resources['estimated_weeks']} weeks")
        print(f"   Recommended Team Size: {resources['recommended_team_size']} people")
        print(f"   Note: Estimates are author-defined, not DRDO-specified")
        
        print(f"\n[DEPLOYMENT RECOMMENDATION]")
        if self.table3_level == Table3VnVRigorLevel.AIVV_C:
            print("   ⚠️ COMPLETE V&V REQUIRED - Highest rigor level")
            print("   → Independent V&V team required")
            print("   → Formal certification may be needed")
            print("   → All safety, security, and regulatory requirements must be met")
        elif self.table3_level == Table3VnVRigorLevel.AIVV_E:
            print("   ⚠️ EXTENSIVE V&V REQUIRED - High rigor level")
            print("   → Comprehensive testing including robustness, fairness, adversarial")
            print("   → Security testing required")
        else:
            print("   ✅ NORMAL V&V - Standard rigor level")
            print("   → Standard testing processes sufficient")
            print("   → Focus on functionality, performance, and usability")
        
        # Save report
        self._save_report(resources)
        
        # Create dashboard
        self._create_dashboard(resources)
        
        return {
            'drdo_level': self.table3_level,
            'rigor_level': self.rigor_level,
            'requirements': self.rigor_requirements,
            'activities': self.selected_activities,
            'resources': resources
        }
    
    def _save_report(self, resources: Dict):
        """Save V&V rigor report"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"vnv_rigor_report_{self.system_name.replace(' ', '_')}_{timestamp}.txt"
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("DRDO V&V RIGOR ASSESSMENT REPORT\n")
            f.write("Reference: DRDO AI V&V Guidelines, Chapter 3, Tables 3 and 4\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"System: {self.system_name}\n")
            f.write(f"Domain: {self.application_domain.upper()}\n")
            f.write("=" * 80 + "\n\n")
            
            f.write("DRDO TABLE 3 - V&V RIGOR LEVEL:\n")
            f.write(f"  Criticality Level: {self.criticality_level}\n")
            f.write(f"  AI Module Criticality: {self.ai_module_criticality}\n")
            f.write(f"  V&V Rigor Level: {self.table3_level.name} ({self.table3_level.value})\n\n")
            
            f.write("DRDO TABLE 4 - RIGOR DESCRIPTION (VERBATIM, bullet-by-bullet):\n")
            for bullet in self.rigor_description_bullets:
                f.write(f"  • {bullet}\n")
            f.write("\n")
            
            f.write("TESTING REQUIREMENTS:\n")
            for req in self.rigor_requirements.testing_requirements:
                f.write(f"  • {req}\n")
            
            f.write("\nDOCUMENTATION REQUIREMENTS:\n")
            for doc in self.rigor_requirements.documentation_requirements:
                f.write(f"  • {doc}\n")
            
            f.write("\nV&V ACTIVITIES:\n")
            for activity in self.selected_activities:
                f.write(f"  • {activity.name}: {activity.estimated_duration}\n")
            
            f.write("\nRESOURCE ESTIMATES (Author-defined, not DRDO-specified):\n")
            f.write(f"  Hours: {resources['estimated_hours']}\n")
            f.write(f"  Weeks: {resources['estimated_weeks']}\n")
            f.write(f"  Team Size: {resources['recommended_team_size']}\n")
        
        print(f"\n[SAVED] Report: '{filename}'")
    
    def _create_dashboard(self, resources: Dict):
        """Create V&V rigor dashboard"""
        try:
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            
            # 1. Rigor level gauge
            ax = axes[0, 0]
            levels = ['AIVV_N', 'AIVV_E', 'AIVV_C']
            level_scores = [1, 2, 3]
            current_score = {
                Table3VnVRigorLevel.AIVV_N: 1,
                Table3VnVRigorLevel.AIVV_E: 2,
                Table3VnVRigorLevel.AIVV_C: 3
            }.get(self.table3_level, 2)
            
            colors = ['#90EE90', '#FFA500', '#8B0000']
            
            for i, (level, score, color) in enumerate(zip(levels, level_scores, colors)):
                if current_score >= score:
                    ax.barh(0, 1, left=score-1, color=color, height=0.5, alpha=0.7)
            
            ax.barh(0, 1, left=current_score-1, color='darkblue', height=0.3, alpha=0.8,
                   label=f'Current: {self.table3_level.name}')
            ax.set_xlim(0, 3)
            ax.set_yticks([])
            ax.set_xticks([0.5, 1.5, 2.5])
            ax.set_xticklabels(levels)
            ax.set_title('DRDO Table 3 - V&V Rigor Level')
            ax.legend(loc='lower right')
            
            # 2. Resource distribution
            ax = axes[0, 1]
            testing_hours = resources['estimated_hours'] * 0.4
            doc_hours = resources['estimated_hours'] * 0.2
            review_hours = resources['estimated_hours'] * 0.2
            management_hours = resources['estimated_hours'] * 0.2
            
            categories = ['Testing', 'Documentation', 'Reviews', 'Management']
            hours = [testing_hours, doc_hours, review_hours, management_hours]
            colors = ['#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7']
            ax.pie(hours, labels=categories, autopct='%1.0f%%', colors=colors)
            ax.set_title(f'Resource Distribution ({resources["estimated_hours"]} hours)')
            
            # 3. Activity timeline
            ax = axes[1, 0]
            activities = [a.name[:20] for a in self.selected_activities[:6]]
            durations = [int(a.estimated_duration.split('-')[0].split()[0]) for a in self.selected_activities[:6]]
            colors = ['#FF6B6B' if d > 4 else '#4ECDC4' if d > 2 else '#90EE90' for d in durations]
            bars = ax.barh(activities, durations, color=colors)
            ax.set_xlabel('Duration (weeks)')
            ax.set_title('V&V Activity Durations')
            for bar, duration in zip(bars, durations):
                ax.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height()/2,
                       f'{duration}w', va='center')
            
            # 4. Rigor level comparison
            ax = axes[1, 1]
            cl_levels = ['CL1', 'CL2', 'CL3', 'CL4', 'CL5']
            aicl_levels = ['AICL_H', 'AICL_M', 'AICL_L']
            
            # Show current position in matrix
            cl_idx = cl_levels.index(self.criticality_level) if self.criticality_level in cl_levels else 0
            aicl_idx = aicl_levels.index(self.ai_module_criticality) if self.ai_module_criticality in aicl_levels else 0
            
            # Create a simple heatmap
            matrix = [
                ['AIVV_C', 'AIVV_C', 'AIVV_C'],
                ['AIVV_C', 'AIVV_E', 'AIVV_E'],
                ['AIVV_E', 'AIVV_E', 'AIVV_N'],
                ['AIVV_E', 'AIVV_N', 'AIVV_N'],
                ['AIVV_E', 'AIVV_N', 'AIVV_N']
            ]
            
            # Display as a table
            cell_text = matrix
            row_labels = cl_levels
            col_labels = aicl_levels
            
            # Highlight current cell
            table = ax.table(cellText=cell_text, rowLabels=row_labels, 
                            colLabels=col_labels, loc='center', cellLoc='center')
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            table.scale(1.2, 1.5)
            
            # Highlight current cell
            current_cell = table[(cl_idx + 1, aicl_idx + 1)] if cl_idx < 5 and aicl_idx < 3 else None
            if current_cell:
                current_cell.set_facecolor('#FFD700')
                current_cell.set_text_props(weight='bold')
            
            ax.axis('off')
            ax.set_title('DRDO Table 3 - CL × AICL → AIVV Level')
            
            plt.tight_layout()
            plt.savefig(f'vnv_rigor_dashboard_{self.system_name.replace(" ", "_")}.png', dpi=150, bbox_inches='tight')
            print(f"[PLOT] Dashboard saved: 'vnv_rigor_dashboard_{self.system_name.replace(' ', '_')}.png'")
            plt.close()
            
        except Exception as e:
            print(f"[WARNING] Dashboard creation failed: {e}")
    
    def determine_rigor_level(self) -> Tuple[VnVRigorLevel, VnVRequirement]:
        """
        Main method to determine V&V rigor level.
        
        Returns:
            Tuple of (internal_rigor_level, requirements)
        """
        print("\n" + "🔬" * 35)
        print("  DETERMINING V&V RIGOR REQUIREMENTS")
        print("  Reference: DRDO Table 3")
        print("🔬" * 35)
        
        report = self.generate_report()
        
        print("\n" + "🔬" * 35)
        print("  ASSESSMENT COMPLETE")
        print(f"  DRDO Rigor Level: {self.table3_level.name}")
        print("🔬" * 35)
        
        return self.rigor_level, self.rigor_requirements


# ============================================================================
# QUICK START EXAMPLES
# ============================================================================

def medical_device_example():
    """Medical device V&V rigor example"""
    print("\n" + "=" * 70)
    print("  MEDICAL DEVICE EXAMPLE")
    print("=" * 70)
    
    assessor = VnVRigorAssessor(
        system_name="Pacemaker Monitor",
        criticality_level='CL1',
        ai_module_criticality='AICL_H',
        application_domain='medical'
    )
    
    level, requirements = assessor.determine_rigor_level()
    
    return assessor


def autonomous_vehicle_example():
    """Autonomous vehicle V&V rigor example"""
    print("\n" + "=" * 70)
    print("  AUTONOMOUS VEHICLE EXAMPLE")
    print("=" * 70)
    
    assessor = VnVRigorAssessor(
        system_name="Autonomous Driving Stack",
        criticality_level='CL2',
        ai_module_criticality='AICL_H',
        application_domain='automotive'
    )
    
    level, requirements = assessor.determine_rigor_level()
    
    return assessor


def financial_system_example():
    """Financial system V&V rigor example"""
    print("\n" + "=" * 70)
    print("  FINANCIAL SYSTEM EXAMPLE")
    print("=" * 70)
    
    assessor = VnVRigorAssessor(
        system_name="Trading Platform",
        criticality_level='CL3',
        ai_module_criticality='AICL_M',
        application_domain='financial'
    )
    
    level, requirements = assessor.determine_rigor_level()
    
    return assessor


def general_application_example():
    """General application V&V rigor example"""
    print("\n" + "=" * 70)
    print("  GENERAL APPLICATION EXAMPLE")
    print("=" * 70)
    
    assessor = VnVRigorAssessor(
        system_name="Recommendation Engine",
        criticality_level='CL4',
        ai_module_criticality='AICL_L',
        application_domain='general'
    )
    
    level, requirements = assessor.determine_rigor_level()
    
    return assessor


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║              DRDO V&V RIGOR LEVELS MODULE - TABLE 3 COMPLIANT               ║
║                     Reference: DRDO AI V&V Guidelines                       ║
║                                                                              ║
║  DRDO Table 3 Mapping (VERIFIED):                                            ║
║  CL1: All AICL levels → AIVV_C (Complete)                                   ║
║  CL2: AICL_H → AIVV_C, AICL_M/L → AIVV_E (Extensive)                       ║
║  CL3: AICL_H/M → AIVV_E, AICL_L → AIVV_N (Normal)                          ║
║  CL4: AICL_H → AIVV_E, AICL_M/L → AIVV_N                                   ║
║  CL5: AICL_H → AIVV_E, AICL_M/L → AIVV_N                                   ║
║                                                                              ║
║  DRDO Table 4 - Rigor of V&V (VERBATIM):                                    ║
║  See get_rigor_description_bullets() for full verbatim bullets.             ║
║                                                                              ║
║  Usage:                                                                      ║
║  assessor = VnVRigorAssessor(                                                ║
║      criticality_level="CL2",                                                ║
║      ai_module_criticality="AICL_H"                                          ║
║  )                                                                           ║
║  level, requirements = assessor.determine_rigor_level()                     ║
╚══════════════════════════════════════════════════════════════════════════════╝
    """)
    
    # Run examples
    medical_device_example()
    print("\n" + "-" * 70 + "\n")
    autonomous_vehicle_example()
    print("\n" + "-" * 70 + "\n")
    financial_system_example()
    print("\n" + "-" * 70 + "\n")
    general_application_example()
    
    print("\n" + "=" * 70)
    print("  PRODUCTION USAGE GUIDE")
    print("=" * 70)
    print("""
    1. Basic V&V rigor assessment:
       from vnv_rigor_assessor import VnVRigorAssessor
       
       assessor = VnVRigorAssessor(
           system_name="Your System",
           criticality_level="CL2",          # CL1-CL5 per Table 1
           ai_module_criticality="AICL_H",   # AICL_H/M/L per Table 2
           application_domain="medical"      # Context only
       )
       
       level, requirements = assessor.determine_rigor_level()
    
    2. DRDO Table 3 Mapping (VERIFIED):
       CL1 + AICL_H/M/L → AIVV_C (Complete)
       CL2 + AICL_H     → AIVV_C
       CL2 + AICL_M/L   → AIVV_E (Extensive)
       CL3 + AICL_H/M   → AIVV_E
       CL3 + AICL_L     → AIVV_N (Normal)
       CL4 + AICL_H     → AIVV_E
       CL4 + AICL_M/L   → AIVV_N
       CL5 + AICL_H     → AIVV_E
       CL5 + AICL_M/L   → AIVV_N
    
    3. Get V&V requirements:
       print(f"DRDO Level: {assessor.table3_level.name}")
       print(f"Testing: {requirements.testing_requirements}")
       print(f"Documentation: {requirements.documentation_requirements}")
    
    4. Review outputs:
       - vnv_rigor_report_*.txt - Detailed report
       - vnv_rigor_dashboard_*.png - Visual dashboard
    """)
    
    print("\n[SUCCESS] DRDO V&V Rigor Levels Module ready for production use!")

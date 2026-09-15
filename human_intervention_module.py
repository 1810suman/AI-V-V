"""
================================================================================
HUMAN INTERVENTION MODULE - DRDO V&V GUIDELINES COMPLIANT
================================================================================
Purpose: Determine the level of human oversight required for AI systems
Reference: Revised_DRDO_V_V_Guidelines_for_AI_Software.docx

DRDO Human Involvement Levels (Section 4):
- HIL (Human-in-the-Loop): Human actively involved in decision making
- HOL (Human-over-the-Loop): Human oversees decisions, intervenes in critical situations
- HOOL (Human-out-of-the-Loop): Completely autonomous, no human intervention

Based on Table 2 - AI Module Criticality:
- AICL_H (High): Module in direct path affecting outcome → HIL or HOL
- AICL_M (Medium): Module may or may not be in direct path → HIL or HOL
- AICL_L (Low): Module does not affect mission output → HOOL

INTERPRETIVE NOTES:
1. CL1/CL2 → HIL: Section 4 states "in defence or safety critical applications,
   Human in the Loop is generally used." CL1/CL2 (describing death, permanent
   disability, mission failure) are treated as the operational stand-in for
   "safety critical." This is an interpretive judgment call, not an explicit
   table mapping.

2. AICL_H and AICL_M both map to HOL by default (outside CL1/CL2 override).
   Since the document says "either HIL or HOL is considered" for both,
   defaulting both to HOL is a conservative choice. Safety impact overrides
   can escalate to HIL when warranted.

3. AICL_L + safety_impact='critical' → HIL override: This treats critical
   safety impact as overriding the "low mission impact" classification.
   This is a fail-safe default prioritizing safety over the AICL classification.

Domain Minimums (Internal constraint, not DRDO-specified):
- Defence, Medical, Aerospace: Minimum HIL
- Automotive, Financial: Minimum HOL
- General: Minimum HOOL

Note: Numeric thresholds (approval thresholds, response times, review frequencies)
are implementation defaults for operational guidance, not DRDO-specified values.

Usage:
    oversight = HumanIntervention(ai_module_cl='AICL_H', system_cl='CL2')
    level, requirements = oversight.determine_oversight()
================================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional, Union
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict
import json
import warnings

warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================================================
# DRDO ENUMS - HUMAN INVOLVEMENT (Section 4)
# ============================================================================

class HumanInvolvementLevel(Enum):
    """
    DRDO Human Involvement Levels (Section 4)
    """
    HIL = "HIL - Human-in-the-Loop"
    HOL = "HOL - Human-over-the-Loop"
    HOOL = "HOOL - Human-out-of-the-Loop"
    
    def get_description(self):
        """Get description from DRDO guidelines"""
        descriptions = {
            "HIL - Human-in-the-Loop": "Human is actively involved in decision making",
            "HOL - Human-over-the-Loop": "Human oversees the decision taken by the AI system, with human intervention only when necessary in critical situations",
            "HOOL - Human-out-of-the-Loop": "Completely autonomous, very little or no human intervention"
        }
        return descriptions.get(self.value, "Unknown")
    
    def get_color(self):
        """Get color for visualization"""
        colors = {
            "HIL - Human-in-the-Loop": "#DC143C",
            "HOL - Human-over-the-Loop": "#FFA500",
            "HOOL - Human-out-of-the-Loop": "#90EE90"
        }
        return colors.get(self.value, "#808080")
    
    def get_priority(self):
        """Get intervention priority"""
        priorities = {
            "HIL - Human-in-the-Loop": "P0 - Highest Oversight Required",
            "HOL - Human-over-the-Loop": "P1 - High Oversight Required",
            "HOOL - Human-out-of-the-Loop": "P2 - Minimal Oversight Required"
        }
        return priorities.get(self.value, "P2")
    
    def get_response_time(self):
        """
        Get required human response time.
        NOTE: These are implementation defaults for operational guidance,
        not DRDO-specified values.
        """
        times = {
            "HIL - Human-in-the-Loop": "Real-time - Immediate",
            "HOL - Human-over-the-Loop": "< 1 minute for critical situations",
            "HOOL - Human-out-of-the-Loop": "Periodic monitoring only"
        }
        return times.get(self.value, "Periodic")
    
    def is_hil(self) -> bool:
        return self == HumanInvolvementLevel.HIL
    
    def is_hol(self) -> bool:
        return self == HumanInvolvementLevel.HOL
    
    def is_hool(self) -> bool:
        return self == HumanInvolvementLevel.HOOL


# ============================================================================
# DRDO AI MODULE CRITICALITY (Table 2)
# ============================================================================

class AIModuleCriticalityType(Enum):
    """
    DRDO AI Module Criticality Levels (Table 2)
    """
    AICL_H = "High (AICL_H)"
    AICL_M = "Medium (AICL_M)"
    AICL_L = "Low (AICL_L)"
    
    @classmethod
    def from_string(cls, value: str):
        """Convert string to AIModuleCriticalityType"""
        mapping = {
            'High': cls.AICL_H, 'AICL_H': cls.AICL_H, 'H': cls.AICL_H,
            'Medium': cls.AICL_M, 'AICL_M': cls.AICL_M, 'M': cls.AICL_M,
            'Low': cls.AICL_L, 'AICL_L': cls.AICL_L, 'L': cls.AICL_L
        }
        return mapping.get(value, cls.AICL_L)
    
    def get_description(self):
        """Get description from Table 2 - EXACT wording from document"""
        descriptions = {
            "High (AICL_H)": "The AI module is in the critical/direct path affecting the outcome. Hence its functioning majorly effects the mission outcome.",
            "Medium (AICL_M)": "The AI module might or might not be in the direct path affecting the outcome. However, it does not have major effect on the outcome.",
            "Low (AICL_L)": "The AI module does not affect the mission output. Its presence might only be contributing to better user experience."
        }
        return descriptions.get(self.value, "Unknown")


# ============================================================================
# DRDO SYSTEM CRITICALITY (Table 1)
# ============================================================================

class SystemCriticalityLevel(Enum):
    """
    DRDO System Criticality Levels (Table 1)
    """
    CL1 = "CL1 - Unacceptable"
    CL2 = "CL2 - High Risk"
    CL3 = "CL3 - Limited Risk"
    CL4 = "CL4 - Minimal Risk"
    CL5 = "CL5 - No Risk"
    
    @classmethod
    def from_string(cls, value: str):
        """Convert string to SystemCriticalityLevel"""
        mapping = {
            'CL1': cls.CL1, 'Unacceptable': cls.CL1,
            'CL2': cls.CL2, 'High Risk': cls.CL2,
            'CL3': cls.CL3, 'Limited Risk': cls.CL3,
            'CL4': cls.CL4, 'Minimal Risk': cls.CL4,
            'CL5': cls.CL5, 'No Risk': cls.CL5
        }
        return mapping.get(value, cls.CL5)
    
    def get_description(self):
        """Get description from Table 1 - EXACT wording from document"""
        descriptions = {
            "CL1 - Unacceptable": "Software whose failure can result in one or more of the following: death, permanent total disability, irreversible significant environmental impact, monetary loss of very high value or highest impact on security.",
            "CL2 - High Risk": "Software whose failure can result in one or more of the following: mission/operation failure, permanent partial disability, reversible significant environmental impact, monetary loss of high value or significant impact on security.",
            "CL3 - Limited Risk": "Software whose failure can result in one or more of the following: reduced mission effectiveness, injury or occupational illness, significant user discomfort, reversible moderate environmental impact, monetary loss of moderate value or moderate impact on security.",
            "CL4 - Minimal Risk": "Software whose failure can result in one or more of the following: user discomfort, monetary loss of low value or negligible impact on security.",
            "CL5 - No Risk": "Software whose failure can result in one or more of the following: no User discomfort, no monetary loss and no impact on security and structural analysis software."
        }
        return descriptions.get(self.value, "Unknown")


# ============================================================================
# DRDO DOMAIN REQUIREMENTS
# ============================================================================

DOMAIN_REQUIREMENTS = {
    'defence': {
        'minimum_oversight': HumanInvolvementLevel.HIL,
        'required_roles': ['Mission Commander', 'Safety Officer', 'System Operator'],
        'regulatory_compliance': ['DRDO Standards', 'MIL-STD-882E']
    },
    'medical': {
        'minimum_oversight': HumanInvolvementLevel.HIL,
        'required_roles': ['Medical Doctor', 'Clinical Specialist', 'Risk Manager'],
        'regulatory_compliance': ['FDA', 'HIPAA', 'MDR']
    },
    'automotive': {
        'minimum_oversight': HumanInvolvementLevel.HOL,
        'required_roles': ['Safety Engineer', 'Test Driver', 'Certification Body'],
        'regulatory_compliance': ['ISO 26262', 'UN R157']
    },
    'aerospace': {
        'minimum_oversight': HumanInvolvementLevel.HIL,
        'required_roles': ['Pilot', 'Flight Engineer', 'Air Traffic Controller'],
        'regulatory_compliance': ['DO-178C', 'FAA', 'EASA']
    },
    'financial': {
        'minimum_oversight': HumanInvolvementLevel.HOL,
        'required_roles': ['Compliance Officer', 'Risk Analyst', 'Auditor'],
        'regulatory_compliance': ['SOX', 'PCI-DSS', 'Basel III']
    },
    'general': {
        'minimum_oversight': HumanInvolvementLevel.HOOL,
        'required_roles': ['System Administrator', 'Quality Assurance'],
        'regulatory_compliance': ['GDPR', 'SOC2']
    }
}


# ============================================================================
# DRDO HUMAN INVOLVEMENT DETERMINATION
# ============================================================================

def determine_human_involvement(system_cl: Union[SystemCriticalityLevel, str],
                                ai_module_cl: Union[AIModuleCriticalityType, str],
                                safety_impact: str = 'medium') -> HumanInvolvementLevel:
    """
    Determine Human Involvement level based on DRDO guidelines.
    
    From the document (Section 4):
    "Depending on the criticality classification of the AI module, three levels 
    of Human Oversight can be decided. For High Risk and Medium Risk applications, 
    either Human in the loop or Human over the loop is considered. However, 
    Human out of the loop is generally considered for Low risk applications. 
    (In defence or safety critical applications, Human in the Loop is generally used.)"
    
    This means:
    - AICL_H (High Risk): HIL OR HOL (either is acceptable)
    - AICL_M (Medium Risk): HIL OR HOL (either is acceptable)
    - AICL_L (Low Risk): HOOL generally considered
    
    INTERPRETIVE NOTES:
    1. CL1/CL2 -> HIL: The document's parenthetical "in defence or safety critical
       applications, Human in the Loop is generally used" does not explicitly define
       CL1/CL2 as "safety critical." This code treats CL1/CL2 (which describe death,
       permanent disability, and mission failure outcomes) as the operational
       stand-in for "safety critical." This is a reasonable interpretation but
       is an interpretive judgment call, not a directly specified table mapping.
    
    2. AICL_H and AICL_M both map to HOL by default: Since the document says
       "either HIL or HOL is considered" for both, defaulting both to HOL is
       a conservative choice. Safety impact overrides can escalate to HIL.
    
    3. AICL_L + safety_impact='critical' -> HIL: This treats critical safety
       impact as overriding the AICL classification. This is a fail-safe default.
    """
    # Convert string inputs if needed
    if isinstance(system_cl, str):
        system_cl = SystemCriticalityLevel.from_string(system_cl)
    if isinstance(ai_module_cl, str):
        ai_module_cl = AIModuleCriticalityType.from_string(ai_module_cl)
    
    # SAFETY IMPACT OVERRIDE: Critical safety impact forces HIL
    # Note: This overrides even AICL_L (low mission impact)
    # This check runs FIRST so it takes priority over all other rules
    if safety_impact.lower() == 'critical':
        return HumanInvolvementLevel.HIL
    
    # INTERPRETATION: Treat CL1/CL2 as "safety critical" per Section 4 parenthetical
    # This is an interpretive judgment call, not an explicit table mapping.
    if system_cl in [SystemCriticalityLevel.CL1, SystemCriticalityLevel.CL2]:
        return HumanInvolvementLevel.HIL
    
    # For High and Medium risk: Either HIL or HOL is acceptable
    # INTERPRETIVE NOTE: Both AICL_H and AICL_M default to HOL.
    # Since the document treats both identically ("either HIL or HOL"),
    # this conservative default is consistent with the source text.
    if ai_module_cl in [AIModuleCriticalityType.AICL_H, AIModuleCriticalityType.AICL_M]:
        # High safety impact with High/Medium AI CL suggests HIL
        if safety_impact.lower() == 'high':
            return HumanInvolvementLevel.HIL
        return HumanInvolvementLevel.HOL
    
    # Low risk: HOOL
    return HumanInvolvementLevel.HOOL


def enforce_domain_minimum(level: HumanInvolvementLevel, 
                           domain: str) -> HumanInvolvementLevel:
    """
    Enforce domain-specific minimum oversight requirements.
    
    This ensures that domain configs (defence, medical, etc.) are respected
    as a floor on the computed human involvement level.
    """
    min_level = DOMAIN_REQUIREMENTS.get(domain, {}).get('minimum_oversight')
    
    if min_level is None:
        return level
    
    # Convert levels to numeric for comparison
    level_order = {
        HumanInvolvementLevel.HIL: 3,
        HumanInvolvementLevel.HOL: 2,
        HumanInvolvementLevel.HOOL: 1
    }
    
    if level_order.get(level, 0) < level_order.get(min_level, 0):
        return min_level
    
    return level


# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class OversightRequirement:
    """Human oversight requirements"""
    level: HumanInvolvementLevel
    required_actions: List[str]
    approval_threshold: float  # Implementation default, not DRDO-specified
    review_frequency: str  # Implementation default, not DRDO-specified
    escalation_procedure: str
    human_roles: List[str]
    training_requirements: List[str]
    monitoring_metrics: List[str]
    regulatory_requirements: List[str]  # Now included


@dataclass
class InterventionPoint:
    """Specific intervention points in the AI workflow"""
    point_id: str
    description: str
    trigger_condition: str
    action_required: str
    time_to_respond: str
    escalation_path: str


# ============================================================================
# HUMAN INTERVENTION CLASS - DRDO COMPLIANT
# ============================================================================

class HumanIntervention:
    """
    DRDO-compliant human intervention determination.
    Based on Section 4 - Human Involvement and Table 2 - AI Module Criticality
    
    NOTE: Numeric thresholds (approval thresholds, response times, review frequencies)
    are implementation defaults for operational guidance, not DRDO-specified values.
    
    INTERPRETIVE NOTES:
    1. CL1/CL2 -> HIL: Section 4 parenthetical "safety critical" is interpreted
       as CL1/CL2. This is an interpretive judgment call.
    
    2. AICL_H/AICL_M both -> HOL: Document treats both as "either HIL or HOL."
       Defaulting to HOL is a conservative choice.
    
    3. AICL_L + critical safety_impact -> HIL: Fail-safe override prioritizing safety.
    """
    
    def __init__(self, system_name: str = "AI System",
                 application_domain: str = 'general',
                 system_cl: Union[SystemCriticalityLevel, str] = 'CL3',
                 ai_module_cl: Union[AIModuleCriticalityType, str] = 'AICL_M',
                 safety_impact: str = 'medium',
                 regulatory_requirements: List[str] = None,
                 deployment_environment: str = 'production'):
        """
        Initialize Human Intervention Assessor - DRDO Compliant
        
        Parameters:
        -----------
        system_name : str
            Name of the AI system
        application_domain : str
            'medical', 'automotive', 'aerospace', 'financial', 'defence', 'general'
        system_cl : SystemCriticalityLevel or str
            System criticality level (CL1-CL5) - Table 1
        ai_module_cl : AIModuleCriticalityType or str
            AI module criticality (AICL_H, AICL_M, AICL_L) - Table 2
        safety_impact : str
            'none', 'low', 'medium', 'high', 'critical'
            NOTE: 'critical' forces HIL (overrides AICL_L), 'high' with High/Medium AICL suggests HIL
        regulatory_requirements : List[str]
            List of applicable regulations
        deployment_environment : str
            'development', 'staging', 'production', 'critical'
        """
        print("="*70)
        print("  HUMAN INTERVENTION MODULE - DRDO V&V GUIDELINES COMPLIANT")
        print("  Reference: Section 4 - Human Involvement")
        print("="*70)
        
        self.system_name = system_name
        self.application_domain = application_domain
        
        # Convert string inputs to enums
        if isinstance(system_cl, str):
            self.system_cl = SystemCriticalityLevel.from_string(system_cl)
        else:
            self.system_cl = system_cl
            
        if isinstance(ai_module_cl, str):
            self.ai_module_cl = AIModuleCriticalityType.from_string(ai_module_cl)
        else:
            self.ai_module_cl = ai_module_cl
        
        self.safety_impact = safety_impact
        self.regulatory_requirements = regulatory_requirements or []
        self.deployment_environment = deployment_environment
        
        # Domain-specific settings
        self.domain_config = DOMAIN_REQUIREMENTS.get(application_domain, DOMAIN_REQUIREMENTS['general'])
        
        # Calculate risk scores (internal heuristic, not DRDO-specified)
        self.criticality_numeric = self._criticality_to_numeric(self.system_cl)
        self.risk_score = self._calculate_risk_score()
        
        # Check for contradictory inputs and warn
        self._check_contradictory_inputs()
        
        # Determine oversight level using DRDO guidelines
        # Store raw level before domain enforcement for transparency
        self._raw_oversight_level = determine_human_involvement(
            self.system_cl, 
            self.ai_module_cl,
            self.safety_impact
        )
        
        # Enforce domain minimum (defence/medical/aerospace etc.)
        self.oversight_level = enforce_domain_minimum(self._raw_oversight_level, self.application_domain)
        
        # Generate requirements
        self.oversight_requirements = self._generate_oversight_requirements()
        
        # Generate intervention points
        self.intervention_points = self._generate_intervention_points()
        
        print(f"\n[INIT] DRDO Human Intervention Assessor ready")
        print(f"[SYSTEM] {system_name}")
        print(f"[DOMAIN] {application_domain.upper()}")
        print(f"[SYSTEM CL] {self.system_cl.value} (Table 1)")
        print(f"[AI MODULE CL] {self.ai_module_cl.value} (Table 2)")
        print(f"[SAFETY IMPACT] {safety_impact.upper()}")
        print(f"[HUMAN INVOLVEMENT] {self.oversight_level.value}")
        print(f"[DESCRIPTION] {self.oversight_level.get_description()}")
        if self.oversight_level != self._raw_oversight_level:
            print(f"[DOMAIN MINIMUM] Enforced: {self.oversight_level.value}")
        if self.regulatory_requirements:
            print(f"[REGULATIONS] {', '.join(self.regulatory_requirements)}")
    
    def _check_contradictory_inputs(self):
        """
        Check for contradictory input combinations and issue warnings.
        """
        # AICL_L + critical safety impact: Low mission impact but critical safety
        if self.ai_module_cl == AIModuleCriticalityType.AICL_L and self.safety_impact.lower() == 'critical':
            warnings.warn(
                "AICL_L (low mission impact) combined with critical safety impact. "
                "Critical safety impact will override AICL_L and force HIL. "
                "This is a fail-safe default prioritizing safety over classification.",
                UserWarning
            )
        
        # AICL_L + high safety impact: Low mission impact but high safety
        if self.ai_module_cl == AIModuleCriticalityType.AICL_L and self.safety_impact.lower() == 'high':
            # This will still result in HOOL (since only 'critical' forces HIL for AICL_L)
            # But it's worth noting the potential inconsistency
            print("\n[INFO] AICL_L (low mission impact) combined with high safety impact.")
            print("  Result: HOOL (safety impact 'high' does not override AICL_L)")
    
    def _criticality_to_numeric(self, level: SystemCriticalityLevel) -> float:
        """Convert CL level to numeric score (internal heuristic)"""
        mapping = {
            SystemCriticalityLevel.CL1: 20,
            SystemCriticalityLevel.CL2: 40,
            SystemCriticalityLevel.CL3: 60,
            SystemCriticalityLevel.CL4: 80,
            SystemCriticalityLevel.CL5: 95
        }
        return mapping.get(level, 50)
    
    def _safety_to_score(self, impact: str) -> float:
        """Convert safety impact to score (internal heuristic)"""
        mapping = {
            'none': 0,
            'low': 25,
            'medium': 50,
            'high': 75,
            'critical': 100
        }
        return mapping.get(impact.lower(), 50)
    
    def _calculate_risk_score(self) -> float:
        """
        Calculate risk score (internal heuristic, not DRDO-specified)
        """
        # Convert AICL to score
        aicl_scores = {
            AIModuleCriticalityType.AICL_H: 80,
            AIModuleCriticalityType.AICL_M: 50,
            AIModuleCriticalityType.AICL_L: 20
        }
        aicl_score = aicl_scores.get(self.ai_module_cl, 50)
        
        # Safety score
        safety_score = self._safety_to_score(self.safety_impact)
        
        # Weighted combination (implementation default)
        combined = (self.criticality_numeric * 0.4 +
                   aicl_score * 0.35 +
                   safety_score * 0.25)
        
        return min(100, combined)
    
    def _generate_oversight_requirements(self) -> OversightRequirement:
        """
        Generate detailed oversight requirements.
        
        NOTE: Numeric thresholds and frequencies are implementation defaults
        for operational guidance, not DRDO-specified values.
        """
        
        if self.oversight_level == HumanInvolvementLevel.HIL:
            required_actions = [
                "Human is actively involved in all decision making",
                "Human reviews all critical outputs before execution",
                "Human can override AI decisions at any point",
                "Real-time monitoring of AI performance"
            ]
            # Implementation defaults, not DRDO-specified
            approval_threshold = 0.50
            review_frequency = "realtime"
            escalation_procedure = "Immediate handoff to human operator → Supervisor review"
            human_roles = ["Primary Decision Maker", "Supervisor", "Safety Monitor"]
            training_requirements = [
                "System functionality and limitations",
                "Manual override procedures",
                "Emergency response protocols",
                "Safety-critical decision making"
            ]
            monitoring_metrics = [
                "Human response time",
                "Override frequency",
                "Decision accuracy comparison",
                "Operator workload"
            ]
            
        elif self.oversight_level == HumanInvolvementLevel.HOL:
            required_actions = [
                "Human oversees AI decisions",
                "Human intervention only when necessary",
                "Human reviews edge cases and critical situations",
                "Periodic review of AI performance"
            ]
            # Implementation defaults, not DRDO-specified
            approval_threshold = 0.75
            review_frequency = "hourly"
            escalation_procedure = "Alert human operator → Escalate to supervisor if unresolved"
            human_roles = ["Oversight Operator", "Quality Assurance", "Risk Manager"]
            training_requirements = [
                "System functionality and limitations",
                "Intervention trigger identification",
                "Escalation protocols"
            ]
            monitoring_metrics = [
                "Human response time",
                "Intervention frequency",
                "Confidence score distribution",
                "Edge case detection rate"
            ]
            
        else:  # HOOL
            required_actions = [
                "No human intervention required",
                "Periodic automated monitoring",
                "Post-deployment review and audit"
            ]
            # Implementation defaults, not DRDO-specified
            approval_threshold = 0.95
            review_frequency = "weekly"
            escalation_procedure = "Automated alert to system administrator"
            human_roles = ["System Monitor", "Quality Assurance"]
            training_requirements = [
                "System functionality overview",
                "Performance monitoring",
                "Audit procedures"
            ]
            monitoring_metrics = [
                "System performance metrics",
                "Error rates",
                "Drift detection"
            ]
        
        # Add domain-specific requirements
        human_roles.extend(self.domain_config.get('required_roles', []))
        
        return OversightRequirement(
            level=self.oversight_level,
            required_actions=required_actions,
            approval_threshold=approval_threshold,
            review_frequency=review_frequency,
            escalation_procedure=escalation_procedure,
            human_roles=human_roles,
            training_requirements=training_requirements,
            monitoring_metrics=monitoring_metrics,
            regulatory_requirements=self.regulatory_requirements  # Now included
        )
    
    def _generate_intervention_points(self) -> List[InterventionPoint]:
        """Generate specific intervention points based on DRDO levels"""
        points = []
        
        # HIL: Extensive intervention points
        if self.oversight_level == HumanInvolvementLevel.HIL:
            points.extend([
                InterventionPoint(
                    point_id="INT-001",
                    description="All critical decisions require human approval",
                    trigger_condition="Any decision affecting safety or mission",
                    action_required="Human reviews and approves",
                    time_to_respond="Immediate",
                    escalation_path="Senior authority review"
                ),
                InterventionPoint(
                    point_id="INT-002",
                    description="Human override available at all times",
                    trigger_condition="Operator decides to override AI",
                    action_required="Manual override executed",
                    time_to_respond="Immediate",
                    escalation_path="Supervisor notification"
                ),
                InterventionPoint(
                    point_id="INT-003",
                    description="Real-time monitoring of all outputs",
                    trigger_condition="Any output generated",
                    action_required="Human reviews and validates",
                    time_to_respond="Real-time",
                    escalation_path="Alert if no response"
                )
            ])
        
        # HOL: Moderate intervention points
        elif self.oversight_level == HumanInvolvementLevel.HOL:
            points.extend([
                InterventionPoint(
                    point_id="INT-001",
                    description="Low confidence predictions require review",
                    trigger_condition=f"Confidence below {self.oversight_requirements.approval_threshold:.0%}",
                    action_required="Human reviews and validates",
                    time_to_respond="30 seconds",
                    escalation_path="Supervisor review"
                ),
                InterventionPoint(
                    point_id="INT-002",
                    description="Edge cases require human oversight",
                    trigger_condition="Input matches edge case pattern",
                    action_required="Human reviews decision",
                    time_to_respond="60 seconds",
                    escalation_path="Expert review"
                ),
                InterventionPoint(
                    point_id="INT-003",
                    description="System degradation requires intervention",
                    trigger_condition="Performance below threshold",
                    action_required="Human investigates and intervenes",
                    time_to_respond="5 minutes",
                    escalation_path="Engineering team"
                )
            ])
        
        # HOOL: Minimal intervention points
        else:
            points.extend([
                InterventionPoint(
                    point_id="INT-001",
                    description="Post-deployment performance review",
                    trigger_condition="System health metrics",
                    action_required="Automated review and alert",
                    time_to_respond="Periodic",
                    escalation_path="System administrator"
                ),
                InterventionPoint(
                    point_id="INT-002",
                    description="Critical system failure requires attention",
                    trigger_condition="System error or failure",
                    action_required="Automated alert to support team",
                    time_to_respond="15 minutes",
                    escalation_path="Support team"
                )
            ])
        
        return points
    
    # ========================================================================
    # REPORTING AND VISUALIZATION
    # ========================================================================
    
    def generate_report(self) -> Dict[str, Any]:
        """
        Generate comprehensive DRDO human intervention report
        """
        print("\n" + "="*70)
        print("  DRDO HUMAN INTERVENTION ASSESSMENT REPORT")
        print("  Reference: Section 4 - Human Involvement")
        print("="*70)
        
        print(f"\n[SYSTEM INFORMATION]")
        print(f"   System Name: {self.system_name}")
        print(f"   Domain: {self.application_domain.upper()}")
        print(f"   Environment: {self.deployment_environment}")
        if self.regulatory_requirements:
            print(f"   Regulatory Requirements: {', '.join(self.regulatory_requirements)}")
        
        print(f"\n[DRDO CRITICALITY ASSESSMENT]")
        print(f"   System CL (Table 1): {self.system_cl.value}")
        print(f"   System Description: {self.system_cl.get_description()[:80]}...")
        print(f"   AI Module CL (Table 2): {self.ai_module_cl.value}")
        print(f"   AI Module Description: {self.ai_module_cl.get_description()}")
        print(f"   Safety Impact: {self.safety_impact.upper()}")
        print(f"   Risk Score: {self.risk_score:.1f}/100 (Internal heuristic)")
        
        print(f"\n[HUMAN INVOLVEMENT DETERMINATION]")
        print(f"   Level: {self.oversight_level.value}")
        print(f"   Description: {self.oversight_level.get_description()}")
        print(f"   Priority: {self.oversight_level.get_priority()}")
        print(f"   Response Time: {self.oversight_level.get_response_time()}")
        print(f"   Approval Threshold: {self.oversight_requirements.approval_threshold:.0%} (Implementation default)")
        print(f"   Review Frequency: {self.oversight_requirements.review_frequency} (Implementation default)")
        
        # FIXED: Use .name to get "CL1" or "CL2" instead of slicing .value
        if self.system_cl in [SystemCriticalityLevel.CL1, SystemCriticalityLevel.CL2]:
            print(f"\n   [INTERPRETIVE NOTE]")
            print(f"   {self.system_cl.name} treated as 'safety critical' per Section 4")
            print(f"   This is an interpretive judgment call, not an explicit table mapping.")
        
        # Show interpretive note if AICL_H/AICL_M collapsed
        if self.ai_module_cl in [AIModuleCriticalityType.AICL_H, AIModuleCriticalityType.AICL_M]:
            print(f"\n   [INTERPRETIVE NOTE]")
            print(f"   AICL_H and AICL_M both default to HOL (Section 4)")
            print(f"   Document treats both as 'either HIL or HOL' - conservative default")
        
        # Show override note if AICL_L + critical safety
        if self.ai_module_cl == AIModuleCriticalityType.AICL_L and self.safety_impact.lower() == 'critical':
            print(f"\n   [OVERRIDE NOTE]")
            print(f"   AICL_L overridden by critical safety impact → HIL")
            print(f"   This is a fail-safe default prioritizing safety.")
        
        if self.oversight_level != self._raw_oversight_level:
            print(f"   Domain Minimum Enforced: {DOMAIN_REQUIREMENTS.get(self.application_domain, {}).get('minimum_oversight', '').value}")
        
        print(f"\n[REQUIRED ACTIONS]")
        for action in self.oversight_requirements.required_actions:
            print(f"   • {action}")
        
        print(f"\n[HUMAN ROLES REQUIRED]")
        for role in self.oversight_requirements.human_roles:
            print(f"   • {role}")
        
        print(f"\n[TRAINING REQUIREMENTS]")
        for training in self.oversight_requirements.training_requirements:
            print(f"   • {training}")
        
        print(f"\n[INTERVENTION POINTS]")
        for point in self.intervention_points:
            print(f"\n   [{point.point_id}] {point.description}")
            print(f"      Trigger: {point.trigger_condition}")
            print(f"      Action: {point.action_required}")
            print(f"      Response Time: {point.time_to_respond}")
        
        print(f"\n[ESCALATION PROCEDURE]")
        print(f"   {self.oversight_requirements.escalation_procedure}")
        
        print(f"\n[MONITORING METRICS]")
        for metric in self.oversight_requirements.monitoring_metrics:
            print(f"   • {metric}")
        
        if self.regulatory_requirements:
            print(f"\n[REGULATORY REQUIREMENTS]")
            for req in self.regulatory_requirements:
                print(f"   • {req}")
        
        # Deployment recommendation
        print(f"\n[DEPLOYMENT RECOMMENDATION]")
        if self.oversight_level == HumanInvolvementLevel.HIL:
            print("   ❌ DEPLOY ONLY WITH HUMAN-IN-THE-LOOP")
            print("   → Human must be actively involved in all decisions")
            print("   → 24/7 operator availability required")
        elif self.oversight_level == HumanInvolvementLevel.HOL:
            print("   ⚠️ DEPLOY WITH HUMAN-OVER-THE-LOOP")
            print("   → Human oversight required for critical situations")
            print("   → Establish real-time notification system")
        else:  # HOOL
            print("   ✅ READY FOR FULLY AUTONOMOUS DEPLOYMENT")
            print("   → Standard monitoring sufficient")
            print("   → Periodic reviews recommended")
        
        # Save report
        self._save_report()
        
        # Create dashboard
        self._create_dashboard()
        
        return {
            'system_cl': self.system_cl.value,
            'ai_module_cl': self.ai_module_cl.value,
            'risk_score': self.risk_score,
            'oversight_level': self.oversight_level,
            'raw_oversight_level': self._raw_oversight_level,
            'requirements': self.oversight_requirements,
            'intervention_points': self.intervention_points
        }
    
    def _save_report(self):
        """Save DRDO human intervention report"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"drdo_human_intervention_report_{self.system_name.replace(' ', '_')}_{timestamp}.txt"
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("DRDO HUMAN INTERVENTION ASSESSMENT REPORT\n")
            f.write("Reference: Section 4 - Human Involvement\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"System: {self.system_name}\n")
            f.write(f"Domain: {self.application_domain.upper()}\n")
            if self.regulatory_requirements:
                f.write(f"Regulatory Requirements: {', '.join(self.regulatory_requirements)}\n")
            f.write("="*70 + "\n\n")
            
            f.write("DRDO CRITICALITY ASSESSMENT:\n")
            f.write(f"  System CL (Table 1): {self.system_cl.value}\n")
            f.write(f"  AI Module CL (Table 2): {self.ai_module_cl.value}\n")
            f.write(f"  AI Module Description: {self.ai_module_cl.get_description()}\n")
            f.write(f"  Risk Score: {self.risk_score:.1f}/100 (Internal heuristic)\n\n")
            
            f.write("HUMAN INVOLVEMENT (Section 4):\n")
            f.write(f"  Level: {self.oversight_level.value}\n")
            f.write(f"  Description: {self.oversight_level.get_description()}\n")
            f.write(f"  Priority: {self.oversight_level.get_priority()}\n")
            f.write(f"  Response Time: {self.oversight_level.get_response_time()}\n")
            f.write(f"  Approval Threshold: {self.oversight_requirements.approval_threshold:.0%} (Implementation default)\n")
            f.write(f"  Review Frequency: {self.oversight_requirements.review_frequency} (Implementation default)\n")
            
            if self.system_cl in [SystemCriticalityLevel.CL1, SystemCriticalityLevel.CL2]:
                f.write("\nINTERPRETIVE NOTE (CL1/CL2):\n")
                f.write(f"  {self.system_cl.name} treated as 'safety critical' per Section 4 parenthetical.\n")
                f.write("  This is an interpretive judgment call, not an explicit table mapping.\n")
            
            if self.ai_module_cl in [AIModuleCriticalityType.AICL_H, AIModuleCriticalityType.AICL_M]:
                f.write("\nINTERPRETIVE NOTE (AICL_H/AICL_M):\n")
                f.write("  AICL_H and AICL_M both default to HOL.\n")
                f.write("  Document treats both as 'either HIL or HOL.'\n")
                f.write("  Conservative default consistent with source text.\n")
            
            if self.ai_module_cl == AIModuleCriticalityType.AICL_L and self.safety_impact.lower() == 'critical':
                f.write("\nOVERRIDE NOTE:\n")
                f.write("  AICL_L overridden by critical safety impact → HIL.\n")
                f.write("  Fail-safe default prioritizing safety over classification.\n")
            
            f.write("\nREQUIRED ACTIONS:\n")
            for action in self.oversight_requirements.required_actions:
                f.write(f"  • {action}\n")
            
            f.write("\nHUMAN ROLES:\n")
            for role in self.oversight_requirements.human_roles:
                f.write(f"  • {role}\n")
            
            f.write("\nTRAINING REQUIREMENTS:\n")
            for training in self.oversight_requirements.training_requirements:
                f.write(f"  • {training}\n")
            
            f.write("\nINTERVENTION POINTS:\n")
            for point in self.intervention_points:
                f.write(f"\n  [{point.point_id}] {point.description}\n")
                f.write(f"    Trigger: {point.trigger_condition}\n")
                f.write(f"    Action: {point.action_required}\n")
            
            if self.regulatory_requirements:
                f.write("\nREGULATORY REQUIREMENTS:\n")
                for req in self.regulatory_requirements:
                    f.write(f"  • {req}\n")
            
            f.write("\nREFERENCE TABLES:\n")
            f.write("  Table 1: System Criticality Levels (CL1-CL5)\n")
            f.write("  Table 2: AI Module Criticality (AICL_H/M/L)\n")
            f.write("  Section 4: Human Involvement (HIL/HOL/HOOL)\n")
            
            f.write("\nNOTE: Numeric thresholds (approval thresholds, response times,\n")
            f.write("review frequencies) are implementation defaults for operational\n")
            f.write("guidance, not DRDO-specified values.\n")
        
        print(f"\n[SAVED] DRDO Report: '{filename}'")
    
    def _create_dashboard(self):
        """Create DRDO human intervention dashboard"""
        try:
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            fig.suptitle('DRDO Human Intervention Dashboard - Section 4', fontsize=14, fontweight='bold')
            
            # 1. Oversight Level Display
            ax = axes[0, 0]
            ax.axis('off')
            level_text = f"""
            DRDO HUMAN INVOLVEMENT LEVEL
            
            {self.oversight_level.value}
            
            {self.oversight_level.get_description()}
            
            Priority: {self.oversight_level.get_priority()}
            Response: {self.oversight_level.get_response_time()}
            
            NOTE: Numeric thresholds are implementation defaults,
            not DRDO-specified values.
            """
            ax.text(0.1, 0.5, level_text, transform=ax.transAxes, fontsize=10,
                   verticalalignment='center', family='monospace',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            ax.set_title('Human Involvement (Section 4)')
            
            # 2. Criticality Assessment
            ax = axes[0, 1]
            ax.axis('off')
            criticality_text = f"""
            DRDO CRITICALITY ASSESSMENT
            
            System CL (Table 1): {self.system_cl.value}
            {self.system_cl.get_description()[:60]}...
            
            AI Module CL (Table 2): {self.ai_module_cl.value}
            {self.ai_module_cl.get_description()}
            
            Safety Impact: {self.safety_impact.upper()}
            Risk Score: {self.risk_score:.1f}/100 (Internal heuristic)
            """
            ax.text(0.1, 0.5, criticality_text, transform=ax.transAxes, fontsize=10,
                   verticalalignment='center', family='monospace',
                   bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
            ax.set_title('Tables 1 & 2 Assessment')
            
            # 3. Required Actions
            ax = axes[1, 0]
            ax.axis('off')
            actions_text = "REQUIRED ACTIONS\n" + "\n".join([f"• {a}" for a in self.oversight_requirements.required_actions[:5]])
            ax.text(0.1, 0.5, actions_text, transform=ax.transAxes, fontsize=10,
                   verticalalignment='center', family='monospace',
                   bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.3))
            ax.set_title('Required Actions')
            
            # 4. Intervention Points
            ax = axes[1, 1]
            ax.axis('off')
            points_text = "INTERVENTION POINTS\n"
            for p in self.intervention_points[:3]:
                points_text += f"\n[{p.point_id}] {p.description[:30]}..."
            ax.text(0.1, 0.5, points_text, transform=ax.transAxes, fontsize=9,
                   verticalalignment='center', family='monospace',
                   bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.3))
            ax.set_title('Intervention Points')
            
            plt.tight_layout()
            plt.savefig(f'drdo_human_intervention_dashboard_{self.system_name.replace(" ", "_")}.png', dpi=150, bbox_inches='tight')
            print(f"[PLOT] DRDO Dashboard saved: 'drdo_human_intervention_dashboard_{self.system_name.replace(' ', '_')}.png'")
            plt.close()
            
        except Exception as e:
            print(f"[WARNING] Dashboard creation failed: {e}")
    
    def determine_oversight(self) -> Tuple[HumanInvolvementLevel, OversightRequirement]:
        """
        Main method to determine human oversight requirements
        """
        print("\n" + "👤"*35)
        print("  DETERMINING DRDO HUMAN OVERSIGHT REQUIREMENTS")
        print("  Based on Section 4 - Human Involvement")
        print("👤"*35)
        
        report = self.generate_report()
        
        print("\n" + "👤"*35)
        print("  ASSESSMENT COMPLETE")
        print(f"  Level: {self.oversight_level.value}")
        print("👤"*35)
        
        return self.oversight_level, self.oversight_requirements


# ============================================================================
# QUICK START EXAMPLES - DRDO COMPLIANT
# ============================================================================

def defence_domain_example():
    """Defence system example - DRDO specific"""
    print("\n" + "="*70)
    print("  DEFENCE DOMAIN EXAMPLE (DRDO Specific)")
    print("="*70)
    
    intervention = HumanIntervention(
        system_name="Weapon Control System",
        application_domain='defence',
        system_cl='CL1',  # Unacceptable - highest criticality
        ai_module_cl='AICL_H',  # High - direct path affecting outcome
        safety_impact='critical',
        deployment_environment='production',
        regulatory_requirements=['DRDO Standards', 'MIL-STD-882E']
    )
    
    level, requirements = intervention.determine_oversight()
    
    print(f"\n[RESULT] {level.value}")
    print(f"   Description: {level.get_description()}")
    
    return intervention


def medical_domain_example():
    """Medical AI system example"""
    print("\n" + "="*70)
    print("  MEDICAL AI SYSTEM EXAMPLE")
    print("="*70)
    
    intervention = HumanIntervention(
        system_name="AI Diagnostic Assistant",
        application_domain='medical',
        system_cl='CL3',  # Limited Risk
        ai_module_cl='AICL_H',  # High - direct path affecting diagnosis
        safety_impact='critical',
        deployment_environment='production',
        regulatory_requirements=['FDA', 'HIPAA', 'MDR']
    )
    
    level, requirements = intervention.determine_oversight()
    
    return intervention


def autonomous_vehicle_example():
    """Autonomous vehicle example"""
    print("\n" + "="*70)
    print("  AUTONOMOUS VEHICLE EXAMPLE")
    print("="*70)
    
    intervention = HumanIntervention(
        system_name="Autonomous Driving System",
        application_domain='automotive',
        system_cl='CL2',  # High Risk
        ai_module_cl='AICL_H',  # High - direct path affecting driving decisions
        safety_impact='high',
        deployment_environment='production',
        regulatory_requirements=['ISO 26262', 'UN R157']
    )
    
    level, requirements = intervention.determine_oversight()
    
    return intervention


def financial_domain_example():
    """Financial fraud detection example"""
    print("\n" + "="*70)
    print("  FINANCIAL SYSTEM EXAMPLE")
    print("="*70)
    
    intervention = HumanIntervention(
        system_name="Fraud Detection System",
        application_domain='financial',
        system_cl='CL3',  # Limited Risk
        ai_module_cl='AICL_M',  # Medium - may or may not be in direct path
        safety_impact='low',
        deployment_environment='production',
        regulatory_requirements=['SOX', 'PCI-DSS']
    )
    
    level, requirements = intervention.determine_oversight()
    
    return intervention


def general_domain_example():
    """General business application example"""
    print("\n" + "="*70)
    print("  GENERAL BUSINESS EXAMPLE")
    print("="*70)
    
    intervention = HumanIntervention(
        system_name="Customer Recommendation Engine",
        application_domain='general',
        system_cl='CL4',  # Minimal Risk
        ai_module_cl='AICL_L',  # Low - does not affect mission output
        safety_impact='none',
        deployment_environment='production'
    )
    
    level, requirements = intervention.determine_oversight()
    
    return intervention


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("""
╔═══════════════════════════════════════════════════════════════════════╗
║              DRDO HUMAN INTERVENTION MODULE                           ║
║  Based on Section 4 - Human Involvement                              ║
║                                                                        ║
║  DRDO HUMAN INVOLVEMENT LEVELS:                                       ║
║  👤 HIL - Human-in-the-Loop (Active involvement)                     ║
║  👤 HOL - Human-over-the-Loop (Oversight, critical only)            ║
║  👤 HOOL - Human-out-of-the-Loop (Fully autonomous)                  ║
║                                                                        ║
║  Based on Table 2 - AI Module Criticality:                          ║
║  🔴 AICL_H (High) → HIL or HOL                                      ║
║  🟠 AICL_M (Medium) → HIL or HOL                                    ║
║  🟢 AICL_L (Low) → HOOL                                             ║
║                                                                        ║
║  INTERPRETIVE NOTES:                                                  ║
║  • CL1/CL2 treated as 'safety critical' per Section 4 parenthetical  ║
║  • AICL_H/AICL_M both default to HOL (document treats identically)   ║
║  • AICL_L + critical safety_impact → HIL (fail-safe override)       ║
║                                                                        ║
║  NOTE: Numeric thresholds are implementation defaults,               ║
║  not DRDO-specified values.                                          ║
╚═══════════════════════════════════════════════════════════════════════╝
    """)
    
    # Run examples
    defence_domain_example()
    print("\n" + "-"*70 + "\n")
    medical_domain_example()
    print("\n" + "-"*70 + "\n")
    autonomous_vehicle_example()
    print("\n" + "-"*70 + "\n")
    financial_domain_example()
    print("\n" + "-"*70 + "\n")
    general_domain_example()
    
    print("\n" + "="*70)
    print("  DRDO COMPLIANT USAGE GUIDE")
    print("  Reference: Section 4 - Human Involvement")
    print("="*70)
    print("""
    1. DRDO Human Intervention Assessment:
       from human_intervention_module import HumanIntervention
       
       intervention = HumanIntervention(
           system_name="Weapon Control System",
           application_domain='defence',
           system_cl='CL1',        # From Table 1 assessment
           ai_module_cl='AICL_H',  # From Table 2 assessment
           safety_impact='critical',
           deployment_environment='production',
           regulatory_requirements=['DRDO Standards', 'MIL-STD-882E']
       )
       
       level, requirements = intervention.determine_oversight()
    
    2. Check deployment readiness:
       if level.is_hil():
           print("HIL required - Deploy only with human-in-loop")
       elif level.is_hol():
           print("HOL required - Deploy with human oversight")
       else:
           print("HOOL - Fully autonomous deployment allowed")
    
    3. Table 2 Reference for Human Involvement:
       AICL_H (High) → HIL or HOL (either acceptable)
       AICL_M (Medium) → HIL or HOL (either acceptable)  
       AICL_L (Low) → HOOL
       
       INTERPRETIVE: CL1/CL2 → HIL (safety critical per Section 4)
       INTERPRETIVE: AICL_H/AICL_M both default to HOL
    
    4. Domain Minimums (enforced):
       Defence, Medical, Aerospace → Minimum HIL
       Automotive, Financial → Minimum HOL
       General → Minimum HOOL
    
    5. Review outputs:
       - drdo_human_intervention_report_*.txt - Detailed DRDO report
       - drdo_human_intervention_dashboard_*.png - Visual dashboard
    
    6. NOTE: Numeric thresholds (approval thresholds, response times,
       review frequencies) are implementation defaults for operational
       guidance, not DRDO-specified values.
    """)
    
    print("\n[SUCCESS] DRDO Human Intervention Module ready for production use!")

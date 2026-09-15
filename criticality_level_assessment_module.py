"""
================================================================================
CRITICALITY LEVEL ASSESSMENT MODULE - DRDO V&V GUIDELINES COMPLIANT
================================================================================
Purpose: Classify software based on risk levels using CL1 to CL5 classifications
Reference: Revised_DRDO_V_V_Guidelines_for_AI_Software.docx

Table 1: Criticality Levels Assessment (DRDO V&V Guidelines)
- CL1 (Unacceptable): Death, permanent disability, irreversible environmental impact
- CL2 (High Risk): Mission failure, permanent partial disability
- CL3 (Limited Risk): Reduced mission effectiveness, injury
- CL4 (Minimal Risk): User discomfort, low monetary loss
- CL5 (No Risk): No user discomfort, no monetary loss

Table 3: V&V Rigor Levels (JOINT mapping with AI Module Criticality)
Table 4: Rigor of V&V (AIVV_C, AIVV_E, AIVV_N descriptions)

IMPORTANT: Table 1 assessment is QUALITATIVE.
The user matches the software's failure consequences to one of the five
CL descriptions. There is NO numeric scoring formula in the document.

This module provides:
1. Table 1 - System Criticality Levels (CL1-CL5) with descriptions
2. Table 2 - AI Module Criticality (AICL_H/M/L) - SHARED enum
3. Table 3 - V&V Rigor mapping (requires BOTH CL and AICL)
4. Table 4 - V&V Rigor descriptions
================================================================================
"""

from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional, Union
from dataclasses import dataclass, field
from enum import Enum
import warnings

warnings.filterwarnings('ignore')


# ============================================================================
# TABLE 1 - SYSTEM CRITICALITY LEVELS
# ============================================================================

class CriticalityLevel(Enum):
    """
    DRDO System Software Criticality Levels (Table 1)
    Based on MIL-STD-882E Software Criticality Index (SwCI)
    """
    CL1 = "CL1 - Unacceptable"
    CL2 = "CL2 - High Risk"
    CL3 = "CL3 - Limited Risk"
    CL4 = "CL4 - Minimal Risk"
    CL5 = "CL5 - No Risk"
    
    @classmethod
    def from_string(cls, value: str):
        """Convert string to CriticalityLevel"""
        mapping = {
            'CL1': cls.CL1, 'Unacceptable': cls.CL1,
            'CL2': cls.CL2, 'High Risk': cls.CL2,
            'CL3': cls.CL3, 'Limited Risk': cls.CL3,
            'CL4': cls.CL4, 'Minimal Risk': cls.CL4,
            'CL5': cls.CL5, 'No Risk': cls.CL5
        }
        return mapping.get(value, cls.CL5)
    
    @classmethod
    def from_enum(cls, value):
        """Convert from any enum instance to CriticalityLevel"""
        if isinstance(value, cls):
            return value
        if hasattr(value, 'value'):
            return cls.from_string(value.value)
        return cls.from_string(str(value))
    
    def get_description(self):
        """
        Get failure consequences description from Table 1
        EXACT wording from the document
        """
        descriptions = {
            "CL1 - Unacceptable": "Software whose failure can result in one or more of the following: death, permanent total disability, irreversible significant environmental impact, monetary loss of very high value or highest impact on security.",
            "CL2 - High Risk": "Software whose failure can result in one or more of the following: mission/operation failure, permanent partial disability, reversible significant environmental impact, monetary loss of high value or significant impact on security.",
            "CL3 - Limited Risk": "Software whose failure can result in one or more of the following: reduced mission effectiveness, injury or occupational illness, significant user discomfort, reversible moderate environmental impact, monetary loss of moderate value or moderate impact on security.",
            "CL4 - Minimal Risk": "Software whose failure can result in one or more of the following: user discomfort, monetary loss of low value or negligible impact on security.",
            "CL5 - No Risk": "Software whose failure can result in one or more of the following: no User discomfort, no monetary loss and no impact on security and structural analysis software."
        }
        return descriptions.get(self.value, "Unknown")
    
    def get_color(self):
        """Get color for visualization"""
        colors = {
            "CL1 - Unacceptable": "#8B0000",
            "CL2 - High Risk": "#DC143C",
            "CL3 - Limited Risk": "#FFA500",
            "CL4 - Minimal Risk": "#FFD700",
            "CL5 - No Risk": "#90EE90"
        }
        return colors.get(self.value, "#808080")


# ============================================================================
# TABLE 2 - AI MODULE CRITICALITY - SHARED ENUM (SINGLE SOURCE OF TRUTH)
# ============================================================================

class AIModuleCriticalityType(Enum):
    """
    AI Module Criticality Types (Table 2)
    Used in Table 3 mapping
    
    THIS IS THE SHARED ENUM - both modules must import from here.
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
    
    @classmethod
    def from_enum(cls, value):
        """
        Convert from any enum instance to AIModuleCriticalityType.
        This handles foreign enum instances from other modules.
        """
        if isinstance(value, cls):
            return value
        if hasattr(value, 'value'):
            return cls.from_string(value.value)
        return cls.from_string(str(value))
    
    def get_description(self):
        """
        Get description from Table 2
        EXACT wording from the document
        """
        descriptions = {
            "High (AICL_H)": "The AI module is in the critical/direct path affecting the outcome. Hence its functioning majorly effects the mission outcome.",
            "Medium (AICL_M)": "The AI module might or might not be in the direct path affecting the outcome. However, it does not have major effect on the outcome.",
            "Low (AICL_L)": "The AI module does not affect the mission output. Its presence might only be contributing to better user experience."
        }
        return descriptions.get(self.value, "Unknown")


# ============================================================================
# TABLE 3 - V&V RIGOR LEVELS (JOINT MAPPING)
# ============================================================================

class VVRigorLevel(Enum):
    """
    DRDO V&V Rigor Levels (Table 4)
    """
    AIVV_C = "AIVV_C (Complete)"
    AIVV_E = "AIVV_E (Extensive)"
    AIVV_N = "AIVV_N (Normal)"
    
    def get_description(self):
        """
        Get description from Table 4
        EXACT wording from the document
        """
        descriptions = {
            "AIVV_C (Complete)": "The V&V should not only be extensive but should also ensure testing with real data samples covering all the specified scenarios along with relevant data. Synthetic data can only be used sparingly. Over and Above Extensive, this level of V&V involves explainability, regulatory compliance, security, reliability under various conditions and fail-safe mechanisms. Complete verification is mandatory for every update of AI model.",
            "AIVV_E (Extensive)": "The V&V shall be exhaustive and test data can have relevant data and synthetic data where real data is not available. However, for important test cases, real data shall also be made available. Extensive Verification is mandatory for every update of AI model. Over and above V&V level of Normal, it includes robustness, fairness, bias detection, and adversarial testing. Ensures reliability under different conditions.",
            "AIVV_N (Normal)": "All important V&V and test cases will be verified with real data and if required can be supplemented with relevant data and synthetic data where real data is not available. It is desirable to have as much real data possible. Normal Testing shall be repeated for major update of AI model because of either change in architecture or major change in data, etc. It is desirable to repeat the tests and verification process for any slight changes in data or architecture. The tests focus on functionality, performance, and usability. Ensures the AI meets expected behavior but does not require deep validation."
        }
        return descriptions.get(self.value, "Unknown")


# ============================================================================
# TABLE 3 MAPPING - EXACTLY AS PER DOCUMENT
# ============================================================================

"""
TABLE 3: Suggested V&V Levels corresponding to software criticality and AI Module Criticality

+-------+----------------------------------------------+---------------+
| CL1   | High (CL1_AICL_H)                            | AIVV_C        |
|       | Medium (CL1_AICL_M)                          | AIVV_C        |
|       | Low (CL1_AICL_L)                             | AIVV_C        |
+-------+----------------------------------------------+---------------+
| CL2   | High (CL2_AICL_H)                            | AIVV_C        |
|       | Medium (CL2_AICL_M)                          | AIVV_E        |
|       | Low (CL2_AICL_L)                             | AIVV_E        |
+-------+----------------------------------------------+---------------+
| CL3   | High (CL3_AICL_H)                            | AIVV_E        |
|       | Medium (CL3_AICL_M)                          | AIVV_E        |
|       | Low (CL3_AICL_L)                             | AIVV_N        |
+-------+----------------------------------------------+---------------+
| CL4   | High (CL3_AICL_H) [NOTE: Doc says CL3 here]  | AIVV_E        |
|       | Medium (CL3_AICL_M) [NOTE: Doc says CL3 here]| AIVV_N        |
|       | Low (CL3_AICL_L) [NOTE: Doc says CL3 here]   | AIVV_N        |
+-------+----------------------------------------------+---------------+
| CL5   | High (CL3_AICL_H) [NOTE: Doc says CL3 here]  | AIVV_E        |
|       | Medium (CL3_AICL_M) [NOTE: Doc says CL3 here]| AIVV_N        |
|       | Low (CL3_AICL_L) [NOTE: Doc says CL3 here]   | AIVV_N        |
+-------+----------------------------------------------+---------------+

NOTE: The document's Table 3 has a copy-paste artifact where CL4 and CL5 rows
are labeled as "CL3_AICL_H/M/L" but contain the correct CL4/CL5 values.
This implementation follows the VALUES from the table, not the labels.
"""

def get_vv_rigor_from_table3(system_cl: CriticalityLevel, ai_module_cl: AIModuleCriticalityType) -> VVRigorLevel:
    """
    Get V&V Rigor Level from Table 3 mapping.
    
    This implements the EXACT mapping from Table 3:
    Takes BOTH System Criticality (CL) AND AI Module Criticality (AICL)
    and returns the single correct V&V Rigor Level.
    
    Parameters:
    -----------
    system_cl : CriticalityLevel
        System software criticality (CL1-CL5) from Table 1
    ai_module_cl : AIModuleCriticalityType
        AI module criticality (AICL_H/M/L) from Table 2
    
    Returns:
    --------
    VVRigorLevel : AIVV_C, AIVV_E, or AIVV_N
    
    Raises:
    -------
    ValueError : If the combination is not found in Table 3
    """
    # Table 3 mapping - EXACTLY as per document
    # NOTE: CL4 and CL5 rows use the VALUES from the table
    # The document's labels say "CL3" but the values are for CL4/CL5
    mapping = {
        # CL1: All AIVV_C
        (CriticalityLevel.CL1, AIModuleCriticalityType.AICL_H): VVRigorLevel.AIVV_C,
        (CriticalityLevel.CL1, AIModuleCriticalityType.AICL_M): VVRigorLevel.AIVV_C,
        (CriticalityLevel.CL1, AIModuleCriticalityType.AICL_L): VVRigorLevel.AIVV_C,
        
        # CL2: AIVV_C for High, AIVV_E for Medium and Low
        (CriticalityLevel.CL2, AIModuleCriticalityType.AICL_H): VVRigorLevel.AIVV_C,
        (CriticalityLevel.CL2, AIModuleCriticalityType.AICL_M): VVRigorLevel.AIVV_E,
        (CriticalityLevel.CL2, AIModuleCriticalityType.AICL_L): VVRigorLevel.AIVV_E,
        
        # CL3: AIVV_E for High and Medium, AIVV_N for Low
        (CriticalityLevel.CL3, AIModuleCriticalityType.AICL_H): VVRigorLevel.AIVV_E,
        (CriticalityLevel.CL3, AIModuleCriticalityType.AICL_M): VVRigorLevel.AIVV_E,
        (CriticalityLevel.CL3, AIModuleCriticalityType.AICL_L): VVRigorLevel.AIVV_N,
        
        # CL4: AIVV_E for High, AIVV_N for Medium and Low
        # NOTE: Document labels these as "CL3" but the VALUES are for CL4
        (CriticalityLevel.CL4, AIModuleCriticalityType.AICL_H): VVRigorLevel.AIVV_E,
        (CriticalityLevel.CL4, AIModuleCriticalityType.AICL_M): VVRigorLevel.AIVV_N,
        (CriticalityLevel.CL4, AIModuleCriticalityType.AICL_L): VVRigorLevel.AIVV_N,
        
        # CL5: AIVV_E for High, AIVV_N for Medium and Low
        # NOTE: Document labels these as "CL3" but the VALUES are for CL5
        (CriticalityLevel.CL5, AIModuleCriticalityType.AICL_H): VVRigorLevel.AIVV_E,
        (CriticalityLevel.CL5, AIModuleCriticalityType.AICL_M): VVRigorLevel.AIVV_N,
        (CriticalityLevel.CL5, AIModuleCriticalityType.AICL_L): VVRigorLevel.AIVV_N,
    }
    
    result = mapping.get((system_cl, ai_module_cl))
    if result is None:
        raise ValueError(f"Table 3 mapping not found for CL={system_cl.value}, AICL={ai_module_cl.value}")
    return result


def get_human_involvement(system_cl: CriticalityLevel, ai_module_cl: AIModuleCriticalityType) -> str:
    """
    Get Human Involvement level based on DRDO guidelines.
    
    From the document:
    "Depending on the criticality classification of the AI module, three levels 
    of Human Oversight can be decided. For High Risk and Medium Risk applications, 
    either Human in the loop or Human over the loop is considered. However, 
    Human out of the loop is generally considered for Low risk applications. 
    (In defence or safety critical applications, Human in the Loop is generally used.)"
    
    This means:
    - AICL_H (High Risk): HIL OR HOL
    - AICL_M (Medium Risk): HIL OR HOL
    - AICL_L (Low Risk): HOOL
    - Defence/Safety Critical (CL1/CL2): HIL generally used
    
    The code below provides the RECOMMENDED level, not a strict 1:1 mapping.
    """
    # Defence/Safety critical: Generally HIL
    if system_cl in [CriticalityLevel.CL1, CriticalityLevel.CL2]:
        return "HIL (Human-in-the-Loop) - Recommended for defence/safety-critical applications"
    
    # For High and Medium risk: Either HIL or HOL is acceptable
    if ai_module_cl in [AIModuleCriticalityType.AICL_H, AIModuleCriticalityType.AICL_M]:
        return "HIL or HOL - Human-in-the-Loop or Human-over-the-Loop (either is acceptable per guidelines)"
    
    # Low risk: HOOL
    return "HOOL - Human-out-of-the-Loop (generally considered for Low risk applications)"


# ============================================================================
# V&V RIGOR ASSESSOR - COMBINES TABLE 1, 2, AND 3
# ============================================================================

class VVRigorAssessor:
    """
    V&V Rigor Assessor that correctly implements Table 3.
    
    This class combines System Criticality (CL) from Table 1
    and AI Module Criticality (AICL) from Table 2 to determine
    the correct V&V Rigor Level (AIVV_C, AIVV_E, AIVV_N).
    
    Usage:
        vv_assessor = VVRigorAssessor(system_cl="CL2", ai_module_cl="AICL_H")
        vv_rigor = vv_assessor.assess()  # Returns AIVV_C
    
        summary = vv_assessor.get_summary()
        print(summary['vv_rigor'])  # AIVV_C
        print(summary['human_involvement'])  # HIL recommended
    """
    
    def __init__(self, system_cl: Union[CriticalityLevel, str] = None,
                 ai_module_cl: Union[AIModuleCriticalityType, str] = None):
        """
        Initialize V&V Rigor Assessor
        
        Parameters:
        -----------
        system_cl : CriticalityLevel or str
            System criticality level (CL1-CL5)
        ai_module_cl : AIModuleCriticalityType or str
            AI module criticality (AICL_H, AICL_M, AICL_L)
        """
        self._system_cl = None
        self._ai_module_cl = None
        self._vv_rigor = None
        
        if system_cl:
            self.system_cl = system_cl
        if ai_module_cl:
            self.ai_module_cl = ai_module_cl
    
    @property
    def system_cl(self) -> CriticalityLevel:
        return self._system_cl
    
    @system_cl.setter
    def system_cl(self, value):
        if isinstance(value, CriticalityLevel):
            self._system_cl = value
        else:
            self._system_cl = CriticalityLevel.from_string(value)
    
    @property
    def ai_module_cl(self) -> AIModuleCriticalityType:
        return self._ai_module_cl
    
    @ai_module_cl.setter
    def ai_module_cl(self, value):
        """
        Set AI Module Criticality with cross-enum support.
        
        This handles:
        1. AIModuleCriticalityType instances (native)
        2. AIModuleCriticalityLevel instances (from Module 2)
        3. Strings
        """
        if isinstance(value, AIModuleCriticalityType):
            self._ai_module_cl = value
        else:
            # Use from_enum to handle foreign enum instances
            self._ai_module_cl = AIModuleCriticalityType.from_enum(value)
    
    @property
    def vv_rigor(self) -> VVRigorLevel:
        if self._vv_rigor is None:
            self.assess()
        return self._vv_rigor
    
    def assess(self, system_cl: Union[CriticalityLevel, str] = None,
               ai_module_cl: Union[AIModuleCriticalityType, str] = None) -> VVRigorLevel:
        """
        Assess V&V Rigor using Table 3 mapping
        
        Returns:
        --------
        VVRigorLevel : The correct V&V rigor level
        """
        if system_cl is not None:
            self.system_cl = system_cl
        if ai_module_cl is not None:
            self.ai_module_cl = ai_module_cl
        
        if self._system_cl is None:
            raise ValueError("System Criticality (CL) must be provided")
        if self._ai_module_cl is None:
            raise ValueError("AI Module Criticality (AICL) must be provided")
        
        self._vv_rigor = get_vv_rigor_from_table3(self._system_cl, self._ai_module_cl)
        return self._vv_rigor
    
    def get_human_involvement(self) -> str:
        """Get human involvement level"""
        if self._system_cl is None or self._ai_module_cl is None:
            return "Unknown - Both CL and AICL required"
        return get_human_involvement(self._system_cl, self._ai_module_cl)
    
    def get_summary(self) -> Dict[str, Any]:
        """Get complete summary"""
        if self._vv_rigor is None:
            self.assess()
        
        return {
            'system_criticality': self._system_cl.value,
            'system_description': self._system_cl.get_description(),
            'ai_module_criticality': self._ai_module_cl.value,
            'ai_module_description': self._ai_module_cl.get_description(),
            'vv_rigor': self._vv_rigor.value,
            'vv_description': self._vv_rigor.get_description(),
            'human_involvement': self.get_human_involvement(),
        }


# ============================================================================
# TABLE 1 ASSESSOR - QUALITATIVE
# ============================================================================

@dataclass
class CriticalityAssessment:
    """Complete criticality assessment result"""
    software_name: str
    criticality_level: CriticalityLevel
    justification: str
    assessed_date: str = field(default_factory=lambda: datetime.now().isoformat())
    assessed_by: str = "AI V&V Agent"


class CriticalityAssessor:
    """
    DRDO-compliant criticality level assessment for software systems.
    Based on Table 1 of Revised_DRDO_V_V_Guidelines_for_AI_Software.docx
    
    IMPORTANT: This assessment is QUALITATIVE based on Table 1 descriptions.
    The user matches the software's failure consequences to the table.
    There is NO numeric scoring formula in the document.
    """
    
    def __init__(self, software_name: str, software_description: str = "",
                 industry: str = 'general'):
        """
        Initialize Criticality Assessor
        
        Parameters:
        -----------
        software_name : str
            Name of the software/system being assessed
        software_description : str
            Description of the software functionality
        industry : str
            'defence', 'medical', 'automotive', 'aerospace', 'financial', 'general'
        """
        print("="*70)
        print("  DRDO CRITICALITY LEVEL ASSESSMENT MODULE")
        print("  Based on Table 1 - Criticality Levels Assessment")
        print("="*70)
        print(f"\n[REFERENCE] Revised_DRDO_V_V_Guidelines_for_AI_Software.docx")
        print(f"[TABLE] 1 - Criticality Levels Assessment")
        print(f"[NOTE] Assessment is QUALITATIVE - no numeric scoring")
        
        self.software_name = software_name
        self.software_description = software_description
        self.industry = industry
        self.criticality_level = None
        self.justification = ""
        
        print(f"\n[INIT] DRDO Criticality Assessor ready")
        print(f"[SOFTWARE] {software_name}")
        print(f"[INDUSTRY] {industry.upper()}")
    
    def assess_criticality(self, interactive: bool = True) -> Tuple[CriticalityLevel, str]:
        """
        Assess criticality level by matching failure consequences to Table 1
        
        Parameters:
        -----------
        interactive : bool
            If True, prompts for user input; if False, uses defaults
        """
        print("\n" + "="*70)
        print("  TABLE 1 - CRITICALITY LEVELS ASSESSMENT")
        print("  Match failure consequences to determine Criticality Level")
        print("="*70)
        
        print("\nTABLE 1 - Criticality Levels Assessment:")
        print("  CL1 (Unacceptable): Software whose failure can result in death,")
        print("       permanent total disability, irreversible significant")
        print("       environmental impact, monetary loss of very high value")
        print("       or highest impact on security.")
        print("\n  CL2 (High Risk): Software whose failure can result in")
        print("       mission/operation failure, permanent partial disability,")
        print("       reversible significant environmental impact, monetary")
        print("       loss of high value or significant impact on security.")
        print("\n  CL3 (Limited Risk): Software whose failure can result in")
        print("       reduced mission effectiveness, injury or occupational")
        print("       illness, significant user discomfort, reversible moderate")
        print("       environmental impact, monetary loss of moderate value")
        print("       or moderate impact on security.")
        print("\n  CL4 (Minimal Risk): Software whose failure can result in")
        print("       user discomfort, monetary loss of low value or negligible")
        print("       impact on security.")
        print("\n  CL5 (No Risk): Software whose failure can result in")
        print("       no User discomfort, no monetary loss and no impact on")
        print("       security and structural analysis software.")
        
        if interactive:
            print("\n" + "-"*70)
            print("  Select the level that matches the software's failure consequences:")
            print("  1: CL1 (Unacceptable)")
            print("  2: CL2 (High Risk)")
            print("  3: CL3 (Limited Risk)")
            print("  4: CL4 (Minimal Risk)")
            print("  5: CL5 (No Risk)")
            
            while True:
                try:
                    choice = input("\nEnter your choice (1-5): ")
                    choice = int(choice)
                    if 1 <= choice <= 5:
                        break
                    print("Please enter a number between 1 and 5")
                except ValueError:
                    print("Please enter a valid number")
            
            level_map = {1: CriticalityLevel.CL1, 2: CriticalityLevel.CL2,
                        3: CriticalityLevel.CL3, 4: CriticalityLevel.CL4,
                        5: CriticalityLevel.CL5}
            self.criticality_level = level_map[choice]
            
            print("\nProvide a brief justification for this assessment:")
            self.justification = input("  Justification: ")
        
        else:
            # Use industry default for non-interactive mode
            # This is a HELPER default, not a DRDO-specified value
            industry_defaults = {
                'defence': CriticalityLevel.CL2,
                'medical': CriticalityLevel.CL3,
                'automotive': CriticalityLevel.CL3,
                'aerospace': CriticalityLevel.CL2,
                'financial': CriticalityLevel.CL3,
                'general': CriticalityLevel.CL4
            }
            self.criticality_level = industry_defaults.get(self.industry, CriticalityLevel.CL4)
            self.justification = f"Industry default for {self.industry} (non-interactive mode)"
        
        print(f"\n[RESULT] {self.criticality_level.value}")
        print(f"   Description: {self.criticality_level.get_description()}")
        print(f"   Justification: {self.justification}")
        
        return self.criticality_level, self.justification
    
    def generate_report(self, ai_module_cl: Optional[AIModuleCriticalityType] = None) -> Dict[str, Any]:
        """Generate assessment report"""
        print("\n" + "="*70)
        print("  DRDO CRITICALITY ASSESSMENT REPORT")
        print("  Reference: Revised_DRDO_V_V_Guidelines_for_AI_Software.docx")
        print("="*70)
        
        if self.criticality_level is None:
            raise ValueError("Assessment not performed. Call assess_criticality() first.")
        
        print(f"\n[SOFTWARE INFORMATION]")
        print(f"   Name: {self.software_name}")
        print(f"   Description: {self.software_description or 'Not provided'}")
        print(f"   Industry: {self.industry.upper()}")
        
        print(f"\n[TABLE 1 - CRITICALITY LEVELS ASSESSMENT]")
        print(f"   Criticality Level: {self.criticality_level.value}")
        print(f"   Description: {self.criticality_level.get_description()}")
        print(f"   Justification: {self.justification}")
        
        # If AI Module CL is provided, show Table 3 mapping
        if ai_module_cl:
            vv_assessor = VVRigorAssessor(self.criticality_level, ai_module_cl)
            vv_rigor = vv_assessor.assess()
            print(f"\n[TABLE 3 - V&V RIGOR MAPPING]")
            print(f"   System CL: {self.criticality_level.value}")
            print(f"   AI Module CL: {ai_module_cl.value}")
            print(f"   V&V Rigor: {vv_rigor.value}")
            print(f"   Description: {vv_rigor.get_description()}")
            print(f"   Human Involvement: {vv_assessor.get_human_involvement()}")
        else:
            print(f"\n[TABLE 3 - V&V RIGOR]")
            print(f"   NOTE: V&V Rigor requires BOTH System CL (this module) AND")
            print(f"   AI Module Criticality (AICL) from the AI Module Criticality module.")
            print(f"   Use VVRigorAssessor(system_cl={self.criticality_level.value}, ai_module_cl=...)")
        
        # Save report
        self._save_report(ai_module_cl)
        
        return {
            'software_name': self.software_name,
            'criticality_level': self.criticality_level.value,
            'description': self.criticality_level.get_description(),
            'justification': self.justification,
        }
    
    def _save_report(self, ai_module_cl: Optional[AIModuleCriticalityType] = None):
        """Save assessment report to file"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"criticality_assessment_{self.software_name.replace(' ', '_')}_{timestamp}.txt"
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("DRDO CRITICALITY LEVEL ASSESSMENT REPORT\n")
            f.write("Based on Table 1 - Criticality Levels Assessment\n")
            f.write("Reference: Revised_DRDO_V_V_Guidelines_for_AI_Software.docx\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Software: {self.software_name}\n")
            f.write(f"Industry: {self.industry.upper()}\n")
            f.write("="*70 + "\n\n")
            
            f.write("EXECUTIVE SUMMARY:\n")
            f.write(f"  Criticality Level: {self.criticality_level.value}\n")
            f.write(f"  Table 1 Description: {self.criticality_level.get_description()}\n")
            f.write(f"  Justification: {self.justification}\n\n")
            
            f.write("REFERENCE TABLES:\n")
            f.write("  Table 1: System Software Criticality Levels (CL1-CL5)\n")
            f.write("  Table 3: V&V Rigor Levels - Requires both CL and AICL\n")
            f.write("  Table 4: Rigor of V&V (AIVV_C, AIVV_E, AIVV_N)\n")
            
            if ai_module_cl:
                vv_assessor = VVRigorAssessor(self.criticality_level, ai_module_cl)
                vv_rigor = vv_assessor.assess()
                f.write("\nTABLE 3 - V&V RIGOR MAPPING:\n")
                f.write(f"  System CL: {self.criticality_level.value}\n")
                f.write(f"  AI Module CL: {ai_module_cl.value}\n")
                f.write(f"  V&V Rigor: {vv_rigor.value}\n")
                f.write(f"  Human Involvement: {vv_assessor.get_human_involvement()}\n")
        
        print(f"\n[SAVED] Report: '{filename}'")
    
    def run_assessment(self, interactive: bool = True, 
                       ai_module_cl: Optional[AIModuleCriticalityType] = None) -> Tuple[CriticalityLevel, str]:
        """Run complete criticality assessment"""
        print("\n" + "📊"*35)
        print("  STARTING DRDO CRITICALITY LEVEL ASSESSMENT")
        print("  Based on Table 1 - Criticality Levels Assessment")
        print("  Assessment is QUALITATIVE - no numeric scoring")
        print("📊"*35)
        
        level, justification = self.assess_criticality(interactive)
        self.generate_report(ai_module_cl)
        
        print("\n" + "📊"*35)
        print("  CRITICALITY ASSESSMENT COMPLETE")
        print(f"  Level: {level.value}")
        print("📊"*35)
        
        return level, justification


# ============================================================================
# TABLE 3 VALIDATION
# ============================================================================

def validate_table3_mapping():
    """Validate Table 3 mapping against the document"""
    print("\n" + "="*70)
    print("  TABLE 3 MAPPING VALIDATION")
    print("  Verifying all 15 combinations from the document")
    print("="*70)
    
    test_cases = [
        ("CL1", "AICL_H", "AIVV_C (Complete)"),
        ("CL1", "AICL_M", "AIVV_C (Complete)"),
        ("CL1", "AICL_L", "AIVV_C (Complete)"),
        ("CL2", "AICL_H", "AIVV_C (Complete)"),
        ("CL2", "AICL_M", "AIVV_E (Extensive)"),
        ("CL2", "AICL_L", "AIVV_E (Extensive)"),
        ("CL3", "AICL_H", "AIVV_E (Extensive)"),
        ("CL3", "AICL_M", "AIVV_E (Extensive)"),
        ("CL3", "AICL_L", "AIVV_N (Normal)"),
        ("CL4", "AICL_H", "AIVV_E (Extensive)"),
        ("CL4", "AICL_M", "AIVV_N (Normal)"),
        ("CL4", "AICL_L", "AIVV_N (Normal)"),
        ("CL5", "AICL_H", "AIVV_E (Extensive)"),
        ("CL5", "AICL_M", "AIVV_N (Normal)"),
        ("CL5", "AICL_L", "AIVV_N (Normal)"),
    ]
    
    all_passed = True
    for cl, aicl, expected in test_cases:
        assessor = VVRigorAssessor(system_cl=cl, ai_module_cl=aicl)
        result = assessor.assess()
        passed = result.value == expected
        status = "✅" if passed else "❌"
        print(f"{status} {cl} + {aicl} → {result.value} (Expected: {expected})")
        if not passed:
            all_passed = False
    
    if all_passed:
        print("\n✅ ALL Table 3 mappings verified correctly!")
    else:
        print("\n❌ Some Table 3 mappings are incorrect!")
    
    return all_passed


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("""
╔═══════════════════════════════════════════════════════════════════════╗
║              DRDO CRITICALITY LEVEL ASSESSMENT MODULE                  ║
║                                                                        ║
║  TABLES IMPLEMENTED:                                                   ║
║  ✓ Table 1 - Criticality Levels (CL1-CL5) - QUALITATIVE              ║
║  ✓ Table 2 - AI Module Criticality (AICL_H/M/L) - SHARED ENUM        ║
║  ✓ Table 3 - V&V Rigor Mapping (JOINT CL + AICL)                     ║
║  ✓ Table 4 - Rigor of V&V (AIVV_C, AIVV_E, AIVV_N)                   ║
║                                                                        ║
║  IMPORTANT: Table 1 is QUALITATIVE - no numeric scoring               ║
║  The user matches failure consequences to CL descriptions            ║
║                                                                        ║
║  Table 3 requires BOTH System CL AND AI Module CL                    ║
║  Use VVRigorAssessor(system_cl, ai_module_cl)                         ║
╚═══════════════════════════════════════════════════════════════════════╝
    """)
    
    # Validate Table 3
    validate_table3_mapping()
    
    print("\n" + "="*70)
    print("  USAGE GUIDE")
    print("="*70)
    print("""
    1. Assess System Criticality (Table 1 - QUALITATIVE):
       from criticality_level_assessment_module import CriticalityAssessor
       
       assessor = CriticalityAssessor(
           software_name="Weapon Control System",
           software_description="AI targeting system",
           industry="defence"
       )
       
       level, justification = assessor.run_assessment(interactive=True)
    
    2. Determine V&V Rigor (Table 3 - JOINT function):
       from criticality_level_assessment_module import VVRigorAssessor, AIModuleCriticalityType
       
       # Requires BOTH CL AND AICL
       vv_assessor = VVRigorAssessor(system_cl="CL2", ai_module_cl="AICL_H")
       vv_rigor = vv_assessor.assess()  # Returns AIVV_C
       
       print(f"V&V Rigor: {vv_rigor.value}")
       print(f"Description: {vv_rigor.get_description()}")
       print(f"Human: {vv_assessor.get_human_involvement()}")
    
    3. Table 3 Quick Reference:
       CL1 + Any AICL → AIVV_C
       CL2 + AICL_H   → AIVV_C
       CL2 + AICL_M/L → AIVV_E
       CL3 + AICL_H/M → AIVV_E
       CL3 + AICL_L   → AIVV_N
       CL4 + AICL_H   → AIVV_E
       CL4 + AICL_M/L → AIVV_N
       CL5 + AICL_H   → AIVV_E
       CL5 + AICL_M/L → AIVV_N
    """)
    
    print("\n[SUCCESS] DRDO Criticality Level Assessment Module ready for production use!")

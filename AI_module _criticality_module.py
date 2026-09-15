"""
================================================================================
AI MODULE CRITICALITY MODULE - DRDO V&V GUIDELINES COMPLIANT
================================================================================
Purpose: Determine the criticality of AI modules as per DRDO V&V Guidelines
Reference: Revised_DRDO_V_V_Guidelines_for_AI_Software.docx - Table 2

Table 2: Criticality of the AI Module
- AICL_H (High): The AI module is in the critical/direct path affecting the outcome.
                 Hence its functioning majorly effects the mission outcome.
- AICL_M (Medium): The AI module might or might not be in the direct path affecting
                   the outcome. However, it does not have major effect on the outcome.
- AICL_L (Low): The AI module does not affect the mission output. Its presence might
                only be contributing to better user experience.

IMPORTANT: 
1. Table 2 is QUALITATIVE - it requires human judgment to determine 
   if a module is in the direct path affecting outcome.
2. This module imports the SHARED enum from criticality_level_assessment_module
3. For V&V Rigor (Table 3), combine AICL with System CL using VVRigorAssessor
   from criticality_level_assessment_module
================================================================================
"""

from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass, field
import warnings

# Import SHARED enum from Module 1 - SINGLE SOURCE OF TRUTH
from criticality_level_assessment_module import AIModuleCriticalityType

warnings.filterwarnings('ignore')


# ============================================================================
# TABLE 2 - AI MODULE CRITICALITY (USES SHARED ENUM)
# ============================================================================

# Re-export the enum for convenience
AIModuleCriticalityLevel = AIModuleCriticalityType

# Also alias for backward compatibility
AIModuleCriticality = AIModuleCriticalityType


# ============================================================================
# HUMAN INVOLVEMENT - AS PER DOCUMENT
# ============================================================================

def get_human_involvement(ai_module_cl: AIModuleCriticalityType, 
                          system_cl: Optional[str] = None) -> str:
    """
    Get Human Involvement level based on DRDO guidelines.
    
    From the document:
    "Depending on the criticality classification of the AI module, three levels 
    of Human Oversight can be decided. For High Risk and Medium Risk applications, 
    either Human in the loop or Human over the loop is considered. However, 
    Human out of the loop is generally considered for Low risk applications. 
    (In defence or safety critical applications, Human in the Loop is generally used.)"
    
    This means:
    - AICL_H (High Risk): HIL OR HOL (either is acceptable)
    - AICL_M (Medium Risk): HIL OR HOL (either is acceptable)
    - AICL_L (Low Risk): HOOL generally considered
    - Defence/Safety Critical (CL1/CL2): HIL generally used
    
    The function below provides the RECOMMENDED/typical level, 
    not a strict 1:1 mapping.
    """
    # Defence/Safety critical: Generally HIL (CL1 or CL2)
    if system_cl in ['CL1', 'CL2', 'CL1 - Unacceptable', 'CL2 - High Risk', 'Unacceptable', 'High Risk']:
        return "HIL (Human-in-the-Loop) - Recommended for defence/safety-critical applications"
    
    # For High and Medium risk: Either HIL or HOL is acceptable
    if ai_module_cl == AIModuleCriticalityType.AICL_H:
        return "HIL or HOL - Human-in-the-Loop or Human-over-the-Loop (either is acceptable per guidelines)"
    elif ai_module_cl == AIModuleCriticalityType.AICL_M:
        return "HIL or HOL - Human-in-the-Loop or Human-over-the-Loop (either is acceptable per guidelines)"
    else:  # AICL_L
        return "HOOL - Human-out-of-the-Loop (generally considered for Low risk applications)"


# ============================================================================
# AI MODULE DATA STRUCTURE
# ============================================================================

@dataclass
class AIModule:
    """AI module data structure"""
    id: str
    name: str
    description: str
    module_type: str  # User-provided description, not used for classification
    dependencies: List[str]
    
    # Table 2 Criticality - This is a JUDGMENT CALL by the user
    # Uses the SHARED enum from Module 1
    ai_module_criticality: AIModuleCriticalityType = AIModuleCriticalityType.AICL_L
    
    # Assessment details - user-provided justification
    assessment_justification: str = ""
    assessed_by: str = ""


# ============================================================================
# AI MODULE CRITICALITY CLASSIFIER - PURELY DOCUMENTATION
# ============================================================================

class AIModuleCriticalityClassifier:
    """
    DRDO-compliant AI module criticality classification.
    Based on Table 2 of Revised_DRDO_V_V_Guidelines_for_AI_Software.docx
    
    IMPORTANT: Table 2 is QUALITATIVE. There is NO automated classification
    logic in the document. The user must determine if a module is in the
    direct path affecting outcome.
    
    This class provides:
    1. Table 2 enum definitions with descriptions (imported from Module 1)
    2. Data structures for storing module criticality assessments
    3. Human involvement guidance
    4. Report generation
    
    It does NOT provide automated classification because the document
    does not specify any classification rules.
    """
    
    def __init__(self, modules: List[Dict] = None, 
                 application_domain: str = 'general'):
        """
        Initialize AI Module Criticality Classifier
        
        Parameters:
        -----------
        modules : List[Dict]
            List of AI modules to classify
            Each dict should include 'id', 'name', 'description', 
            'module_type', 'dependencies', and optionally 'ai_module_criticality'
        application_domain : str
            'defence', 'medical', 'automotive', 'aerospace', 'financial', 'general'
        """
        print("="*70)
        print("  DRDO AI MODULE CRITICALITY CLASSIFIER")
        print("  Based on Table 2 - Criticality of the AI Module")
        print("="*70)
        print(f"\n[REFERENCE] Revised_DRDO_V_V_Guidelines_for_AI_Software.docx")
        print(f"[TABLE] 2 - Criticality of the AI Module")
        print(f"[NOTE] Uses SHARED enum from criticality_level_assessment_module")
        
        self.application_domain = application_domain
        
        # Initialize modules
        self.modules = self._initialize_modules(modules)
        
        # Assessment results
        self.high_impact_modules = []
        self.medium_impact_modules = []
        self.low_impact_modules = []
        
        print(f"\n[INIT] DRDO AI Module Criticality Classifier ready")
        print(f"[DOMAIN] {application_domain.upper()}")
        print(f"[MODULES] {len(self.modules)} modules to assess")
        print(f"\n[IMPORTANT] Table 2 is QUALITATIVE - no automated classification")
        print("  The user must determine if each module is in the direct path")
        print("  affecting the outcome based on the Table 2 criteria.")
    
    def _initialize_modules(self, modules):
        """Initialize modules from config or create defaults"""
        if modules:
            module_objects = []
            for mod in modules:
                # Get AICL from input or default to LOW
                aicl_str = mod.get('ai_module_criticality', 'L')
                aicl = AIModuleCriticalityType.from_string(aicl_str)
                
                module_objects.append(AIModule(
                    id=mod.get('id', f"MOD-{len(module_objects)+1:03d}"),
                    name=mod.get('name', 'Unnamed Module'),
                    description=mod.get('description', ''),
                    module_type=mod.get('module_type', 'unknown'),
                    dependencies=mod.get('dependencies', []),
                    ai_module_criticality=aicl,
                    assessment_justification=mod.get('justification', ''),
                    assessed_by=mod.get('assessed_by', '')
                ))
            return module_objects
        else:
            return self._get_default_modules()
    
    def _get_default_modules(self):
        """Get default modules - all set to LOW by default"""
        default_modules = []
        
        if self.application_domain == 'defence':
            default_modules = [
                AIModule("MOD-001", "Surveillance Data Ingestion", "Sensor data collection", "data_pipeline", []),
                AIModule("MOD-002", "Target Detection", "AI target identification", "model_inference", ["MOD-001"]),
                AIModule("MOD-003", "Threat Assessment", "Threat level classification", "model_inference", ["MOD-002"]),
                AIModule("MOD-004", "Weapon Control", "Weapon system control", "safety_critical", ["MOD-003"]),
                AIModule("MOD-005", "Communication Relay", "Secure communication", "api_gateway", ["MOD-004"]),
                AIModule("MOD-006", "System Health Monitor", "System diagnostics", "monitoring", ["MOD-001", "MOD-002"]),
            ]
        else:  # general
            default_modules = [
                AIModule("MOD-001", "Data Ingestion", "Data collection and validation", "data_pipeline", []),
                AIModule("MOD-002", "Feature Engineering", "Feature extraction and selection", "feature_engineering", ["MOD-001"]),
                AIModule("MOD-003", "Model Inference", "Core prediction engine", "model_inference", ["MOD-002"]),
                AIModule("MOD-004", "Output Processing", "Result formatting and validation", "post_processing", ["MOD-003"]),
                AIModule("MOD-005", "API Gateway", "Request handling and routing", "api_gateway", ["MOD-004"]),
                AIModule("MOD-006", "Monitoring", "Performance and drift monitoring", "monitoring", ["MOD-003"]),
            ]
        
        return default_modules
    
    # ========================================================================
    # MANUAL ASSESSMENT - USER PROVIDES THE JUDGMENT
    # ========================================================================
    
    def assess_module(self, module_id: str, aicl: str, 
                      justification: str) -> AIModule:
        """
        Manually assess a module's criticality.
        
        The user must determine the AICL based on Table 2 criteria:
        - High (AICL_H): Module is in critical/direct path affecting outcome
        - Medium (AICL_M): Module may or may not be in direct path, no major effect
        - Low (AICL_L): Module does not affect mission output, only UX
        
        Parameters:
        -----------
        module_id : str
            The module ID to assess
        aicl : str
            The criticality level to assign ('High', 'Medium', or 'Low')
        justification : str
            Why this level was chosen
        """
        # Find the module
        module = next((m for m in self.modules if m.id == module_id), None)
        if module is None:
            raise ValueError(f"Module {module_id} not found")
        
        # Convert string to enum (uses the shared enum)
        aicl_enum = AIModuleCriticalityType.from_string(aicl)
        
        # Assign the criticality
        module.ai_module_criticality = aicl_enum
        module.assessment_justification = justification
        module.assessed_by = "User"
        
        print(f"\n[ASSESSED] {module_id}: {module.name}")
        print(f"   AICL: {aicl_enum.value}")
        print(f"   Description: {aicl_enum.get_description()}")
        print(f"   Justification: {justification}")
        
        return module
    
    def assess_all_modules(self, assessments: Dict[str, Tuple[str, str]]) -> List[AIModule]:
        """
        Manually assess multiple modules at once.
        
        Parameters:
        -----------
        assessments : Dict[str, Tuple[str, str]]
            Dictionary mapping module_id to (aicl, justification)
            e.g., {'MOD-001': ('High', 'Module is in direct path')}
        """
        for module_id, (aicl_str, justification) in assessments.items():
            self.assess_module(module_id, aicl_str, justification)
        
        self._update_lists()
        return self.modules
    
    def _update_lists(self):
        """Update the impact lists based on assessments"""
        self.high_impact_modules = [m for m in self.modules if m.ai_module_criticality == AIModuleCriticalityType.AICL_H]
        self.medium_impact_modules = [m for m in self.modules if m.ai_module_criticality == AIModuleCriticalityType.AICL_M]
        self.low_impact_modules = [m for m in self.modules if m.ai_module_criticality == AIModuleCriticalityType.AICL_L]
    
    # ========================================================================
    # REPORT GENERATION
    # ========================================================================
    
    def generate_report(self, system_cl: Optional[str] = None) -> Dict[str, Any]:
        """
        Generate DRDO-compliant report
        
        Parameters:
        -----------
        system_cl : str, optional
            System criticality (CL1-CL5) for human involvement calculation
        """
        print("\n" + "="*70)
        print("  DRDO AI MODULE CRITICALITY REPORT")
        print("  Reference: Revised_DRDO_V_V_Guidelines_for_AI_Software.docx")
        print("  Table 2 - Criticality of the AI Module")
        print("="*70)
        
        self._update_lists()
        
        print(f"\n[TABLE 2 - AI MODULE CRITICALITY]")
        print(f"   AICL_H (High - Direct Path): {len(self.high_impact_modules)} modules")
        for m in self.high_impact_modules:
            print(f"      🔴 {m.id}: {m.name}")
            print(f"         Justification: {m.assessment_justification or 'Not provided'}")
        
        print(f"\n   AICL_M (Medium - Indirect Path): {len(self.medium_impact_modules)} modules")
        for m in self.medium_impact_modules:
            print(f"      🟠 {m.id}: {m.name}")
            print(f"         Justification: {m.assessment_justification or 'Not provided'}")
        
        print(f"\n   AICL_L (Low - Non-Path): {len(self.low_impact_modules)} modules")
        for m in self.low_impact_modules:
            print(f"      🟢 {m.id}: {m.name}")
            print(f"         Justification: {m.assessment_justification or 'Not provided'}")
        
        print(f"\n[TOTAL] {len(self.modules)} modules assessed")
        
        print(f"\n[HUMAN INVOLVEMENT]")
        for module in self.modules:
            human = get_human_involvement(module.ai_module_criticality, system_cl)
            print(f"   {module.id}: {human}")
        
        print(f"\n[NEXT STEP - TABLE 3 MAPPING]")
        print("   Combine each module's AICL with System CL using VVRigorAssessor:")
        print("   from criticality_level_assessment_module import VVRigorAssessor")
        print("   vv_assessor = VVRigorAssessor(system_cl='CL2', ai_module_cl='AICL_H')")
        print("   vv_rigor = vv_assessor.assess()  # Returns AIVV_C for CL2 + AICL_H")
        
        # Save report
        self._save_report(system_cl)
        
        return {
            'total_modules': len(self.modules),
            'high_impact': len(self.high_impact_modules),
            'medium_impact': len(self.medium_impact_modules),
            'low_impact': len(self.low_impact_modules)
        }
    
    def _save_report(self, system_cl: Optional[str] = None):
        """Save DRDO Table 2 report"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"ai_module_criticality_report_{timestamp}.txt"
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("DRDO AI MODULE CRITICALITY REPORT\n")
            f.write("Based on Table 2 - Criticality of the AI Module\n")
            f.write("Reference: Revised_DRDO_V_V_Guidelines_for_AI_Software.docx\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Application Domain: {self.application_domain}\n")
            if system_cl:
                f.write(f"System CL: {system_cl}\n")
            f.write("="*70 + "\n\n")
            
            f.write("TABLE 2 - AI MODULE CRITICALITY:\n")
            f.write("  High (AICL_H): Module is in critical/direct path affecting outcome\n")
            f.write("  Medium (AICL_M): Module may or may not be in direct path, no major effect\n")
            f.write("  Low (AICL_L): Module does not affect mission output, only UX\n\n")
            
            f.write("MODULE CLASSIFICATION:\n")
            for module in self.modules:
                f.write(f"\n  [{module.ai_module_criticality.value}] {module.id}: {module.name}\n")
                f.write(f"    Type: {module.module_type}\n")
                f.write(f"    Description: {module.ai_module_criticality.get_description()}\n")
                f.write(f"    Justification: {module.assessment_justification or 'Not provided'}\n")
                f.write(f"    Assessed By: {module.assessed_by or 'Unknown'}\n")
                f.write(f"    Dependencies: {', '.join(module.dependencies) if module.dependencies else 'None'}\n")
            
            f.write("\n" + "="*70 + "\n")
            f.write("HUMAN INVOLVEMENT (per guidelines):\n")
            for module in self.modules:
                human = get_human_involvement(module.ai_module_criticality, system_cl)
                f.write(f"  {module.id}: {human}\n")
            
            f.write("\nNEXT STEP - TABLE 3 MAPPING:\n")
            f.write("  Combine AICL with System CL using VVRigorAssessor\n")
            f.write("  from criticality_level_assessment_module import VVRigorAssessor\n")
        
        print(f"\n[SAVED] Report: '{filename}'")
    
    def run_classification(self, system_cl: Optional[str] = None):
        """
        Run the classification - currently just generates report.
        The user must manually assess each module.
        
        Parameters:
        -----------
        system_cl : str, optional
            System criticality (CL1-CL5) for human involvement calculation
        """
        print("\n" + "🎯"*35)
        print("  DRDO AI MODULE CRITICALITY CLASSIFICATION")
        print("  Based on Table 2 - Criticality of the AI Module")
        print("🎯"*35)
        
        print("\n[NOTE] Table 2 is QUALITATIVE - no automated classification.")
        print("  Use assess_module() or assess_all_modules() to assign AICL values.")
        print("  Each module must be assessed based on whether it is in the")
        print("  direct path affecting the outcome.")
        
        self.generate_report(system_cl)
        
        print("\n" + "🎯"*35)
        print("  CLASSIFICATION COMPLETE")
        print("🎯"*35)
        
        return self.modules, self.high_impact_modules, self.medium_impact_modules, self.low_impact_modules


# ============================================================================
# EXAMPLE: MANUAL ASSESSMENT
# ============================================================================

def manual_assessment_example():
    """Example of manually assessing modules using Table 2 criteria"""
    print("\n" + "="*70)
    print("  MANUAL ASSESSMENT EXAMPLE")
    print("  Using Table 2 criteria to assess modules")
    print("="*70)
    
    # Create classifier with default modules
    classifier = AIModuleCriticalityClassifier(application_domain='defence')
    
    # Manually assess each module based on Table 2 criteria
    assessments = {
        'MOD-001': ('Medium', 'Data ingestion - may or may not be in direct path, no major effect on outcome'),
        'MOD-002': ('High', 'Target detection is in the critical/direct path affecting outcome'),
        'MOD-003': ('High', 'Threat assessment is in the critical/direct path affecting outcome'),
        'MOD-004': ('High', 'Weapon control is in the critical/direct path affecting outcome'),
        'MOD-005': ('Low', 'Communication relay does not affect mission output, only user experience'),
        'MOD-006': ('Low', 'System health monitor does not affect mission output, only user experience'),
    }
    
    classifier.assess_all_modules(assessments)
    
    # Generate report with system CL for human involvement
    classifier.generate_report(system_cl="CL2")
    
    # Demonstrate Table 3 combination
    print("\n" + "="*70)
    print("  TABLE 3 DEMONSTRATION")
    print("  Combining AICL with System CL")
    print("="*70)
    
    try:
        from criticality_level_assessment_module import VVRigorAssessor
        
        print("\n[EXAMPLE] System CL: CL2 (from Table 1 assessment)")
        print("   Module: MOD-002 (Target Detection) → AICL_H")
        print("   → Table 3 Mapping: CL2 + AICL_H → AIVV_C (Complete)")
        
        vv_assessor = VVRigorAssessor(system_cl="CL2", ai_module_cl="AICL_H")
        vv_rigor = vv_assessor.assess()
        
        print(f"\n   V&V Rigor: {vv_rigor.value}")
        print(f"   Description: {vv_rigor.get_description()}")
        print(f"   Human Involvement: {vv_assessor.get_human_involvement()}")
        
    except ImportError as e:
        print(f"\n[NOTE] criticality_level_assessment_module not found: {e}")
        print("  To demonstrate Table 3, ensure the module exists:")
        print("  from criticality_level_assessment_module import VVRigorAssessor")
    
    return classifier


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("""
╔═══════════════════════════════════════════════════════════════════════╗
║              DRDO AI MODULE CRITICALITY CLASSIFIER                    ║
║  Based on Table 2 - Criticality of the AI Module                      ║
║                                                                        ║
║  IMPORTANT: Table 2 is QUALITATIVE                                    ║
║  There is NO automated classification in the document.                ║
║  The user must determine:                                             ║
║  🔴 AICL_H - Module is in direct path affecting outcome              ║
║  🟠 AICL_M - Module may or may not be in direct path                ║
║  🟢 AICL_L - Module does not affect mission output                   ║
║                                                                        ║
║  For V&V Rigor (Table 3), combine AICL with System CL                ║
║  using VVRigorAssessor from criticality_level_assessment_module.py   ║
╚═══════════════════════════════════════════════════════════════════════╝
    """)
    
    # Run example
    manual_assessment_example()
    
    print("\n" + "="*70)
    print("  USAGE GUIDE")
    print("  Reference: Revised_DRDO_V_V_Guidelines_for_AI_Software.docx")
    print("="*70)
    print("""
    1. Assess AI Module Criticality (Table 2):
       from ai_module_criticality import AIModuleCriticalityClassifier
       
       # Create classifier with your modules
       classifier = AIModuleCriticalityClassifier(application_domain='defence')
       
       # Manually assess each module using Table 2 criteria
       assessments = {
           'MOD-001': ('Medium', 'Data ingestion - no major effect on outcome'),
           'MOD-002': ('High', 'Module is in direct path affecting outcome'),
           'MOD-003': ('Low', 'Module does not affect mission output'),
       }
       
       classifier.assess_all_modules(assessments)
       classifier.generate_report(system_cl="CL2")
    
    2. Combine with System CL for Table 3 (V&V Rigor):
       from criticality_level_assessment_module import VVRigorAssessor
       
       # System CL from Table 1 assessment
       # AICL from Table 2 assessment (above)
       vv_assessor = VVRigorAssessor(system_cl="CL2", ai_module_cl="AICL_H")
       vv_rigor = vv_assessor.assess()
       
       print(f"V&V Rigor: {vv_rigor.value}")  # AIVV_C for CL2 + AICL_H
    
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
    
    4. Human Involvement (per guidelines):
       High/Medium Risk: HIL or HOL (either is acceptable)
       Low Risk: HOOL (generally considered)
       Defence/Safety Critical (CL1/CL2): HIL (generally used)
    """)

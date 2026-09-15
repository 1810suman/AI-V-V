"""
DRDO V&V Rigor Checklists.

Implements Table 4 (Rigor of V&V) and the tailoring activities in Tables 7-9 of the
Revised DRDO V&V Guidelines for AI Software.

CORRECTIONS (v3.0 - FINAL):
1. ✅ Table number: 5 → 4 (verified against source document)
2. ✅ Item ID uniqueness: Cross-category collisions fixed with unique prefixes
3. ✅ Evidence lookup: Uses (category, item_id) tuple for proper namespace
4. ✅ No auto-generation: Explicit flag required for summary
5. ✅ Category prefix validation: All TABLE_4 keys must have prefixes
6. ✅ O(1) item lookup: Added index for efficient evidence updates

The guideline defines only:
- AIVV_N (Normal)
- AIVV_E (Extensive) 
- AIVV_C (Complete)

It does NOT define:
- R1-R5 grading
- Numerical completion scores
- Automatic approval

All statuses require human review of evidence. Nothing self-certifies.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union

__all__ = [
    "RigorLevel", 
    "ChecklistStatus", 
    "ChecklistItem", 
    "Checklist", 
    "RigorChecklistGenerator"
]


class RigorLevel(Enum):
    """
    DRDO V&V Rigor Levels - Table 4 (Rigor of V&V)
    
    Reference: Revised_DRDO_V_V_Guidelines_for_AI_Software.docx - Table 4
    """
    AIVV_N = "AIVV_N (Normal)"
    AIVV_E = "AIVV_E (Extensive)"
    AIVV_C = "AIVV_C (Complete)"

    @classmethod
    def from_value(cls, value: Any) -> "RigorLevel":
        if isinstance(value, cls):
            return value
        text = str(getattr(value, "value", value)).upper()
        if "AIVV_N" in text or text == "NORMAL":
            return cls.AIVV_N
        if "AIVV_E" in text or text == "EXTENSIVE":
            return cls.AIVV_E
        if "AIVV_C" in text or text == "COMPLETE":
            return cls.AIVV_C
        raise ValueError("rigor_level must be AIVV_N, AIVV_E, or AIVV_C")


class ChecklistStatus(Enum):
    """
    DRDO-compliant checklist statuses.
    
    No "PASS" status - evidence must be reviewed by human.
    """
    PENDING = "PENDING"
    EVIDENCE_PROVIDED = "EVIDENCE_PROVIDED"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    GAP = "GAP"


@dataclass
class ChecklistItem:
    """
    Individual checklist item with DRDO Table 4 reference.
    
    item_id format: {CATEGORY_PREFIX}-{NUMBER}
    Example: TD-001, REQ_VER-001, REQ_VAL-001, DV-001, MV-001
    """
    item_id: str
    category: str
    activity: str
    required_for_level: str  # AIVV_N, AIVV_E, AIVV_C
    source: str  # DRDO reference
    status: ChecklistStatus = ChecklistStatus.PENDING
    evidence: Any = None
    
    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        return data


@dataclass
class Checklist:
    """Complete checklist for a category"""
    category: str
    rigor_level: RigorLevel
    items: List[ChecklistItem]
    generated_date: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    
    # FIXED: Added item index for O(1) lookups
    _item_index: Dict[str, int] = field(default_factory=dict, repr=False)
    
    def __post_init__(self):
        """Build item index for efficient lookups."""
        self._rebuild_index()
    
    def _rebuild_index(self) -> None:
        """Rebuild the item index."""
        self._item_index = {item.item_id: idx for idx, item in enumerate(self.items)}
    
    def get_item(self, item_id: str) -> Optional[ChecklistItem]:
        """Get an item by ID in O(1) time."""
        idx = self._item_index.get(item_id)
        if idx is not None:
            return self.items[idx]
        return None
    
    def update_item(self, item_id: str, **kwargs) -> bool:
        """Update an item by ID in O(1) time."""
        idx = self._item_index.get(item_id)
        if idx is None:
            return False
        item = self.items[idx]
        for key, value in kwargs.items():
            if hasattr(item, key):
                setattr(item, key, value)
        return True
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "category": self.category,
            "rigor_level": self.rigor_level.value,
            "items": [item.to_dict() for item in self.items],
            "generated_date": self.generated_date
        }


# ============================================================================
# TABLE 4 - RIGOR OF V&V (EXACT CONTENT FROM DRDO DOCUMENT)
# ============================================================================
# Reference: Revised_DRDO_V_V_Guidelines_for_AI_Software.docx - Table 4
#
# Table 4 defines the rigor levels with category-specific requirements.
# Normal is the base; Extensive and Complete are additive over Normal.
# 
# Note from document: "It is okay to follow a more stringent test level
# but not a lower one."
# ============================================================================

TABLE_4 = {
    "Test Data": {
        "AIVV_N": [
            "Use relevant data; real data is desirable and synthetic data is used only where real data is unavailable."
        ],
        "AIVV_E": [
            "Use relevant and synthetic data only when sufficient real data is unavailable; real data is preferable for training and testing."
        ],
        "AIVV_C": [
            "Test with real data samples covering all possible scenarios; use synthetic data sparingly as augmentation."
        ],
    },
    "Requirements Verification": {
        "AIVV_N": [
            "Verify functional, non-functional, data, accuracy, consistency, and system-integration requirements."
        ],
        "AIVV_E": [
            "Also verify target environment, platform, usage, hardware/resource configuration, and system integration requirements."
        ],
        "AIVV_C": [
            "Also verify SRS performance criteria, constraints, and limitations align with high-level user requirements."
        ],
    },
    "Requirements Validation": {
        "AIVV_N": [
            "Conduct unit, integration, and interface testing; verify functionality against requirements."
        ],
        "AIVV_E": [
            "Also conduct formal code review, exploratory testing, and verify software/dataset/model configuration baselines across the lifecycle."
        ],
        "AIVV_C": [
            "Also use simulation, runtime monitoring, anomaly detection, metamorphic testing, and red teaming; verify drift, bias, security, safety, failover, logging, and reproducibility controls."
        ],
    },
    "Data Validation": {
        "AIVV_N": [
            "Check data processing/output accuracy, discrepancies, operational relevance, basic source validation, and OOD data verification."
        ],
        "AIVV_E": [
            "Also perform data quality metrics, standard quality checks, and preprocessing verification."
        ],
        "AIVV_C": [
            "Also perform rigorous quality, bias/fairness, profiling, and diversity checks."
        ],
    },
    "Model V&V": {
        "AIVV_N": [
            "Validate model performance, basic model behavior, and user acceptance against requirements."
        ],
        "AIVV_E": [
            "Also validate controlled-environment behavior, robustness, fairness/bias, adversarial resistance, and monitoring/logging."
        ],
        "AIVV_C": [
            "Also validate explainability, security, reliability, regulatory compliance, and fail-safe mechanisms with real scenario coverage."
        ],
    },
}


# ============================================================================
# CATEGORY PREFIXES - UNIQUE PER CATEGORY
# ============================================================================
# FIXED: All TABLE_4 keys must have a prefix defined here.
# Validation ensures no drift between TABLE_4 and CATEGORY_PREFIXES.
# ============================================================================

CATEGORY_PREFIXES = {
    "Test Data": "TD",
    "Requirements Verification": "REQ_VER",
    "Requirements Validation": "REQ_VAL",
    "Data Validation": "DV",
    "Model V&V": "MV",
}


def _validate_category_prefixes() -> None:
    """
    Validate that all TABLE_4 categories have prefixes defined.
    
    Raises ValueError if any category is missing a prefix, preventing
    silent item_id collisions.
    """
    missing = [cat for cat in TABLE_4 if cat not in CATEGORY_PREFIXES]
    if missing:
        raise ValueError(
            f"Missing category prefixes for: {', '.join(missing)}. "
            f"Add entries to CATEGORY_PREFIXES."
        )


# Run validation at module import
_validate_category_prefixes()


class RigorChecklistGenerator:
    """
    Create DRDO-compliant evidence checklists without inventing results or thresholds.
    
    Key principles:
    - No automatic PASS status - all statuses require human review
    - No numerical completion scores - DRDO does not define these
    - No automatic approval - human review required
    - Extensive and Complete are additive over Normal (Table 4 note)
    
    Usage:
        generator = RigorChecklistGenerator(rigor_level="AIVV_E")
        checklists = generator.generate_all_checklists()
        summary = generator.generate_executive_summary()
        
        # Or use Table 3 mapping:
        generator = RigorChecklistGenerator(
            system_cl="CL2", 
            ai_module_cl="AICL_H"
        )
    """

    def __init__(
        self, 
        rigor_level: Any = None,
        evidence: Optional[Dict[Tuple[str, str], Any]] = None,
        system_cl: Optional[Any] = None,
        ai_module_cl: Optional[Any] = None,
        auto_generate: bool = False
    ) -> None:
        """
        Initialize RigorChecklistGenerator.
        
        Parameters:
        -----------
        rigor_level : RigorLevel or str
            AIVV_N, AIVV_E, or AIVV_C
        evidence : Dict[Tuple[str, str], Any]
            Evidence keyed by (category, item_id)
            Example: {("Requirements Verification", "REQ_VER-001"): "evidence content"}
        system_cl : CriticalityLevel or str
            For Table 3 mapping (CL1-CL5)
        ai_module_cl : AIModuleCriticalityType or str
            For Table 3 mapping (AICL_H/M/L)
        auto_generate : bool
            If True, auto-generate all checklists on init
        """
        if rigor_level is None:
            if system_cl is None or ai_module_cl is None:
                raise ValueError(
                    "Provide rigor_level or both system_cl and ai_module_cl for Table 3 mapping."
                )
            # Use Table 3 mapping from criticality_level_assessment_module
            from criticality_level_assessment_module import (
                get_vv_rigor_from_table3,
                CriticalityLevel,
                AIModuleCriticalityType
            )
            rigor_level = get_vv_rigor_from_table3(
                CriticalityLevel.from_enum(system_cl),
                AIModuleCriticalityType.from_enum(ai_module_cl)
            )
        
        self.rigor_level = RigorLevel.from_value(rigor_level)
        
        # Evidence storage - keyed by (category, item_id) to avoid collisions
        self.evidence: Dict[Tuple[str, str], Any] = evidence or {}
        
        self.checklists: Dict[str, Checklist] = {}
        self._checklists_generated = False
        
        if auto_generate:
            self.generate_all_checklists()
    
    def _get_category_prefix(self, category: str) -> str:
        """Get unique prefix for a category."""
        # Since _validate_category_prefixes() runs at import, this should always succeed
        return CATEGORY_PREFIXES.get(category, category[:4].upper())
    
    def _get_levels_to_include(self) -> List[str]:
        """
        Determine which rigor levels to include based on current rigor level.
        
        Table 4 note: "It is okay to follow a more stringent test level but not a lower one."
        Therefore:
        - AIVV_N: Include only Normal
        - AIVV_E: Include Normal + Extensive
        - AIVV_C: Include Normal + Extensive + Complete
        """
        mapping = {
            RigorLevel.AIVV_N: ["AIVV_N"],
            RigorLevel.AIVV_E: ["AIVV_N", "AIVV_E"],
            RigorLevel.AIVV_C: ["AIVV_N", "AIVV_E", "AIVV_C"],
        }
        return mapping.get(self.rigor_level, ["AIVV_N"])

    def generate_checklist(self, category: str) -> Checklist:
        """
        Generate checklist for a specific category using Table 4.
        
        Parameters:
        -----------
        category : str
            Must be one of TABLE_4 keys
        """
        if category not in TABLE_4:
            raise ValueError(f"Unknown Table 4 category: {category}")
        
        items = []
        prefix = self._get_category_prefix(category)
        index = 1
        
        for level in self._get_levels_to_include():
            for activity in TABLE_4[category][level]:
                # FIXED: Use unique item_id with full category namespace
                item_id = f"{prefix}-{index:03d}"
                
                # FIXED: Evidence lookup uses (category, item_id) tuple
                evidence = self.evidence.get((category, item_id))
                status = (
                    ChecklistStatus.EVIDENCE_PROVIDED 
                    if evidence is not None 
                    else ChecklistStatus.PENDING
                )
                
                items.append(ChecklistItem(
                    item_id=item_id,
                    category=category,
                    activity=activity,
                    required_for_level=level,
                    source="DRDO Table 4",
                    status=status,
                    evidence=evidence
                ))
                index += 1
        
        checklist = Checklist(category, self.rigor_level, items)
        self.checklists[category] = checklist
        self._checklists_generated = True
        return checklist

    def generate_all_checklists(self) -> Dict[str, Checklist]:
        """Generate checklists for all Table 4 categories."""
        for category in TABLE_4:
            self.generate_checklist(category)
        return self.checklists

    def add_evidence(self, category: str, item_id: str, evidence: Any) -> None:
        """
        Add evidence for a specific checklist item.
        
        FIXED: O(1) lookup using Checklist._item_index.
        
        Parameters:
        -----------
        category : str
            Category name (must match TABLE_4 key)
        item_id : str
            Item ID (e.g., "REQ_VER-001")
        evidence : Any
            Evidence content
        """
        self.evidence[(category, item_id)] = evidence
        
        # Update existing checklist item using O(1) index lookup
        if category in self.checklists:
            checklist = self.checklists[category]
            if checklist.update_item(item_id, evidence=evidence, status=ChecklistStatus.EVIDENCE_PROVIDED):
                return
        
        # If not found in existing checklists, store for later
        # (will be applied when checklist is generated)
        self.evidence[(category, item_id)] = evidence

    def get_item_status(self, category: str, item_id: str) -> ChecklistStatus:
        """Get status of a specific checklist item."""
        if category in self.checklists:
            item = self.checklists[category].get_item(item_id)
            if item:
                return item.status
        return ChecklistStatus.PENDING

    def generate_executive_summary(self, force_regenerate: bool = False) -> Dict[str, Any]:
        """
        Generate executive summary of all checklists.
        
        FIXED: No longer auto-generates silently.
        
        Parameters:
        -----------
        force_regenerate : bool
            If True, regenerate checklists even if already generated.
            If False and checklists not generated, returns empty summary.
        """
        if not self._checklists_generated:
            if force_regenerate:
                self.generate_all_checklists()
            else:
                return {
                    "rigor_level": self.rigor_level.value,
                    "total_items": 0,
                    "evidence_provided": 0,
                    "evidence_pending": 0,
                    "not_applicable": 0,
                    "gaps": 0,
                    "approval_status": "EVIDENCE_REVIEW_REQUIRED",
                    "status": "NO_CHECKLISTS_GENERATED",
                    "note": "Call generate_all_checklists() first, or set force_regenerate=True",
                    "table_reference": "Table 4 (Rigor of V&V)"
                }
        
        items = [item for checklist in self.checklists.values() for item in checklist.items]
        
        evidence_provided = sum(1 for item in items if item.status == ChecklistStatus.EVIDENCE_PROVIDED)
        pending = sum(1 for item in items if item.status == ChecklistStatus.PENDING)
        not_applicable = sum(1 for item in items if item.status == ChecklistStatus.NOT_APPLICABLE)
        gaps = sum(1 for item in items if item.status == ChecklistStatus.GAP)
        
        return {
            "rigor_level": self.rigor_level.value,
            "total_items": len(items),
            "evidence_provided": evidence_provided,
            "evidence_pending": pending,
            "not_applicable": not_applicable,
            "gaps": gaps,
            "approval_status": "EVIDENCE_REVIEW_REQUIRED",  # Always requires human review
            "note": "DRDO does not define a checklist completion score or automatic approval.",
            "table_reference": "Table 4 (Rigor of V&V)",
            "levels_included": self._get_levels_to_include()
        }

    def generate_report(self, regenerate: bool = True) -> Dict[str, Any]:
        """
        Generate comprehensive report.
        
        Parameters:
        -----------
        regenerate : bool
            If True, regenerate all checklists before reporting.
        """
        if regenerate or not self._checklists_generated:
            self.generate_all_checklists()
        
        return {
            "checklists": {key: value.to_dict() for key, value in self.checklists.items()},
            "summary": self.generate_executive_summary(force_regenerate=False),
            "table_reference": "Table 4 (Rigor of V&V)",
            "disclaimer": "No automatic approval - human review required for all evidence."
        }

    def run_generation(self) -> Tuple[Dict[str, Checklist], Dict[str, Any]]:
        """
        Run complete checklist generation.
        
        Returns:
        --------
        checklists : Dict[str, Checklist]
            Generated checklists by category
        summary : Dict[str, Any]
            Executive summary
        """
        self.generate_all_checklists()
        summary = self.generate_executive_summary(force_regenerate=False)
        return self.checklists, summary


# ============================================================================
# HELPER: Convert Table 3 rigor mapping
# ============================================================================

def get_rigor_from_criticality(
    system_cl: str,
    ai_module_cl: str
) -> RigorLevel:
    """
    Get V&V Rigor Level from Table 3 mapping.
    
    This is a convenience wrapper around the criticality_level_assessment_module.
    
    Parameters:
    -----------
    system_cl : str
        CL1, CL2, CL3, CL4, or CL5
    ai_module_cl : str
        AICL_H, AICL_M, or AICL_L
    
    Returns:
    --------
    RigorLevel : AIVV_N, AIVV_E, or AIVV_C
    """
    from criticality_level_assessment_module import (
        get_vv_rigor_from_table3,
        CriticalityLevel,
        AIModuleCriticalityType
    )
    
    rigor = get_vv_rigor_from_table3(
        CriticalityLevel.from_string(system_cl),
        AIModuleCriticalityType.from_string(ai_module_cl)
    )
    return RigorLevel.from_value(rigor)


# ============================================================================
# USAGE EXAMPLES
# ============================================================================

def example_basic_usage():
    """Basic usage example"""
    print("\n" + "="*70)
    print("  EXAMPLE: BASIC USAGE")
    print("="*70)
    
    generator = RigorChecklistGenerator(rigor_level="AIVV_E")
    checklists, summary = generator.run_generation()
    
    print(f"\n[SUMMARY]")
    print(f"   Rigor Level: {summary['rigor_level']}")
    print(f"   Total Items: {summary['total_items']}")
    print(f"   Evidence Provided: {summary['evidence_provided']}")
    print(f"   Evidence Pending: {summary['evidence_pending']}")
    print(f"   Table Reference: {summary['table_reference']}")
    print(f"   Approval Status: {summary['approval_status']}")
    
    print(f"\n[CHECKLISTS GENERATED]")
    for category, checklist in checklists.items():
        print(f"   {category}: {len(checklist.items)} items")
    
    return generator


def example_with_evidence():
    """Example with evidence provided"""
    print("\n" + "="*70)
    print("  EXAMPLE: WITH EVIDENCE")
    print("="*70)
    
    evidence = {
        ("Requirements Verification", "REQ_VER-001"): "SRS document v2.3 approved",
        ("Requirements Verification", "REQ_VER-002"): "Traceability matrix complete",
        ("Test Data", "TD-001"): "Data quality report attached",
    }
    
    generator = RigorChecklistGenerator(
        rigor_level="AIVV_C",
        evidence=evidence,
        auto_generate=True
    )
    
    checklists, summary = generator.run_generation()
    
    print(f"\n[SUMMARY]")
    print(f"   Total Items: {summary['total_items']}")
    print(f"   Evidence Provided: {summary['evidence_provided']}")
    print(f"   Evidence Pending: {summary['evidence_pending']}")
    print(f"   Levels Included: {summary['levels_included']}")
    
    # Show O(1) lookup in action
    print("\n[O(1) ITEM LOOKUP]")
    item = checklists["Requirements Verification"].get_item("REQ_VER-001")
    if item:
        print(f"   REQ_VER-001: {item.status.value}")
    
    return generator


def example_table3_mapping():
    """Example using Table 3 mapping"""
    print("\n" + "="*70)
    print("  EXAMPLE: TABLE 3 MAPPING")
    print("="*70)
    
    # System CL2 + AI Module AICL_H → AIVV_C (per Table 3)
    generator = RigorChecklistGenerator(
        system_cl="CL2",
        ai_module_cl="AICL_H",
        auto_generate=True
    )
    
    print(f"\n[TABLE 3 MAPPING]")
    print(f"   System CL: CL2")
    print(f"   AI Module CL: AICL_H")
    print(f"   → Rigor Level: {generator.rigor_level.value}")
    
    summary = generator.generate_executive_summary()
    print(f"   Total Items: {summary['total_items']}")
    print(f"   Levels Included: {summary['levels_included']}")
    
    return generator


def example_item_uniqueness_verification():
    """Verify item ID uniqueness"""
    print("\n" + "="*70)
    print("  EXAMPLE: ITEM ID UNIQUENESS VERIFICATION")
    print("="*70)
    
    generator = RigorChecklistGenerator(rigor_level="AIVV_C")
    checklists, _ = generator.run_generation()
    
    print("\n[ITEM IDs BY CATEGORY]")
    for category, checklist in checklists.items():
        prefix = CATEGORY_PREFIXES.get(category, category[:4].upper())
        ids = [item.item_id for item in checklist.items[:3]]
        print(f"   {category}: {ids}")
    
    print("\n[UNIQUENESS CHECK]")
    all_ids = []
    for checklist in checklists.values():
        all_ids.extend([item.item_id for item in checklist.items])
    
    unique_ids = set(all_ids)
    if len(all_ids) == len(unique_ids):
        print("   ✅ All item IDs are unique")
    else:
        print("   ❌ Duplicate item IDs found")
        duplicates = [id for id in all_ids if all_ids.count(id) > 1]
        print(f"   Duplicates: {set(duplicates)}")
    
    print("\n[PREFIX VALIDATION]")
    print(f"   TABLE_4 categories: {list(TABLE_4.keys())}")
    print(f"   CATEGORY_PREFIXES entries: {list(CATEGORY_PREFIXES.keys())}")
    all_covered = all(cat in CATEGORY_PREFIXES for cat in TABLE_4)
    print(f"   All categories covered: {'✅ Yes' if all_covered else '❌ No'}")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("""
╔═══════════════════════════════════════════════════════════════════════╗
║              DRDO V&V RIGOR CHECKLISTS MODULE (v3.0 - FINAL)         ║
║  Based on Revised_DRDO_V_V_Guidelines_for_AI_Software.docx            ║
║                                                                        ║
║  FINAL IMPROVEMENTS:                                                   ║
║  ✅ Table citation: 4 (verified against source)                       ║
║  ✅ Item ID uniqueness: Unique prefixes per category                   ║
║  ✅ Evidence lookup: (category, item_id) tuple namespace               ║
║  ✅ No auto-generation: Explicit flag required                        ║
║  ✅ Prefix validation: All TABLE_4 keys validated at import           ║
║  ✅ O(1) item lookup: Checklist._item_index for efficient updates     ║
║                                                                        ║
║  TABLE 4: RIGOR OF V&V                                                ║
║  ✓ Test Data                    ✓ Requirements Verification           ║
║  ✓ Requirements Validation       ✓ Data Validation                    ║
║  ✓ Model V&V                                                          ║
║                                                                        ║
║  KEY PRINCIPLES:                                                       ║
║  ✓ No automatic PASS - all statuses require human review             ║
║  ✓ No numerical completion scores - DRDO does not define these       ║
║  ✓ No automatic approval - human review required                     ║
║  ✓ Extensive and Complete are additive over Normal                   ║
║                                                                        ║
║  EVIDENCE STATUSES:                                                    ║
║  ✓ PENDING            - No evidence provided                         ║
║  ✓ EVIDENCE_PROVIDED  - Evidence exists, needs review                ║
║  ✓ NOT_APPLICABLE     - Item doesn't apply to this system           ║
║  ✓ GAP                - Evidence required but missing/unacceptable   ║
╚═══════════════════════════════════════════════════════════════════════╝
    """)
    
    # Run examples
    example_basic_usage()
    print("\n" + "-"*70 + "\n")
    
    example_with_evidence()
    print("\n" + "-"*70 + "\n")
    
    example_table3_mapping()
    print("\n" + "-"*70 + "\n")
    
    example_item_uniqueness_verification()
    
    print("\n" + "="*70)
    print("  PRODUCTION USAGE GUIDE")
    print("="*70)
    print("""
    1. Basic usage:
       from rigor_checklists import RigorChecklistGenerator
       
       generator = RigorChecklistGenerator(rigor_level="AIVV_E")
       checklists, summary = generator.run_generation()
    
    2. With evidence:
       evidence = {
           ("Requirements Verification", "REQ_VER-001"): "SRS v2.3",
           ("Test Data", "TD-001"): "Data quality report",
       }
       
       generator = RigorChecklistGenerator(
           rigor_level="AIVV_C",
           evidence=evidence,
           auto_generate=True
       )
       
       checklists, summary = generator.run_generation()
    
    3. Using Table 3 mapping:
       generator = RigorChecklistGenerator(
           system_cl="CL2",
           ai_module_cl="AICL_H"
       )
       checklists, summary = generator.run_generation()
    
    4. Add evidence after generation (O(1) lookup):
       generator.add_evidence("Requirements Verification", "REQ_VER-001", "New evidence")
    
    5. Check item status (O(1) lookup):
       status = generator.get_item_status("Requirements Verification", "REQ_VER-001")
    
    6. O(1) item retrieval:
       checklist = generator.checklists["Requirements Verification"]
       item = checklist.get_item("REQ_VER-001")
    
    7. IMPORTANT: 
       - No automatic PASS - all statuses require human review
       - No numerical completion scores - DRDO does not define these
       - approval_status is always "EVIDENCE_REVIEW_REQUIRED"
    """)
    
    print("\n[SUCCESS] DRDO Rigor Checklists Module v3.0 (FINAL) ready for production use!")

"""DRDO risk-assessment evidence register.

The DRDO guideline requires the D&D team to identify risks for each task,
assess likelihood and impact against mission objectives, and define mitigation.
It does not prescribe numeric likelihood/impact values, a risk-score formula,
default risks, default mitigations, or an automatic acceptance decision.

Accurate source references (verified against DRDO AI V&V Guidelines document):
- Chapter 3, Table 1: Criticality Levels Assessment (CL1-CL5) - likelihood/impact
  qualitative assessment, risk matrix creation
- Chapter 3, Table 20: Technical activities for Safety Testing - consequence
  analysis, hazard assessment, risk mitigation verification (Item 1(a): "Assess the 
  consequences and probability of each hazard")

Note: The `owner` and `residual_risk` fields are module-added traceability
requirements for accountability, not literal DRDO-specified requirements.
Table 20 requires mitigation verification but does not explicitly mandate
an "owner" field or "residual_risk" tracking. This module adds them for
practical auditability and post-mitigation tracking.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple
import warnings

__all__ = [
    "RiskLevel", 
    "Likelihood", 
    "Impact", 
    "Risk", 
    "MissionObjective", 
    "RiskAssessor",
    "RiskValidationError"
]


class RiskValidationError(Exception):
    """Raised when risk data fails validation."""
    pass


class RiskLevel(Enum):
    UNASSESSED = "UNASSESSED"
    ACCEPTED = "ACCEPTED_BY_PROJECT"
    MITIGATION_REQUIRED = "MITIGATION_REQUIRED"
    RESIDUAL_RISK_REVIEW = "RESIDUAL_RISK_REVIEW"


class Likelihood(Enum):
    UNASSESSED = "UNASSESSED"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class Impact(Enum):
    UNASSESSED = "UNASSESSED"
    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    SEVERE = "SEVERE"


@dataclass
class Risk:
    """Represents a risk identified by the D&D team.
    
    DRDO-required fields:
    - description: Risk description
    - task_id: Links risk to a specific task
    - likelihood/impact: Qualitative assessment (Chapter 3, Table 1)
    - mitigation: Mitigation strategy (Chapter 3, Table 20)
    
    Module-added traceability fields (not DRDO-specified):
    - owner: Responsible party for mitigation (added for accountability)
    - residual_risk: Post-mitigation risk assessment (optional, triggers
      RESIDUAL_RISK_REVIEW level if present)
    
    References:
    - Chapter 3, Table 1: Criticality Levels Assessment for likelihood/impact
    - Chapter 3, Table 20: Safety Testing for consequence analysis and mitigation
    """
    id: str
    task_id: str
    description: str
    mission_objective_ids: List[str]
    likelihood: Likelihood = Likelihood.UNASSESSED
    impact: Impact = Impact.UNASSESSED
    mitigation: str = ""
    owner: str = ""  # Module-added traceability field
    residual_risk: str = ""  # Module-added traceability field (optional)
    evidence: Dict[str, Any] = field(default_factory=dict)
    risk_level: RiskLevel = RiskLevel.UNASSESSED
    created_date: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    _risk_level_dirty: bool = field(default=True, repr=False, compare=False)
    
    def __post_init__(self) -> None:
        """Validate evidence structure for consequence analysis.
        
        Reference: Chapter 3, Table 20, Item 1(a) requires assessing
        consequences and probability of each hazard.
        """
        if "consequence_analysis" in self.evidence:
            if not isinstance(self.evidence["consequence_analysis"], dict):
                warnings.warn(
                    f"Risk {self.id}: 'consequence_analysis' evidence should be a dict with "
                    f"analysis results. Found: {type(self.evidence['consequence_analysis'])}"
                )
    
    def set_evidence(self, key: str, value: Any) -> None:
        """Set evidence with validation for critical keys.
        
        Args:
            key: Evidence key (e.g., 'consequence_analysis', 'accepted_by')
            value: Evidence value
            
        Raises:
            RiskValidationError: If consequence_analysis is not a dict
        """
        if key == "consequence_analysis" and not isinstance(value, dict):
            raise RiskValidationError(
                f"consequence_analysis evidence must be a dict, got {type(value)}. "
                f"Expected format: {{'analysis_results': str, 'assessment_date': str, "
                f"'assessed_by': str, 'hazard_consequences': str}}"
            )
        self.evidence[key] = value
        self._risk_level_dirty = True
    
    def get_evidence(self, key: str, default: Any = None) -> Any:
        """Get evidence value."""
        return self.evidence.get(key, default)
    
    def has_consequence_analysis(self) -> bool:
        """Check if consequence analysis evidence is present.
        
        Reference: Chapter 3, Table 20, Item 1(a): "Assess the consequences
        and probability of each hazard"
        """
        return bool(self.evidence.get("consequence_analysis"))
    
    def _compute_risk_level(self) -> RiskLevel:
        """Recompute risk_level based on current state.
        
        DRDO-sourced:
        - Likelihood and impact assessment (Chapter 3, Table 1)
        - Mitigation strategy (Chapter 3, Table 20)
        
        Module-added:
        - residual_risk: When present, triggers RESIDUAL_RISK_REVIEW
        - Acceptance decision tracking (must be human, not automatic)
        """
        if self.residual_risk:  # Module-added: optional residual risk tracking
            return RiskLevel.RESIDUAL_RISK_REVIEW
        if self._is_accepted():
            return RiskLevel.ACCEPTED
        if (self.likelihood != Likelihood.UNASSESSED and 
            self.impact != Impact.UNASSESSED and 
            self.mitigation):
            return RiskLevel.MITIGATION_REQUIRED
        return RiskLevel.UNASSESSED
    
    def _is_accepted(self) -> bool:
        """Check if risk has been formally accepted by project/D&D team.
        
        DRDO: no automatic acceptance; must be approved by competent authority.
        This module uses the 'accepted_by' evidence key to track human approval.
        """
        accepted_by = self.evidence.get("accepted_by")
        return bool(accepted_by and self.mitigation)
    
    def refresh_risk_level(self) -> RiskLevel:
        """Recompute and update risk_level from current fields."""
        self.risk_level = self._compute_risk_level()
        self._risk_level_dirty = False
        return self.risk_level
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary with refreshed state."""
        if self._risk_level_dirty:
            self.refresh_risk_level()
        data = asdict(self)
        data.pop("_risk_level_dirty", None)
        data.update({
            "likelihood": self.likelihood.value,
            "impact": self.impact.value,
            "risk_level": self.risk_level.value,
            "has_consequence_analysis": self.has_consequence_analysis()
        })
        return data
    
    def to_dict_stable(self) -> Dict[str, Any]:
        """Convert to dictionary without auto-refreshing."""
        data = asdict(self)
        data.pop("_risk_level_dirty", None)
        data.update({
            "likelihood": self.likelihood.value,
            "impact": self.impact.value,
            "risk_level": self.risk_level.value,
            "has_consequence_analysis": self.has_consequence_analysis()
        })
        return data


@dataclass
class MissionObjective:
    """Represents a mission objective as defined by the D&D team.
    
    DRDO requirement: assess risks against mission objectives and
    stakeholder impact (Chapter 3, Table 1: Criticality Levels Assessment).
    
    The stakeholder_impact field here is the authoritative source for
    mission-level stakeholder impact. Risk-level stakeholder impact
    should be derived from or reference this field.
    """
    id: str
    name: str
    description: str
    stakeholder_impact: str = ""
    risks: List[Risk] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["risks"] = [risk.to_dict() for risk in self.risks]
        return data


class RiskAssessor:
    """Record the project/D&D risk matrix; never invent a risk result.
    
    DRDO compliance (verified against source document):
    - No numeric likelihood/impact values (qualitative only, Table 1)
    - No risk-score formula
    - No default risks
    - No automatic acceptance (requires competent authority approval)
    - Qualitative, human-judgment-driven assessment
    - Consequence analysis required (Table 20, Item 1(a))
    - Risk level recomputed on access (dirty-flag pattern)
    - ID uniqueness validation to prevent collisions
    
    Module-added traceability (not DRDO-specified):
    - `owner` field for mitigation accountability
    - `residual_risk` field for optional post-mitigation tracking
      (triggers RESIDUAL_RISK_REVIEW when present)
    
    Source references (verified against DRDO AI V&V Guidelines):
    - Chapter 3, Table 1: Criticality Levels Assessment (likelihood/impact)
    - Chapter 3, Table 20: Technical activities for Safety Testing 
      (consequence analysis, hazard assessment, risk mitigation)
    """
    
    SOURCE = "DRDO AI V&V Guidelines: Chapter 3, Table 1 (Criticality Levels Assessment) and Chapter 3, Table 20 (Safety Testing)"

    def __init__(
        self, 
        mission_objectives: Optional[List[Dict[str, Any]]] = None,
        risks: Optional[List[Dict[str, Any]]] = None,
        application_domain: str = "general"
    ) -> None:
        self.application_domain = application_domain
        self.mission_objectives = [
            self._objective(value, index) 
            for index, value in enumerate(mission_objectives or [])
        ]
        self.risks = [
            self._risk(value, index) 
            for index, value in enumerate(risks or [])
        ]
        self._link_risks()
        self._validate_uniqueness()

    @staticmethod
    def _enum(enum_cls, value: Any) -> Enum:
        """Convert value to enum with validation tracking.
        
        Returns UNASSESSED for invalid values with a warning.
        Distinguishes "invalid input" from "genuinely unassessed" for audit trail.
        """
        if isinstance(value, enum_cls):
            return value
        
        try:
            text = str(getattr(value, "value", value)).upper().replace(" ", "_")
            if text in enum_cls.__members__:
                return enum_cls[text]
        except (AttributeError, ValueError):
            pass
        
        # Log warning for invalid input - this allows audit trail
        warnings.warn(
            f"Invalid value '{value}' for {enum_cls.__name__}. "
            f"Using {enum_cls.__name__}.UNASSESSED. "
            f"Valid values: {', '.join(e.value for e in enum_cls)}"
        )
        return enum_cls.UNASSESSED

    def _objective(self, value: Dict[str, Any], index: int) -> MissionObjective:
        return MissionObjective(
            str(value.get("id", f"OBJ-{index + 1:03d}")),
            str(value.get("name", "Unnamed objective")),
            str(value.get("description", "")),
            str(value.get("stakeholder_impact", ""))
        )

    def _risk(self, value: Dict[str, Any], index: int) -> Risk:
        likelihood = self._enum(Likelihood, value.get("likelihood"))
        impact = self._enum(Impact, value.get("impact"))
        mitigation = str(value.get("mitigation", "")).strip()
        owner = str(value.get("owner", "")).strip()
        residual_risk = str(value.get("residual_risk", "")).strip()
        evidence = dict(value.get("evidence", {}))
        
        # Compute initial risk level (DRDO: no automatic acceptance)
        if residual_risk:  # Module-added: optional residual risk
            level = RiskLevel.RESIDUAL_RISK_REVIEW
        elif evidence.get("accepted_by") and mitigation:
            level = RiskLevel.ACCEPTED
        elif (likelihood != Likelihood.UNASSESSED and 
              impact != Impact.UNASSESSED and 
              mitigation):
            level = RiskLevel.MITIGATION_REQUIRED
        else:
            level = RiskLevel.UNASSESSED
        
        return Risk(
            str(value.get("id", f"RISK-{index + 1:03d}")),
            str(value.get("task_id", "")),
            str(value.get("description", "")),
            list(value.get("mission_objective_ids", [])),
            likelihood,
            impact,
            mitigation,
            owner,
            residual_risk,
            evidence,
            level,
            _risk_level_dirty=False  # Already computed
        )

    def _link_risks(self) -> None:
        """Link risks to mission objectives."""
        by_id = {objective.id: objective for objective in self.mission_objectives}
        for risk in self.risks:
            for objective_id in risk.mission_objective_ids:
                if objective_id in by_id:
                    by_id[objective_id].risks.append(risk)
                else:
                    warnings.warn(
                        f"Risk {risk.id} references objective {objective_id} "
                        f"which does not exist in mission objectives"
                    )

    def _validate_uniqueness(self) -> None:
        """Validate ID uniqueness across risks and objectives.
        
        Prevents silent ID collisions that would corrupt _link_risks.
        """
        risk_ids: Set[str] = set()
        for risk in self.risks:
            if risk.id in risk_ids:
                warnings.warn(
                    f"Duplicate risk ID found: {risk.id}. "
                    f"This will cause ambiguous linking in _link_risks."
                )
            risk_ids.add(risk.id)
        
        obj_ids: Set[str] = set()
        for obj in self.mission_objectives:
            if obj.id in obj_ids:
                warnings.warn(
                    f"Duplicate objective ID found: {obj.id}."
                )
            obj_ids.add(obj.id)

    def create_risk_matrix(self) -> Dict[str, List[Dict[str, Any]]]:
        """Create qualitative risk matrix.
        
        DRDO: qualitative matrix with likelihood x impact pairs.
        UNASSESSED risks are included in their own bucket rather than excluded
        so unassessed risks are visible in the matrix.
        
        Reference: Chapter 3, Table 1: Criticality Levels Assessment
        """
        matrix: Dict[str, List[Dict[str, Any]]] = {}
        for risk in self.risks:
            key = f"{risk.likelihood.value} x {risk.impact.value}"
            matrix.setdefault(key, []).append(risk.to_dict())
        
        # Ensure consistent ordering of matrix keys
        return dict(sorted(matrix.items()))

    def create_risk_matrix_summary(self) -> Dict[str, Any]:
        """Create summary of risk matrix including unassessed count.
        
        Allows report consumers to distinguish "risk deliberately placed
        in a matrix cell" from "risk not yet assessed."
        """
        matrix = self.create_risk_matrix()
        total_risks = len(self.risks)
        assessed_risks = sum(
            1 for risk in self.risks 
            if risk.likelihood != Likelihood.UNASSESSED 
            and risk.impact != Impact.UNASSESSED
        )
        unassessed_risks = total_risks - assessed_risks
        
        return {
            "matrix": matrix,
            "total_risks": total_risks,
            "assessed_risks": assessed_risks,
            "unassessed_risks": unassessed_risks,
            "unassessed_risks_flagged": unassessed_risks > 0,
            "matrix_cells": len(matrix)
        }

    def assess_mission_objective_risks(self) -> Dict[str, Any]:
        """Assess risks per mission objective.
        
        DRDO: risks must be assessed against mission objectives.
        Reference: Chapter 3, Table 1
        """
        return {
            objective.id: {
                "objective": objective.name,
                "objective_description": objective.description,
                "stakeholder_impact": objective.stakeholder_impact,
                "risk_ids": [risk.id for risk in objective.risks],
                "unassessed": [
                    risk.id for risk in objective.risks 
                    if risk.risk_level == RiskLevel.UNASSESSED
                ],
                "unassessed_count": len([
                    risk for risk in objective.risks 
                    if risk.risk_level == RiskLevel.UNASSESSED
                ])
            }
            for objective in self.mission_objectives
        }

    def perform_consequence_analysis(self) -> List[Dict[str, Any]]:
        """Analyze consequences per risk.
        
        DRDO requirement: consequence analysis evidence is mandatory.
        
        Reference: Chapter 3, Table 20, Item 1(a): "Assess the consequences
        and probability of each hazard"
        
        Expected consequence_analysis dict format:
        - analysis_results: str - detailed consequence analysis
        - assessment_date: str - when the analysis was performed
        - assessed_by: str - who performed the analysis
        - hazard_consequences: str - description of hazard consequences
        - probability_assessment: str - qualitative probability assessment
        """
        results = []
        for risk in self.risks:
            has_consequence_analysis = risk.has_consequence_analysis()
            consequence_data = risk.evidence.get("consequence_analysis", {})
            
            results.append({
                "risk_id": risk.id,
                "risk_description": risk.description,
                "impact": risk.impact.value,
                "likelihood": risk.likelihood.value,
                "risk_stakeholder_impact": risk.evidence.get("stakeholder_impact"),
                "mission_objective_ids": risk.mission_objective_ids,
                "consequence_analysis": consequence_data,
                "consequence_analysis_present": has_consequence_analysis,
                "consequence_evidence_required": not has_consequence_analysis,
                "status": "COMPLETE" if has_consequence_analysis else "EVIDENCE_REQUIRED",
                "assessment_date": consequence_data.get("assessment_date") if has_consequence_analysis else None,
                "assessed_by": consequence_data.get("assessed_by") if has_consequence_analysis else None,
                "hazard_consequences": consequence_data.get("hazard_consequences") if has_consequence_analysis else None
            })
        return results

    def create_mitigation_plan(self) -> List[Dict[str, Any]]:
        """Create mitigation plan per risk.
        
        DRDO-required: risk mitigation verification (Chapter 3, Table 20).
        Module-added: owner and residual_risk tracking for accountability.
        
        Note: residual_risk is optional - if present, triggers
        RESIDUAL_RISK_REVIEW. If absent, shows as REVIEW_REQUIRED.
        
        Reference: Chapter 3, Table 20 - Safety Testing requires verifying
        and validating potential risks identified by the designer.
        """
        return [{
            "risk_id": risk.id,
            "risk_description": risk.description,
            "mitigation": risk.mitigation or "REQUIRED",
            "owner": risk.owner or "REQUIRED",  # Module-added traceability
            "residual_risk": risk.residual_risk or "REVIEW_REQUIRED",  # Module-added optional
            "status": "COMPLETE" if (risk.mitigation and risk.owner) else "INCOMPLETE"
        } for risk in self.risks]

    def generate_risk_report(self) -> Dict[str, Any]:
        """Generate comprehensive risk report.
        
        DRDO compliance:
        - Flags gaps requiring D&D team action
        - Never auto-approves (returns EVIDENCE_REVIEW_REQUIRED or RESIDUAL_RISK_REVIEW_REQUIRED)
        - Includes consequence analysis status
        - Risk level is recomputed for all risks
        
        References:
        - Chapter 3, Table 1: Criticality Levels Assessment (likelihood/impact)
        - Chapter 3, Table 20, Item 1(a): Consequence analysis
        - Chapter 3, Table 20: Safety Testing (mitigation verification)
        
        Note on gaps:
        - All gap checks are DRDO-sourced except 'owner' (module-added traceability)
        - 'residual_risk' is optional and not enforced as a required gap
        """
        gaps = []
        risks_needing_consequence = []
        risks_with_invalid_evidence = []
        
        for risk in self.risks:
            # Refresh risk level to ensure current state
            risk.refresh_risk_level()
            
            # Gap checks
            if not risk.description:
                gaps.append(f"{risk.id}: description required")
            if not risk.task_id:
                gaps.append(f"{risk.id}: task_id required")
            if risk.likelihood == Likelihood.UNASSESSED:
                gaps.append(f"{risk.id}: D&D likelihood assessment required (Chapter 3, Table 1)")
            if risk.impact == Impact.UNASSESSED:
                gaps.append(f"{risk.id}: D&D impact assessment required (Chapter 3, Table 1)")
            if not risk.mitigation:
                gaps.append(f"{risk.id}: mitigation strategy required (Chapter 3, Table 20)")
            
            # Module-added traceability requirements (not DRDO-specified)
            if not risk.owner:
                gaps.append(f"{risk.id}: mitigation owner required (module-added traceability)")
            
            # Note: residual_risk is optional - not enforced as a required gap
            # It triggers RESIDUAL_RISK_REVIEW when present, but is not required
            
            # Check consequence analysis (Chapter 3, Table 20, Item 1(a))
            if not risk.has_consequence_analysis():
                risks_needing_consequence.append(risk.id)
                gaps.append(
                    f"{risk.id}: consequence_analysis evidence required. "
                    f"Set evidence['consequence_analysis'] with analysis results "
                    f"(see Chapter 3, Table 20, Item 1(a): Assess consequences "
                    f"and probability of each hazard)."
                )
            else:
                # Validate consequence analysis structure
                ca = risk.evidence.get("consequence_analysis", {})
                if not isinstance(ca, dict):
                    risks_with_invalid_evidence.append({
                        "risk_id": risk.id,
                        "issue": "consequence_analysis must be a dict"
                    })
                elif not ca.get("analysis_results") and not ca.get("hazard_consequences"):
                    risks_with_invalid_evidence.append({
                        "risk_id": risk.id,
                        "issue": "consequence_analysis missing 'analysis_results' or 'hazard_consequences'"
                    })
        
        # Determine approval status
        # DRDO: never auto-approve; always require human review
        if gaps:
            approval_status = "EVIDENCE_REVIEW_REQUIRED"
        else:
            # Check if any residual risks need review
            # residual_risk is module-added and optional
            has_residual = any(risk.residual_risk for risk in self.risks)
            approval_status = "RESIDUAL_RISK_REVIEW_REQUIRED" if has_residual else "EVIDENCE_REVIEW_REQUIRED"
        
        return {
            "source": self.SOURCE,
            "application_domain": self.application_domain,
            "mission_objectives": [objective.to_dict() for objective in self.mission_objectives],
            "risk_matrix_summary": self.create_risk_matrix_summary(),
            "mitigation_plan": self.create_mitigation_plan(),
            "consequence_analysis": self.perform_consequence_analysis(),
            "gaps": gaps,
            "risks_needing_consequence_analysis": risks_needing_consequence,
            "risks_with_invalid_evidence": risks_with_invalid_evidence,
            "approval_status": approval_status,
            "total_risks": len(self.risks),
            "risks_with_gaps": len(gaps),
            "generated_at": datetime.now(timezone.utc).isoformat()
        }

    def run_risk_assessment(self) -> Tuple[List[Risk], None, str, str, List[Dict[str, Any]]]:
        """Run full risk assessment.
        
        Returns:
            Tuple of (risks, None for score, approval_status, message, mitigation_plan)
        
        DRDO specifies no risk score, so None is returned where a score would be.
        """
        report = self.generate_risk_report()
        
        # DRDO compliance message
        message = (
            "Project/D&D approval required. DRDO specifies no numeric risk score; "
            "qualitative assessment per Chapter 3, Table 1 (Criticality Levels Assessment) "
            "must be reviewed by competent authority. "
            "See Chapter 3, Table 20 for consequence analysis and safety testing requirements."
        )
        
        return (
            self.risks, 
            None,  # No risk score per DRDO
            report["approval_status"], 
            message, 
            report["mitigation_plan"]
        )
    
    def add_risk(self, risk_data: Dict[str, Any]) -> Risk:
        """Add a new risk to the register with validation.
        
        Raises:
            RiskValidationError: If required fields are missing or ID duplicate
        """
        # Validate required fields (DRDO-sourced + module-added)
        required_fields = ["task_id", "description"]  # DRDO-sourced
        # Note: owner and mitigation are validated in generate_risk_report
        # residual_risk is optional - not enforced as required
        
        for field_name in required_fields:
            if not risk_data.get(field_name):
                raise RiskValidationError(f"Risk missing required field: {field_name}")
        
        risk = self._risk(risk_data, len(self.risks))
        
        # Check for duplicate ID (stricter than warning for explicit adds)
        if any(r.id == risk.id for r in self.risks):
            raise RiskValidationError(f"Risk ID {risk.id} already exists")
        
        self.risks.append(risk)
        self._link_risks()
        return risk
    
    def update_risk_evidence(self, risk_id: str, evidence_key: str, evidence_value: Any) -> None:
        """Update evidence for a specific risk.
        
        Automatically refreshes risk level after evidence update.
        """
        for risk in self.risks:
            if risk.id == risk_id:
                risk.set_evidence(evidence_key, evidence_value)
                risk.refresh_risk_level()
                return
        raise RiskValidationError(f"Risk {risk_id} not found")
    
    def get_unassessed_risks(self) -> List[Risk]:
        """Get all risks that are still UNASSESSED."""
        return [r for r in self.risks if r.risk_level == RiskLevel.UNASSESSED]
    
    def get_risks_by_objective(self, objective_id: str) -> List[Risk]:
        """Get all risks linked to a specific objective."""
        for obj in self.mission_objectives:
            if obj.id == objective_id:
                return obj.risks
        return []
    
    def get_risks_needing_consequence_analysis(self) -> List[Risk]:
        """Get risks that need consequence analysis evidence."""
        return [r for r in self.risks if not r.has_consequence_analysis()]
    
    def validate_risk_completeness(self, risk_id: str) -> Dict[str, Any]:
        """Validate completeness of a specific risk against DRDO requirements.
        
        References:
        - Chapter 3, Table 1: Criticality Levels Assessment (likelihood/impact)
        - Chapter 3, Table 20, Item 1(a): Consequence analysis
        - Chapter 3, Table 20: Safety Testing (mitigation verification)
        
        Note on module-added fields:
        - 'owner' is module-added traceability (not DRDO-specified)
        - 'residual_risk' is optional (not DRDO-specified)
        """
        risk = None
        for r in self.risks:
            if r.id == risk_id:
                risk = r
                break
        
        if not risk:
            raise RiskValidationError(f"Risk {risk_id} not found")
        
        risk.refresh_risk_level()
        validation_results = {
            "risk_id": risk.id,
            "valid": True,
            "issues": [],
            "references": {
                "likelihood_impact": "Chapter 3, Table 1 (DRDO)",
                "mitigation": "Chapter 3, Table 20 (DRDO)",
                "consequence_analysis": "Chapter 3, Table 20, Item 1(a) (DRDO)",
                "owner": "Module-added traceability (not DRDO-specified)",
                "residual_risk": "Module-added optional (not DRDO-specified)"
            }
        }
        
        if not risk.description:
            validation_results["valid"] = False
            validation_results["issues"].append("description required")
        if not risk.task_id:
            validation_results["valid"] = False
            validation_results["issues"].append("task_id required")
        if risk.likelihood == Likelihood.UNASSESSED:
            validation_results["valid"] = False
            validation_results["issues"].append("likelihood assessment required (Chapter 3, Table 1)")
        if risk.impact == Impact.UNASSESSED:
            validation_results["valid"] = False
            validation_results["issues"].append("impact assessment required (Chapter 3, Table 1)")
        if not risk.mitigation:
            validation_results["valid"] = False
            validation_results["issues"].append("mitigation strategy required (Chapter 3, Table 20)")
        if not risk.owner:
            validation_results["valid"] = False
            validation_results["issues"].append(
                "mitigation owner required (module-added traceability, not DRDO-specified)"
            )
        if not risk.has_consequence_analysis():
            validation_results["valid"] = False
            validation_results["issues"].append(
                "consequence analysis evidence required (Chapter 3, Table 20, Item 1(a))"
            )
        
        # residual_risk is optional - not checked for completeness
        validation_results["current_risk_level"] = risk.risk_level.value
        return validation_results

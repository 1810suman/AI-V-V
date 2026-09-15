"""
================================================================================
VERIFICATION ANOMALY REPORT MODULE - DRDO V&V COMPLIANT
================================================================================
Purpose: Document anomalies detected during V&V with comprehensive tracking

DRDO References (VERIFIED against source document):
- Table 23: Anomaly Report Codes (A1-A10) - VERBATIM
- Table 25: Code Anomaly Classification Description (AC1-AC4) - VERBATIM
- Appendix F: V&V Report and Task/Anomaly Report Format

Functionality:
1. Anomaly Capture (description, impact, cause, criticality, recommendations)
2. Anomaly Classification & Prioritization
3. Root Cause Analysis
4. Impact Assessment
5. Remediation Tracking
6. Trend Analysis
7. Export to Multiple Formats (CSV, JSON, HTML, PDF)

Anomaly Types (Author-defined, not DRDO-specified):
- Requirements Anomaly
- Design Anomaly
- Implementation Anomaly
- Test Anomaly
- Documentation Anomaly
- Process Anomaly

DRDO Severity Levels (Table 25 - VERBATIM):
- AC1: "The failure causes a system crash or unrecoverable data loss or jeopardizes personnel."
- AC2: "The failure causes impairment of critical system functions and no workaround solution exists"
- AC3: "The failure causes inconvenience or annoyance."
- AC4: "None of the above or the anomaly concerns an enhancement rather than failure."

DRDO Anomaly Codes (Table 23 - VERBATIM):
- A1: Documentation Problem
- A2: Ambiguous Statement
- A3: Incomplete Item
- A4: Incorrect Item
- A5: Missing Item
- A6: Conflicting Items
- A7: Confusing Items
- A8: Redundant Items
- A9: Illogical Item
- A10: Non-Verifiable Item

SEVERITY ENUM NOTE:
The 5-tier severity scale (CRITICAL, HIGH, MEDIUM, LOW, INFO) is an
INTERNAL REFINEMENT layered on top of DRDO Table 25's AC1-AC4 scale.
This is an author-defined convenience for prioritization, NOT a DRDO-specified
classification. The AC1-AC4 mapping is the authoritative DRDO classification.

TABLE 23 MAPPING NOTE:
get_table23_code() maps AnomalyType (Requirements, Design, Implementation, etc.)
to Table 23 codes (A1-A10). This mapping is an AUTHOR-DEFINED HEURISTIC, NOT
a DRDO-specified algorithm. Table 23 codes describe documentation/requirements-
statement defect kinds (ambiguous, incomplete, conflicting, etc.), not software
anomaly types like "Security" or "Performance." The mapping is plausible but
has no textual basis in the DRDO document.

TABLE 23 DEFAULT NOTE:
Table 23 in DRDO has no "Other" catch-all code. The from_string() method
defaults to A1 ("Documentation Problem") for unmatched inputs. This is an
author-defined choice, NOT a DRDO-specified default.

Usage:
    reporter = AnomalyReporter(system_name="AI System", project_id="PRJ-001")
    anomaly_id = reporter.report_anomaly(
        title="Model accuracy below threshold",
        description="Accuracy 75% vs requirement 85%",
        severity="HIGH",
        recommendation="Retrain with more data"
    )
    report = reporter.generate_report()
================================================================================
"""

import pandas as pd
import numpy as np
import json
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict, Counter
import matplotlib.pyplot as plt
import seaborn as sns
import hashlib
import warnings

warnings.filterwarnings('ignore')

__all__ = ['Table23AnomalyCode', 'Table25Classification', 'AnomalySeverity', 
           'AnomalyType', 'AnomalyStatus', 'Anomaly', 'AnomalyMetrics', 'AnomalyReporter']

# Set style for better plots
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except:
    plt.style.use('default')
sns.set_palette("husl")

# ============================================================================
# DRDO TABLE 23 - ANOMALY REPORT CODES (VERBATIM)
# ============================================================================

class Table23AnomalyCode(Enum):
    """
    DRDO Table 23 - Anomaly Report Codes (VERBATIM from source)
    
    The DRDO document defines these 10 code/label pairs. 
    Table 23 has NO "Other" catch-all code - defaults to A1 for unmatched inputs
    is an author-defined choice, NOT a DRDO-specified default.
    """
    A1 = "Documentation Problem"
    A2 = "Ambiguous Statement"
    A3 = "Incomplete Item"
    A4 = "Incorrect Item"
    A5 = "Missing Item"
    A6 = "Conflicting Items"
    A7 = "Confusing Items"
    A8 = "Redundant Items"
    A9 = "Illogical Item"
    A10 = "Non-Verifiable Item"

    @classmethod
    def from_string(cls, val: str) -> 'Table23AnomalyCode':
        """
        Get code by string identifier.
        
        NOTE: Defaults to A1 for unmatched inputs. This is an author-defined
        choice since Table 23 has no "Other" catch-all code in the DRDO document.
        """
        if not val:
            return cls.A1
        v = str(val).upper().strip()
        for member in cls:
            if member.name == v or member.value.upper() in v.upper():
                return member
        return cls.A1  # Author-defined default (not DRDO-specified)


# ============================================================================
# DRDO TABLE 25 - CODE ANOMALY CLASSIFICATION DESCRIPTION (VERBATIM)
# ============================================================================

class Table25Classification(Enum):
    """
    DRDO Table 25 - Code Anomaly Classification Description (VERBATIM)
    
    This is the AUTHORITATIVE DRDO severity classification.
    The AnomalySeverity enum below is an internal refinement layered on top.
    """
    AC1 = "The failure causes a system crash or unrecoverable data loss or jeopardizes personnel."
    AC2 = "The failure causes impairment of critical system functions and no workaround solution exists"
    AC3 = "The failure causes inconvenience or annoyance."
    AC4 = "None of the above or the anomaly concerns an enhancement rather than failure."

    @classmethod
    def from_severity(cls, severity: str) -> 'Table25Classification':
        """
        Map internal severity to DRDO Table 25 classification.
        
        This mapping is author-defined, NOT DRDO-specified.
        """
        s = str(severity).upper().strip()
        
        # AC1: Critical
        if 'CRITICAL' in s or 'URGENT' in s or 'AC1' in s:
            return cls.AC1
        
        # AC2: High
        if 'HIGH' in s or 'AC2' in s:
            return cls.AC2
        
        # AC3: Medium, Low
        if 'MEDIUM' in s or 'LOW' in s or 'AC3' in s:
            return cls.AC3
        
        # AC4: Info, or any other
        return cls.AC4

    def get_severity_badge(self) -> str:
        """Get a short badge label"""
        badges = {
            'AC1': '🔴 CRITICAL',
            'AC2': '🟠 HIGH', 
            'AC3': '🟡 MEDIUM/LOW',
            'AC4': '⚪ INFO'
        }
        return badges.get(self.name, '⚪ INFO')


# ============================================================================
# INTERNAL SEVERITY ENUM (NON-DRDO REFINEMENT)
# ============================================================================

class AnomalySeverity(Enum):
    """
    Anomaly severity levels - INTERNAL REFINEMENT, NOT DRDO-SPECIFIED.
    
    This 5-tier scale is an author-defined convenience for prioritization.
    It maps to DRDO Table 25 (AC1-AC4) via Table25Classification.from_severity().
    For DRDO compliance reporting, use Table25Classification directly.
    
    DRDO Table 25 mapping (author-defined):
    - CRITICAL → AC1
    - HIGH → AC2
    - MEDIUM/LOW → AC3
    - INFO → AC4
    """
    CRITICAL = 5  # Maps to AC1
    HIGH = 4      # Maps to AC2
    MEDIUM = 3    # Maps to AC3
    LOW = 2       # Maps to AC3
    INFO = 1      # Maps to AC4
    
    def get_color(self) -> str:
        """Get color for visualization"""
        colors = {
            "CRITICAL": "#DC143C",  # Crimson Red
            "HIGH": "#FF6B6B",      # Light Red
            "MEDIUM": "#FFA500",    # Orange
            "LOW": "#FFD700",       # Gold
            "INFO": "#90EE90"       # Light Green
        }
        return colors.get(self.name, "#808080")
    
    def get_table25(self) -> Table25Classification:
        """Get the corresponding DRDO Table 25 classification"""
        return Table25Classification.from_severity(self.name)
    
    def get_table25_description(self) -> str:
        """Get the verbatim DRDO Table 25 description"""
        return self.get_table25().value
    
    def get_action(self) -> str:
        """
        Get recommended action based on severity.
        
        NOTE: These actions are author-defined, not DRDO-specified.
        The AC1-AC4 references in parentheses indicate the mapping.
        """
        actions = {
            "CRITICAL": "Immediate action required - Stop work (AC1)",
            "HIGH": "Urgent action required - Address within 24 hours (AC2)",
            "MEDIUM": "Action required - Address within 1 week (AC3)",
            "LOW": "Monitor - Address in next sprint (AC3)",
            "INFO": "Informational - No action required (AC4)"
        }
        return actions.get(self.name, "Review as needed")


class AnomalyType(Enum):
    """Anomaly type classification (Author-defined, not DRDO-specified)"""
    REQUIREMENTS = "Requirements Anomaly"
    DESIGN = "Design Anomaly"
    IMPLEMENTATION = "Implementation Anomaly"
    TEST = "Test Anomaly"
    DOCUMENTATION = "Documentation Anomaly"
    PROCESS = "Process Anomaly"
    DATA = "Data Anomaly"
    PERFORMANCE = "Performance Anomaly"
    SECURITY = "Security Anomaly"
    SAFETY = "Safety Anomaly"


class AnomalyStatus(Enum):
    """Anomaly lifecycle status (Author-defined, not DRDO-specified)"""
    REPORTED = "Reported"
    CONFIRMED = "Confirmed"
    IN_PROGRESS = "In Progress"
    FIXED = "Fixed"
    VERIFIED = "Verified"
    CLOSED = "Closed"
    REJECTED = "Rejected"
    DEFERRED = "Deferred"


@dataclass
class Anomaly:
    """Complete anomaly data structure"""
    id: str
    title: str
    description: str
    severity: AnomalySeverity
    anomaly_type: AnomalyType
    status: AnomalyStatus
    detected_by: str
    detected_date: str
    module: str
    root_cause: str = ""
    impact_analysis: str = ""
    recommendation: str = ""
    assigned_to: str = ""
    target_fix_date: str = ""
    actual_fix_date: str = ""
    verification_evidence: str = ""
    comments: List[str] = field(default_factory=list)
    attachments: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    
    def get_table23_code(self) -> Table23AnomalyCode:
        """
        Get DRDO Table 23 code for this anomaly.
        
        NOTE: This mapping is an AUTHOR-DEFINED HEURISTIC, NOT a DRDO-specified
        algorithm. Table 23 codes describe documentation/requirements-statement
        defect kinds (ambiguous, incomplete, conflicting, etc.), not software
        anomaly types like "Security" or "Performance." The mapping below is
        plausible but has no textual basis in the DRDO document.
        """
        # Author-defined mapping from AnomalyType to Table23AnomalyCode
        # This is NOT DRDO-specified
        type_to_code = {
            AnomalyType.DOCUMENTATION: Table23AnomalyCode.A1,
            AnomalyType.REQUIREMENTS: Table23AnomalyCode.A2,
            AnomalyType.DESIGN: Table23AnomalyCode.A3,
            AnomalyType.IMPLEMENTATION: Table23AnomalyCode.A4,
            AnomalyType.TEST: Table23AnomalyCode.A5,
            AnomalyType.PROCESS: Table23AnomalyCode.A6,
            AnomalyType.DATA: Table23AnomalyCode.A9,
            AnomalyType.PERFORMANCE: Table23AnomalyCode.A10,
            AnomalyType.SECURITY: Table23AnomalyCode.A5,
            AnomalyType.SAFETY: Table23AnomalyCode.A4
        }
        return type_to_code.get(self.anomaly_type, Table23AnomalyCode.A1)
    
    def get_table25_code(self) -> Table25Classification:
        """Get DRDO Table 25 code for this anomaly."""
        return Table25Classification.from_severity(self.severity.name)
    
    def to_drdo_report_entry(self) -> Dict[str, str]:
        """Format as DRDO Appendix F report entry"""
        return {
            'Anomaly ID': self.id,
            'Title': self.title,
            'Table 23 Code': self.get_table23_code().name,
            'Table 23 Description': self.get_table23_code().value,
            'Table 25 Code': self.get_table25_code().name,
            'Table 25 Description': self.get_table25_code().value,
            'Severity (Internal)': self.severity.name,
            'Status': self.status.value,
            'Module': self.module,
            'Root Cause': self.root_cause,
            'Recommendation': self.recommendation
        }


@dataclass
class AnomalyMetrics:
    """Metrics for anomaly analysis"""
    total_anomalies: int
    by_severity: Dict[str, int]
    by_type: Dict[str, int]
    by_status: Dict[str, int]
    by_module: Dict[str, int]
    by_table23: Dict[str, int]
    by_table25: Dict[str, int]
    avg_resolution_time_days: float
    open_count: int
    closed_count: int
    critical_count: int
    high_count: int


# ============================================================================
# ANOMALY REPORTER CLASS
# ============================================================================

class AnomalyReporter:
    """
    Comprehensive anomaly reporting for V&V activities
    
    DRDO Compliance:
    - Table 23: Anomaly Report Codes (verbatim)
    - Table 25: Code Anomaly Classification Description (verbatim)
    - Appendix F: V&V Report and Anomaly Report Format
    
    Author-Defined Elements (NOT DRDO-specified):
    - 5-tier severity scale (AnomalySeverity) - internal refinement
    - AnomalyType → Table23AnomalyCode mapping (heuristic)
    - A1 default for unmatched Table 23 inputs (no "Other" code exists)
    """
    
    def __init__(self, system_name: str = "AI System",
                 project_id: str = None,
                 version: str = "1.0.0",
                 repository_path: str = None):
        """
        Initialize Anomaly Reporter
        
        Parameters:
        -----------
        system_name : str
            Name of the system under test
        project_id : str
            Project identifier
        version : str
            Current version
        repository_path : str
            Path to store anomaly reports
        """
        print("="*70)
        print("  VERIFICATION ANOMALY REPORT MODULE - DRDO V&V COMPLIANT")
        print("  Reference: DRDO Appendix F (Tables 23 and 25)")
        print("="*70)
        
        self.system_name = system_name
        self.project_id = project_id or f"PRJ-{datetime.now().strftime('%Y%m%d')}"
        self.version = version
        self.repository_path = repository_path or "./anomaly_reports"
        
        # Initialize storage
        self.anomalies: Dict[str, Anomaly] = {}
        self.anomaly_counter = 0
        
        # Create repository directory
        import os
        os.makedirs(self.repository_path, exist_ok=True)
        
        print(f"\n[INIT] Anomaly Reporter ready")
        print(f"[SYSTEM] {system_name}")
        print(f"[PROJECT] {self.project_id}")
        print(f"[VERSION] {version}")
        print(f"[REPOSITORY] {self.repository_path}")
        print(f"[DRDO TABLES] 23 (Anomaly Codes - VERBATIM) and 25 (Severity - VERBATIM)")
        print(f"[SEVERITY NOTE] 5-tier internal refinement layered on AC1-AC4 (author-defined)")
        print(f"[TABLE 23 MAPPING] AnomalyType→Table23Code mapping is author-defined heuristic (not DRDO-specified)")
        print(f"[TABLE 23 DEFAULT] No 'Other' catch-all - defaults to A1 (author-defined)")
    
    def _generate_anomaly_id(self) -> str:
        """Generate unique anomaly ID"""
        self.anomaly_counter += 1
        return f"ANOM-{self.project_id}-{datetime.now().strftime('%Y%m%d')}-{self.anomaly_counter:04d}"
    
    def report_anomaly(self,
                       title: str,
                       description: str,
                       severity: str,
                       anomaly_type: str,
                       module: str,
                       detected_by: str = "V&V Team",
                       root_cause: str = "",
                       impact_analysis: str = "",
                       recommendation: str = "",
                       assigned_to: str = "",
                       tags: List[str] = None) -> str:
        """
        Report a new anomaly
        
        Parameters:
        -----------
        title : str
            Short title of the anomaly
        description : str
            Detailed description
        severity : str
            'CRITICAL', 'HIGH', 'MEDIUM', 'LOW', 'INFO'
            (Internal refinement; maps to DRDO Table 25 AC1-AC4)
        anomaly_type : str
            'REQUIREMENTS', 'DESIGN', 'IMPLEMENTATION', 'TEST', 'DOCUMENTATION', 
            'PROCESS', 'DATA', 'PERFORMANCE', 'SECURITY', 'SAFETY'
        module : str
            Module where anomaly was found
        detected_by : str
            Person/team who detected the anomaly
        root_cause : str
            Root cause analysis (optional)
        impact_analysis : str
            Impact assessment (optional)
        recommendation : str
            Recommended fix (optional)
        assigned_to : str
            Person assigned to fix (optional)
        tags : List[str]
            Additional tags for categorization
        
        Returns:
        --------
        str: Anomaly ID
        """
        anomaly_id = self._generate_anomaly_id()
        
        severity_map = {
            'CRITICAL': AnomalySeverity.CRITICAL,
            'HIGH': AnomalySeverity.HIGH,
            'MEDIUM': AnomalySeverity.MEDIUM,
            'LOW': AnomalySeverity.LOW,
            'INFO': AnomalySeverity.INFO
        }
        
        type_map = {
            'REQUIREMENTS': AnomalyType.REQUIREMENTS,
            'DESIGN': AnomalyType.DESIGN,
            'IMPLEMENTATION': AnomalyType.IMPLEMENTATION,
            'TEST': AnomalyType.TEST,
            'DOCUMENTATION': AnomalyType.DOCUMENTATION,
            'PROCESS': AnomalyType.PROCESS,
            'DATA': AnomalyType.DATA,
            'PERFORMANCE': AnomalyType.PERFORMANCE,
            'SECURITY': AnomalyType.SECURITY,
            'SAFETY': AnomalyType.SAFETY
        }
        
        severity_enum = severity_map.get(severity.upper(), AnomalySeverity.MEDIUM)
        type_enum = type_map.get(anomaly_type.upper(), AnomalyType.IMPLEMENTATION)
        table25_code = Table25Classification.from_severity(severity_enum.name)
        
        anomaly = Anomaly(
            id=anomaly_id,
            title=title,
            description=description,
            severity=severity_enum,
            anomaly_type=type_enum,
            status=AnomalyStatus.REPORTED,
            detected_by=detected_by,
            detected_date=datetime.now().isoformat(),
            module=module,
            root_cause=root_cause,
            impact_analysis=impact_analysis,
            recommendation=recommendation,
            assigned_to=assigned_to,
            tags=tags or []
        )
        
        self.anomalies[anomaly_id] = anomaly
        
        # Get Table 23 code (author-defined heuristic)
        table23_code = anomaly.get_table23_code()
        
        print(f"\n[REPORTED] {anomaly_id}: {title}")
        print(f"   Severity (Internal): {severity.upper()}")
        print(f"   DRDO Table 25: {table25_code.name} - {table25_code.value[:50]}...")
        print(f"   DRDO Table 23: {table23_code.name} - {table23_code.value}")
        print(f"      (Mapping: author-defined heuristic, not DRDO-specified)")
        print(f"   Type: {anomaly_type.upper()}")
        print(f"   Module: {module}")
        
        return anomaly_id
    
    def update_anomaly_status(self, anomaly_id: str, status: str, 
                              comments: str = None):
        """
        Update anomaly status
        
        Parameters:
        -----------
        anomaly_id : str
            Anomaly identifier
        status : str
            'REPORTED', 'CONFIRMED', 'IN_PROGRESS', 'FIXED', 'VERIFIED', 
            'CLOSED', 'REJECTED', 'DEFERRED'
        comments : str
            Additional comments
        """
        if anomaly_id not in self.anomalies:
            print(f"[ERROR] Anomaly {anomaly_id} not found")
            return
        
        status_map = {
            'REPORTED': AnomalyStatus.REPORTED,
            'CONFIRMED': AnomalyStatus.CONFIRMED,
            'IN_PROGRESS': AnomalyStatus.IN_PROGRESS,
            'FIXED': AnomalyStatus.FIXED,
            'VERIFIED': AnomalyStatus.VERIFIED,
            'CLOSED': AnomalyStatus.CLOSED,
            'REJECTED': AnomalyStatus.REJECTED,
            'DEFERRED': AnomalyStatus.DEFERRED
        }
        
        anomaly = self.anomalies[anomaly_id]
        old_status = anomaly.status
        anomaly.status = status_map.get(status.upper(), AnomalyStatus.REPORTED)
        
        if comments:
            anomaly.comments.append(f"{datetime.now().isoformat()}: {comments}")
        
        if status.upper() == 'FIXED':
            anomaly.actual_fix_date = datetime.now().isoformat()
        
        print(f"\n[UPDATED] {anomaly_id}: {old_status.value} → {anomaly.status.value}")
        if comments:
            print(f"   Comment: {comments}")
    
    def add_verification_evidence(self, anomaly_id: str, evidence: str):
        """Add verification evidence for fixed anomaly"""
        if anomaly_id not in self.anomalies:
            print(f"[ERROR] Anomaly {anomaly_id} not found")
            return
        
        self.anomalies[anomaly_id].verification_evidence = evidence
        print(f"[EVIDENCE] Added to {anomaly_id}")
    
    def get_anomaly(self, anomaly_id: str) -> Optional[Anomaly]:
        """Get anomaly by ID"""
        return self.anomalies.get(anomaly_id)
    
    def get_anomalies_by_severity(self, severity: str) -> List[Anomaly]:
        """Get anomalies by severity"""
        severity_map = {
            'CRITICAL': AnomalySeverity.CRITICAL,
            'HIGH': AnomalySeverity.HIGH,
            'MEDIUM': AnomalySeverity.MEDIUM,
            'LOW': AnomalySeverity.LOW,
            'INFO': AnomalySeverity.INFO
        }
        target = severity_map.get(severity.upper())
        return [a for a in self.anomalies.values() if a.severity == target]
    
    def get_open_anomalies(self) -> List[Anomaly]:
        """Get all open anomalies (not closed/rejected)"""
        closed_statuses = {AnomalyStatus.CLOSED, AnomalyStatus.REJECTED}
        return [a for a in self.anomalies.values() if a.status not in closed_statuses]
    
    def calculate_metrics(self) -> AnomalyMetrics:
        """Calculate anomaly metrics with DRDO Table 23/25 breakdowns"""
        anomalies = list(self.anomalies.values())
        
        if not anomalies:
            return AnomalyMetrics(
                total_anomalies=0,
                by_severity={},
                by_type={},
                by_status={},
                by_module={},
                by_table23={},
                by_table25={},
                avg_resolution_time_days=0,
                open_count=0,
                closed_count=0,
                critical_count=0,
                high_count=0
            )
        
        # By severity (internal)
        by_severity = Counter([a.severity.name for a in anomalies])
        
        # By type
        by_type = Counter([a.anomaly_type.value for a in anomalies])
        
        # By status
        by_status = Counter([a.status.value for a in anomalies])
        
        # By module
        by_module = Counter([a.module for a in anomalies])
        
        # By DRDO Table 23 (using author-defined heuristic)
        by_table23 = Counter([a.get_table23_code().name for a in anomalies])
        
        # By DRDO Table 25
        by_table25 = Counter([a.get_table25_code().name for a in anomalies])
        
        # Resolution time for closed anomalies
        closed_anomalies = [a for a in anomalies if a.status == AnomalyStatus.CLOSED and a.actual_fix_date]
        resolution_times = []
        for a in closed_anomalies:
            detected = datetime.fromisoformat(a.detected_date)
            fixed = datetime.fromisoformat(a.actual_fix_date)
            resolution_times.append((fixed - detected).days)
        
        avg_resolution = np.mean(resolution_times) if resolution_times else 0
        
        open_count = len([a for a in anomalies if a.status not in [AnomalyStatus.CLOSED, AnomalyStatus.REJECTED]])
        closed_count = len([a for a in anomalies if a.status == AnomalyStatus.CLOSED])
        critical_count = by_severity.get('CRITICAL', 0)
        high_count = by_severity.get('HIGH', 0)
        
        return AnomalyMetrics(
            total_anomalies=len(anomalies),
            by_severity=dict(by_severity),
            by_type=dict(by_type),
            by_status=dict(by_status),
            by_module=dict(by_module),
            by_table23=dict(by_table23),
            by_table25=dict(by_table25),
            avg_resolution_time_days=avg_resolution,
            open_count=open_count,
            closed_count=closed_count,
            critical_count=critical_count,
            high_count=high_count
        )
    
    def generate_report(self) -> Dict[str, Any]:
        """
        Generate comprehensive anomaly report with DRDO Table 23/25 breakdown
        """
        print("\n" + "="*70)
        print("  VERIFICATION ANOMALY REPORT - DRDO APPENDIX F")
        print("  Tables 23 (Anomaly Codes) and 25 (Severity)")
        print("="*70)
        
        metrics = self.calculate_metrics()
        open_anomalies = self.get_open_anomalies()
        
        print(f"\n[SUMMARY]")
        print(f"   Total Anomalies: {metrics.total_anomalies}")
        print(f"   Open Anomalies: {metrics.open_count}")
        print(f"   Closed Anomalies: {metrics.closed_count}")
        print(f"   Critical (Internal): {metrics.critical_count}")
        print(f"   High (Internal): {metrics.high_count}")
        print(f"   Avg Resolution Time: {metrics.avg_resolution_time_days:.1f} days")
        
        print(f"\n[DRDO TABLE 25 - SEVERITY CLASSIFICATION] (VERBATIM)")
        for code, count in sorted(metrics.by_table25.items(), key=lambda x: -x[1]):
            desc = getattr(Table25Classification, code, Table25Classification.AC4).value
            print(f"   {code}: {count} - {desc}")
        
        print(f"\n[DRDO TABLE 23 - ANOMALY CODES] (VERBATIM LABELS)")
        print(f"   NOTE: Type→Code mapping uses author-defined heuristic (not DRDO-specified)")
        for code, count in sorted(metrics.by_table23.items(), key=lambda x: -x[1]):
            desc = getattr(Table23AnomalyCode, code, Table23AnomalyCode.A1).value
            print(f"   {code}: {count} - {desc}")
        
        print(f"\n[SEVERITY BREAKDOWN (Internal - Non-DRDO)]")
        for severity, count in sorted(metrics.by_severity.items(), key=lambda x: -x[1]):
            print(f"   {severity}: {count}")
        
        print(f"\n[TYPE BREAKDOWN (Author-defined)]")
        for atype, count in sorted(metrics.by_type.items(), key=lambda x: -x[1])[:5]:
            print(f"   {atype}: {count}")
        
        print(f"\n[MODULE BREAKDOWN]")
        for module, count in sorted(metrics.by_module.items(), key=lambda x: -x[1])[:5]:
            print(f"   {module}: {count}")
        
        if open_anomalies:
            print(f"\n[OPEN ANOMALIES]")
            for anomaly in open_anomalies[:10]:
                print(f"\n   [{anomaly.id}] {anomaly.title}")
                print(f"      Table 25: {anomaly.get_table25_code().name}")
                print(f"      Table 23: {anomaly.get_table23_code().name} (heuristic mapping)")
                print(f"      Status: {anomaly.status.value}")
                print(f"      Assigned: {anomaly.assigned_to or 'Unassigned'}")
        
        # Generate visualizations
        self._create_visualizations(metrics)
        
        # Export reports
        self.export_to_csv()
        self.export_to_json()
        self.export_to_html()
        self.export_drdo_report()
        
        return {
            'metrics': metrics,
            'anomalies': self.anomalies,
            'open_anomalies': open_anomalies
        }
    
    def _create_visualizations(self, metrics: AnomalyMetrics):
        """Create visualization dashboard"""
        try:
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            
            # 1. DRDO Table 25 - Severity Classification
            ax = axes[0, 0]
            codes = list(metrics.by_table25.keys())
            counts = list(metrics.by_table25.values())
            colors = ['#8B0000' if 'AC1' in c else '#DC143C' if 'AC1' in c else 
                     '#FF6B6B' if 'AC2' in c else '#FFA500' if 'AC3' in c else '#90EE90' 
                     for c in codes]
            bars = ax.bar(codes, counts, color=colors)
            ax.set_ylabel('Count')
            ax.set_title('DRDO Table 25 - Severity (VERBATIM)')
            ax.set_xlabel('AC1-AC4')
            for bar, count in zip(bars, counts):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                       str(count), ha='center', va='bottom')
            
            # 2. DRDO Table 23 - Anomaly Codes (top 8)
            ax = axes[0, 1]
            table23_items = list(metrics.by_table23.items())
            table23_items.sort(key=lambda x: -x[1])
            top_items = table23_items[:8]
            codes = [c for c, _ in top_items]
            counts = [cnt for _, cnt in top_items]
            colors = plt.cm.Set3(np.linspace(0, 1, len(codes)))
            ax.pie(counts, labels=codes, autopct='%1.0f%%', colors=colors)
            ax.set_title('DRDO Table 23 - Anomaly Codes (VERBATIM Labels)\n(Heuristic mapping)')
            
            # 3. Status distribution
            ax = axes[1, 0]
            statuses = list(metrics.by_status.keys())
            status_counts = list(metrics.by_status.values())
            colors = ['#2ECC71' if s == 'Closed' else '#E74C3C' if s in ['Reported', 'Confirmed'] else '#F39C12' for s in statuses]
            bars = ax.barh(statuses, status_counts, color=colors)
            ax.set_xlabel('Count')
            ax.set_title('Anomalies by Status')
            for bar, count in zip(bars, status_counts):
                ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                       str(count), va='center')
            
            # 4. Open vs Closed
            ax = axes[1, 1]
            open_closed = ['Open', 'Closed']
            counts = [metrics.open_count, metrics.closed_count]
            colors = ['#E74C3C', '#2ECC71']
            bars = ax.bar(open_closed, counts, color=colors)
            ax.set_ylabel('Count')
            ax.set_title('Open vs Closed Anomalies')
            for bar, count in zip(bars, counts):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                       str(count), ha='center', va='bottom')
            
            plt.tight_layout()
            filename = f"{self.repository_path}/anomaly_dashboard_{self.project_id}.png"
            plt.savefig(filename, dpi=150, bbox_inches='tight')
            print(f"\n[PLOT] Dashboard saved: {filename}")
            plt.close()
            
        except Exception as e:
            print(f"[WARNING] Visualization failed: {e}")
    
    def export_to_csv(self, filename: str = None):
        """Export anomalies to CSV with DRDO Table 23/25 columns"""
        if not filename:
            filename = f"{self.repository_path}/anomaly_report_{self.project_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        rows = []
        for anomaly in self.anomalies.values():
            rows.append({
                'ID': anomaly.id,
                'Title': anomaly.title,
                'Description': anomaly.description,
                'Severity (Internal)': anomaly.severity.name,
                'DRDO Table 25 Code': anomaly.get_table25_code().name,
                'DRDO Table 25 Description': anomaly.get_table25_code().value,
                'DRDO Table 23 Code': anomaly.get_table23_code().name,
                'DRDO Table 23 Description': anomaly.get_table23_code().value,
                'Table 23 Mapping': 'Author-defined heuristic (not DRDO-specified)',
                'Type': anomaly.anomaly_type.value,
                'Status': anomaly.status.value,
                'Module': anomaly.module,
                'Detected By': anomaly.detected_by,
                'Detected Date': anomaly.detected_date,
                'Root Cause': anomaly.root_cause,
                'Impact Analysis': anomaly.impact_analysis,
                'Recommendation': anomaly.recommendation,
                'Assigned To': anomaly.assigned_to,
                'Tags': ', '.join(anomaly.tags)
            })
        
        df = pd.DataFrame(rows)
        df.to_csv(filename, index=False)
        print(f"\n[EXPORT] CSV saved: {filename}")
        return filename
    
    def export_to_json(self, filename: str = None):
        """Export anomalies to JSON with DRDO Table 23/25 fields"""
        if not filename:
            filename = f"{self.repository_path}/anomaly_report_{self.project_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        export_data = {
            'system_name': self.system_name,
            'project_id': self.project_id,
            'version': self.version,
            'export_date': datetime.now().isoformat(),
            'drdo_tables': {
                'table_23': 'Anomaly Report Codes (A1-A10) - VERBATIM',
                'table_25': 'Code Anomaly Classification Description (AC1-AC4) - VERBATIM'
            },
            'notes': {
                'table_23_mapping': 'AnomalyType→Table23Code mapping is author-defined heuristic (not DRDO-specified)',
                'table_23_default': 'No "Other" catch-all - defaults to A1 (author-defined)',
                'severity_internal': '5-tier scale is internal refinement, not DRDO-specified'
            },
            'metrics': {
                'total_anomalies': len(self.anomalies),
                'open_count': len(self.get_open_anomalies()),
                'by_table23': dict(Counter([a.get_table23_code().name for a in self.anomalies.values()])),
                'by_table25': dict(Counter([a.get_table25_code().name for a in self.anomalies.values()])),
                'by_severity': dict(Counter([a.severity.name for a in self.anomalies.values()])),
                'by_type': dict(Counter([a.anomaly_type.value for a in self.anomalies.values()]))
            },
            'anomalies': []
        }
        
        for anomaly in self.anomalies.values():
            export_data['anomalies'].append({
                'id': anomaly.id,
                'title': anomaly.title,
                'description': anomaly.description,
                'severity_internal': anomaly.severity.name,
                'drdo_table_23': {
                    'code': anomaly.get_table23_code().name,
                    'description': anomaly.get_table23_code().value,
                    'mapping_note': 'Author-defined heuristic, not DRDO-specified'
                },
                'drdo_table_25': {
                    'code': anomaly.get_table25_code().name,
                    'description': anomaly.get_table25_code().value
                },
                'type': anomaly.anomaly_type.value,
                'status': anomaly.status.value,
                'module': anomaly.module,
                'detected_by': anomaly.detected_by,
                'detected_date': anomaly.detected_date,
                'root_cause': anomaly.root_cause,
                'impact_analysis': anomaly.impact_analysis,
                'recommendation': anomaly.recommendation,
                'assigned_to': anomaly.assigned_to,
                'target_fix_date': anomaly.target_fix_date,
                'actual_fix_date': anomaly.actual_fix_date,
                'tags': anomaly.tags,
                'comments': anomaly.comments
            })
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2)
        
        print(f"\n[EXPORT] JSON saved: {filename}")
        return filename
    
    def export_to_html(self, filename: str = None):
        """Export anomalies to HTML report with DRDO Table 23/25"""
        if not filename:
            filename = f"{self.repository_path}/anomaly_report_{self.project_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
        
        metrics = self.calculate_metrics()
        
        html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Verification Anomaly Report - {self.system_name}</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }}
        .container {{ max-width: 1200px; margin: 0 auto; background: white; padding: 20px; border-radius: 10px; }}
        h1 {{ color: #333; border-bottom: 2px solid #4CAF50; padding-bottom: 10px; }}
        h2 {{ color: #555; margin-top: 30px; }}
        .summary {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 20px; border-radius: 10px; margin-bottom: 20px; display: flex; flex-wrap: wrap; justify-content: space-around; }}
        .metric {{ text-align: center; padding: 10px; }}
        .metric-value {{ font-size: 28px; font-weight: bold; }}
        .metric-label {{ font-size: 14px; opacity: 0.9; }}
        table {{ border-collapse: collapse; width: 100%; margin-top: 20px; font-size: 14px; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
        th {{ background-color: #4CAF50; color: white; }}
        .critical {{ background-color: #ffcccc; }}
        .high {{ background-color: #ffe6cc; }}
        .medium {{ background-color: #ffffcc; }}
        .low {{ background-color: #e6f3ff; }}
        .info {{ background-color: #f0f0f0; }}
        .drdo-note {{ background: #fff3cd; border-left: 4px solid #ffc107; padding: 10px; margin: 15px 0; }}
        .heuristic-note {{ background: #e8f4fd; border-left: 4px solid #2196F3; padding: 10px; margin: 15px 0; }}
        tr:hover {{ background-color: #f5f5f5; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>Verification Anomaly Report</h1>
        <p><strong>System:</strong> {self.system_name}</p>
        <p><strong>Project:</strong> {self.project_id}</p>
        <p><strong>Version:</strong> {self.version}</p>
        <p><strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        <p><strong>DRDO Reference:</strong> Appendix F (Tables 23 and 25)</p>
        
        <div class="drdo-note">
            <strong>📋 DRDO Tables (VERBATIM):</strong><br>
            <strong>Table 23:</strong> Anomaly Report Codes (A1-A10)<br>
            <strong>Table 25:</strong> Code Anomaly Classification Description (AC1-AC4)
        </div>
        
        <div class="heuristic-note">
            <strong>🔧 Author-Defined Mappings:</strong><br>
            <strong>Table 23 mapping:</strong> AnomalyType→Table23Code mapping is author-defined heuristic (NOT DRDO-specified).<br>
            <strong>Severity refinement:</strong> 5-tier scale is internal refinement layered on AC1-AC4.<br>
            <strong>Table 23 default:</strong> No "Other" catch-all - defaults to A1 (author-defined).
        </div>
        
        <div class="summary">
            <div class="metric">
                <div class="metric-value">{metrics.total_anomalies}</div>
                <div class="metric-label">Total Anomalies</div>
            </div>
            <div class="metric">
                <div class="metric-value">{metrics.open_count}</div>
                <div class="metric-label">Open</div>
            </div>
            <div class="metric">
                <div class="metric-value">{metrics.closed_count}</div>
                <div class="metric-label">Closed</div>
            </div>
            <div class="metric">
                <div class="metric-value">{metrics.critical_count}</div>
                <div class="metric-label">Critical</div>
            </div>
            <div class="metric">
                <div class="metric-value">{metrics.high_count}</div>
                <div class="metric-label">High</div>
            </div>
        </div>
        
        <h2>DRDO Table 25 - Severity Classification (VERBATIM)</h2>
        <table>
            <thead><tr><th>Code</th><th>Description</th><th>Count</th></tr></thead>
            <tbody>
"""
        
        for code, count in sorted(metrics.by_table25.items(), key=lambda x: -x[1]):
            desc = getattr(Table25Classification, code, Table25Classification.AC4).value
            html += f"""
                <tr>
                    <td><strong>{code}</strong></td>
                    <td>{desc}</td>
                    <td>{count}</td>
                </tr>
"""
        
        html += """
            </tbody>
        </table>
        
        <h2>DRDO Table 23 - Anomaly Codes (VERBATIM Labels)</h2>
        <p><em>AnomalyType→Table23Code mapping uses author-defined heuristic (not DRDO-specified).</em></p>
        <table>
            <thead><tr><th>Code</th><th>Description</th><th>Count</th></tr></thead>
            <tbody>
"""
        
        for code, count in sorted(metrics.by_table23.items(), key=lambda x: -x[1]):
            desc = getattr(Table23AnomalyCode, code, Table23AnomalyCode.A1).value
            html += f"""
                <tr>
                    <td><strong>{code}</strong></td>
                    <td>{desc}</td>
                    <td>{count}</td>
                </tr>
"""
        
        html += """
            </tbody>
        </table>
        
        <h2>Anomaly Details</h2>
        <table>
            <thead>
                <tr>
                    <th>ID</th><th>Title</th><th>Table 25</th><th>Table 23</th><th>Status</th><th>Module</th>
                </tr>
            </thead>
            <tbody>
"""
        
        severity_class = {
            'CRITICAL': 'critical',
            'HIGH': 'high',
            'MEDIUM': 'medium',
            'LOW': 'low',
            'INFO': 'info'
        }
        
        for anomaly in sorted(self.anomalies.values(), key=lambda x: -x.severity.value):
            html += f"""
            <tr class="{severity_class.get(anomaly.severity.name, '')}">
                <td>{anomaly.id}</td>
                <td>{anomaly.title}</td>
                <td><strong>{anomaly.get_table25_code().name}</strong></td>
                <td>{anomaly.get_table23_code().name}</td>
                <td>{anomaly.status.value}</td>
                <td>{anomaly.module}</td>
            </tr>
"""
        
        html += """
            </tbody>
        </table>
    </div>
</body>
</html>
"""
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(html)
        
        print(f"\n[EXPORT] HTML saved: {filename}")
        return filename
    
    def export_drdo_report(self, filename: str = None):
        """
        Export DRDO-compliant report with Tables 23 and 25 (VERBATIM)
        """
        if not filename:
            filename = f"{self.repository_path}/drdo_anomaly_report_{self.project_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("DRDO VERIFICATION ANOMALY REPORT\n")
            f.write(f"System: {self.system_name}\n")
            f.write(f"Project: {self.project_id}\n")
            f.write(f"Version: {self.version}\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 80 + "\n\n")
            
            f.write("REFERENCE: DRDO V&V Guidelines, Appendix F\n")
            f.write("  Table 23: Anomaly Report Codes (A1-A10) - VERBATIM\n")
            f.write("  Table 25: Code Anomaly Classification Description (AC1-AC4) - VERBATIM\n\n")
            
            f.write("TABLE 23 - ANOMALY REPORT CODES (VERBATIM):\n")
            for code in Table23AnomalyCode:
                f.write(f"  {code.name}: {code.value}\n")
            f.write("\n")
            f.write("  NOTE: AnomalyType→Table23Code mapping is author-defined heuristic (not DRDO-specified)\n\n")
            
            f.write("TABLE 25 - SEVERITY CLASSIFICATION (VERBATIM):\n")
            for code in [Table25Classification.AC1, Table25Classification.AC2, 
                         Table25Classification.AC3, Table25Classification.AC4]:
                f.write(f"  {code.name}: {code.value}\n")
            f.write("\n")
            
            metrics = self.calculate_metrics()
            
            f.write("OBSERVATIONS BY TABLE 23 (heuristic mapping):\n")
            for code, count in sorted(metrics.by_table23.items(), key=lambda x: -x[1]):
                desc = getattr(Table23AnomalyCode, code, Table23AnomalyCode.A1).value
                f.write(f"  {code}: {count} - {desc}\n")
            f.write("\n")
            
            f.write("OBSERVATIONS BY TABLE 25:\n")
            for code, count in sorted(metrics.by_table25.items(), key=lambda x: -x[1]):
                desc = getattr(Table25Classification, code, Table25Classification.AC4).value
                f.write(f"  {code}: {count} - {desc}\n")
            f.write("\n")
            
            f.write("DETAILED ANOMALIES:\n")
            for anomaly in self.anomalies.values():
                f.write(f"\n  [{anomaly.id}] {anomaly.title}\n")
                f.write(f"    Table 23: {anomaly.get_table23_code().name} - {anomaly.get_table23_code().value} (heuristic mapping)\n")
                f.write(f"    Table 25: {anomaly.get_table25_code().name} - {anomaly.get_table25_code().value}\n")
                f.write(f"    Status: {anomaly.status.value}\n")
                if anomaly.root_cause:
                    f.write(f"    Root Cause: {anomaly.root_cause}\n")
                if anomaly.recommendation:
                    f.write(f"    Recommendation: {anomaly.recommendation}\n")
        
        print(f"\n[EXPORT] DRDO Report saved: {filename}")
        return filename


# ============================================================================
# QUICK START EXAMPLES
# ============================================================================

def demo_anomaly_reporting():
    """Demonstrate anomaly reporting functionality"""
    print("\n" + "="*70)
    print("  DEMO: ANOMALY REPORTING")
    print("="*70)
    
    # Create reporter
    reporter = AnomalyReporter(
        system_name="Medical Diagnosis AI",
        project_id="MED-2024-001",
        version="2.1.0"
    )
    
    # Report anomalies
    anomaly1 = reporter.report_anomaly(
        title="Model accuracy below threshold",
        description="Model achieved only 82% accuracy on validation set, requirement is 90%",
        severity="HIGH",
        anomaly_type="PERFORMANCE",
        module="Model Inference",
        detected_by="V&V Team Lead",
        root_cause="Insufficient training data for rare classes",
        impact_analysis="Potential misdiagnosis for rare conditions",
        recommendation="Collect more data for minority classes or use data augmentation",
        assigned_to="ML Team",
        tags=["accuracy", "performance", "training"]
    )
    
    anomaly2 = reporter.report_anomaly(
        title="Missing input validation",
        description="API endpoint accepts malformed input without validation",
        severity="CRITICAL",
        anomaly_type="SECURITY",
        module="API Gateway",
        detected_by="Security Team",
        root_cause="Input validation not implemented",
        impact_analysis="Potential for injection attacks",
        recommendation="Implement input validation middleware",
        assigned_to="Backend Team",
        tags=["security", "api", "validation"]
    )
    
    anomaly3 = reporter.report_anomaly(
        title="Documentation outdated",
        description="API documentation doesn't match current implementation",
        severity="LOW",
        anomaly_type="DOCUMENTATION",
        module="Documentation",
        detected_by="Technical Writer",
        recommendation="Update API documentation",
        assigned_to="Documentation Team",
        tags=["documentation", "api"]
    )
    
    # Update status
    reporter.update_anomaly_status(anomaly2, "IN_PROGRESS", "Started input validation implementation")
    reporter.update_anomaly_status(anomaly3, "FIXED", "Documentation updated")
    
    # Add verification evidence
    reporter.add_verification_evidence(anomaly3, "Documentation review completed - all endpoints documented")
    
    # Generate report
    report = reporter.generate_report()
    
    return reporter


def medical_device_example():
    """Medical device anomaly reporting example"""
    print("\n" + "="*70)
    print("  MEDICAL DEVICE EXAMPLE")
    print("="*70)
    
    reporter = AnomalyReporter(
        system_name="Patient Monitor System",
        project_id="PMS-2024-001",
        version="1.0.0"
    )
    
    # Safety-critical anomaly
    reporter.report_anomaly(
        title="False negative detection for arrhythmia",
        description="Model fails to detect 5% of arrhythmia cases during validation",
        severity="CRITICAL",
        anomaly_type="SAFETY",
        module="Cardiac Detection",
        detected_by="Clinical Validation Team",
        root_cause="Training data imbalance",
        impact_analysis="Patient safety risk - missed critical events",
        recommendation="Retrain with balanced dataset, add clinical validation step",
        assigned_to="ML Engineering",
        tags=["safety", "clinical", "false-negative"]
    )
    
    # Performance anomaly
    reporter.report_anomaly(
        title="Inference latency exceeds requirements",
        description="P95 latency is 150ms, requirement is 100ms",
        severity="HIGH",
        anomaly_type="PERFORMANCE",
        module="Real-time Processing",
        detected_by="Performance Team",
        root_cause="Model size too large",
        recommendation="Optimize model or use GPU acceleration",
        assigned_to="ML Ops",
        tags=["performance", "latency"]
    )
    
    reporter.generate_report()
    
    return reporter


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("""
╔═══════════════════════════════════════════════════════════════════════╗
║              VERIFICATION ANOMALY REPORT MODULE                       ║
║              DRDO V&V COMPLIANT - Appendix F                         ║
║                                                                        ║
║  DRDO Tables Implemented (VERBATIM):                                 ║
║  ✓ Table 23: Anomaly Report Codes (A1-A10)                          ║
║  ✓ Table 25: Code Anomaly Classification (AC1-AC4)                  ║
║                                                                        ║
║  Author-Defined Mappings (NOT DRDO-specified):                       ║
║  ✓ 5-tier severity: Internal refinement                              ║
║  ✓ Table 23 mapping: AnomalyType→A1-A10 heuristic                   ║
║  ✓ Table 23 default: A1 for unmatched (no "Other" code)             ║
║                                                                        ║
║  Features:                                                            ║
║  ✓ Complete Anomaly Lifecycle Management                             ║
║  ✓ Severity Classification (Critical → Info)                         ║
║  ✓ Root Cause & Impact Analysis                                      ║
║  ✓ Status Tracking & Assignment                                      ║
║  ✓ Multi-format Export (CSV, JSON, HTML, TXT)                       ║
║  ✓ Visual Analytics Dashboard                                        ║
║  ✓ Metrics & Trending Analysis                                       ║
╚═══════════════════════════════════════════════════════════════════════╝
    """)
    
    # Run demos
    demo_anomaly_reporting()
    print("\n" + "-"*70 + "\n")
    medical_device_example()
    
    print("\n" + "="*70)
    print("  PRODUCTION USAGE GUIDE")
    print("="*70)
    print("""
    1. Report an anomaly:
       from anomaly_reporter import AnomalyReporter
       
       reporter = AnomalyReporter(
           system_name="Your System",
           project_id="PRJ-001",
           version="1.0.0"
       )
       
       anomaly_id = reporter.report_anomaly(
           title="Issue title",
           description="Detailed description",
           severity="HIGH",        # CRITICAL→AC1, HIGH→AC2, MEDIUM/LOW→AC3, INFO→AC4
           anomaly_type="IMPLEMENTATION",
           module="Module Name",
           root_cause="Root cause analysis",
           impact_analysis="Impact assessment",
           recommendation="Recommended fix",
           assigned_to="Assignee Name"
       )
    
    2. Track progress:
       reporter.update_anomaly_status(anomaly_id, "IN_PROGRESS")
       reporter.update_anomaly_status(anomaly_id, "FIXED", "Fix implemented")
       reporter.add_verification_evidence(anomaly_id, "Test evidence")
    
    3. Generate DRDO-compliant reports:
       report = reporter.generate_report()
       reporter.export_drdo_report()  # DRDO Appendix F format
       reporter.export_to_csv()       # Excel format
       reporter.export_to_json()      # API format
       reporter.export_to_html()      # Web report
    
    4. DRDO Table 23/25 Notes:
       - Table 23 labels (A1-A10): VERBATIM from DRDO
       - Table 25 labels (AC1-AC4): VERBATIM from DRDO
       - No "Other" catch-all in Table 23 - default A1 is author-defined
       - 5-tier severity is internal refinement, NOT DRDO-specified
       - AnomalyType→Table23Code mapping is author-defined heuristic
    """)
    
    print("\n[SUCCESS] Verification Anomaly Report Module ready for production use!")

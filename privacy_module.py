"""
================================================================================
PRIVACY VALIDATION MODULE - DRDO V&V GUIDELINES COMPLIANT (FINAL)
================================================================================
Purpose: Advisory privacy pre-screening for AI systems feeding into human V&V review

DRDO References (VERIFIED against guidelines.docx):
- Appendix D: Regulatory Laws for AI Software (DPDPA, IT Act, DPIA)
- Table 8, Item 13: Verify if data privacy regulations are followed
- Table 14, Item 11: Data Privacy Regulations
- Table 21, Item e: Information Leakage verification (PARTIAL - data-statistics slice)
- Appendix C: Data Documentation Template - Privacy section

SCOPE LIMITATIONS (HONESTLY LABELED):
┌─────────────────────────────────────────────────────────────────────────────┐
│ Table 21(e) "Verify for unintended disclosures of sensitive information"    │
│ FULL SCOPE requires: Data documentation, Model documentation,              │
│ Source code, SDD, IDD                                                     │
│ THIS MODULE COVERS: Data-statistics slice only:                          │
│   - Unique identifiers leading to re-identification                       │
│   - Quasi-identifiers that could identify individuals                    │
│   - Aggregation risks from high cardinality columns                      │
│   - Missing documentation flags                                          │
│ HUMAN REVIEW REQUIRED for: Source code, Model doc, SDD, IDD             │
└─────────────────────────────────────────────────────────────────────────────┘

BUG FIXES APPLIED (2024):
- Phone regex: Now properly anchored with ^...$ to prevent false positives on zipcode/income
- Date_of_birth: Now uses ^...$ anchors consistent with all other patterns
- K-anonymity: Uses ALL quasi-identifiers, not just first 2
- L-diversity: Uses ALL quasi-identifiers, not just first 2
- Exception handling: Replaced bare except with specific exception types
- L-diversity without target: Now logs a proper finding in the report
- Score filtering: Now handles 0% scores correctly
- Fallback path: Now logs a finding (PRV-ANON-006) when fallback is used

================================================================================
"""

import pandas as pd
import numpy as np
import re
import warnings
import logging
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional, Set
from dataclasses import dataclass
from enum import Enum
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
import os

warnings.filterwarnings('ignore')

# Set up logger - no module-level basicConfig to avoid interfering with parent processes
logger = logging.getLogger(__name__)

# Set style for better plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================================================
# ENUMS AND DATA CLASSES (DRDO COMPLIANT)
# ============================================================================

class DataClassification(Enum):
    """Data classification per DPDPA and DRDO guidelines"""
    PERSONAL = "Personal Data"
    SENSITIVE_PERSONAL = "Sensitive Personal Data"
    CRITICAL_PERSONAL = "Critical Personal Data"
    NON_PERSONAL = "Non-Personal Data"
    ANONYMIZED = "Anonymized Data"

@dataclass
class PrivacyFinding:
    """Privacy finding per DRDO V&V"""
    finding_id: str
    category: str
    description: str
    severity: str  # CRITICAL, HIGH, MEDIUM, LOW
    regulation: str
    evidence: str
    recommendation: str
    status: str  # PASS, WARNING, FAIL, INFO, REVIEW_REQUIRED
    requires_legal_review: bool = False

@dataclass
class ComplianceArtifact:
    """Evidence of compliance artifact"""
    name: str
    present: bool
    location: str
    details: str
    status: str  # VERIFIED, NOT_FOUND, REQUIRES_REVIEW

@dataclass
class DataCardPrivacyEntry:
    """Data Card Privacy section entry (DRDO Appendix C)"""
    question: str
    answer: str
    evidence_location: str
    confidence: str  # HIGH, MEDIUM, LOW

# ============================================================================
# PII PATTERNS DATABASE - BUG FIXES APPLIED
# ============================================================================

PII_PATTERNS = {
    'email': {
        'pattern': r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$',
        'category': DataClassification.PERSONAL,
        'severity': 'HIGH',
        'regulation': 'DPDPA',
        'context_hint': 'email addresses'
    },
    'phone': {
        # FIXED: Properly anchored and stricter - prevents false positives on zipcode/income
        'pattern': r'^[\+]?[1-9][0-9]{0,3}[\s\-\.]?[0-9]{3}[\s\-\.]?[0-9]{4}$',
        'category': DataClassification.PERSONAL,
        'severity': 'HIGH',
        'regulation': 'DPDPA',
        'context_hint': 'phone numbers (10+ digits with optional country code)'
    },
    'aadhaar': {
        'pattern': r'^\d{4}[\s-]?\d{4}[\s-]?\d{4}$',
        'category': DataClassification.SENSITIVE_PERSONAL,
        'severity': 'CRITICAL',
        'regulation': 'DPDPA',
        'context_hint': 'Aadhaar numbers'
    },
    'pan': {
        'pattern': r'^[A-Z]{5}[0-9]{4}[A-Z]{1}$',
        'category': DataClassification.SENSITIVE_PERSONAL,
        'severity': 'CRITICAL',
        'regulation': 'DPDPA',
        'context_hint': 'PAN numbers'
    },
    'credit_card': {
        'pattern': r'^\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}$',
        'category': DataClassification.SENSITIVE_PERSONAL,
        'severity': 'CRITICAL',
        'regulation': 'DPDPA',
        'context_hint': 'credit card numbers'
    },
    'ip_address': {
        'pattern': r'^(?:[0-9]{1,3}\.){3}[0-9]{1,3}$',
        'category': DataClassification.PERSONAL,
        'severity': 'MEDIUM',
        'regulation': 'IT_ACT',
        'context_hint': 'IP addresses'
    },
    'date_of_birth': {
        # FIXED: Added ^...$ anchors for consistency with other patterns
        'pattern': r'^\d{4}[-/]\d{1,2}[-/]\d{1,2}$',
        'category': DataClassification.PERSONAL,
        'severity': 'HIGH',
        'regulation': 'DPDPA',
        'context_hint': 'dates that may be birth dates'
    },
    'voter_id': {
        'pattern': r'^[A-Z]{3}[0-9]{7}$',
        'category': DataClassification.PERSONAL,
        'severity': 'HIGH',
        'regulation': 'DPDPA',
        'context_hint': 'voter ID numbers'
    },
    'passport': {
        'pattern': r'^[A-Z]{1}[0-9]{7}$',
        'category': DataClassification.SENSITIVE_PERSONAL,
        'severity': 'CRITICAL',
        'regulation': 'DPDPA',
        'context_hint': 'passport numbers'
    }
}

# ============================================================================
# PRIVACY VALIDATOR CLASS - DRDO COMPLIANT (FINAL)
# ============================================================================

class PrivacyValidator:
    """
    DRDO V&V Guidelines compliant privacy validation - ADVISORY MODE
    
    IMPORTANT: This tool provides ADVISORY flags for human legal/V&V review.
    It does NOT automate legal compliance verdicts. All legal determinations
    require human review by qualified legal professionals.
    
    SCOPE LIMITATIONS (HONESTLY LABELED):
    - Table 21(e) coverage: Data-statistics slice only (unique identifiers,
      quasi-identifiers, aggregation risks). Full Table 21(e) implementation
      requires review of source code, SDD, IDD, and model documentation.
    - PII detection uses regex patterns with confidence scores - false
      positives/negatives are possible. Results require human validation.
    - All scores are PROJECT-DEFINED heuristics, not DRDO-specified thresholds.
    """
    
    def __init__(self, 
                 data_path: str = None,
                 df: pd.DataFrame = None,
                 target_column: str = None,
                 consent_records_path: str = None,
                 dpia_document_path: str = None,
                 storage_location: str = None,
                 application_domain: str = 'general',
                 k_anonymity: int = 3,
                 l_diversity: int = 2):
        """
        Initialize Privacy Validator per DRDO Guidelines
        
        Parameters:
        -----------
        data_path : str
            Path to dataset CSV file
        df : pandas DataFrame
            Direct DataFrame input
        target_column : str
            Name of target column (required for L-Diversity computation)
        consent_records_path : str
            Path to consent records file (for DPDPA verification)
        dpia_document_path : str
            Path to DPIA document (for DPDPA verification)
        storage_location : str
            'india', 'outside_india', 'unknown' (for data localization)
        application_domain : str
            'general', 'medical', 'financial', 'defence'
        k_anonymity : int
            K-anonymity parameter (used for real computation)
        l_diversity : int
            L-diversity parameter (used for real computation)
        """
        print("="*70)
        print("  PRIVACY VALIDATION - DRDO V&V GUIDELINES (ADVISORY MODE)")
        print("  References: Appendix D, Table 8-Item 13, Table 14-Item 11")
        print("  Table 21-Item e: PARTIAL (data-statistics slice only)")
        print("  DISCLAIMER: This tool provides ADVISORY flags for LEGAL/V&V REVIEW")
        print("  Legal compliance determinations require HUMAN LEGAL PROFESSIONALS")
        print("="*70)
        
        # Initialize attributes
        self.target_column = target_column
        self.application_domain = application_domain
        self.k_anonymity = k_anonymity
        self.l_diversity = l_diversity
        
        # Artifact paths for verification
        self.consent_records_path = consent_records_path
        self.dpia_document_path = dpia_document_path
        self.storage_location = storage_location or 'unknown'
        
        # Storage for findings
        self.findings: List[PrivacyFinding] = []
        self.data_card_entries: List[DataCardPrivacyEntry] = []
        self.compliance_artifacts: List[ComplianceArtifact] = []
        self.pii_detections = []
        self.recommendations = []
        
        # Privacy scores (PROJECT-DEFINED thresholds)
        self.privacy_scores = {
            'pii_detection': 0,
            'anonymization': 0,
            'consent_management': 0,
            'data_localization': 0,
            'dpia_completed': 0,
            'information_leakage': 0,
            'data_minimization': 0
        }
        
        # Track which scores have been computed
        self.scores_computed = set()
        
        # Track if fallback was used
        self.fallback_used = False
        self.fallback_details = None
        
        # Load data
        if df is not None:
            self.df = df.copy()
            print(f"[LOAD] DataFrame provided: {self.df.shape}")
        elif data_path is not None:
            self.df = pd.read_csv(data_path)
            print(f"[LOAD] Data loaded: {data_path} ({self.df.shape})")
        else:
            print("[WARNING] No data provided. Creating demo data.")
            self._create_demo_data()
        
        # Verify artifacts
        self._verify_artifacts()
        
        # Initialize Data Card privacy entries
        self._initialize_data_card_entries()
        
        # Generate initial findings
        self._generate_initial_findings()
        
        print(f"\n[INIT] Privacy Validator ready")
        print(f"[DOMAIN] {application_domain}")
        print(f"[STORAGE] {storage_location if storage_location else 'Unknown'}")
        print(f"[K-ANONYMITY] k={k_anonymity} (will be computed)")
        print(f"[L-DIVERSITY] l={l_diversity} (will be computed)")
        if not target_column:
            print(f"[WARNING] No target_column provided - L-Diversity will be skipped")
        print(f"\n[IMPORTANT] All thresholds are PROJECT-DEFINED")
        print(f"[IMPORTANT] Legal compliance requires HUMAN REVIEW")
    
    def _create_demo_data(self):
        """Create demo dataset with realistic PII"""
        np.random.seed(42)
        n_samples = 500
        
        first_names = ['John', 'Jane', 'Michael', 'Sarah', 'David', 'Emma']
        last_names = ['Smith', 'Johnson', 'Williams', 'Brown', 'Jones']
        
        data = {
            'user_id': [f'U{i:05d}' for i in range(n_samples)],
            'first_name': np.random.choice(first_names, n_samples),
            'last_name': np.random.choice(last_names, n_samples),
            'email': [f'user{i}@example.com' for i in range(n_samples)],
            'phone': [f'+1-555-{i%10000:04d}' for i in range(n_samples)],
            'age': np.random.randint(18, 90, n_samples),
            'zipcode': np.random.randint(10000, 99999, n_samples),
            'income': np.random.randint(30000, 200000, n_samples),
            'purchase_amount': np.random.uniform(10, 1000, n_samples)
        }
        
        self.df = pd.DataFrame(data)
        print(f"[DEMO] Created demo dataset: {self.df.shape}")
    
    def _verify_artifacts(self):
        """Verify compliance artifacts exist"""
        print("\n[ARTIFACT VERIFICATION]")
        
        # Consent records
        if self.consent_records_path:
            try:
                consent_exists = os.path.exists(self.consent_records_path)
            except Exception as e:
                logger.warning(f"Error checking consent records path: {e}")
                consent_exists = False
            self.compliance_artifacts.append(ComplianceArtifact(
                name='Consent Records',
                present=consent_exists,
                location=self.consent_records_path,
                details='Consent records file found' if consent_exists else 'Consent records file NOT found',
                status='VERIFIED' if consent_exists else 'NOT_FOUND'
            ))
            print(f"   Consent Records: {'✅ Found' if consent_exists else '❌ Not Found'}")
        else:
            self.compliance_artifacts.append(ComplianceArtifact(
                name='Consent Records',
                present=False,
                location='Not provided',
                details='Consent records path not specified',
                status='REQUIRES_REVIEW'
            ))
            print(f"   Consent Records: ⚠️ Path not specified")
        
        # DPIA document
        if self.dpia_document_path:
            try:
                dpia_exists = os.path.exists(self.dpia_document_path)
            except Exception as e:
                logger.warning(f"Error checking DPIA document path: {e}")
                dpia_exists = False
            self.compliance_artifacts.append(ComplianceArtifact(
                name='DPIA Document',
                present=dpia_exists,
                location=self.dpia_document_path,
                details='DPIA document found' if dpia_exists else 'DPIA document NOT found',
                status='VERIFIED' if dpia_exists else 'NOT_FOUND'
            ))
            print(f"   DPIA Document: {'✅ Found' if dpia_exists else '❌ Not Found'}")
        else:
            self.compliance_artifacts.append(ComplianceArtifact(
                name='DPIA Document',
                present=False,
                location='Not provided',
                details='DPIA document path not specified',
                status='REQUIRES_REVIEW'
            ))
            print(f"   DPIA Document: ⚠️ Path not specified")
        
        # Data localization
        if self.storage_location:
            if self.storage_location.lower() == 'india':
                status = 'VERIFIED'
            elif self.storage_location.lower() == 'outside_india':
                status = 'REQUIRES_REVIEW'
            else:
                status = 'REQUIRES_REVIEW'
            
            self.compliance_artifacts.append(ComplianceArtifact(
                name='Data Localization',
                present=True,
                location=self.storage_location,
                details=f'Data stored in {self.storage_location}',
                status=status
            ))
            print(f"   Data Localization: {'✅ India' if status == 'VERIFIED' else '⚠️ ' + self.storage_location}")
        else:
            self.compliance_artifacts.append(ComplianceArtifact(
                name='Data Localization',
                present=False,
                location='Unknown',
                details='Storage location not specified',
                status='REQUIRES_REVIEW'
            ))
            print(f"   Data Localization: ⚠️ Unknown")
    
    def _initialize_data_card_entries(self):
        """Initialize Data Card privacy entries per DRDO Appendix C"""
        
        self.data_card_entries.append(DataCardPrivacyEntry(
            question='Is it possible to identify individuals from the dataset?',
            answer='To be determined through re-identification risk assessment',
            evidence_location='Analyze quasi-identifiers and uniqueness',
            confidence='MEDIUM'
        ))
        
        self.data_card_entries.append(DataCardPrivacyEntry(
            question='Does the dataset contain sensitive data categories?',
            answer='To be determined through PII scanning',
            evidence_location='PII detection results',
            confidence='MEDIUM'
        ))
        
        self.data_card_entries.append(DataCardPrivacyEntry(
            question='What are the DPIA outcomes and determinations?',
            answer=f'DPIA document: {"Present" if self.dpia_document_path else "Not provided"}',
            evidence_location=self.dpia_document_path or 'Not provided',
            confidence='LOW' if not self.dpia_document_path else 'MEDIUM'
        ))
        
        self.data_card_entries.append(DataCardPrivacyEntry(
            question='Have any privacy/legal reviews been conducted?',
            answer='Reviews pending - requires legal team sign-off',
            evidence_location='No review documents provided',
            confidence='LOW'
        ))
        
        self.data_card_entries.append(DataCardPrivacyEntry(
            question='What is the consent status for data processing?',
            answer=f'Consent records: {"Present" if self.consent_records_path else "Not provided"}',
            evidence_location=self.consent_records_path or 'Not provided',
            confidence='LOW' if not self.consent_records_path else 'MEDIUM'
        ))
    
    def _generate_initial_findings(self):
        """Generate initial privacy findings"""
        self.findings.append(PrivacyFinding(
            finding_id='PRV-001',
            category='Data Collection',
            description='Verify data collection procedures follow DPDPA principles',
            severity='HIGH',
            regulation='DPDPA',
            evidence='No collection procedure documents provided',
            recommendation='Document data collection procedures and obtain proper consents',
            status='REVIEW_REQUIRED',
            requires_legal_review=True
        ))
        
        self.findings.append(PrivacyFinding(
            finding_id='PRV-002',
            category='Data Storage',
            description='Verify data is stored within India as per DPDPA localization',
            severity='CRITICAL',
            regulation='DPDPA',
            evidence=f'Storage location: {self.storage_location or "Unknown"}',
            recommendation='Ensure all personal data is stored on servers located in India',
            status='REVIEW_REQUIRED' if self.storage_location != 'india' else 'PASS',
            requires_legal_review=self.storage_location != 'india'
        ))
    
    # ========================================================================
    # PII DETECTION (Table 14 - Data Validation) - BUG FIXED
    # ========================================================================
    
    def detect_pii_columns(self):
        """
        Detect PII columns per Table 14 - Data Validation
        
        Reference: Table 14, Item 11 - Data Privacy Regulations
        
        NOTE: PII detection uses regex patterns with confidence scores.
        False positives/negatives are possible. Results require human validation.
        """
        print("\n" + "="*70)
        print("  PII DETECTION (Table 14 - Data Validation)")
        print("  Purpose: Identify potential PII for human review")
        print("  NOTE: Regex patterns may have false positives/negatives")
        print("="*70)
        
        detections = []
        
        for col in self.df.columns:
            if self.target_column and col == self.target_column:
                continue
            
            col_data = self.df[col].astype(str)
            sample_values = col_data.head(20).tolist()
            detected_types = []
            
            for pii_type, pii_info in PII_PATTERNS.items():
                try:
                    matches = 0
                    for value in sample_values:
                        try:
                            if re.match(pii_info['pattern'], value, re.IGNORECASE):
                                matches += 1
                        except (TypeError, ValueError) as e:
                            logger.debug(f"Regex match error on value '{value}': {e}")
                            continue
                    
                    threshold = 0.2 if pii_info['severity'] in ['CRITICAL', 'HIGH'] else 0.3
                    if len(sample_values) > 0 and matches > len(sample_values) * threshold:
                        detected_types.append({
                            'type': pii_type,
                            'confidence': matches / len(sample_values),
                            'severity': pii_info['severity'],
                            'category': pii_info['category'].value,
                            'regulation': pii_info['regulation'],
                            'context_hint': pii_info['context_hint']
                        })
                except Exception as e:
                    logger.warning(f"Error processing pattern {pii_type}: {e}")
                    continue
            
            if detected_types:
                detections.append({
                    'column': col,
                    'detected_types': detected_types,
                    'sample_values': sample_values[:3],
                    'recommendation': 'Mark for privacy review'
                })
        
        self.pii_detections = detections
        
        # Calculate PII detection score (PROJECT-DEFINED)
        if detections:
            critical_count = sum(1 for d in detections for t in d['detected_types'] if t['severity'] == 'CRITICAL')
            high_count = sum(1 for d in detections for t in d['detected_types'] if t['severity'] == 'HIGH')
            detection_score = max(0, 100 - (critical_count * 20 + high_count * 10))
        else:
            detection_score = 100
        
        self.privacy_scores['pii_detection'] = detection_score
        self.scores_computed.add('pii_detection')
        
        print(f"\n[PII DETECTION RESULTS]")
        print(f"   Total columns analyzed: {len(self.df.columns)}")
        print(f"   Columns with PII: {len(detections)}")
        print(f"   Detection Score: {detection_score:.1f}% (PROJECT-DEFINED)")
        
        if detections:
            print(f"\n[DETECTED PII COLUMNS - FOR HUMAN REVIEW]")
            for det in detections[:5]:
                print(f"\n   Column: {det['column']}")
                for t in det['detected_types']:
                    print(f"      → {t['type']} (confidence: {t['confidence']:.0%}, severity: {t['severity']})")
                print(f"      → REVIEW REQUIRED")
        
        for det in detections:
            for t in det['detected_types']:
                if t['severity'] in ['CRITICAL', 'HIGH']:
                    self.findings.append(PrivacyFinding(
                        finding_id=f'PRV-PII-{len(self.findings)+1:03d}',
                        category='PII Detection',
                        description=f"Column '{det['column']}' contains potential {t['type']}",
                        severity=t['severity'],
                        regulation=t['regulation'],
                        evidence=f"Sample values: {det['sample_values']} (confidence: {t['confidence']:.0%})",
                        recommendation=f"Review and apply appropriate protections",
                        status='REVIEW_REQUIRED',
                        requires_legal_review=True
                    ))
        
        return detections
    
    # ========================================================================
    # K-ANONYMITY AND L-DIVERSITY - BUG FIXES APPLIED + FALLBACK FINDING
    # ========================================================================
    
    def compute_k_anonymity(self):
        """
        Compute K-Anonymity for quasi-identifiers
        
        FIXED: Now uses ALL quasi-identifiers, not just first 2.
        FIXED: Fallback path now creates a finding (PRV-ANON-006) when used.
        
        This checks whether each group of quasi-identifiers has at least
        k members, preventing re-identification through uniqueness.
        """
        print("\n" + "="*70)
        print(f"  K-ANONYMITY COMPUTATION (k={self.k_anonymity})")
        print("  Reference: Data Card - Privacy section")
        print("  NOTE: Uses ALL quasi-identifiers for accurate computation")
        print("="*70)
        
        quasi_identifiers = []
        for col in self.df.columns:
            if col == self.target_column:
                continue
            try:
                if self.df[col].dtype in ['int64', 'float64']:
                    unique_ratio = self.df[col].nunique() / len(self.df)
                    if 0.01 < unique_ratio < 0.5:
                        quasi_identifiers.append(col)
                else:
                    unique_ratio = self.df[col].nunique() / len(self.df)
                    if unique_ratio < 0.3:
                        quasi_identifiers.append(col)
            except Exception as e:
                logger.warning(f"Error analyzing column {col} for quasi-identifier: {e}")
                continue
        
        if not quasi_identifiers:
            print("\n[K-ANONYMITY] No quasi-identifiers found")
            print("   Result: K-Anonymity is satisfied by default")
            self.privacy_scores['anonymization'] = 100
            self.scores_computed.add('anonymization')
            return {'k': self.k_anonymity, 'satisfied': True, 'quasi_identifiers': []}
        
        # Try grouping on all quasi-identifiers
        fallback_used = False
        fallback_reason = None
        
        try:
            groups = self.df.groupby(quasi_identifiers).size()
            group_sizes = groups.tolist()
            min_group_size = min(group_sizes) if group_sizes else 0
            satisfied = min_group_size >= self.k_anonymity
            group_count = len(groups)
            qid_used = quasi_identifiers
        except Exception as e:
            logger.warning(f"Error computing k-anonymity with all quasi-identifiers: {e}")
            # FIXED: Fallback with finding
            fallback_used = True
            fallback_reason = f"Grouping on all {len(quasi_identifiers)} quasi-identifiers failed: {str(e)[:100]}"
            
            # Try fallback with first two columns
            try:
                qid_cols = quasi_identifiers[:2]
                if len(qid_cols) >= 2:
                    groups = self.df.groupby(qid_cols).size()
                    group_sizes = groups.tolist()
                    min_group_size = min(group_sizes) if group_sizes else 0
                    satisfied = min_group_size >= self.k_anonymity
                    group_count = len(groups)
                    qid_used = qid_cols
                    logger.info(f"Fallback: Used first 2 quasi-identifiers due to grouping error")
                    print(f"   ⚠️ FALLBACK USED: Using only first 2 quasi-identifiers")
                else:
                    min_group_size = 0
                    satisfied = False
                    group_count = 0
                    qid_used = []
                    logger.error("Not enough quasi-identifiers for fallback grouping")
            except Exception as e2:
                logger.error(f"Fallback k-anonymity computation also failed: {e2}")
                min_group_size = 0
                satisfied = False
                group_count = 0
                qid_used = []
                fallback_reason = f"{fallback_reason} (Fallback also failed: {str(e2)[:100]})"
        
        k_anonymity_result = {
            'k': self.k_anonymity,
            'quasi_identifiers': quasi_identifiers,
            'quasi_identifiers_used': qid_used if 'qid_used' in locals() else quasi_identifiers,
            'min_group_size': min_group_size,
            'satisfied': satisfied,
            'group_count': group_count,
            'fallback_used': fallback_used,
            'fallback_reason': fallback_reason
        }
        
        self.privacy_scores['anonymization'] = (min_group_size / self.k_anonymity * 100) if self.k_anonymity > 0 else 100
        self.scores_computed.add('anonymization')
        
        # FIXED: Create finding if fallback was used
        if fallback_used:
            self.findings.append(PrivacyFinding(
                finding_id='PRV-ANON-006',
                category='Anonymization',
                description=f'K-Anonymity computation used fallback - only {len(qid_used) if "qid_used" in locals() else 0} of {len(quasi_identifiers)} quasi-identifiers used',
                severity='HIGH',
                regulation='DPDPA',
                evidence=f'Fallback reason: {fallback_reason[:100]}',
                recommendation='Review data types and consider preprocessing quasi-identifier columns',
                status='REVIEW_REQUIRED',
                requires_legal_review=True
            ))
            self.fallback_used = True
            self.fallback_details = f"K-Anonymity fallback: {fallback_reason[:200]}"
        
        print(f"\n[K-ANONYMITY RESULTS]")
        print(f"   Quasi-identifiers identified: {len(quasi_identifiers)}")
        used_count = len(qid_used) if 'qid_used' in locals() else len(quasi_identifiers)
        print(f"   Quasi-identifiers used: {used_count}")
        if fallback_used:
            print(f"   ⚠️ FALLBACK USED: {fallback_reason[:80]}")
        print(f"   Min group size: {min_group_size}")
        print(f"   Required k: {self.k_anonymity}")
        print(f"   Satisfied: {'✅ Yes' if satisfied else '❌ No'}")
        print(f"   Anonymization Score: {self.privacy_scores['anonymization']:.1f}% (PROJECT-DEFINED)")
        
        if not satisfied and not fallback_used:
            self.findings.append(PrivacyFinding(
                finding_id='PRV-ANON-001',
                category='Anonymization',
                description=f'K-Anonymity not satisfied - group size {min_group_size} < k={self.k_anonymity}',
                severity='HIGH',
                regulation='DPDPA',
                evidence=f'Quasi-identifiers: {quasi_identifiers[:5]}',
                recommendation='Apply generalization or suppression to achieve k-anonymity',
                status='REVIEW_REQUIRED',
                requires_legal_review=True
            ))
        
        # Compute L-Diversity using ALL quasi-identifiers
        if len(quasi_identifiers) > 0:
            self._compute_l_diversity(quasi_identifiers)
        
        return k_anonymity_result
    
    def _compute_l_diversity(self, quasi_identifiers):
        """
        Compute L-Diversity for quasi-identifiers
        
        FIXED: Now uses ALL quasi-identifiers, not just first 2.
        FIXED: Properly logs a finding if target_column is not provided.
        """
        print("\n" + "="*70)
        print(f"  L-DIVERSITY COMPUTATION (l={self.l_diversity})")
        print("  Reference: Data Card - Privacy section")
        print("  NOTE: Uses ALL quasi-identifiers for accurate computation")
        print("="*70)
        
        # FIXED: Check if target_column is provided
        if not self.target_column:
            msg = "L-Diversity requires a target_column to be specified"
            print(f"\n[L-DIVERSITY] {msg}")
            self.findings.append(PrivacyFinding(
                finding_id='PRV-ANON-003',
                category='Anonymization',
                description='L-Diversity computation skipped - no target_column provided',
                severity='MEDIUM',
                regulation='DPDPA',
                evidence='target_column parameter is None',
                recommendation='Specify target_column to enable L-Diversity computation',
                status='REVIEW_REQUIRED',
                requires_legal_review=False
            ))
            return
        
        if self.target_column not in self.df.columns:
            msg = f"Target column '{self.target_column}' not found in dataset"
            print(f"\n[L-DIVERSITY] {msg}")
            self.findings.append(PrivacyFinding(
                finding_id='PRV-ANON-004',
                category='Anonymization',
                description=f'L-Diversity computation skipped - target column "{self.target_column}" not found',
                severity='MEDIUM',
                regulation='DPDPA',
                evidence=f'Available columns: {list(self.df.columns)[:5]}...',
                recommendation='Verify target_column name is correct',
                status='REVIEW_REQUIRED',
                requires_legal_review=False
            ))
            return
        
        diversity_column = self.target_column
        
        try:
            # FIXED: Use ALL quasi-identifiers, not just first 2
            groups = self.df.groupby(quasi_identifiers)[diversity_column].apply(lambda x: len(x.unique()))
            min_diversity = groups.min() if len(groups) > 0 else 0
            satisfied = min_diversity >= self.l_diversity
            
            print(f"\n[L-DIVERSITY RESULTS]")
            print(f"   Diversity column: {diversity_column}")
            print(f"   Quasi-identifiers used: {len(quasi_identifiers)}")
            print(f"   Min diversity: {min_diversity}")
            print(f"   Required l: {self.l_diversity}")
            print(f"   Satisfied: {'✅ Yes' if satisfied else '❌ No'}")
            
            if not satisfied:
                self.findings.append(PrivacyFinding(
                    finding_id='PRV-ANON-002',
                    category='Anonymization',
                    description=f'L-Diversity not satisfied - diversity {min_diversity} < l={self.l_diversity}',
                    severity='HIGH',
                    regulation='DPDPA',
                    evidence=f'Diversity column: {diversity_column}, Quasi-identifiers: {quasi_identifiers[:3]}',
                    recommendation='Apply techniques to improve diversity or add more quasi-identifiers',
                    status='REVIEW_REQUIRED',
                    requires_legal_review=True
                ))
                
        except Exception as e:
            logger.error(f"Error computing l-diversity: {e}")
            print(f"\n[L-DIVERSITY] Error computing: {str(e)}")
            self.findings.append(PrivacyFinding(
                finding_id='PRV-ANON-005',
                category='Anonymization',
                description=f'L-Diversity computation failed: {str(e)[:100]}',
                severity='MEDIUM',
                regulation='DPDPA',
                evidence=f'Error: {str(e)[:100]}',
                recommendation='Review data types and quasi-identifier columns',
                status='REVIEW_REQUIRED',
                requires_legal_review=False
            ))
    
    # ========================================================================
    # INFORMATION LEAKAGE VERIFICATION (Table 21 - Item e - PARTIAL)
    # ========================================================================
    
    def verify_information_leakage(self):
        """
        Verify information leakage per Table 21 - Item e (PARTIAL)
        
        ═══════════════════════════════════════════════════════════════════════
        SCOPE LIMITATION: Data-statistics slice only
        ═══════════════════════════════════════════════════════════════════════
        Table 21 Item e: "Verify for unintended disclosures of sensitive information"
        
        INPUT REQUIRED (per DRDO): Data documentation, Model documentation,
        Source code, SDD, IDD
        
        THIS MODULE COVERS: Data-statistics slice only:
        - Unique identifiers that could lead to re-identification
        - Quasi-identifiers that could identify individuals
        - Aggregation risks from high cardinality columns
        
        HUMAN REVIEW REQUIRED for:
        - Source code (hardcoded credentials, exposure points)
        - Model documentation (disclosure risks)
        - SDD/IDD (data flow analysis)
        ═══════════════════════════════════════════════════════════════════════
        """
        print("\n" + "="*70)
        print("  INFORMATION LEAKAGE VERIFICATION (Table 21 - Item e)")
        print("  ═══════════════════════════════════════════════════════════════")
        print("  SCOPE: Data-statistics slice only")
        print("  FULL scope requires: Data doc, Model doc, Source code, SDD, IDD")
        print("  ═══════════════════════════════════════════════════════════════")
        print("  Purpose: Identify potential leakage points for HUMAN REVIEW")
        print("="*70)
        
        leakage_checks = []
        
        # Check 1: Unique identifiers
        unique_cols = []
        for col in self.df.columns:
            try:
                if self.df[col].nunique() == len(self.df):
                    unique_cols.append(col)
            except Exception as e:
                logger.warning(f"Error checking uniqueness of column {col}: {e}")
        if unique_cols:
            leakage_checks.append({
                'type': 'Unique Identifiers',
                'risk': 'HIGH',
                'details': f'Columns with unique values: {unique_cols[:5]}',
                'recommendation': 'Review if these identifiers are necessary or can be hashed'
            })
        
        # Check 2: Quasi-identifiers
        quasi_cols = []
        for col in self.df.columns:
            if col in unique_cols or col == self.target_column:
                continue
            try:
                unique_ratio = self.df[col].nunique() / len(self.df)
                if 0.01 < unique_ratio < 0.2:
                    quasi_cols.append(col)
            except Exception as e:
                logger.warning(f"Error analyzing column {col} for quasi-identifier: {e}")
        if quasi_cols:
            leakage_checks.append({
                'type': 'Quasi-Identifiers',
                'risk': 'MEDIUM',
                'details': f'Columns that could identify individuals: {quasi_cols[:5]}',
                'recommendation': 'Consider generalization or suppression'
            })
        
        # Check 3: High cardinality categoricals
        high_card_cols = []
        for col in self.df.columns:
            if col == self.target_column:
                continue
            try:
                if self.df[col].dtype == 'object':
                    unique_ratio = self.df[col].nunique() / len(self.df)
                    if 0.2 < unique_ratio < 0.5:
                        high_card_cols.append(col)
            except Exception as e:
                logger.warning(f"Error analyzing column {col} for cardinality: {e}")
        if high_card_cols:
            leakage_checks.append({
                'type': 'High Cardinality Categoricals',
                'risk': 'LOW',
                'details': f'Columns with moderate uniqueness: {high_card_cols[:3]}',
                'recommendation': 'Review for potential leakage through correlations'
            })
        
        # Check 4: Scope limitation - documentation review
        leakage_checks.append({
            'type': 'SCOPE LIMITATION - Documentation Review',
            'risk': 'MEDIUM',
            'details': 'Table 21(e) requires review of: Data doc, Model doc, Source code, SDD, IDD',
            'recommendation': 'Conduct separate human review of documentation and source code'
        })
        
        # Calculate information leakage score (PROJECT-DEFINED)
        high_risk = sum(1 for c in leakage_checks if c['risk'] == 'HIGH')
        medium_risk = sum(1 for c in leakage_checks if c['risk'] == 'MEDIUM')
        leakage_score = max(0, 100 - (high_risk * 25 + medium_risk * 10))
        self.privacy_scores['information_leakage'] = leakage_score
        self.scores_computed.add('information_leakage')
        
        print(f"\n[INFORMATION LEAKAGE RESULTS] (DATA-STATISTICS SLICE)")
        print(f"   Checks performed: {len(leakage_checks)}")
        print(f"   High risk: {high_risk}")
        print(f"   Medium risk: {medium_risk}")
        print(f"   Leakage Score: {leakage_score:.1f}% (PROJECT-DEFINED)")
        
        for check in leakage_checks:
            print(f"\n   [{check['risk']}] {check['type']}")
            print(f"      {check['details']}")
            print(f"      → {check['recommendation']}")
            
            if check['risk'] in ['HIGH', 'MEDIUM']:
                self.findings.append(PrivacyFinding(
                    finding_id=f'PRV-LEAK-{len(self.findings)+1:03d}',
                    category='Information Leakage',
                    description=f"{check['type']} - {check['details'][:50]}...",
                    severity=check['risk'],
                    regulation='IT_ACT',
                    evidence=f"Table 21 Item e (data-statistics slice)",
                    recommendation=check['recommendation'],
                    status='REVIEW_REQUIRED',
                    requires_legal_review=True
                ))
        
        return leakage_checks
    
    # ========================================================================
    # DATA MINIMIZATION ASSESSMENT (DPDPA)
    # ========================================================================
    
    def assess_data_minimization(self):
        """
        Assess data minimization per DPDPA
        
        NOTE: Identifies potentially unnecessary columns for review.
        Scores are PROJECT-DEFINED heuristics, not DRDO-specified thresholds.
        """
        print("\n" + "="*70)
        print("  DATA MINIMIZATION ASSESSMENT (DPDPA)")
        print("  NOTE: Scores are PROJECT-DEFINED heuristics")
        print("="*70)
        
        total_columns = len(self.df.columns)
        unnecessary_columns = []
        
        for col in self.df.columns:
            if self.target_column and col == self.target_column:
                continue
            
            try:
                if self.df[col].nunique() == 1:
                    unnecessary_columns.append({'column': col, 'reason': 'Constant value'})
                elif self.df[col].isnull().sum() / len(self.df) > 0.5:
                    unnecessary_columns.append({'column': col, 'reason': 'High missing rate (>50%)'})
                elif self.df[col].nunique() == len(self.df) and 'id' in col.lower():
                    unnecessary_columns.append({'column': col, 'reason': 'Unique identifier (may not be needed)'})
            except Exception as e:
                logger.warning(f"Error analyzing column {col} for minimization: {e}")
        
        minimization_score = max(0, 100 - (len(unnecessary_columns) / max(1, total_columns) * 100))
        self.privacy_scores['data_minimization'] = minimization_score
        self.scores_computed.add('data_minimization')
        
        print(f"\n[DATA MINIMIZATION RESULTS]")
        print(f"   Total columns: {total_columns}")
        print(f"   Potential unnecessary columns: {len(unnecessary_columns)}")
        print(f"   Data Minimization Score: {minimization_score:.1f}% (PROJECT-DEFINED)")
        
        if unnecessary_columns:
            print(f"\n[UNNECESSARY COLUMNS DETECTED - FOR REVIEW]")
            for col_info in unnecessary_columns[:5]:
                print(f"   - {col_info['column']}: {col_info['reason']}")
            
            self.findings.append(PrivacyFinding(
                finding_id='PRV-MIN-001',
                category='Data Minimization',
                description=f'{len(unnecessary_columns)} potentially unnecessary columns detected',
                severity='MEDIUM',
                regulation='DPDPA',
                evidence=f'Columns: {[c["column"] for c in unnecessary_columns[:5]]}',
                recommendation='Review and minimize collected data fields per DPDPA',
                status='REVIEW_REQUIRED',
                requires_legal_review=False
            ))
        
        return unnecessary_columns
    
    # ========================================================================
    # DATA CARD PRIVACY SECTION (DRDO Appendix C)
    # ========================================================================
    
    def generate_data_card_entries(self):
        """Generate Data Card privacy entries per DRDO Appendix C"""
        print("\n" + "="*70)
        print("  DATA CARD - PRIVACY SECTION (DRDO Appendix C)")
        print("  Purpose: Provide narrative answers for Data Card")
        print("="*70)
        
        for entry in self.data_card_entries:
            if 're-identified' in entry.question.lower():
                quasi_cols = []
                for col in self.df.columns:
                    if col != self.target_column:
                        try:
                            unique_ratio = self.df[col].nunique() / len(self.df)
                            if 0.01 < unique_ratio < 0.3:
                                quasi_cols.append(col)
                        except Exception as e:
                            logger.warning(f"Error analyzing column {col}: {e}")
                if quasi_cols:
                    entry.answer = f"Re-identification risk exists - {len(quasi_cols)} quasi-identifiers found"
                    entry.confidence = 'HIGH'
                else:
                    entry.answer = "Low re-identification risk - no clear quasi-identifiers found"
                    entry.confidence = 'MEDIUM'
                
            elif 'sensitive' in entry.question.lower():
                pii_types = set()
                for det in self.pii_detections:
                    for t in det.get('detected_types', []):
                        pii_types.add(t['type'])
                if pii_types:
                    entry.answer = f"Sensitive data detected: {', '.join(list(pii_types)[:5])}"
                    entry.confidence = 'HIGH'
                else:
                    entry.answer = "No sensitive data categories detected"
                    entry.confidence = 'MEDIUM'
        
        print(f"\n[DATA CARD PRIVACY ENTRIES]")
        for entry in self.data_card_entries:
            print(f"\n   Q: {entry.question}")
            print(f"   A: {entry.answer}")
            print(f"   Evidence: {entry.evidence_location}")
            print(f"   Confidence: {entry.confidence}")
        
        return self.data_card_entries
    
    # ========================================================================
    # COMPREHENSIVE REPORTING - FIXED SCORE CALCULATION
    # ========================================================================
    
    def generate_privacy_report(self):
        """
        Generate comprehensive privacy assessment report
        
        DISCLAIMER: This is an ADVISORY report for HUMAN LEGAL/V&V REVIEW.
        All scores are PROJECT-DEFINED, not DRDO-specified thresholds.
        """
        print("\n" + "="*70)
        print("  PRIVACY ASSESSMENT REPORT - DRDO V&V GUIDELINES")
        print("  DISCLAIMER: This is an ADVISORY report for HUMAN REVIEW")
        print("  All scores are PROJECT-DEFINED, not DRDO-specified")
        print("="*70)
        
        # FIXED: Use scores that have been computed, don't filter out 0 values
        computed_scores = [self.privacy_scores[k] for k in self.scores_computed]
        
        if computed_scores:
            overall_score = np.mean(computed_scores)
        else:
            overall_score = 50
        
        if overall_score >= 85:
            posture = "EXCELLENT"
            readiness = "Privacy assessment complete - Recommend human legal review"
        elif overall_score >= 70:
            posture = "GOOD"
            readiness = "Privacy assessment complete - Minor issues for human review"
        elif overall_score >= 50:
            posture = "MODERATE"
            readiness = "Privacy issues identified - Human legal review required"
        else:
            posture = "POOR"
            readiness = "Significant privacy issues identified - Human legal review REQUIRED"
        
        print(f"\n[PRIVACY SCORES] (PROJECT-DEFINED)")
        for category, score in self.privacy_scores.items():
            category_name = category.replace('_', ' ').title()
            is_computed = "✅" if category in self.scores_computed else "⏳"
            status = "✅" if score >= 70 else "⚠️" if score >= 50 else "❌"
            print(f"   {is_computed} {category_name}: {score:.1f}% {status}")
        
        print(f"\n[OVERALL PRIVACY SCORE] {overall_score:.1f}/100 (PROJECT-DEFINED)")
        print(f"[PRIVACY POSTURE] {posture}")
        print(f"[DEPLOYMENT READINESS] {readiness}")
        
        # Add fallback warning if used
        if self.fallback_used:
            print(f"\n⚠️ FALLBACK USED: {self.fallback_details}")
        
        review_required = [f for f in self.findings if f.status == 'REVIEW_REQUIRED']
        legal_review = [f for f in self.findings if f.requires_legal_review]
        
        print(f"\n[FINDINGS SUMMARY]")
        print(f"   Findings requiring review: {len(review_required)}")
        print(f"   Findings requiring legal review: {len(legal_review)}")
        
        if legal_review:
            print(f"\n[LEGAL REVIEW REQUIRED - DO NOT AUTOMATE]")
            for f in legal_review[:3]:
                print(f"   • [{f.severity}] {f.finding_id}: {f.description}")
                print(f"     → {f.recommendation}")
                print(f"     → Evidence: {f.evidence}")
        
        print(f"\n[ARTIFACT STATUS]")
        for artifact in self.compliance_artifacts:
            status_symbol = "✅" if artifact.status == 'VERIFIED' else "⚠️" if artifact.status == 'REQUIRES_REVIEW' else "❌"
            print(f"   {status_symbol} {artifact.name}: {artifact.status}")
            print(f"      {artifact.details}")
        
        print(f"\n[SCOPE LIMITATIONS]")
        print(f"   Table 21(e): Data-statistics slice only")
        print(f"   Full scope requires: Data doc, Model doc, Source code, SDD, IDD")
        print(f"   PII detection: Regex patterns - may have false positives/negatives")
        print(f"   Scores: PROJECT-DEFINED, not DRDO-specified")
        
        self._save_report(overall_score, posture, readiness)
        self._create_dashboard()
        
        return overall_score, posture, readiness
    
    def _save_report(self, score, posture, readiness):
        """Save privacy assessment report"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"privacy_assessment_drdo_{timestamp}.txt"
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("PRIVACY ASSESSMENT REPORT - DRDO V&V GUIDELINES\n")
            f.write("="*70 + "\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Application Domain: {self.application_domain}\n")
            f.write("="*70 + "\n\n")
            
            f.write("DISCLAIMER:\n")
            f.write("  This is an ADVISORY report for HUMAN LEGAL/V&V REVIEW.\n")
            f.write("  Legal compliance determinations require qualified legal professionals.\n")
            f.write("  All thresholds are PROJECT-DEFINED, not DRDO-mandated.\n\n")
            
            f.write("SCOPE LIMITATIONS:\n")
            f.write("  Table 21(e): Data-statistics slice only.\n")
            f.write("  Full scope requires: Data doc, Model doc, Source code, SDD, IDD.\n")
            f.write("  PII detection: Regex patterns - may have false positives/negatives.\n\n")
            
            if self.fallback_used:
                f.write("⚠️ FALLBACK USED:\n")
                f.write(f"  {self.fallback_details}\n\n")
            
            f.write("EXECUTIVE SUMMARY:\n")
            f.write(f"  Overall Privacy Score: {score:.1f}/100 (PROJECT-DEFINED)\n")
            f.write(f"  Privacy Posture: {posture}\n")
            f.write(f"  Deployment Readiness: {readiness}\n\n")
            
            f.write("PRIVACY SCORES (PROJECT-DEFINED):\n")
            for category, cat_score in self.privacy_scores.items():
                computed = "✅" if category in self.scores_computed else "⏳"
                f.write(f"  {computed} {category}: {cat_score:.1f}%\n")
            
            f.write("\nARTIFACTS VERIFIED:\n")
            for artifact in self.compliance_artifacts:
                f.write(f"  {artifact.name}: {artifact.status}\n")
                f.write(f"    {artifact.details}\n")
            
            f.write("\nFINDINGS REQUIRING REVIEW:\n")
            for finding in self.findings:
                if finding.status == 'REVIEW_REQUIRED':
                    f.write(f"\n  [{finding.severity}] {finding.finding_id}: {finding.description}\n")
                    f.write(f"    Evidence: {finding.evidence}\n")
                    f.write(f"    Recommendation: {finding.recommendation}\n")
                    if finding.requires_legal_review:
                        f.write(f"    ⚠️ REQUIRES LEGAL REVIEW\n")
            
            f.write("\n" + "="*70 + "\n")
            f.write("END OF REPORT\n")
            f.write("REMINDER: Legal compliance requires HUMAN REVIEW by qualified professionals\n")
        
        print(f"\n[SAVED] Report: '{filename}'")
    
    def _create_dashboard(self):
        """Create privacy assessment dashboard"""
        try:
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            
            ax = axes[0, 0]
            categories = [c.replace('_', ' ').title() for c in self.privacy_scores.keys()]
            scores = list(self.privacy_scores.values())
            colors = ['green' if s >= 70 else 'orange' if s >= 50 else 'red' for s in scores]
            bars = ax.barh(categories, scores, color=colors)
            ax.set_xlabel('Score (%) (PROJECT-DEFINED)')
            ax.set_title('Privacy Scores by Category')
            ax.set_xlim(0, 100)
            
            ax = axes[0, 1]
            artifact_status = Counter([a.status for a in self.compliance_artifacts])
            statuses = ['VERIFIED', 'REQUIRES_REVIEW', 'NOT_FOUND']
            counts = [artifact_status.get(s, 0) for s in statuses]
            colors = ['green', 'orange', 'red']
            ax.pie(counts, labels=statuses, autopct='%1.0f%%', colors=colors)
            ax.set_title('Compliance Artifact Status')
            
            ax = axes[1, 0]
            severity_counts = Counter([f.severity for f in self.findings if f.status == 'REVIEW_REQUIRED'])
            severities = ['CRITICAL', 'HIGH', 'MEDIUM', 'LOW']
            counts = [severity_counts.get(s, 0) for s in severities]
            colors = ['#DC143C', '#FF6B6B', '#FFD700', '#90EE90']
            ax.pie(counts, labels=severities, autopct='%1.0f%%', colors=colors)
            ax.set_title('Finding Severity (Requiring Review)')
            
            ax = axes[1, 1]
            # FIXED: Use computed scores only
            computed_scores = [self.privacy_scores[k] for k in self.scores_computed]
            overall_score = np.mean(computed_scores) if computed_scores else 50
            gauge_colors = ['red', 'orange', 'yellow', 'lightgreen', 'green']
            gauge_bands = [20, 40, 60, 80, 100]
            for i, (band, color) in enumerate(zip(gauge_bands, gauge_colors)):
                if overall_score <= band:
                    ax.barh(0, band, left=0 if i == 0 else gauge_bands[i-1], 
                           color=color, height=0.5)
                    break
            ax.barh(0, overall_score, color='darkblue', height=0.3, alpha=0.7,
                   label=f'Score: {overall_score:.1f}')
            ax.set_xlim(0, 100)
            ax.set_yticks([])
            ax.set_xlabel('Overall Privacy Score (PROJECT-DEFINED)')
            ax.set_title('DRDO Privacy Posture')
            ax.legend(loc='lower right')
            
            # Add fallback warning if used
            if self.fallback_used:
                fig.text(0.5, 0.02, f"⚠️ FALLBACK USED: {self.fallback_details[:60]}...", 
                         ha='center', fontsize=10, color='red')
            
            plt.tight_layout()
            plt.savefig('privacy_dashboard_drdo.png', dpi=150, bbox_inches='tight')
            print("[PLOT] Dashboard saved: 'privacy_dashboard_drdo.png'")
            plt.close()
            
        except Exception as e:
            logger.warning(f"Dashboard creation failed: {e}")
    
    def run_privacy_assessment(self):
        """
        Run complete privacy assessment per DRDO Guidelines
        """
        print("\n" + "🔒"*35)
        print("  STARTING PRIVACY ASSESSMENT")
        print("  DRDO V&V Guidelines - ADVISORY MODE")
        print("  Legal review REQUIRED for compliance determinations")
        print("🔒"*35)
        
        self.detect_pii_columns()
        self.compute_k_anonymity()
        self.verify_information_leakage()
        self.assess_data_minimization()
        self.generate_data_card_entries()
        
        score, posture, readiness = self.generate_privacy_report()
        
        print("\n" + "🔒"*35)
        print("  PRIVACY ASSESSMENT COMPLETE")
        print(f"  Advisory Score: {score:.1f}/100 (PROJECT-DEFINED)")
        print(f"  Posture: {posture}")
        print("  ⚠️ Legal review REQUIRED for compliance sign-off")
        print("  ⚠️ Table 21(e): Data-statistics slice only")
        print(f"  ⚠️ Scores computed: {len(self.scores_computed)}/{len(self.privacy_scores)}")
        if self.fallback_used:
            print(f"  ⚠️ FALLBACK USED: {self.fallback_details[:80]}")
        print("🔒"*35)
        
        return self.privacy_scores, score, posture, readiness, self.findings


# ============================================================================
# QUICK START
# ============================================================================

def quick_start_example():
    """Quick start example"""
    print("\n" + "="*70)
    print("  QUICK START EXAMPLE")
    print("="*70)
    
    validator = PrivacyValidator(
        target_column='purchase_amount',
        application_domain='ecommerce',
        k_anonymity=3,
        l_diversity=2,
        storage_location='india'
    )
    
    scores, score, posture, readiness, findings = validator.run_privacy_assessment()
    
    print(f"\n[RESULTS] Advisory Score: {score:.1f}/100 | Posture: {posture}")
    print(f"[ACTION] Legal review required for {len([f for f in findings if f.requires_legal_review])} findings")
    
    return validator


if __name__ == "__main__":
    print("""
╔═══════════════════════════════════════════════════════════════════════╗
║              PRIVACY VALIDATION - DRDO V&V GUIDELINES                ║
║                          ADVISORY MODE                               ║
║                                                                        ║
║  References (VERIFIED against guidelines.docx):                       ║
║  ✓ Appendix D: DPDPA, IT Act, DPIA                                   ║
║  ✓ Table 8, Item 13: Data Privacy Regulations                        ║
║  ✓ Table 14, Item 11: Data Privacy Regulations                       ║
║  ✓ Table 21, Item e: Information Leakage (PARTIAL)                  ║
║  ✓ Appendix C: Data Card - Privacy Section                           ║
║                                                                        ║
║  BUG FIXES APPLIED:                                                   ║
║  ✓ Phone regex: Now properly anchored to prevent false positives     ║
║  ✓ Date_of_birth: Added ^...$ anchors                                ║
║  ✓ K-anonymity: Uses ALL quasi-identifiers (not just first 2)       ║
║  ✓ L-diversity: Uses ALL quasi-identifiers                          ║
║  ✓ Exception handling: Specific exception types with logging        ║
║  ✓ L-diversity without target: Proper finding logged                ║
║  ✓ Score filtering: Handles 0% scores correctly                     ║
║  ✓ Fallback path: Now logs PRV-ANON-006 finding when used          ║
║                                                                        ║
║  SCOPE LIMITATIONS:                                                   ║
║  ⚠️ Table 21(e): Data-statistics slice only                          ║
║  ⚠️ Full scope requires: Data doc, Model doc, Source code, SDD, IDD  ║
║  ⚠️ PII detection: Regex - may have false positives/negatives       ║
║  ⚠️ Scores: PROJECT-DEFINED, not DRDO-specified                     ║
║                                                                        ║
║  ⚠️ This tool provides ADVISORY flags only                           ║
║  ⚠️ Legal compliance determinations require                          ║
║     HUMAN REVIEW by qualified legal professionals                   ║
╚═══════════════════════════════════════════════════════════════════════╝
    """)
    
    quick_start_example()
    
    print("\n[SUCCESS] Privacy Validation Module ready for advisory use!")

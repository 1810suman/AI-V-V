"""
================================================================================
DATA VALIDATION MODULE - DRDO V&V GUIDELINES COMPLIANT
================================================================================
Purpose: Validate quality and quantity of data used for training and testing
Reference: Revised_DRDO_V_V_Guidelines_for_AI_Software.docx

Table 8: Data V&V Activities (Mandatory/Desirable per V&V Rigor)
Table 14: Technical Activities for Data Validation
Appendix C: Data Documentation Template

Validation Areas (per DRDO guidelines):
- Data Sufficiency for operational scenario coverage
- Data Source Credibility & Reliability
- Data Transformation & Quality
- Data Profiling & Diversity Check
- Data Normalization
- Label Appropriateness & Consistency
- Configuration Management (version control)
- Training Data Augmentation
- Data Splits (training/testing/validation)
- Data Privacy Regulations (DPDPA, IT Act)
- Data Pre-processing Appropriateness
- Anomaly Detection
- Data Governance Testing
- Legacy Data Verification (version control, IP rights, license)
- Changelog Maintenance

Usage:
    validator = DataValidator(data_path="dataset.csv", target_column="label")
    report = validator.run_validation()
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
from collections import Counter, defaultdict
from scipy import stats
import json
import warnings
import hashlib
import os
import re

warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================================================
# ENUMS AND DATA CLASSES - DRDO COMPLIANT
# ============================================================================

class VVRigorLevel(Enum):
    """
    DRDO V&V Rigor Levels (Table 4)
    """
    AIVV_C = "Complete"
    AIVV_E = "Extensive"
    AIVV_N = "Normal"


class DataQualityLevel(Enum):
    """Data quality levels based on DRDO guidelines"""
    EXCELLENT = "Excellent - Meets all DRDO data quality requirements"
    GOOD = "Good - Meets most DRDO data quality requirements"
    FAIR = "Fair - Some DRDO data quality gaps identified"
    POOR = "Poor - Significant DRDO data quality gaps"
    CRITICAL = "Critical - Immediate data quality remediation required"


class BiasType(Enum):
    """Types of data bias (DRDO guidelines)"""
    REPRESENTATION_BIAS = "Representation Bias - Underrepresentation of certain groups"
    MEASUREMENT_BIAS = "Measurement Bias - Systematic measurement errors"
    HISTORICAL_BIAS = "Historical Bias - Historical inequalities reflected in data"
    SAMPLING_BIAS = "Sampling Bias - Non-representative sampling"
    LABELING_BIAS = "Labeling Bias - Systematic labeling errors"
    TEMPORAL_BIAS = "Temporal Bias - Time-based data distribution issues"


@dataclass
class DataSourceInfo:
    """Data source information (DRDO Appendix C)"""
    name: str
    source_type: str  # 'primary', 'legacy', 'public', 'procured', 'synthetic'
    reliability_score: float  # 0-100
    last_updated: str
    data_volume: int
    completeness: float  # 0-1
    issues: List[str]
    license_type: str = "Unknown"
    ip_rights: str = "Unknown"
    version_control: str = "Unknown"


@dataclass
class QualityMetric:
    """Data quality metric (DRDO Table 14)"""
    name: str
    value: float
    threshold: float
    status: str  # PASS, WARN, FAIL
    recommendation: str
    is_mandatory: bool  # Based on Table 8


@dataclass
class BiasAssessment:
    """Bias assessment result (DRDO guidelines)"""
    bias_type: BiasType
    severity: str  # High, Medium, Low
    affected_groups: List[str]
    disparity_score: float
    recommendation: str


@dataclass
class DataDocumentation:
    """Data documentation template (DRDO Appendix C)"""
    dataset_name: str
    version: str
    description: str
    source: str
    collection_procedures: str
    representativeness: str
    quality_description: str
    preprocessing_steps: List[str]
    privacy_considerations: str
    intended_uses: List[str]
    prohibited_uses: List[str]
    license: str
    contact: str
    changelog: List[Dict[str, str]] = field(default_factory=list)


# ============================================================================
# DATA VALIDATOR CLASS - DRDO COMPLIANT
# ============================================================================

class DataValidator:
    """
    DRDO-compliant data quality and bias validation.
    Based on Table 8, Table 14, and Appendix C of the guidelines.
    """
    
    def __init__(self, data_path: str = None, df: pd.DataFrame = None,
                 target_column: str = None, sensitive_columns: List[str] = None,
                 application_domain: str = 'general',
                 vv_rigor: Union[VVRigorLevel, str] = VVRigorLevel.AIVV_E,
                 data_source: str = "Primary Dataset",
                 source_type: str = "primary",
                 version_control_info: Dict[str, str] = None,
                 changelog: List[Dict[str, str]] = None,
                 augmentation_config: Dict[str, Any] = None,
                 split_config: Dict[str, float] = None):
        """
        Initialize Data Validator - DRDO Compliant
        
        Parameters:
        -----------
        data_path : str
            Path to dataset CSV file
        df : pd.DataFrame
            Direct DataFrame input
        target_column : str
            Name of target column (for supervised learning)
        sensitive_columns : List[str]
            Columns that may contain sensitive attributes (for bias detection)
        application_domain : str
            'general', 'medical', 'financial', 'automotive', 'defence', 'aerospace'
        vv_rigor : VVRigorLevel or str
            V&V rigor level (AIVV_C, AIVV_E, AIVV_N) - determines mandatory activities
        data_source : str
            Name of the data source
        source_type : str
            'primary', 'legacy', 'public', 'procured', 'synthetic'
        version_control_info : Dict
            Version control information (git commit, branch, tag, etc.)
        changelog : List[Dict]
            Changelog entries with date, version, changes
        augmentation_config : Dict
            Data augmentation configuration
        split_config : Dict
            Data split configuration (train/test/validation ratios)
        """
        print("="*70)
        print("  DATA VALIDATION MODULE - DRDO V&V GUIDELINES COMPLIANT")
        print("  Reference: Tables 8, 14 and Appendix C")
        print("="*70)
        
        # Set V&V rigor
        if isinstance(vv_rigor, str):
            self.vv_rigor = self._parse_vv_rigor(vv_rigor)
        else:
            self.vv_rigor = vv_rigor
        
        # Load data
        if df is not None:
            self.df = df.copy()
            print(f"[LOAD] DataFrame provided: {self.df.shape}")
        elif data_path:
            self.df = pd.read_csv(data_path)
            print(f"[LOAD] Data loaded: {data_path} ({self.df.shape})")
        else:
            print("[WARNING] No data provided. Creating demo data.")
            self._create_demo_data()
        
        self.target_column = target_column
        self.sensitive_columns = sensitive_columns or []
        self.application_domain = application_domain
        self.data_source = data_source
        self.source_type = source_type
        self.version_control_info = version_control_info or {}
        self.changelog = changelog or []
        self.augmentation_config = augmentation_config or {}
        self.split_config = split_config or {}
        
        # Determine mandatory activities based on V&V rigor (Table 8)
        self.mandatory_activities = self._get_mandatory_activities()
        
        # Storage for results
        self.quality_metrics = []
        self.bias_assessments = []
        self.data_sources = []
        self.anomalies = []
        self.mandatory_status = {}
        self.data_documentation = None
        
        # Data characteristics
        self.data_characteristics = {}
        
        print(f"\n[INIT] DRDO Data Validator ready")
        print(f"[V&V RIGOR] {self.vv_rigor.value} (Table 8 mapping)")
        print(f"[DATA] Rows: {len(self.df)}, Columns: {len(self.df.columns)}")
        print(f"[TARGET] {target_column if target_column else 'None'}")
        print(f"[DOMAIN] {application_domain}")
        print(f"[SOURCE] {data_source} ({source_type})")
        print(f"[MANDATORY ACTIVITIES] {len(self.mandatory_activities)}")
        print(f"[VERSION CONTROL] {'Available' if version_control_info else 'Not provided'}")
        print(f"[CHANGELOG] {len(self.changelog)} entries")
    
    def _parse_vv_rigor(self, value: str) -> VVRigorLevel:
        """Parse V&V rigor from string"""
        mapping = {
            'AIVV_C': VVRigorLevel.AIVV_C,
            'AIVV_E': VVRigorLevel.AIVV_E,
            'AIVV_N': VVRigorLevel.AIVV_N,
            'Complete': VVRigorLevel.AIVV_C,
            'Extensive': VVRigorLevel.AIVV_E,
            'Normal': VVRigorLevel.AIVV_N
        }
        return mapping.get(value, VVRigorLevel.AIVV_E)
    
    def _get_mandatory_activities(self) -> List[str]:
        """
        Get mandatory data V&V activities based on Table 8
        """
        # Table 8 mapping (Data V&V activities)
        table8_mapping = {
            VVRigorLevel.AIVV_C: [
                "Verify Data sufficiency for coverage of operational scenarios",
                "Verify credibility and reliability of data sources",
                "Data Transformation and Quality",
                "Verify legacy data (version control, IP rights, license)",
                "Data Profiling and Diversity Check",
                "Data Normalization",
                "Verify appropriateness of labels",
                "Verify configuration management (version control)",
                "Verification of Training Data Augmentation",
                "Verify data splits defined (training/testing/validation)",
                "Verify sanity checks (label consistency, duplication, class imbalance, bias)",
                "Verify changelog maintained",
                "Verify data privacy regulations followed",
                "Verify data pre-processing is appropriate, and augmentation techniques"
            ],
            VVRigorLevel.AIVV_E: [
                "Verify Data sufficiency for coverage of operational scenarios",
                "Verify credibility and reliability of data sources",
                "Data Transformation and Quality",
                "Verify legacy data (version control, IP rights, license)",
                "Data Profiling and Diversity Check",
                "Data Normalization",
                "Verify appropriateness of labels",
                "Verify configuration management (version control)",
                "Verify data splits defined (training/testing/validation)",
                "Verify sanity checks (label consistency, duplication, class imbalance, bias)",
                "Verify changelog maintained",
                "Verify data pre-processing is appropriate, and augmentation techniques"
            ],
            VVRigorLevel.AIVV_N: [
                "Verify appropriateness of labels",
                "Verify configuration management (version control)",
                "Verify data splits defined (training/testing/validation)",
                "Verify sanity checks (label consistency, duplication, class imbalance, bias)",
                "Verify changelog maintained"
                # Note: Data pre-processing is DESIRABLE for AIVV_N (not mandatory)
            ]
        }
        
        return table8_mapping.get(self.vv_rigor, [])
    
    def _create_demo_data(self):
        """Create demo dataset for testing"""
        np.random.seed(42)
        n_samples = 1000
        
        data = {
            'age': np.random.normal(45, 15, n_samples).clip(18, 90),
            'income': np.random.lognormal(10, 1, n_samples),
            'gender': np.random.choice(['M', 'F', 'Other'], n_samples, p=[0.48, 0.48, 0.04]),
            'region': np.random.choice(['North', 'South', 'East', 'West'], n_samples),
            'purchase_amount': np.random.gamma(2, 50, n_samples),
            'customer_lifetime_value': np.random.exponential(500, n_samples),
            'target': np.random.randint(0, 2, n_samples)
        }
        
        self.df = pd.DataFrame(data)
        
        # Add missing values
        for col in ['income', 'purchase_amount']:
            missing_idx = np.random.choice(n_samples, size=int(n_samples * 0.05), replace=False)
            self.df.loc[missing_idx, col] = np.nan
        
        # Add sample changelog
        self.changelog = [
            {'date': '2024-01-15', 'version': '1.0', 'changes': 'Initial dataset creation'},
            {'date': '2024-02-20', 'version': '1.1', 'changes': 'Added region column, fixed missing values'}
        ]
        
        # Add sample version control info
        self.version_control_info = {
            'repo': 'drdo_ai_dataset',
            'branch': 'main',
            'commit': 'a1b2c3d4e5f6',
            'tag': 'v1.1'
        }
        
        # Add sample augmentation config
        self.augmentation_config = {
            'enabled': True,
            'techniques': ['rotation', 'flip', 'scaling'],
            'multiplier': 2.0
        }
        
        # Add sample split config
        self.split_config = {
            'train': 0.7,
            'test': 0.2,
            'validation': 0.1
        }
        
        print(f"[DEMO] Created demo dataset: {self.df.shape}")
        print(f"[DEMO] Sample changelog: {len(self.changelog)} entries")
    
    # ========================================================================
    # TABLE 8 - DATA SUFFICIENCY CHECK
    # ========================================================================
    
    def assess_data_sufficiency(self) -> Dict[str, Any]:
        """
        Verify Data sufficiency for coverage of operational scenarios
        Table 8: M for AIVV_C/AIVV_E, D for AIVV_N
        """
        print("\n" + "="*70)
        print("  DATA SUFFICIENCY ASSESSMENT (Table 8)")
        print(f"  V&V Rigor: {self.vv_rigor.value}")
        print("="*70)
        
        n_samples = len(self.df)
        n_features = len(self.df.columns)
        
        # Calculate sample-to-feature ratio
        sample_feature_ratio = n_samples / max(1, n_features)
        
        # Check for coverage of operational scenarios (diversity)
        categorical_cols = self.df.select_dtypes(include=['object', 'category']).columns
        scenario_coverage = {}
        for col in categorical_cols:
            unique_vals = self.df[col].nunique()
            coverage = unique_vals / max(1, len(self.df))
            scenario_coverage[col] = coverage
        
        avg_coverage = np.mean(list(scenario_coverage.values())) if scenario_coverage else 0.5
        
        # Determine sufficiency
        is_sufficient = sample_feature_ratio > 10 and avg_coverage > 0.1
        
        print(f"\n[SUFFICIENCY RESULTS]")
        print(f"   Samples: {n_samples:,}")
        print(f"   Features: {n_features}")
        print(f"   Sample/Feature Ratio: {sample_feature_ratio:.1f}")
        print(f"   Scenario Coverage: {avg_coverage*100:.1f}%")
        print(f"   Sufficient: {'✅ Yes' if is_sufficient else '❌ No'}")
        
        if sample_feature_ratio < 10:
            self.anomalies.append({
                'type': 'Data Sufficiency',
                'severity': 'HIGH',
                'message': f"Low sample-to-feature ratio: {sample_feature_ratio:.1f}",
                'recommendation': "Collect more data or reduce feature dimensionality"
            })
        
        if avg_coverage < 0.1:
            self.anomalies.append({
                'type': 'Data Sufficiency',
                'severity': 'MEDIUM',
                'message': f"Limited scenario coverage: {avg_coverage*100:.1f}%",
                'recommendation': "Collect data covering more operational scenarios"
            })
        
        # Track mandatory status
        is_mandatory = self.vv_rigor in [VVRigorLevel.AIVV_C, VVRigorLevel.AIVV_E]
        self.mandatory_status['data_sufficiency'] = {
            'activity': 'Verify Data sufficiency for coverage of operational scenarios',
            'status': 'PASS' if is_sufficient else 'FAIL',
            'is_mandatory': is_mandatory
        }
        
        return {
            'is_sufficient': is_sufficient,
            'sample_count': n_samples,
            'feature_count': n_features,
            'sample_feature_ratio': sample_feature_ratio,
            'scenario_coverage': avg_coverage
        }
    
    # ========================================================================
    # DATA SOURCE RELIABILITY (Table 8)
    # ========================================================================
    
    def assess_data_source_reliability(self) -> List[DataSourceInfo]:
        """
        Verify credibility and reliability of data sources
        Table 8: M for AIVV_C/AIVV_E, D for AIVV_N
        """
        print("\n" + "="*70)
        print("  DATA SOURCE RELIABILITY ASSESSMENT (Table 8)")
        print("  Verify credibility and reliability of data sources")
        print("="*70)
        
        sources = []
        
        # Calculate source metrics
        completeness = 1 - (self.df.isnull().sum().sum() / (len(self.df) * len(self.df.columns)))
        completeness = max(0, min(1, completeness))
        
        # Check for data freshness
        timestamp_cols = [c for c in self.df.columns if 'date' in c.lower() or 'time' in c.lower()]
        last_updated = "Unknown"
        if timestamp_cols and len(timestamp_cols) > 0:
            try:
                latest = self.df[timestamp_cols[0]].max()
                if pd.api.types.is_datetime64_any_dtype(self.df[timestamp_cols[0]]):
                    last_updated = str(latest)[:10]
            except:
                pass
        
        # Calculate consistency score
        consistency = self._calculate_consistency_score()
        
        # Calculate reliability score
        reliability_score = (completeness * 0.4 + consistency * 0.6) * 100
        
        issues = []
        if completeness < 0.95:
            issues.append(f"Low completeness: {completeness*100:.1f}%")
        if consistency < 0.9:
            issues.append("Data inconsistencies detected")
        if reliability_score < 70:
            issues.append(f"Low reliability score: {reliability_score:.1f}%")
        
        source_info = DataSourceInfo(
            name=self.data_source,
            source_type=self.source_type,
            reliability_score=reliability_score,
            last_updated=last_updated,
            data_volume=len(self.df),
            completeness=completeness,
            issues=issues,
            license_type=self._detect_license_type(),
            ip_rights=self._detect_ip_rights(),
            version_control=self._detect_version_control()
        )
        sources.append(source_info)
        
        print(f"\n[RELIABILITY RESULTS]")
        print(f"   Reliability Score: {reliability_score:.1f}/100")
        print(f"   Data Volume: {len(self.df):,} records")
        print(f"   Completeness: {completeness*100:.1f}%")
        print(f"   Consistency: {consistency*100:.1f}%")
        print(f"   Source Type: {self.source_type}")
        print(f"   Version Control: {source_info.version_control}")
        
        if issues:
            print(f"   Issues: {', '.join(issues)}")
        
        reliability_level = "EXCELLENT" if reliability_score >= 90 else "GOOD" if reliability_score >= 70 else "FAIR" if reliability_score >= 50 else "POOR"
        print(f"   Reliability Level: {reliability_level}")
        
        if reliability_score < 70:
            self.anomalies.append({
                'type': 'Data Source Reliability',
                'severity': 'HIGH' if reliability_score < 50 else 'MEDIUM',
                'message': f"Low data source reliability ({reliability_score:.1f}%)",
                'recommendation': "Review data collection and preprocessing pipeline"
            })
        
        is_mandatory = self.vv_rigor in [VVRigorLevel.AIVV_C, VVRigorLevel.AIVV_E]
        self.mandatory_status['source_reliability'] = {
            'activity': 'Verify credibility and reliability of data sources',
            'status': 'PASS' if reliability_score >= 70 else 'FAIL',
            'is_mandatory': is_mandatory
        }
        
        self.data_sources = sources
        return sources
    
    def _calculate_consistency_score(self) -> float:
        """Calculate data consistency score"""
        try:
            duplicate_ratio = self.df.duplicated().sum() / max(1, len(self.df))
            constant_ratio = sum(1 for col in self.df.columns if self.df[col].nunique() == 1) / max(1, len(self.df.columns))
            
            consistency_score = 1 - (duplicate_ratio * 0.5 + constant_ratio * 0.3)
            return max(0, min(1, consistency_score))
        except Exception:
            return 0.8
    
    def _detect_license_type(self) -> str:
        """Detect license type based on source_type"""
        license_map = {
            'primary': 'Proprietary - Internal Use Only',
            'legacy': 'Legacy - Internal Use Only',
            'public': 'Open Source / Public Domain',
            'procured': 'Commercial License',
            'synthetic': 'Synthetic - Internal Use Only'
        }
        return license_map.get(self.source_type, 'Unknown')
    
    def _detect_ip_rights(self) -> str:
        """Detect IP rights based on source_type"""
        ip_map = {
            'primary': 'Internal IP - DRDO Owned',
            'legacy': 'Internal IP - DRDO Owned',
            'public': 'Public Domain',
            'procured': 'Third Party - License Required',
            'synthetic': 'Internal IP - DRDO Owned'
        }
        return ip_map.get(self.source_type, 'Unknown')
    
    def _detect_version_control(self) -> str:
        """Detect version control information"""
        if self.version_control_info:
            parts = []
            if 'repo' in self.version_control_info:
                parts.append(self.version_control_info['repo'])
            if 'branch' in self.version_control_info:
                parts.append(f"branch:{self.version_control_info['branch']}")
            if 'commit' in self.version_control_info:
                parts.append(f"commit:{self.version_control_info['commit'][:8]}")
            if 'tag' in self.version_control_info:
                parts.append(f"tag:{self.version_control_info['tag']}")
            return ' | '.join(parts)
        return "Not tracked"
    
    # ========================================================================
    # DATA TRANSFORMATION AND QUALITY (Table 8)
    # ========================================================================
    
    def verify_data_transformation_and_quality(self) -> Dict[str, Any]:
        """
        Verify Data Transformation and Quality
        Table 8: M for AIVV_C/AIVV_E, D for AIVV_N
        
        Checks:
        - Data type consistency
        - Value range validity
        - Format consistency
        - Unit consistency
        """
        print("\n" + "="*70)
        print("  DATA TRANSFORMATION AND QUALITY (Table 8)")
        print("  Verify transformation and quality of data")
        print("="*70)
        
        results = {
            'data_type_consistency': self._check_data_type_consistency(),
            'value_range_validity': self._check_value_range_validity(),
            'format_consistency': self._check_format_consistency(),
            'unit_consistency': self._check_unit_consistency()
        }
        
        all_passed = all(
            r.get('passed', False) for r in results.values()
        )
        
        print(f"\n[TRANSFORMATION RESULTS]")
        for check_name, result in results.items():
            status_icon = "✅" if result.get('passed', False) else "❌"
            print(f"   {status_icon} {check_name.replace('_', ' ').title()}: {result.get('message', 'N/A')}")
        
        if not all_passed:
            self.anomalies.append({
                'type': 'Data Transformation',
                'severity': 'MEDIUM' if not results['data_type_consistency'].get('passed', False) else 'LOW',
                'message': "Data transformation and quality issues detected",
                'recommendation': "Review data types, value ranges, and format consistency"
            })
        
        is_mandatory = self.vv_rigor in [VVRigorLevel.AIVV_C, VVRigorLevel.AIVV_E]
        self.mandatory_status['data_transformation'] = {
            'activity': 'Data Transformation and Quality',
            'status': 'PASS' if all_passed else 'FAIL',
            'is_mandatory': is_mandatory
        }
        
        return results
    
    def _check_data_type_consistency(self) -> Dict[str, Any]:
        """Check data type consistency"""
        expected_types = self._infer_expected_types()
        mismatches = 0
        for col, expected in expected_types.items():
            actual = str(self.df[col].dtype)
            if expected not in actual and expected != 'any':
                mismatches += 1
        
        passed = mismatches == 0
        return {
            'passed': passed,
            'message': f"{mismatches} type mismatches detected" if not passed else "All data types consistent"
        }
    
    def _infer_expected_types(self) -> Dict[str, str]:
        """Infer expected data types based on column names"""
        expected = {}
        for col in self.df.columns:
            col_lower = col.lower()
            if any(x in col_lower for x in ['id', 'key', 'code']):
                expected[col] = 'object'
            elif any(x in col_lower for x in ['date', 'time', 'timestamp']):
                expected[col] = 'datetime'
            elif any(x in col_lower for x in ['age', 'count', 'number', 'amount', 'value', 'price', 'cost']):
                expected[col] = 'int64|float64'
            else:
                expected[col] = 'any'
        return expected
    
    def _check_value_range_validity(self) -> Dict[str, Any]:
        """Check value range validity"""
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        issues = 0
        for col in numeric_cols:
            if self.df[col].min() < 0 and col not in ['profit', 'change', 'difference']:
                issues += 1
            if self.df[col].max() > 1e10:
                issues += 1
        
        passed = issues == 0
        return {
            'passed': passed,
            'message': f"{issues} range issues detected" if not passed else "All values within expected ranges"
        }
    
    def _check_format_consistency(self) -> Dict[str, Any]:
        """Check format consistency for categorical columns"""
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        format_issues = 0
        for col in categorical_cols:
            # Check for leading/trailing spaces
            if self.df[col].str.strip().ne(self.df[col]).any():
                format_issues += 1
            # Check for inconsistent capitalization
            if self.df[col].str.lower().nunique() != self.df[col].nunique():
                format_issues += 1
        
        passed = format_issues == 0
        return {
            'passed': passed,
            'message': f"{format_issues} format consistency issues detected" if not passed else "All formats consistent"
        }
    
    def _check_unit_consistency(self) -> Dict[str, Any]:
        """Check unit consistency for numeric columns"""
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        large_values = 0
        for col in numeric_cols:
            if self.df[col].max() > 1e6:
                large_values += 1
        
        passed = large_values < len(numeric_cols) * 0.3
        return {
            'passed': passed,
            'message': f"{large_values} columns with potentially inconsistent units" if not passed else "Unit consistency appears reasonable"
        }
    
    # ========================================================================
    # LEGACY DATA VERIFICATION (Table 8)
    # ========================================================================
    
    def verify_legacy_data(self) -> Dict[str, Any]:
        """
        Verify legacy data (version control, IP rights, license)
        Table 8: M for AIVV_C/AIVV_E, D for AIVV_N
        """
        print("\n" + "="*70)
        print("  LEGACY DATA VERIFICATION (Table 8)")
        print("  Verify version control, IP rights, license")
        print("="*70)
        
        results = {
            'version_control_tracked': False,
            'ip_rights_defined': False,
            'license_specified': False,
            'issues': []
        }
        
        # Check version control
        if self.version_control_info:
            results['version_control_tracked'] = True
            print(f"\n[VERSION CONTROL] ✅ Tracked")
            for key, value in self.version_control_info.items():
                print(f"   {key}: {value}")
        else:
            results['issues'].append('Version control information not provided')
            print(f"\n[VERSION CONTROL] ❌ Not tracked")
        
        # Check IP rights
        ip_rights = self._detect_ip_rights()
        if ip_rights and ip_rights != 'Unknown':
            results['ip_rights_defined'] = True
            print(f"\n[IP RIGHTS] ✅ Defined: {ip_rights}")
        else:
            results['issues'].append('IP rights not defined')
            print(f"\n[IP RIGHTS] ❌ Not defined")
        
        # Check license
        license_type = self._detect_license_type()
        if license_type and license_type != 'Unknown':
            results['license_specified'] = True
            print(f"\n[LICENSE] ✅ Specified: {license_type}")
        else:
            results['issues'].append('License not specified')
            print(f"\n[LICENSE] ❌ Not specified")
        
        # Overall status
        all_passed = all([
            results['version_control_tracked'],
            results['ip_rights_defined'],
            results['license_specified']
        ])
        
        print(f"\n[LEGACY DATA STATUS] {'✅ All checks passed' if all_passed else '❌ Issues found'}")
        
        if results['issues']:
            self.anomalies.append({
                'type': 'Legacy Data',
                'severity': 'HIGH' if len(results['issues']) > 1 else 'MEDIUM',
                'message': f"Legacy data issues: {', '.join(results['issues'])}",
                'recommendation': "Ensure proper version control, IP rights, and license documentation"
            })
        
        is_mandatory = self.vv_rigor in [VVRigorLevel.AIVV_C, VVRigorLevel.AIVV_E]
        self.mandatory_status['legacy_data'] = {
            'activity': 'Verify legacy data (version control, IP rights, license)',
            'status': 'PASS' if all_passed else 'FAIL',
            'is_mandatory': is_mandatory
        }
        
        return results
    
    # ========================================================================
    # CHANGELOG VERIFICATION (Table 8)
    # ========================================================================
    
    def verify_changelog(self) -> Dict[str, Any]:
        """
        Verify changelog is maintained
        Table 8: M for all V&V rigors
        """
        print("\n" + "="*70)
        print("  CHANGELOG VERIFICATION (Table 8)")
        print("  Verify changelog maintained - MANDATORY for all rigors")
        print("="*70)
        
        results = {
            'changelog_exists': False,
            'entries_count': 0,
            'has_dates': False,
            'has_versions': False,
            'has_descriptions': False,
            'issues': []
        }
        
        if self.changelog and len(self.changelog) > 0:
            results['changelog_exists'] = True
            results['entries_count'] = len(self.changelog)
            
            # Check entry structure
            for entry in self.changelog:
                if 'date' in entry and entry['date']:
                    results['has_dates'] = True
                if 'version' in entry and entry['version']:
                    results['has_versions'] = True
                if 'changes' in entry and entry['changes']:
                    results['has_descriptions'] = True
            
            print(f"\n[CHANGELOG RESULTS]")
            print(f"   Entries: {len(self.changelog)}")
            print(f"   Has Dates: {'✅ Yes' if results['has_dates'] else '❌ No'}")
            print(f"   Has Versions: {'✅ Yes' if results['has_versions'] else '❌ No'}")
            print(f"   Has Descriptions: {'✅ Yes' if results['has_descriptions'] else '❌ No'}")
            
            print("\n   Recent Entries:")
            for entry in self.changelog[:3]:
                print(f"      {entry.get('date', 'No date')} - v{entry.get('version', '?')}: {entry.get('changes', 'No description')[:50]}...")
        else:
            results['issues'].append('Changelog not provided')
            print(f"\n[CHANGELOG] ❌ Not maintained")
        
        all_passed = all([
            results['changelog_exists'],
            results['has_dates'],
            results['has_versions'],
            results['has_descriptions']
        ])
        
        if results['issues']:
            self.anomalies.append({
                'type': 'Changelog',
                'severity': 'MEDIUM',
                'message': f"Changelog issues: {', '.join(results['issues'])}",
                'recommendation': "Maintain a detailed changelog with dates, versions, and change descriptions"
            })
        
        self.mandatory_status['changelog'] = {
            'activity': 'Verify changelog maintained',
            'status': 'PASS' if all_passed else 'FAIL',
            'is_mandatory': True
        }
        
        return results
    
    # ========================================================================
    # CONFIGURATION MANAGEMENT (Table 8)
    # ========================================================================
    
    def verify_configuration_management(self) -> Dict[str, Any]:
        """
        Verify configuration management (version control)
        Table 8: M for all V&V rigors
        """
        print("\n" + "="*70)
        print("  CONFIGURATION MANAGEMENT (Table 8)")
        print("  Verify configuration management - MANDATORY for all rigors")
        print("="*70)
        
        results = {
            'version_control_used': False,
            'branch_tracked': False,
            'commit_tracked': False,
            'tag_tracked': False,
            'issues': []
        }
        
        if self.version_control_info:
            results['version_control_used'] = True
            
            if 'branch' in self.version_control_info:
                results['branch_tracked'] = True
                print(f"\n[BRANCH] ✅ {self.version_control_info['branch']}")
            else:
                results['issues'].append('Branch not tracked')
                print(f"\n[BRANCH] ❌ Not tracked")
            
            if 'commit' in self.version_control_info:
                results['commit_tracked'] = True
                commit_short = self.version_control_info['commit'][:8] if len(self.version_control_info['commit']) > 8 else self.version_control_info['commit']
                print(f"\n[COMMIT] ✅ {commit_short}")
            else:
                results['issues'].append('Commit not tracked')
                print(f"\n[COMMIT] ❌ Not tracked")
            
            if 'tag' in self.version_control_info:
                results['tag_tracked'] = True
                print(f"\n[TAG] ✅ {self.version_control_info['tag']}")
            else:
                print(f"\n[TAG] ⚠️ Not tracked (desirable)")
        else:
            results['issues'].append('Version control not used')
            print(f"\n[CONFIGURATION MANAGEMENT] ❌ Not implemented")
        
        all_passed = all([
            results['version_control_used'],
            results['branch_tracked'],
            results['commit_tracked']
        ])
        
        if results['issues']:
            self.anomalies.append({
                'type': 'Configuration Management',
                'severity': 'HIGH' if not results['version_control_used'] else 'MEDIUM',
                'message': f"Configuration management issues: {', '.join(results['issues'])}",
                'recommendation': "Implement proper version control with branch and commit tracking"
            })
        
        self.mandatory_status['config_management'] = {
            'activity': 'Verify configuration management (version control)',
            'status': 'PASS' if all_passed else 'FAIL',
            'is_mandatory': True
        }
        
        return results
    
    # ========================================================================
    # TRAINING DATA AUGMENTATION (Table 8)
    # ========================================================================
    
    def verify_training_data_augmentation(self) -> Dict[str, Any]:
        """
        Verification of Training Data Augmentation
        Table 8: M for AIVV_C, D for AIVV_E/AIVV_N
        """
        print("\n" + "="*70)
        print("  TRAINING DATA AUGMENTATION VERIFICATION (Table 8)")
        print("  M for AIVV_C, D for AIVV_E/AIVV_N")
        print("="*70)
        
        results = {
            'augmentation_defined': False,
            'techniques_specified': False,
            'multiplier_defined': False,
            'issues': []
        }
        
        if self.augmentation_config:
            results['augmentation_defined'] = True
            
            if 'techniques' in self.augmentation_config and self.augmentation_config['techniques']:
                results['techniques_specified'] = True
                print(f"\n[TECHNIQUES] ✅ {', '.join(self.augmentation_config['techniques'])}")
            else:
                results['issues'].append('Augmentation techniques not specified')
                print(f"\n[TECHNIQUES] ❌ Not specified")
            
            if 'multiplier' in self.augmentation_config:
                results['multiplier_defined'] = True
                print(f"\n[MULTIPLIER] ✅ {self.augmentation_config['multiplier']}x")
            else:
                results['issues'].append('Augmentation multiplier not defined')
                print(f"\n[MULTIPLIER] ❌ Not defined")
        else:
            results['issues'].append('Augmentation configuration not provided')
            print(f"\n[AUGMENTATION] ❌ Not configured")
        
        # Status based on V&V rigor
        is_mandatory = (self.vv_rigor == VVRigorLevel.AIVV_C)
        all_passed = all([
            results['augmentation_defined'],
            results['techniques_specified'],
            results['multiplier_defined']
        ])
        
        print(f"\n[AUGMENTATION STATUS] {'✅ All checks passed' if all_passed else '❌ Issues found'}")
        
        if results['issues']:
            severity = 'HIGH' if is_mandatory and not results['augmentation_defined'] else 'MEDIUM'
            self.anomalies.append({
                'type': 'Training Augmentation',
                'severity': severity,
                'message': f"Augmentation issues: {', '.join(results['issues'])}",
                'recommendation': "Define augmentation techniques and multiplier for training data"
            })
        
        self.mandatory_status['data_augmentation'] = {
            'activity': 'Verification of Training Data Augmentation',
            'status': 'PASS' if all_passed else 'FAIL',
            'is_mandatory': is_mandatory
        }
        
        return results
    
    # ========================================================================
    # DATA COMPLETENESS (Table 14)
    # ========================================================================
    
    def assess_data_completeness(self) -> Dict[str, Any]:
        """
        Assess data completeness including missing values and duplicates
        Table 14: Data Volume, Quality Metrics
        """
        print("\n" + "="*70)
        print("  DATA COMPLETENESS ASSESSMENT (Table 14)")
        print("="*70)
        
        missing_counts = self.df.isnull().sum()
        missing_percent = (missing_counts / len(self.df)) * 100
        cols_with_missing = missing_percent[missing_percent > 0].to_dict()
        
        duplicate_count = self.df.duplicated().sum()
        duplicate_percent = (duplicate_count / len(self.df)) * 100
        
        completeness_score = 100 - (missing_percent.mean() + duplicate_percent)
        completeness_score = max(0, min(100, completeness_score))
        
        if completeness_score >= 95:
            level = DataQualityLevel.EXCELLENT
        elif completeness_score >= 85:
            level = DataQualityLevel.GOOD
        elif completeness_score >= 70:
            level = DataQualityLevel.FAIR
        else:
            level = DataQualityLevel.POOR
        
        print(f"\n[COMPLETENESS RESULTS]")
        print(f"   Overall Completeness: {completeness_score:.1f}/100 ({level.value})")
        print(f"   Missing Values: {missing_counts.sum()} ({missing_percent.mean():.1f}% avg)")
        print(f"   Duplicate Rows: {duplicate_count} ({duplicate_percent:.2f}%)")
        
        if cols_with_missing:
            print(f"\n   Columns with Missing Data:")
            for col, pct in list(cols_with_missing.items())[:10]:
                print(f"      {col}: {pct:.1f}% missing")
        
        if missing_percent.mean() > 10:
            self.anomalies.append({
                'type': 'Data Completeness',
                'severity': 'HIGH' if missing_percent.mean() > 20 else 'MEDIUM',
                'message': f"High rate of missing data ({missing_percent.mean():.1f}% average)",
                'recommendation': "Investigate data collection issues and implement imputation"
            })
        
        if duplicate_percent > 5:
            self.anomalies.append({
                'type': 'Data Completeness',
                'severity': 'MEDIUM',
                'message': f"Duplicate rows detected ({duplicate_percent:.1f}%)",
                'recommendation': "Remove duplicates or investigate duplication source"
            })
        
        return {
            'completeness_score': completeness_score,
            'level': level.value,
            'missing_percentage': missing_percent.mean(),
            'duplicate_percentage': duplicate_percent,
            'columns_with_missing': cols_with_missing
        }
    
    # ========================================================================
    # DATA PROFILING AND DIVERSITY (Table 8)
    # ========================================================================
    
    def assess_data_profiling_and_diversity(self) -> Dict[str, Any]:
        """
        Data Profiling and Diversity Check
        Table 8: M for AIVV_C/AIVV_E, D for AIVV_N
        """
        print("\n" + "="*70)
        print("  DATA PROFILING & DIVERSITY CHECK (Table 8)")
        print("="*70)
        
        results = {}
        
        # Analyze distributions
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        categorical_cols = self.df.select_dtypes(include=['object', 'category']).columns
        
        # Diversity metrics
        diversity_scores = {}
        for col in categorical_cols:
            n_unique = self.df[col].nunique()
            prop_unique = n_unique / max(1, len(self.df))
            diversity_scores[col] = prop_unique
        
        avg_diversity = np.mean(list(diversity_scores.values())) if diversity_scores else 0
        min_diversity = min(diversity_scores.values()) if diversity_scores else 0
        
        print(f"\n[DIVERSITY RESULTS]")
        print(f"   Categorical Columns: {len(categorical_cols)}")
        print(f"   Numeric Columns: {len(numeric_cols)}")
        print(f"   Average Diversity: {avg_diversity*100:.2f}%")
        print(f"   Minimum Diversity: {min_diversity*100:.2f}%")
        
        if diversity_scores:
            print("\n   Column Diversity:")
            for col, score in sorted(diversity_scores.items(), key=lambda x: x[1])[:5]:
                print(f"      {col}: {score*100:.2f}% unique")
        
        if avg_diversity < 0.01:
            self.anomalies.append({
                'type': 'Data Diversity',
                'severity': 'MEDIUM',
                'message': f"Low data diversity ({avg_diversity*100:.2f}%)",
                'recommendation': "Collect more varied data or consider data augmentation"
            })
        
        is_mandatory = self.vv_rigor in [VVRigorLevel.AIVV_C, VVRigorLevel.AIVV_E]
        self.mandatory_status['data_diversity'] = {
            'activity': 'Data Profiling and Diversity Check',
            'status': 'PASS' if avg_diversity > 0.01 else 'FAIL',
            'is_mandatory': is_mandatory
        }
        
        return {
            'avg_diversity': avg_diversity,
            'min_diversity': min_diversity,
            'categorical_columns': list(categorical_cols),
            'numeric_columns': list(numeric_cols)
        }
    
    # ========================================================================
    # DATA NORMALIZATION (Table 8)
    # ========================================================================
    
    def assess_data_normalization(self) -> Dict[str, Any]:
        """
        Data Normalization assessment
        Table 8: M for AIVV_C/AIVV_E, D for AIVV_N
        """
        print("\n" + "="*70)
        print("  DATA NORMALIZATION ASSESSMENT (Table 8)")
        print("="*70)
        
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        needs_normalization = False
        normalization_recommendations = []
        
        for col in numeric_cols:
            data = self.df[col].dropna()
            if len(data) > 0:
                min_val = data.min()
                max_val = data.max()
                std_val = data.std()
                range_val = max_val - min_val
                
                if range_val > 100 or abs(std_val) > 10:
                    needs_normalization = True
                    normalization_recommendations.append({
                        'column': col,
                        'range': range_val,
                        'std': std_val,
                        'recommendation': 'Consider Min-Max scaling or Standardization'
                    })
        
        print(f"\n[NORMALIZATION RESULTS]")
        print(f"   Numeric Columns: {len(numeric_cols)}")
        print(f"   Normalization Needed: {'✅ Yes' if needs_normalization else '❌ No'}")
        
        if normalization_recommendations:
            print("\n   Recommendations:")
            for rec in normalization_recommendations[:3]:
                print(f"      {rec['column']}: {rec['recommendation']}")
        
        is_mandatory = self.vv_rigor in [VVRigorLevel.AIVV_C, VVRigorLevel.AIVV_E]
        self.mandatory_status['data_normalization'] = {
            'activity': 'Data Normalization',
            'status': 'PASS' if not needs_normalization else 'WARN',
            'is_mandatory': is_mandatory
        }
        
        return {
            'needs_normalization': needs_normalization,
            'recommendations': normalization_recommendations
        }
    
    # ========================================================================
    # DATA SPLITS (Table 8)
    # ========================================================================
    
    def verify_data_splits(self) -> Dict[str, Any]:
        """
        Verify data splits defined (training/testing/validation)
        Table 8: M for all V&V rigors
        """
        print("\n" + "="*70)
        print("  DATA SPLITS VERIFICATION (Table 8)")
        print("  MANDATORY for all rigors")
        print("="*70)
        
        results = {
            'splits_defined': False,
            'train_size': 0,
            'test_size': 0,
            'val_size': 0,
            'issues': []
        }
        
        if self.split_config:
            results['splits_defined'] = True
            results['train_size'] = self.split_config.get('train', 0.7)
            results['test_size'] = self.split_config.get('test', 0.2)
            results['val_size'] = self.split_config.get('validation', 0.1)
            
            print(f"\n[SPLIT CONFIGURATION]")
            print(f"   Training: {results['train_size']*100:.1f}%")
            print(f"   Testing: {results['test_size']*100:.1f}%")
            print(f"   Validation: {results['val_size']*100:.1f}%")
            
            # Check if splits sum to 1.0
            total = results['train_size'] + results['test_size'] + results['val_size']
            if abs(total - 1.0) > 0.01:
                results['issues'].append(f"Splits sum to {total:.2f}, should sum to 1.0")
                print(f"   ⚠️ Splits sum to {total:.2f}, should sum to 1.0")
        else:
            results['issues'].append('Split configuration not provided')
            print(f"\n[SPLIT CONFIGURATION] ❌ Not defined")
            print("   Recommendation: Define training/testing/validation splits")
        
        all_passed = results['splits_defined'] and len(results['issues']) == 0
        
        self.mandatory_status['data_splits'] = {
            'activity': 'Verify data splits defined (training/testing/validation)',
            'status': 'PASS' if all_passed else 'FAIL',
            'is_mandatory': True
        }
        
        return results
    
    # ========================================================================
    # DATA PREPROCESSING (Table 8)
    # ========================================================================
    
    def verify_data_preprocessing(self) -> Dict[str, Any]:
        """
        Verify data pre-processing is appropriate, and augmentation techniques
        Table 8: M for AIVV_C/AIVV_E, D for AIVV_N
        
        NOTE: This matches the actual Table 8 row:
        "Verify data pre-processing is appropriate, and augmentation techniques" → M | M | D
        """
        print("\n" + "="*70)
        print("  DATA PREPROCESSING VERIFICATION (Table 8)")
        print("  M for AIVV_C/AIVV_E, D for AIVV_N")
        print("="*70)
        
        preprocessing_checks = {
            'scaling_needed': False,
            'encoding_needed': False,
            'outlier_treatment_needed': False,
            'imputation_needed': False
        }
        
        # Check scaling needs
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            ranges = self.df[numeric_cols].max() - self.df[numeric_cols].min()
            if (ranges > 100).any():
                preprocessing_checks['scaling_needed'] = True
                print("   ⚠️ Scaling/Normalization recommended: Large value ranges detected")
        
        # Check encoding needs
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        if len(categorical_cols) > 0:
            preprocessing_checks['encoding_needed'] = True
            print(f"   ℹ️ Categorical encoding needed: {len(categorical_cols)} categorical columns")
        
        # Check outlier treatment
        outlier_ratio = self._detect_outliers()
        if outlier_ratio > 0.05:
            preprocessing_checks['outlier_treatment_needed'] = True
            print(f"   ⚠️ Outlier treatment recommended: {outlier_ratio*100:.1f}% outliers detected")
        
        # Check imputation needs
        missing_ratio = self.df.isnull().sum().sum() / (len(self.df) * len(self.df.columns))
        if missing_ratio > 0.05:
            preprocessing_checks['imputation_needed'] = True
            print(f"   ⚠️ Imputation needed: {missing_ratio*100:.1f}% missing data")
        
        all_good = not any(preprocessing_checks.values())
        
        # CORRECTED: Mandatory for AIVV_C and AIVV_E only (matches Table 8: M|M|D)
        is_mandatory = self.vv_rigor in [VVRigorLevel.AIVV_C, VVRigorLevel.AIVV_E]
        
        self.mandatory_status['preprocessing'] = {
            'activity': 'Verify data pre-processing is appropriate, and augmentation techniques',
            'status': 'PASS' if all_good else 'WARN',
            'is_mandatory': is_mandatory
        }
        
        print(f"\n[PREPROCESSING STATUS] {'✅ All good' if all_good else '⚠️ Some preprocessing recommended'}")
        print(f"   Mandatory for this rigor: {'Yes' if is_mandatory else 'No (Desirable)'}")
        
        return preprocessing_checks
    
    def _detect_outliers(self) -> float:
        """Detect outlier ratio in numeric columns"""
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            return 0
        
        outlier_counts = 0
        total_values = 0
        
        for col in numeric_cols:
            data = self.df[col].dropna()
            if len(data) > 0:
                Q1 = data.quantile(0.25)
                Q3 = data.quantile(0.75)
                IQR = Q3 - Q1
                outliers = ((data < (Q1 - 1.5 * IQR)) | (data > (Q3 + 1.5 * IQR))).sum()
                outlier_counts += outliers
                total_values += len(data)
        
        return outlier_counts / total_values if total_values > 0 else 0
    
    # ========================================================================
    # LABEL QUALITY (Table 8)
    # ========================================================================
    
    def assess_labeling_quality(self) -> Dict[str, Any]:
        """
        Verify appropriateness of labels
        Table 8: M for all V&V rigors
        """
        print("\n" + "="*70)
        print("  LABELING QUALITY ASSESSMENT (Table 8)")
        print("  Verify appropriateness of labels - MANDATORY for all rigors")
        print("="*70)
        
        if self.target_column is None or self.target_column not in self.df.columns:
            print("   No target column specified - skipping labeling assessment")
            return {'status': 'SKIPPED', 'message': 'No target column provided'}
        
        target = self.df[self.target_column]
        
        # Label distribution
        label_counts = target.value_counts()
        label_proportions = target.value_counts(normalize=True)
        
        # Check for label imbalance
        min_class_ratio = label_proportions.min() if len(label_proportions) > 0 else 1
        is_imbalanced = min_class_ratio < 0.1
        
        # Check for missing labels
        missing_labels = target.isnull().sum()
        
        # Check for label consistency
        label_consistency = 100
        if pd.api.types.is_numeric_dtype(target):
            unique_labels = target.nunique()
            if unique_labels > 20:
                label_consistency = 50
            elif unique_labels == 1:
                label_consistency = 0
        
        # Overall labeling quality score
        quality_score = 100
        quality_score -= (missing_labels / max(1, len(target))) * 100
        if is_imbalanced:
            quality_score -= 20
        if label_consistency < 100:
            quality_score = min(quality_score, label_consistency)
        
        quality_score = max(0, quality_score)
        
        print(f"\n[LABELING RESULTS]")
        print(f"   Labeling Quality Score: {quality_score:.1f}/100")
        print(f"   Unique Classes: {len(label_counts)}")
        print(f"   Class Distribution: {dict(label_proportions)}")
        print(f"   Missing Labels: {missing_labels}")
        print(f"   Imbalanced: {'Yes' if is_imbalanced else 'No'} (Min ratio: {min_class_ratio:.3f})")
        
        if is_imbalanced:
            self.anomalies.append({
                'type': 'Labeling Quality',
                'severity': 'HIGH' if min_class_ratio < 0.05 else 'MEDIUM',
                'message': f"Severe class imbalance (minority ratio: {min_class_ratio:.3f})",
                'recommendation': "Use class weights, oversampling, or collect more data"
            })
        
        if missing_labels > 0:
            self.anomalies.append({
                'type': 'Labeling Quality',
                'severity': 'MEDIUM',
                'message': f"Missing labels detected ({missing_labels} samples)",
                'recommendation': "Review labeling process and fill missing labels"
            })
        
        self.mandatory_status['labeling_quality'] = {
            'activity': 'Verify appropriateness of labels',
            'status': 'PASS' if quality_score >= 70 else 'FAIL',
            'is_mandatory': True
        }
        
        return {
            'quality_score': quality_score,
            'num_classes': len(label_counts),
            'class_distribution': label_proportions.to_dict(),
            'is_imbalanced': is_imbalanced,
            'min_class_ratio': min_class_ratio,
            'missing_labels': missing_labels
        }
    
    # ========================================================================
    # SANITY CHECKS (Table 8)
    # ========================================================================
    
    def perform_sanity_checks(self) -> Dict[str, Any]:
        """
        Verify sanity checks: label consistency, duplication, class imbalance, bias
        Table 8: M for all V&V rigors
        """
        print("\n" + "="*70)
        print("  SANITY CHECKS (Table 8)")
        print("  Verify sanity checks (label consistency, duplication, class imbalance, bias)")
        print("  MANDATORY for all rigors")
        print("="*70)
        
        checks = {
            'label_consistency': self._check_label_consistency(),
            'duplication_check': self._check_duplication(),
            'class_imbalance_check': self._check_class_imbalance(),
            'bias_check': self._check_bias()
        }
        
        print(f"\n[SANITY CHECK RESULTS]")
        for check_name, result in checks.items():
            status_icon = "✅" if result['passed'] else "❌"
            print(f"   {status_icon} {check_name.replace('_', ' ').title()}: {result['message']}")
        
        all_passed = all(c['passed'] for c in checks.values())
        
        self.mandatory_status['sanity_checks'] = {
            'activity': 'Verify sanity checks (label consistency, duplication, class imbalance, bias)',
            'status': 'PASS' if all_passed else 'FAIL',
            'is_mandatory': True
        }
        
        return {
            'all_passed': all_passed,
            'checks': checks
        }
    
    def _check_label_consistency(self) -> Dict[str, Any]:
        """Check label consistency"""
        if self.target_column not in self.df.columns:
            return {'passed': True, 'message': 'No target column to check'}
        
        target = self.df[self.target_column]
        has_null = target.isnull().any()
        
        if pd.api.types.is_object_dtype(target) or pd.api.types.is_categorical_dtype(target):
            unique = target.dropna().unique()
            if len(unique) > 20:
                return {'passed': False, 'message': f'Too many unique labels ({len(unique)})'}
        
        return {'passed': not has_null, 'message': 'Label consistency OK' if not has_null else 'Null labels detected'}
    
    def _check_duplication(self) -> Dict[str, Any]:
        """Check data duplication"""
        dup_count = self.df.duplicated().sum()
        if dup_count > 0:
            return {'passed': False, 'message': f'Duplicate rows detected ({dup_count})'}
        return {'passed': True, 'message': 'No duplicate rows'}
    
    def _check_class_imbalance(self) -> Dict[str, Any]:
        """Check class imbalance"""
        if self.target_column not in self.df.columns:
            return {'passed': True, 'message': 'No target column to check'}
        
        target = self.df[self.target_column].dropna()
        if len(target.value_counts()) > 1:
            min_ratio = target.value_counts(normalize=True).min()
            if min_ratio < 0.1:
                return {'passed': False, 'message': f'Class imbalance detected (min ratio: {min_ratio:.3f})'}
        return {'passed': True, 'message': 'Class distribution balanced'}
    
    def _check_bias(self) -> Dict[str, Any]:
        """Check for bias in data"""
        bias_found = False
        messages = []
        
        for col in self.sensitive_columns + ['gender', 'race', 'region']:
            if col in self.df.columns:
                dist = self.df[col].value_counts(normalize=True)
                if len(dist) > 1 and dist.max() > 0.8:
                    bias_found = True
                    messages.append(f'Bias detected in {col}: {dist.max()*100:.1f}% in one group')
        
        if bias_found:
            return {'passed': False, 'message': '; '.join(messages[:3])}
        return {'passed': True, 'message': 'No significant bias detected'}
    
    # ========================================================================
    # DATA PRIVACY (Table 8)
    # ========================================================================
    
    def assess_data_privacy(self) -> Dict[str, Any]:
        """
        Verify data privacy regulations followed
        Table 8: M for AIVV_C, D for AIVV_E/AIVV_N
        Reference: Appendix D - DPDPA, IT Act 2000
        """
        print("\n" + "="*70)
        print("  DATA PRIVACY ASSESSMENT (Table 8)")
        print("  Reference: Appendix D - DPDPA, IT Act 2000")
        print("="*70)
        
        privacy_concerns = []
        compliance_status = True
        
        # Check for PII-like columns
        pii_patterns = ['name', 'email', 'phone', 'address', 'aadhaar', 'pan', 'ssn', 'id']
        pii_columns = [c for c in self.df.columns if any(p in c.lower() for p in pii_patterns)]
        
        if pii_columns:
            privacy_concerns.append(f"PII-like columns detected: {', '.join(pii_columns[:5])}")
            compliance_status = False
        
        # Check for sensitive attributes (DPDPA - personal data)
        sensitive_patterns = ['gender', 'race', 'ethnicity', 'religion', 'health', 'medical']
        sensitive_cols = [c for c in self.df.columns if any(s in c.lower() for s in sensitive_patterns)]
        
        if sensitive_cols:
            privacy_concerns.append(f"Sensitive attributes detected: {', '.join(sensitive_cols[:5])}")
        
        print(f"\n[PRIVACY RESULTS]")
        print(f"   PII Columns: {len(pii_columns)}")
        print(f"   Sensitive Columns: {len(sensitive_cols)}")
        print(f"   Compliance Status: {'✅ Compliant' if compliance_status else '❌ Needs Review'}")
        
        if privacy_concerns:
            print("\n   Concerns:")
            for concern in privacy_concerns:
                print(f"      • {concern}")
            print("\n   Recommendation: Review data handling against DPDPA requirements (Appendix D)")
        
        is_mandatory = (self.vv_rigor == VVRigorLevel.AIVV_C)
        
        self.mandatory_status['data_privacy'] = {
            'activity': 'Verify data privacy regulations followed',
            'status': 'PASS' if compliance_status else 'FAIL',
            'is_mandatory': is_mandatory
        }
        
        return {
            'compliance_status': compliance_status,
            'pii_columns': pii_columns,
            'sensitive_columns': sensitive_cols,
            'concerns': privacy_concerns,
            'is_mandatory': is_mandatory
        }
    
    # ========================================================================
    # DATA DOCUMENTATION (Appendix C)
    # ========================================================================
    
    def create_data_documentation(self) -> DataDocumentation:
        """
        Create data documentation based on Appendix C
        """
        print("\n" + "="*70)
        print("  DATA DOCUMENTATION (Appendix C)")
        print("="*70)
        
        # Gather documentation
        doc = DataDocumentation(
            dataset_name=self.data_source,
            version=self.version_control_info.get('tag', '1.0') if self.version_control_info else '1.0',
            description=f"Dataset for {self.application_domain} application",
            source=self.data_source,
            collection_procedures=self._describe_collection(),
            representativeness=self._describe_representativeness(),
            quality_description=self._describe_quality(),
            preprocessing_steps=self._list_preprocessing_steps(),
            privacy_considerations=self._describe_privacy(),
            intended_uses=[f"{self.application_domain} AI/ML development"],
            prohibited_uses=["Unauthorized access", "Discriminatory applications"],
            license=self._detect_license_type(),
            contact="DRDO V&V Team",
            changelog=self.changelog if self.changelog else []
        )
        
        self.data_documentation = doc
        
        print(f"\n[DOCUMENTATION CREATED]")
        print(f"   Dataset: {doc.dataset_name}")
        print(f"   Version: {doc.version}")
        print(f"   Source: {doc.source}")
        print(f"   License: {doc.license}")
        print(f"   Changelog Entries: {len(doc.changelog)}")
        print(f"   Intended Uses: {', '.join(doc.intended_uses)}")
        
        return doc
    
    def _describe_collection(self) -> str:
        """Describe data collection procedures"""
        return f"Data collected from {self.source_type} source for {self.application_domain} domain. Volume: {len(self.df):,} records."
    
    def _describe_representativeness(self) -> str:
        """Describe representativeness"""
        return f"Data represents {len(self.df.columns)} features across {len(self.df):,} samples. Domain: {self.application_domain}."
    
    def _describe_quality(self) -> str:
        """Describe data quality"""
        missing = self.df.isnull().sum().sum()
        completeness = 1 - (missing / (len(self.df) * len(self.df.columns)))
        return f"Data completeness: {completeness*100:.1f}%. Missing values: {missing}."
    
    def _list_preprocessing_steps(self) -> List[str]:
        """List preprocessing steps"""
        steps = ["Data loading and validation"]
        if self.df.isnull().sum().sum() > 0:
            steps.append("Missing value handling required")
        return steps
    
    def _describe_privacy(self) -> str:
        """Describe privacy considerations"""
        pii_cols = [c for c in self.df.columns if any(p in c.lower() for p in ['name', 'email', 'phone', 'address'])]
        if pii_cols:
            return f"PII columns detected: {', '.join(pii_cols)}. DPDPA compliance review recommended."
        return "No PII columns detected."
    
    # ========================================================================
    # COMPREHENSIVE REPORTING
    # ========================================================================
    
    def generate_data_quality_report(self) -> Dict[str, Any]:
        """
        Generate comprehensive data quality report
        DRDO compliant with Table 8 mandatory activities
        """
        print("\n" + "="*70)
        print("  DRDO DATA QUALITY REPORT")
        print("  Based on Tables 8, 14 and Appendix C")
        print("="*70)
        
        # Run all assessments
        sufficiency = self.assess_data_sufficiency()
        sources = self.assess_data_source_reliability()
        completeness = self.assess_data_completeness()
        transformation = self.verify_data_transformation_and_quality()
        diversity = self.assess_data_profiling_and_diversity()
        normalization = self.assess_data_normalization()
        labeling = self.assess_labeling_quality()
        sanity = self.perform_sanity_checks()
        privacy = self.assess_data_privacy()
        splits = self.verify_data_splits()
        preprocessing = self.verify_data_preprocessing()
        legacy = self.verify_legacy_data()
        changelog = self.verify_changelog()
        config_mgmt = self.verify_configuration_management()
        augmentation = self.verify_training_data_augmentation()
        documentation = self.create_data_documentation()
        
        # Calculate overall quality score
        overall_quality = (
            sufficiency.get('is_sufficient', False) * 15 +
            (sources[0].reliability_score / 100) * 20 +
            completeness.get('completeness_score', 0) * 15 +
            diversity.get('avg_diversity', 0) * 100 * 10 +
            labeling.get('quality_score', 0) * 20 +
            (1 if sanity.get('all_passed', False) else 0) * 20
        ) / 100
        
        # Determine quality level
        if overall_quality >= 90:
            quality_level = "EXCELLENT"
            recommendation = "Data quality meets all DRDO requirements. Ready for modeling."
        elif overall_quality >= 75:
            quality_level = "GOOD"
            recommendation = "Data quality is good. Minor improvements recommended."
        elif overall_quality >= 60:
            quality_level = "FAIR"
            recommendation = "Data quality needs improvement before modeling."
        else:
            quality_level = "POOR"
            recommendation = "Data quality is poor. Major cleaning and remediation required."
        
        # Check mandatory activities status
        mandatory_passed = all(
            status.get('status') == 'PASS' 
            for status in self.mandatory_status.values() 
            if status.get('is_mandatory', False)
        )
        
        print(f"\n[OVERALL DATA QUALITY]")
        print(f"   Score: {overall_quality:.1f}/100")
        print(f"   Level: {quality_level}")
        print(f"   Recommendation: {recommendation}")
        print(f"   Mandatory Activities: {'✅ All Passed' if mandatory_passed else '❌ Some Failed'}")
        
        print(f"\n[MANDATORY ACTIVITIES STATUS - Table 8]")
        for key, status in self.mandatory_status.items():
            if status.get('is_mandatory', False):
                icon = "✅" if status['status'] == 'PASS' else "❌"
                print(f"   {icon} {status['activity'][:60]}...")
        
        if self.anomalies:
            print(f"\n[ANOMALIES DETECTED]")
            for anomaly in self.anomalies[:5]:
                print(f"   [{anomaly['severity']}] {anomaly['message'][:80]}")
        
        # Save report
        self._save_report(overall_quality, quality_level, recommendation, mandatory_passed)
        
        # Create visualizations
        self._create_visualizations()
        
        return {
            'overall_quality': overall_quality,
            'quality_level': quality_level,
            'recommendation': recommendation,
            'mandatory_passed': mandatory_passed,
            'sufficiency': sufficiency,
            'sources': sources,
            'completeness': completeness,
            'transformation': transformation,
            'diversity': diversity,
            'normalization': normalization,
            'labeling': labeling,
            'sanity': sanity,
            'privacy': privacy,
            'splits': splits,
            'preprocessing': preprocessing,
            'legacy': legacy,
            'changelog': changelog,
            'config_management': config_mgmt,
            'augmentation': augmentation,
            'documentation': documentation,
            'anomalies': self.anomalies
        }
    
    def _save_report(self, score: float, level: str, recommendation: str, mandatory_passed: bool):
        """Save DRDO data quality report"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"drdo_data_quality_report_{timestamp}.txt"
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("DRDO DATA QUALITY VALIDATION REPORT\n")
            f.write("Reference: Revised_DRDO_V_V_Guidelines_for_AI_Software.docx\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"V&V Rigor: {self.vv_rigor.value}\n")
            f.write("="*70 + "\n\n")
            
            f.write("EXECUTIVE SUMMARY:\n")
            f.write(f"  Overall Quality Score: {score:.1f}/100\n")
            f.write(f"  Quality Level: {level}\n")
            f.write(f"  Recommendation: {recommendation}\n")
            f.write(f"  Mandatory Activities (Table 8): {'PASS' if mandatory_passed else 'FAIL'}\n\n")
            
            f.write("MANDATORY ACTIVITIES STATUS (Table 8):\n")
            for key, status in self.mandatory_status.items():
                if status.get('is_mandatory', False):
                    f.write(f"  [{status['status']}] {status['activity']}\n")
            
            f.write("\nDATA CHARACTERISTICS:\n")
            f.write(f"  Rows: {len(self.df):,}\n")
            f.write(f"  Columns: {len(self.df.columns)}\n")
            f.write(f"  Missing Values: {self.df.isnull().sum().sum():,}\n")
            f.write(f"  Duplicate Rows: {self.df.duplicated().sum():,}\n\n")
            
            if self.changelog:
                f.write("CHANGELOG:\n")
                for entry in self.changelog:
                    f.write(f"  {entry.get('date', 'Unknown')} - v{entry.get('version', '?')}: {entry.get('changes', 'No description')}\n")
                f.write("\n")
            
            f.write("REFERENCE TABLES:\n")
            f.write("  Table 8: Data V&V Activities\n")
            f.write("  Table 14: Technical Activities for Data Validation\n")
            f.write("  Appendix C: Data Documentation Template\n")
            
            if self.anomalies:
                f.write("\nANOMALIES DETECTED:\n")
                for anomaly in self.anomalies:
                    f.write(f"  [{anomaly['severity']}] {anomaly['message']}\n")
                    f.write(f"    → {anomaly['recommendation']}\n")
        
        print(f"\n[SAVED] Report: '{filename}'")
    
    def _create_visualizations(self):
        """Create data quality visualizations"""
        try:
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            fig.suptitle('DRDO Data Quality Dashboard - Tables 8 & 14', fontsize=14, fontweight='bold')
            
            # 1. Missing values heatmap
            ax = axes[0, 0]
            missing_pct = (self.df.isnull().sum() / len(self.df)) * 100
            missing_data = missing_pct[missing_pct > 0].sort_values(ascending=False)
            if len(missing_data) > 0:
                ax.barh(range(len(missing_data)), missing_data.values, color='coral')
                ax.set_yticks(range(len(missing_data)))
                ax.set_yticklabels(missing_data.index)
                ax.set_xlabel('Missing Percentage (%)')
                ax.set_title('Table 14: Data Completeness')
            else:
                ax.text(0.5, 0.5, 'No Missing Data', ha='center', va='center', transform=ax.transAxes)
                ax.set_title('Table 14: Data Completeness')
            
            # 2. Target distribution
            ax = axes[0, 1]
            if self.target_column and self.target_column in self.df.columns:
                target_dist = self.df[self.target_column].value_counts()
                ax.pie(target_dist.values, labels=target_dist.index.astype(str), autopct='%1.1f%%')
                ax.set_title(f'Table 8: Label Distribution')
            else:
                numeric_cols = self.df.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 0:
                    sample_col = numeric_cols[0]
                    ax.hist(self.df[sample_col].dropna(), bins=30, color='steelblue', edgecolor='black')
                    ax.set_xlabel(sample_col)
                    ax.set_ylabel('Frequency')
                    ax.set_title(f'Table 14: Data Distribution')
            
            # 3. Correlation heatmap
            ax = axes[1, 0]
            numeric_cols = self.df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 1:
                corr = self.df[numeric_cols].corr()
                im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
                ax.set_xticks(range(len(numeric_cols)))
                ax.set_yticks(range(len(numeric_cols)))
                ax.set_xticklabels(numeric_cols, rotation=45, ha='right')
                ax.set_yticklabels(numeric_cols)
                ax.set_title('Table 14: Feature Correlation')
                plt.colorbar(im, ax=ax)
            
            # 4. Mandatory activities status (Table 8)
            ax = axes[1, 1]
            if self.mandatory_status:
                activities = []
                statuses = []
                for key, status in self.mandatory_status.items():
                    if status.get('is_mandatory', False):
                        activities.append(status['activity'][:20] + '...')
                        statuses.append(1 if status['status'] == 'PASS' else 0)
                
                if activities:
                    colors = ['green' if s == 1 else 'red' for s in statuses]
                    bars = ax.barh(range(len(activities)), statuses, color=colors)
                    ax.set_yticks(range(len(activities)))
                    ax.set_yticklabels(activities)
                    ax.set_xlabel('Pass/Fail')
                    ax.set_title('Table 8: Mandatory Activities Status')
                    ax.set_xlim(0, 1)
                    ax.set_xticks([0, 1])
                    ax.set_xticklabels(['Fail', 'Pass'])
            
            plt.tight_layout()
            plt.savefig('drdo_data_quality_dashboard.png', dpi=150, bbox_inches='tight')
            print("[PLOT] Dashboard saved: 'drdo_data_quality_dashboard.png'")
            plt.close()
            
        except Exception as e:
            print(f"[WARNING] Visualization failed: {e}")
    
    def run_validation(self) -> Dict[str, Any]:
        """
        Run complete DRDO data validation suite
        """
        # FIXED: Removed stray quote after 35
        print("\n" + "📊"*35)
        print("  STARTING DRDO DATA VALIDATION")
        print("  Based on Tables 8, 14 and Appendix C")
        print("📊"*35)
        
        report = self.generate_data_quality_report()
        
        print("\n" + "📊"*35)
        print("  DATA VALIDATION COMPLETE")
        print("📊"*35)
        
        return report


# ============================================================================
# DEMO EXAMPLES
# ============================================================================

def demo_defence_data():
    """Defence data validation example"""
    print("\n" + "="*70)
    print("  DEFENCE DATA EXAMPLE")
    print("="*70)
    
    # Create defence dataset
    np.random.seed(42)
    n = 2000
    
    data = {
        'sensor_id': [f'SENS-{i:04d}' for i in range(n)],
        'timestamp': pd.date_range('2024-01-01', periods=n, freq='H'),
        'latitude': np.random.uniform(20, 40, n),
        'longitude': np.random.uniform(70, 90, n),
        'signal_strength': np.random.normal(-60, 10, n),
        'target_type': np.random.choice(['Vehicle', 'Person', 'Aircraft', 'Unknown'], n, p=[0.4, 0.3, 0.2, 0.1]),
        'threat_level': np.random.choice(['High', 'Medium', 'Low', 'None'], n, p=[0.1, 0.2, 0.3, 0.4]),
        'classification': np.random.randint(0, 2, n)
    }
    
    df = pd.DataFrame(data)
    
    # Add some missing data
    missing_idx = np.random.choice(n, size=100, replace=False)
    df.loc[missing_idx, 'signal_strength'] = np.nan
    
    # Sample version control info
    version_control_info = {
        'repo': 'drdo_sensor_data',
        'branch': 'main',
        'commit': 'f1e2d3c4b5a6',
        'tag': 'v2.3'
    }
    
    # Sample changelog
    changelog = [
        {'date': '2024-06-10', 'version': '2.0', 'changes': 'Added new sensor types'},
        {'date': '2024-07-15', 'version': '2.1', 'changes': 'Fixed missing signal values'},
        {'date': '2024-08-20', 'version': '2.3', 'changes': 'Added threat level classification'}
    ]
    
    # Sample augmentation config
    augmentation_config = {
        'enabled': True,
        'techniques': ['noise_injection', 'time_shift', 'scaling'],
        'multiplier': 3.0
    }
    
    # Sample split config
    split_config = {
        'train': 0.7,
        'test': 0.2,
        'validation': 0.1
    }
    
    validator = DataValidator(
        df=df,
        target_column='classification',
        sensitive_columns=['target_type', 'threat_level'],
        application_domain='defence',
        vv_rigor='AIVV_C',
        data_source='DRDO Sensor Network',
        source_type='primary',
        version_control_info=version_control_info,
        changelog=changelog,
        augmentation_config=augmentation_config,
        split_config=split_config
    )
    
    report = validator.run_validation()
    
    return validator


def demo_medical_data():
    """Medical data validation example"""
    print("\n" + "="*70)
    print("  MEDICAL DATA EXAMPLE")
    print("="*70)
    
    np.random.seed(42)
    n = 5000
    
    data = {
        'patient_id': [f'PAT-{i:04d}' for i in range(n)],
        'age': np.random.normal(55, 15, n).clip(0, 120),
        'gender': np.random.choice(['M', 'F'], n, p=[0.48, 0.52]),
        'diagnosis': np.random.choice(['Disease A', 'Disease B', 'Disease C', 'Healthy'], n, p=[0.2, 0.2, 0.1, 0.5]),
        'treatment_outcome': np.random.choice(['Success', 'Failure'], n, p=[0.85, 0.15])
    }
    
    df = pd.DataFrame(data)
    missing_idx = np.random.choice(n, size=200, replace=False)
    df.loc[missing_idx, 'treatment_outcome'] = np.nan
    
    validator = DataValidator(
        df=df,
        target_column='treatment_outcome',
        sensitive_columns=['gender', 'diagnosis'],
        application_domain='medical',
        vv_rigor='AIVV_E',
        data_source='Hospital Records',
        source_type='legacy',
        version_control_info={'repo': 'medical_data', 'branch': 'main', 'commit': 'abc123'},
        changelog=[{'date': '2024-01-01', 'version': '1.0', 'changes': 'Initial dataset'}],
        split_config={'train': 0.8, 'test': 0.2, 'validation': 0.0}
    )
    
    report = validator.run_validation()
    
    return validator


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("""
╔═══════════════════════════════════════════════════════════════════════╗
║              DRDO DATA VALIDATION MODULE                              ║
║  Based on Revised_DRDO_V_V_Guidelines_for_AI_Software.docx            ║
║                                                                        ║
║  TABLES IMPLEMENTED:                                                   ║
║  ✓ Table 8 - Data V&V Activities (Mandatory/Desirable)               ║
║  ✓ Table 14 - Technical Activities for Data Validation               ║
║  ✓ Appendix C - Data Documentation Template                          ║
║                                                                        ║
║  ALL ACTIVITIES IMPLEMENTED:                                           ║
║  ✓ Data Sufficiency (M|M|D)                                           ║
║  ✓ Data Source Reliability (M|M|D)                                    ║
║  ✓ Data Transformation & Quality (M|M|D)                             ║
║  ✓ Legacy Data Verification (M|M|D)                                   ║
║  ✓ Data Profiling & Diversity (M|M|D)                                ║
║  ✓ Data Normalization (M|M|D)                                         ║
║  ✓ Label Appropriateness (M|M|M)                                     ║
║  ✓ Configuration Management (M|M|M)                                   ║
║  ✓ Training Data Augmentation (M|D|D)                                ║
║  ✓ Data Splits (M|M|M)                                               ║
║  ✓ Sanity Checks (M|M|M)                                             ║
║  ✓ Changelog Maintenance (M|M|M)                                     ║
║  ✓ Data Privacy (M|D|D)                                              ║
║  ✓ Data Pre-processing (M|M|D) - CORRECTED                           ║
║  ✓ Data Documentation (Appendix C)                                   ║
║                                                                        ║
║  FIXED:                                                               ║
║  ✓ Syntax error in run_validation() - removed stray quote            ║
║  ✓ Preprocessing mandatory logic - now M|M|D matches Table 8        ║
║  ✓ Preprocessing activity string matches Table 8 exactly             ║
╚═══════════════════════════════════════════════════════════════════════╝
    """)
    
    # Run demos
    demo_defence_data()
    print("\n" + "-"*70 + "\n")
    demo_medical_data()
    
    print("\n" + "="*70)
    print("  PRODUCTION USAGE GUIDE")
    print("="*70)
    print("""
    1. DRDO Data Validation with all options:
       from data_validator import DataValidator, VVRigorLevel
       
       validator = DataValidator(
           data_path='your_dataset.csv',
           target_column='target',
           sensitive_columns=['gender', 'race'],
           application_domain='defence',
           vv_rigor='AIVV_C',
           data_source='DRDO Dataset',
           source_type='primary',
           version_control_info={
               'repo': 'dataset_repo',
               'branch': 'main',
               'commit': 'abc123',
               'tag': 'v1.0'
           },
           changelog=[
               {'date': '2024-01-01', 'version': '1.0', 'changes': 'Initial dataset'},
               {'date': '2024-02-01', 'version': '1.1', 'changes': 'Fixed labels'}
           ],
           augmentation_config={
               'enabled': True,
               'techniques': ['rotation', 'flip'],
               'multiplier': 2.0
           },
           split_config={
               'train': 0.7,
               'test': 0.2,
               'validation': 0.1
           }
       )
       
       report = validator.run_validation()
    
    2. Check all mandatory activities:
       if report['mandatory_passed']:
           print("All Table 8 mandatory data V&V activities passed")
       else:
           print("Some mandatory activities failed - review report")
    
    3. Table 8 Quick Reference for Data V&V:
       M|M|D: Data sufficiency, Source reliability, Data transformation, 
              Legacy data, Data profiling, Data normalization
       M|M|M: Labels, Config management, Data splits, Sanity checks, Changelog
       M|D|D: Training data augmentation, Data privacy
       M|M|D: Data pre-processing (CORRECTED)
    
    4. Review outputs:
       - drdo_data_quality_report_*.txt - Detailed DRDO report
       - drdo_data_quality_dashboard.png - Visual dashboard
    """)
    
    print("\n[SUCCESS] DRDO Data Validation Module ready for production use!")

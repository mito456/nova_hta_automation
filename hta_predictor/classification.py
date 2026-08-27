"""Document classification and metadata enrichment for NICE HTA documents.

Rules-first architecture: deterministic path/filename-based classification with
LLM fallback only for ambiguous cases.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Optional

from .models import DocumentRecord


class LifecycleStage(str, Enum):
    PUBLISHED = "published"
    IN_DEVELOPMENT = "in_development"
    AWAITING_DEVELOPMENT = "awaiting_development"
    TOPIC_PRIORITISATION = "topic_prioritisation"
    GUIDELINE = "guideline"
    HEALTH_TECHNOLOGY_GUIDANCE = "health_technology_guidance"
    RULES = "rules"
    UNKNOWN = "unknown"


class DocumentType(str, Enum):
    FINAL_GUIDANCE = "final_guidance"
    DRAFT_GUIDANCE = "draft_guidance"
    INFORMATION_FOR_PUBLIC = "information_for_public"
    COMMITTEE_PAPERS = "committee_papers"
    FINAL_APPRAISAL_DETERMINATION = "final_appraisal_determination"
    APPRAISAL_CONSULTATION_DOCUMENT = "appraisal_consultation_document"
    FINAL_SCOPE = "final_scope"
    DRAFT_SCOPE = "draft_scope"
    STAKEHOLDER_COMMENTS = "stakeholder_comments"
    EQUALITY_IMPACT_ASSESSMENT = "equality_impact_assessment"
    RESOURCE_IMPACT = "resource_impact"
    IMPLEMENTATION_SUPPORT = "implementation_support"
    PROJECT_INFORMATION = "project_information"
    COMPANY_SUBMISSION = "company_submission"
    EVIDENCE_REVIEW = "evidence_review"
    RESEARCH = "research"
    STATISTICAL_DATA = "statistical_data"
    METHODOLOGY_RULES = "methodology_rules"
    ADMINISTRATIVE = "administrative"
    OTHER = "other"
    UNKNOWN = "unknown"


class DocumentRole(str, Enum):
    PRIMARY_DECISION = "primary_decision"
    PRIMARY_EVIDENCE = "primary_evidence"
    SUPPORTING_EVIDENCE = "supporting_evidence"
    BACKGROUND = "background"
    ADMINISTRATIVE = "administrative"
    UNKNOWN = "unknown"


class VersionStatus(str, Enum):
    FINAL = "final"
    DRAFT = "draft"
    CONSULTATION = "consultation"
    HISTORICAL = "historical"
    CURRENT = "current"
    UNKNOWN = "unknown"


class Confidentiality(str, Enum):
    PUBLIC = "public"
    NON_CONFIDENTIAL = "non_confidential"
    CONFIDENTIAL = "confidential"
    UNKNOWN = "unknown"


class Relevance(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    EXCLUDE = "exclude"
    UNKNOWN = "unknown"


class ClassificationMethod(str, Enum):
    RULE = "rule"
    LLM = "llm"
    HYBRID = "hybrid"


@dataclass
class ClassificationResult:
    """Result of a single classification rule."""
    value: str
    confidence: float
    reason: str


@dataclass
class ClassifiedDocument:
    """Fully classified document with all HTA metadata."""
    document_id: str
    appraisal_id: Optional[str] = None
    asset_name: Optional[str] = None
    therapy_area: str = "obesity_weight_management"
    lifecycle_stage: str = LifecycleStage.UNKNOWN.value
    document_type: str = DocumentType.UNKNOWN.value
    document_role: str = DocumentRole.UNKNOWN.value
    version_status: str = VersionStatus.UNKNOWN.value
    confidentiality: str = Confidentiality.UNKNOWN.value
    relevance: str = Relevance.UNKNOWN.value
    classification_method: str = ClassificationMethod.RULE.value
    classification_confidence: float = 0.0
    classification_status: str = "classified"
    needs_review: bool = False
    classification_issues: list[str] = field(default_factory=list)

    def as_json(self) -> dict:
        return asdict(self)


@dataclass
class ClassificationReport:
    """Aggregate classification statistics."""
    total_documents: int = 0
    classified_by_rules: int = 0
    classified_by_llm: int = 0
    classified_by_hybrid: int = 0
    needs_review: int = 0
    classification_failures: int = 0
    counts_by_document_type: dict[str, int] = field(default_factory=dict)
    counts_by_lifecycle_stage: dict[str, int] = field(default_factory=dict)
    counts_by_relevance: dict[str, int] = field(default_factory=dict)
    appraisal_ids_detected: list[str] = field(default_factory=list)
    assets_detected: list[str] = field(default_factory=list)
    conflicts_detected: int = 0

    def as_json(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Controlled vocabulary validation
# ---------------------------------------------------------------------------

def validate_lifecycle_stage(value: str) -> bool:
    return value in [e.value for e in LifecycleStage]


def validate_document_type(value: str) -> bool:
    return value in [e.value for e in DocumentType]


def validate_document_role(value: str) -> bool:
    return value in [e.value for e in DocumentRole]


def validate_version_status(value: str) -> bool:
    return value in [e.value for e in VersionStatus]


def validate_confidentiality(value: str) -> bool:
    return value in [e.value for e in Confidentiality]


def validate_relevance(value: str) -> bool:
    return value in [e.value for e in Relevance]


# ---------------------------------------------------------------------------
# Appraisal ID extraction
# ---------------------------------------------------------------------------

APPRAISAL_ID_PATTERN = re.compile(
    r'\b(?:TA|HTG|ID|GID-TA|TSID)\d+\b', re.IGNORECASE
)


def extract_appraisal_id(path: str) -> Optional[str]:
    """Extract appraisal ID from a path string.

    Looks for patterns like TA875, HTG293, ID6516, GID-TA12443, TSID12381.
    """
    matches = APPRAISAL_ID_PATTERN.findall(path)
    if matches:
        return matches[0].upper()
    return None


# ---------------------------------------------------------------------------
# Asset name extraction
# ---------------------------------------------------------------------------

def extract_asset_name(path: str, appraisal_id: Optional[str] = None) -> Optional[str]:
    """Extract asset (drug/technology) name from folder structure.

    The folder name typically contains "Drug Name (TA123)" format.
    We extract the part before the appraisal ID.
    """
    if not appraisal_id:
        return None

    parts = Path(path).parts
    # First check folder parts
    for part in parts:
        if appraisal_id in part:
            # Found the folder with the appraisal ID
            # Extract asset name: "Semaglutide (TA875)" -> "Semaglutide"
            # Also handle "Semaglutide 7.2mg (ID6699)" -> "Semaglutide 7.2mg"
            name_part = part.replace(appraisal_id, "").strip()
            name_part = name_part.strip("()[] -_")
            # Clean up common suffixes from HTML filenames
            name_part = re.sub(r'\s*_\s*Guidance\s*_\s*NICE\.html$', '', name_part)
            name_part = re.sub(r'\s*\[\s*\]', '', name_part)
            if name_part:
                return name_part

    # If not found in folders, check the filename
    filename = Path(path).name
    if appraisal_id in filename:
        name_part = filename.replace(appraisal_id, "").strip()
        name_part = name_part.strip("()[] -_")
        name_part = re.sub(r'\s*_\s*Guidance\s*_\s*NICE\.html$', '', name_part)
        name_part = re.sub(r'\s*\[\s*\]', '', name_part)
        if name_part:
            return name_part

    return None


# ---------------------------------------------------------------------------
# Lifecycle stage classification
# ---------------------------------------------------------------------------

LIFECYCLE_PATH_RULES = [
    # (path_pattern, LifecycleStage, confidence, reason)
    (r'Technology appraisal guidance/Published/', LifecycleStage.PUBLISHED, 0.95, "Published TA folder"),
    (r'Technology appraisal guidance/In Development/', LifecycleStage.IN_DEVELOPMENT, 0.95, "In Development TA folder"),
    (r'Technology appraisal guidance/Awaiting Development/', LifecycleStage.AWAITING_DEVELOPMENT, 0.95, "Awaiting Development TA folder"),
    (r'Technology appraisal guidance/Topic Prioritisation/', LifecycleStage.TOPIC_PRIORITISATION, 0.95, "Topic Prioritisation TA folder"),
    (r'NICE guidelines/', LifecycleStage.GUIDELINE, 0.9, "NICE guidelines folder"),
    (r'HeathTech guidance/', LifecycleStage.HEALTH_TECHNOLOGY_GUIDANCE, 0.9, "HealthTech guidance folder"),
    (r'[Rr]ules/', LifecycleStage.RULES, 0.9, "Rules folder"),
]


def classify_lifecycle_stage(relative_path: str) -> ClassificationResult:
    """Classify lifecycle stage from folder path."""
    for pattern, stage, conf, reason in LIFECYCLE_PATH_RULES:
        if re.search(pattern, relative_path):
            return ClassificationResult(value=stage.value, confidence=conf, reason=reason)
    return ClassificationResult(
        value=LifecycleStage.UNKNOWN.value,
        confidence=0.1,
        reason="No matching lifecycle folder pattern"
    )


# ---------------------------------------------------------------------------
# Document type classification
# ---------------------------------------------------------------------------

DOC_TYPE_PATH_RULES = [
    # (path_pattern, DocumentType, confidence, reason)
    # FILENAME-BASED RULES (must come first - more specific)
    (r'final.appraisal.determination|final-appraisal-determination', DocumentType.FINAL_APPRAISAL_DETERMINATION, 0.95, "Final appraisal determination"),
    (r'appraisal.consultation|appraisal-consultation', DocumentType.APPRAISAL_CONSULTATION_DOCUMENT, 0.95, "Appraisal consultation document"),
    (r'final.scope|final-scope', DocumentType.FINAL_SCOPE, 0.9, "Final scope document"),
    (r'draft.scope|draft-scope', DocumentType.DRAFT_SCOPE, 0.9, "Draft scope document"),
    (r'stakeholder.comments|stakeholder-comments|consultation.comments|consultation-comments', DocumentType.STAKEHOLDER_COMMENTS, 0.9, "Stakeholder/consultation comments"),
    (r'equality.impact|equality-impact', DocumentType.EQUALITY_IMPACT_ASSESSMENT, 0.9, "Equality impact assessment"),
    (r'resource.impact|resource-impact', DocumentType.RESOURCE_IMPACT, 0.9, "Resource impact document"),
    (r'implementation.support|implementation-support', DocumentType.IMPLEMENTATION_SUPPORT, 0.9, "Implementation support"),
    (r'company.submission|company-submission', DocumentType.COMPANY_SUBMISSION, 0.9, "Company submission in filename"),
    (r'committee.papers|committee-papers', DocumentType.COMMITTEE_PAPERS, 0.9, "Committee papers in filename"),
    (r'evidence.review|evidence-review', DocumentType.EVIDENCE_REVIEW, 0.85, "Evidence review"),
    (r'statistical.data|statistical-data', DocumentType.STATISTICAL_DATA, 0.85, "Statistical data"),
    (r'methodology|methodology.rules', DocumentType.METHODOLOGY_RULES, 0.8, "Methodology/rules document"),
    # FOLDER-BASED RULES (more general)
    # Guidance folder - final guidance documents
    (r'/Guidance/', DocumentType.FINAL_GUIDANCE, 0.9, "Final guidance document in Guidance folder"),
    # Draft guidance folder
    (r'Draft guidance/', DocumentType.DRAFT_GUIDANCE, 0.85, "Draft guidance document"),
    (r'Information for the public/', DocumentType.INFORMATION_FOR_PUBLIC, 0.95, "Information for the public folder"),
    (r'Information to the public/', DocumentType.INFORMATION_FOR_PUBLIC, 0.95, "Information to the public folder"),
    # In Development folders (must come before generic Project documents/)
    (r'In Development/.*/Project information', DocumentType.PROJECT_INFORMATION, 0.9, "In Development project info"),
    (r'In Development/.*/Project documents/.*\.pdf$', DocumentType.COMPANY_SUBMISSION, 0.7, "In Development company submission"),
    (r'In Development/.*/Project documents/.*\.docx$', DocumentType.ADMINISTRATIVE, 0.7, "In Development admin docx"),
    # Awaiting Development - project documents (must come before generic Project information/)
    (r'Awaiting Development/.*/Project information', DocumentType.PROJECT_INFORMATION, 0.9, "Awaiting Development project info"),
    (r'Awaiting Development/.*/[^/]+\.pdf$', DocumentType.COMPANY_SUBMISSION, 0.8, "Awaiting Development company submission PDF"),
    (r'Awaiting Development/.*/Notes/', DocumentType.OTHER, 0.85, "Awaiting Development notes"),
    # Generic folder patterns
    (r'Project information', DocumentType.PROJECT_INFORMATION, 0.9, "Project information folder"),
    (r'Project documents/', DocumentType.COMPANY_SUBMISSION, 0.7, "Project documents folder (likely company submission)"),
    # Evidence folder - evidence review
    (r'/Evidence/', DocumentType.EVIDENCE_REVIEW, 0.85, "Evidence folder"),
    (r'research/', DocumentType.RESEARCH, 0.7, "Research folder"),
    (r'Declaration of interests/', DocumentType.ADMINISTRATIVE, 0.8, "Declaration of interests"),
    (r'Invitation to participate/', DocumentType.ADMINISTRATIVE, 0.7, "Invitation to participate"),
    (r'Expected publication/', DocumentType.ADMINISTRATIVE, 0.7, "Expected publication folder"),
    (r'Topic prioritisation/', DocumentType.PROJECT_INFORMATION, 0.7, "Topic prioritisation folder"),
    (r'Topic selection/', DocumentType.COMPANY_SUBMISSION, 0.7, "Topic selection documents"),
    # Tools and Resources subfolders
    (r'Tools and [Rr]esources/Case studies/', DocumentType.OTHER, 0.8, "Case studies"),
    (r'Tools and [Rr]esources/Implementation [Ss]upport/', DocumentType.IMPLEMENTATION_SUPPORT, 0.8, "Implementation support"),
    (r'Tools and [Rr]esources/Resource impact/', DocumentType.RESOURCE_IMPACT, 0.9, "Resource impact"),
    (r'Tools and [Rr]esources/Summary versions/', DocumentType.OTHER, 0.8, "Summary versions"),
    (r'Tools and [Rr]esources/Education/', DocumentType.OTHER, 0.8, "Education"),
    (r'Tools and [Rr]esources/Audit and service improvement/', DocumentType.OTHER, 0.8, "Audit and service improvement"),
    (r'Tools and [Rr]esources/Commissioning support/', DocumentType.OTHER, 0.7, "Commissioning support"),
    # History folder subfolders
    (r'History/Draft guidance/', DocumentType.DRAFT_GUIDANCE, 0.85, "Draft guidance in History"),
    (r'History/Final draft guidance/', DocumentType.DRAFT_GUIDANCE, 0.8, "Final draft guidance in History"),
    (r'History/Final draft guidance 1/', DocumentType.DRAFT_GUIDANCE, 0.8, "Final draft guidance 1 in History"),
    (r'History/Expected publication/', DocumentType.ADMINISTRATIVE, 0.7, "Expected publication"),
    (r'History/Invitation to participate/', DocumentType.ADMINISTRATIVE, 0.7, "Invitation to participate"),
    (r'History/Declaration of interests/', DocumentType.ADMINISTRATIVE, 0.8, "Declaration of interests"),
    (r'History/Appeal/', DocumentType.OTHER, 0.8, "Appeal documents"),
    (r'History/Statement/', DocumentType.OTHER, 0.8, "Statement documents"),
    (r'History/Committee meetings/', DocumentType.COMMITTEE_PAPERS, 0.8, "Committee meetings"),
    # Awaiting Development - project documents and PDFs (must come before generic Notes/)
    (r'Awaiting Development/.*/Project information', DocumentType.PROJECT_INFORMATION, 0.9, "Awaiting Development project info"),
    (r'Awaiting Development/.*/[^/]+\.pdf$', DocumentType.COMPANY_SUBMISSION, 0.8, "Awaiting Development company submission PDF"),
    (r'Awaiting Development/.*/Notes/', DocumentType.OTHER, 0.85, "Awaiting Development notes"),
    # NICE guidelines specific folders
    (r'NICE guidelines/.*/Guidance/', DocumentType.FINAL_GUIDANCE, 0.9, "NICE guidelines Guidance folder"),
    (r'NICE guidelines/.*/Tools and [Rr]esources/Audit and service improvement/', DocumentType.OTHER, 0.8, "Audit and service improvement"),
    (r'NICE guidelines/.*/Tools and [Rr]esources/Case studies/', DocumentType.OTHER, 0.8, "Case studies"),
    (r'NICE guidelines/.*/Tools and [Rr]esources/Commissioning support/Research/', DocumentType.RESEARCH, 0.8, "Commissioning support research"),
    (r'NICE guidelines/.*/Tools and [Rr]esources/Commissioning support/', DocumentType.OTHER, 0.7, "Commissioning support"),
    (r'NICE guidelines/.*/Tools and [Rr]esources/Implementation support/', DocumentType.IMPLEMENTATION_SUPPORT, 0.85, "Implementation support"),
    (r'NICE guidelines/.*/Tools and [Rr]esources/Resource impact/', DocumentType.RESOURCE_IMPACT, 0.9, "Resource impact"),
    (r'NICE guidelines/.*/Tools and [Rr]esources/Summary versions/', DocumentType.OTHER, 0.8, "Summary versions"),
    (r'NICE guidelines/.*/Tools and [Rr]esources/Education/', DocumentType.OTHER, 0.8, "Education"),
    (r'NICE guidelines/.*/Information for the public/', DocumentType.INFORMATION_FOR_PUBLIC, 0.95, "NICE guidelines public info"),
    # In Development folders (must come before generic Notes/)
    (r'In Development/.*/Project information', DocumentType.PROJECT_INFORMATION, 0.9, "In Development project info"),
    (r'In Development/.*/Project documents/.*\.pdf$', DocumentType.COMPANY_SUBMISSION, 0.7, "In Development company submission"),
    (r'In Development/.*/Project documents/.*\.docx$', DocumentType.ADMINISTRATIVE, 0.7, "In Development admin docx"),
    # Generic folder patterns
    (r'Notes/', DocumentType.OTHER, 0.6, "Notes folder"),
]


def classify_document_type(relative_path: str, filename: str) -> ClassificationResult:
    """Classify document type from path and filename."""
    # relative_path already includes the filename, so use it directly
    combined = relative_path.lower()
    for pattern, dtype, conf, reason in DOC_TYPE_PATH_RULES:
        if re.search(pattern, combined, re.IGNORECASE):
            return ClassificationResult(value=dtype.value, confidence=conf, reason=reason)
    return ClassificationResult(
        value=DocumentType.UNKNOWN.value,
        confidence=0.1,
        reason="No matching document type pattern"
    )


# ---------------------------------------------------------------------------
# Document role classification
# ---------------------------------------------------------------------------

DOC_ROLE_RULES = [
    # (doc_type_pattern, lifecycle_pattern, DocumentRole, confidence, reason)
    (DocumentType.FINAL_GUIDANCE.value, None, DocumentRole.PRIMARY_DECISION, 0.95, "Final guidance is primary decision"),
    (DocumentType.FINAL_APPRAISAL_DETERMINATION.value, None, DocumentRole.PRIMARY_DECISION, 0.95, "FAD is primary decision"),
    (DocumentType.COMMITTEE_PAPERS.value, None, DocumentRole.PRIMARY_EVIDENCE, 0.9, "Committee papers are primary evidence"),
    (DocumentType.APPRAISAL_CONSULTATION_DOCUMENT.value, None, DocumentRole.PRIMARY_EVIDENCE, 0.9, "ACD is primary evidence"),
    (DocumentType.FINAL_SCOPE.value, None, DocumentRole.PRIMARY_EVIDENCE, 0.85, "Final scope is primary evidence"),
    (DocumentType.DRAFT_SCOPE.value, None, DocumentRole.SUPPORTING_EVIDENCE, 0.8, "Draft scope is supporting"),
    (DocumentType.EVIDENCE_REVIEW.value, None, DocumentRole.PRIMARY_EVIDENCE, 0.9, "Evidence review is primary evidence"),
    (DocumentType.COMPANY_SUBMISSION.value, None, DocumentRole.PRIMARY_EVIDENCE, 0.9, "Company submission is primary evidence"),
    (DocumentType.RESOURCE_IMPACT.value, None, DocumentRole.SUPPORTING_EVIDENCE, 0.85, "Resource impact is supporting"),
    (DocumentType.IMPLEMENTATION_SUPPORT.value, None, DocumentRole.SUPPORTING_EVIDENCE, 0.8, "Implementation support is supporting"),
    (DocumentType.INFORMATION_FOR_PUBLIC.value, None, DocumentRole.BACKGROUND, 0.9, "Public info is background"),
    (DocumentType.EQUALITY_IMPACT_ASSESSMENT.value, None, DocumentRole.SUPPORTING_EVIDENCE, 0.8, "EIA is supporting"),
    (DocumentType.STAKEHOLDER_COMMENTS.value, None, DocumentRole.SUPPORTING_EVIDENCE, 0.8, "Stakeholder comments are supporting"),
    (DocumentType.PROJECT_INFORMATION.value, None, DocumentRole.BACKGROUND, 0.8, "Project info is background"),
    (DocumentType.METHODOLOGY_RULES.value, None, DocumentRole.BACKGROUND, 0.8, "Methodology is background"),
    (DocumentType.RESEARCH.value, None, DocumentRole.BACKGROUND, 0.7, "Research is background"),
    (DocumentType.STATISTICAL_DATA.value, None, DocumentRole.SUPPORTING_EVIDENCE, 0.7, "Statistical data is supporting"),
    (DocumentType.OTHER.value, LifecycleStage.GUIDELINE.value, DocumentRole.BACKGROUND, 0.7, "NICE guidelines other docs background"),
    (DocumentType.OTHER.value, LifecycleStage.HEALTH_TECHNOLOGY_GUIDANCE.value, DocumentRole.BACKGROUND, 0.7, "HealthTech other docs background"),
    (DocumentType.OTHER.value, LifecycleStage.PUBLISHED.value, DocumentRole.SUPPORTING_EVIDENCE, 0.8, "Published other docs supporting evidence"),
    (DocumentType.OTHER.value, LifecycleStage.AWAITING_DEVELOPMENT.value, DocumentRole.BACKGROUND, 0.7, "Awaiting development other docs background"),
    (None, LifecycleStage.PUBLISHED.value, DocumentRole.PRIMARY_DECISION, 0.5, "Published docs default to primary"),
]


def classify_document_role(doc_type: str, lifecycle_stage: str) -> ClassificationResult:
    """Classify document role based on type and lifecycle."""
    for dtype_pattern, lifecycle_pattern, role, conf, reason in DOC_ROLE_RULES:
        type_match = dtype_pattern is None or dtype_pattern == doc_type
        lifecycle_match = lifecycle_pattern is None or lifecycle_pattern == lifecycle_stage
        if type_match and lifecycle_match:
            return ClassificationResult(value=role.value, confidence=conf, reason=reason)
    return ClassificationResult(
        value=DocumentRole.UNKNOWN.value,
        confidence=0.1,
        reason="No matching role rule"
    )


# ---------------------------------------------------------------------------
# Version status classification
# ---------------------------------------------------------------------------

def classify_version_status(relative_path: str, doc_type: str) -> ClassificationResult:
    """Classify version status from path and document type."""
    combined = relative_path.lower()
    
    # First check specific path patterns that override document type
    # History folder draft guidance -> historical
    if doc_type in [DocumentType.DRAFT_GUIDANCE.value, DocumentType.DRAFT_SCOPE.value] and '/history/' in combined:
        return ClassificationResult(value=VersionStatus.HISTORICAL.value, confidence=0.9, reason="Draft guidance in History folder is historical")
    
    # Then check document type - most reliable indicator
    if doc_type in [DocumentType.FINAL_GUIDANCE.value, DocumentType.FINAL_APPRAISAL_DETERMINATION.value,
                    DocumentType.FINAL_SCOPE.value]:
        # For NICE guidelines, final guidance is "current" not "final"
        if 'NICE guidelines' in relative_path:
            return ClassificationResult(value=VersionStatus.CURRENT.value, confidence=0.85, reason="NICE guidelines final guidance is current")
        return ClassificationResult(value=VersionStatus.FINAL.value, confidence=0.9, reason="Document type implies final")
    if doc_type in [DocumentType.DRAFT_GUIDANCE.value, DocumentType.DRAFT_SCOPE.value]:
        return ClassificationResult(value=VersionStatus.DRAFT.value, confidence=0.9, reason="Document type implies draft")
    if doc_type == DocumentType.APPRAISAL_CONSULTATION_DOCUMENT.value:
        return ClassificationResult(value=VersionStatus.CONSULTATION.value, confidence=0.9, reason="Document type implies consultation")
    
    # Then check path patterns
    VERSION_RULES = [
        (r'final.guidance|final-guidance|Final guidance', VersionStatus.FINAL, 0.95, "Final guidance in path"),
        (r'draft.guidance|draft-guidance|Draft guidance', VersionStatus.DRAFT, 0.9, "Draft guidance in path"),
        (r'consultation|appraisal.consultation|appraisal-consultation', VersionStatus.CONSULTATION, 0.9, "Consultation in path"),
        (r'/History/', VersionStatus.HISTORICAL, 0.85, "History folder"),
        (r'/Published/', VersionStatus.CURRENT, 0.7, "Published folder implies current"),
        (r'/In Development/', VersionStatus.DRAFT, 0.7, "In Development implies draft"),
        (r'/Awaiting Development/', VersionStatus.DRAFT, 0.7, "Awaiting Development implies draft"),
        (r'/Topic Prioritisation/', VersionStatus.DRAFT, 0.7, "Topic Prioritisation implies draft"),
        # NICE guidelines folders
        (r'NICE guidelines/.*/Guidance/', VersionStatus.CURRENT, 0.8, "NICE guidelines Guidance folder"),
        (r'NICE guidelines/.*/Tools and [Rr]esources/', VersionStatus.CURRENT, 0.7, "NICE guidelines Tools and Resources"),
        (r'NICE guidelines/.*/Information for the public/', VersionStatus.CURRENT, 0.8, "NICE guidelines public info"),
    ]
    
    for pattern, vstatus, conf, reason in VERSION_RULES:
        if re.search(pattern, combined, re.IGNORECASE):
            return ClassificationResult(value=vstatus.value, confidence=conf, reason=reason)
    
    # Default for NICE guidelines: current
    if 'NICE guidelines' in relative_path:
        return ClassificationResult(value=VersionStatus.CURRENT.value, confidence=0.5, reason="NICE guidelines default current")
    # Default for Topic Prioritisation: draft
    if 'Topic Prioritisation' in relative_path:
        return ClassificationResult(value=VersionStatus.DRAFT.value, confidence=0.5, reason="Topic Prioritisation default draft")
    return ClassificationResult(
        value=VersionStatus.UNKNOWN.value,
        confidence=0.1,
        reason="No matching version pattern"
    )


# ---------------------------------------------------------------------------
# Confidentiality classification
# ---------------------------------------------------------------------------

CONFIDENTIALITY_RULES = [
    (r'non.conf|non-conf|NON-CONF', Confidentiality.NON_CONFIDENTIAL, 0.95, "NON-CONF in filename"),
    (r'confidential|CONF', Confidentiality.CONFIDENTIAL, 0.9, "Confidential marker"),
    (r'Information for the public|Information to the public', Confidentiality.PUBLIC, 0.85, "Public info folder"),
    (r'public|Public', Confidentiality.PUBLIC, 0.8, "Public marker"),
]


def classify_confidentiality(relative_path: str, filename: str) -> ClassificationResult:
    """Classify confidentiality from path and filename."""
    combined = relative_path.lower()
    for pattern, conf, confidence, reason in CONFIDENTIALITY_RULES:
        if re.search(pattern, combined, re.IGNORECASE):
            return ClassificationResult(value=conf.value, confidence=confidence, reason=reason)
    # Default: most NICE documents are public
    return ClassificationResult(
        value=Confidentiality.PUBLIC.value,
        confidence=0.6,
        reason="Default: NICE documents typically public"
    )


# ---------------------------------------------------------------------------
# Relevance classification
# ---------------------------------------------------------------------------

RELEVANCE_RULES = [
    # (doc_type_pattern, lifecycle_pattern, Relevance, confidence, reason)
    (DocumentType.FINAL_GUIDANCE.value, None, Relevance.HIGH, 0.95, "Final guidance is high relevance"),
    (DocumentType.FINAL_APPRAISAL_DETERMINATION.value, None, Relevance.HIGH, 0.95, "FAD is high relevance"),
    (DocumentType.APPRAISAL_CONSULTATION_DOCUMENT.value, None, Relevance.HIGH, 0.9, "ACD is high relevance"),
    (DocumentType.COMMITTEE_PAPERS.value, None, Relevance.HIGH, 0.9, "Committee papers high relevance"),
    (DocumentType.FINAL_SCOPE.value, None, Relevance.HIGH, 0.85, "Final scope high relevance"),
    (DocumentType.COMPANY_SUBMISSION.value, None, Relevance.HIGH, 0.9, "Company submission high relevance"),
    (DocumentType.EVIDENCE_REVIEW.value, None, Relevance.HIGH, 0.9, "Evidence review high relevance"),
    (DocumentType.RESOURCE_IMPACT.value, None, Relevance.HIGH, 0.85, "Resource impact high relevance"),
    (DocumentType.IMPLEMENTATION_SUPPORT.value, None, Relevance.MEDIUM, 0.8, "Implementation support medium"),
    (DocumentType.INFORMATION_FOR_PUBLIC.value, None, Relevance.MEDIUM, 0.8, "Public info medium"),
    (DocumentType.EQUALITY_IMPACT_ASSESSMENT.value, None, Relevance.MEDIUM, 0.75, "EIA medium"),
    (DocumentType.DRAFT_GUIDANCE.value, None, Relevance.MEDIUM, 0.8, "Draft guidance medium"),
    (DocumentType.DRAFT_SCOPE.value, None, Relevance.MEDIUM, 0.75, "Draft scope medium"),
    # Topic prioritisation project information is low relevance (must come before general PROJECT_INFORMATION)
    (DocumentType.PROJECT_INFORMATION.value, LifecycleStage.TOPIC_PRIORITISATION.value, Relevance.LOW, 0.7, "Topic prioritisation project info low relevance"),
    (DocumentType.PROJECT_INFORMATION.value, None, Relevance.MEDIUM, 0.7, "Project info medium"),
    (DocumentType.STAKEHOLDER_COMMENTS.value, None, Relevance.MEDIUM, 0.7, "Stakeholder comments medium"),
    (DocumentType.METHODOLOGY_RULES.value, None, Relevance.LOW, 0.7, "Methodology low"),
    (DocumentType.RESEARCH.value, None, Relevance.LOW, 0.6, "Research low"),
    (DocumentType.STATISTICAL_DATA.value, None, Relevance.LOW, 0.6, "Statistical data low"),
    (DocumentType.ADMINISTRATIVE.value, None, Relevance.EXCLUDE, 0.9, "Administrative exclude"),
    # NICE guidelines: other docs in guideline lifecycle are medium relevance
    (DocumentType.OTHER.value, LifecycleStage.GUIDELINE.value, Relevance.MEDIUM, 0.7, "NICE guidelines other docs medium relevance"),
    (DocumentType.OTHER.value, LifecycleStage.HEALTH_TECHNOLOGY_GUIDANCE.value, Relevance.MEDIUM, 0.7, "HealthTech guidance other docs medium relevance"),
    (DocumentType.OTHER.value, LifecycleStage.PUBLISHED.value, Relevance.HIGH, 0.8, "Published other docs high relevance"),
    (None, LifecycleStage.AWAITING_DEVELOPMENT.value, Relevance.MEDIUM, 0.6, "Awaiting development medium"),
    (None, LifecycleStage.TOPIC_PRIORITISATION.value, Relevance.LOW, 0.6, "Topic prioritisation low"),
    (None, LifecycleStage.IN_DEVELOPMENT.value, Relevance.MEDIUM, 0.6, "In development medium"),
    (None, LifecycleStage.PUBLISHED.value, Relevance.HIGH, 0.8, "Published lifecycle high relevance"),
]


def classify_relevance(doc_type: str, lifecycle_stage: str) -> ClassificationResult:
    """Classify relevance based on document type and lifecycle."""
    for dtype_pattern, lifecycle_pattern, rel, conf, reason in RELEVANCE_RULES:
        type_match = dtype_pattern is None or dtype_pattern == doc_type
        lifecycle_match = lifecycle_pattern is None or lifecycle_pattern == lifecycle_stage
        if type_match and lifecycle_match:
            return ClassificationResult(value=rel.value, confidence=conf, reason=reason)
    return ClassificationResult(
        value=Relevance.UNKNOWN.value,
        confidence=0.1,
        reason="No matching relevance rule"
    )


# ---------------------------------------------------------------------------
# Main classification orchestrator
# ---------------------------------------------------------------------------

CONFIDENCE_THRESHOLD = 0.7


def classify_document(doc: DocumentRecord) -> ClassifiedDocument:
    """Run full rules-based classification on a document."""
    classified = ClassifiedDocument(document_id=doc.document_id)

    # 1. Extract appraisal ID and asset name from path
    classified.appraisal_id = extract_appraisal_id(doc.relative_path)
    classified.asset_name = extract_asset_name(doc.relative_path, classified.appraisal_id)

    # 2. Classify lifecycle stage
    lifecycle_result = classify_lifecycle_stage(doc.relative_path)
    classified.lifecycle_stage = lifecycle_result.value

    # 3. Classify document type
    doc_type_result = classify_document_type(doc.relative_path, doc.filename)
    classified.document_type = doc_type_result.value

    # 4. Classify document role (depends on type + lifecycle)
    role_result = classify_document_role(classified.document_type, classified.lifecycle_stage)
    classified.document_role = role_result.value

    # 5. Classify version status (depends on path + type)
    version_result = classify_version_status(doc.relative_path, classified.document_type)
    classified.version_status = version_result.value

    # 6. Classify confidentiality
    conf_result = classify_confidentiality(doc.relative_path, doc.filename)
    classified.confidentiality = conf_result.value

    # 7. Classify relevance (depends on type + lifecycle)
    relevance_result = classify_relevance(classified.document_type, classified.lifecycle_stage)
    classified.relevance = relevance_result.value

    # 8. Compute overall confidence and method
    confidences = [
        lifecycle_result.confidence,
        doc_type_result.confidence,
        role_result.confidence,
        version_result.confidence,
        conf_result.confidence,
        relevance_result.confidence,
    ]
    classified.classification_confidence = sum(confidences) / len(confidences)

    # Determine method: use average confidence for threshold
    # Key fields (lifecycle, document_type) must have reasonable confidence
    key_confidences = [lifecycle_result.confidence, doc_type_result.confidence]
    avg_confidence = classified.classification_confidence
    min_key_conf = min(key_confidences)

    if avg_confidence >= CONFIDENCE_THRESHOLD and min_key_conf >= 0.5:
        classified.classification_method = ClassificationMethod.RULE.value
    else:
        classified.classification_method = ClassificationMethod.HYBRID.value
        classified.needs_review = True
        classified.classification_issues.append(f"Low confidence: {classified.classification_confidence:.2f}")

    # Validate controlled vocabularies
    _validate_classified(classified)

    return classified


def _validate_classified(classified: ClassifiedDocument) -> None:
    """Validate controlled vocabularies and add issues."""
    if not validate_lifecycle_stage(classified.lifecycle_stage):
        classified.classification_issues.append(f"Invalid lifecycle_stage: {classified.lifecycle_stage}")
        classified.needs_review = True
    if not validate_document_type(classified.document_type):
        classified.classification_issues.append(f"Invalid document_type: {classified.document_type}")
        classified.needs_review = True
    if not validate_document_role(classified.document_role):
        classified.classification_issues.append(f"Invalid document_role: {classified.document_role}")
        classified.needs_review = True
    if not validate_version_status(classified.version_status):
        classified.classification_issues.append(f"Invalid version_status: {classified.version_status}")
        classified.needs_review = True
    if not validate_confidentiality(classified.confidentiality):
        classified.classification_issues.append(f"Invalid confidentiality: {classified.confidentiality}")
        classified.needs_review = True
    if not validate_relevance(classified.relevance):
        classified.classification_issues.append(f"Invalid relevance: {classified.relevance}")
        classified.needs_review = True

    # Cross-validation rules
    if classified.lifecycle_stage == LifecycleStage.PUBLISHED.value and classified.document_type == DocumentType.DRAFT_GUIDANCE.value:
        classified.classification_issues.append("Published TA with draft guidance type - conflict")
        classified.needs_review = True
        classified.conflicts_detected = 1

    if classified.lifecycle_stage == LifecycleStage.RULES.value and classified.asset_name:
        classified.classification_issues.append("Rules document has asset name - unexpected")
        classified.needs_review = True

    if classified.classification_issues:
        classified.classification_status = "needs_review"
    else:
        classified.classification_status = "classified"


# ---------------------------------------------------------------------------
# LLM fallback stub
# ---------------------------------------------------------------------------

def llm_fallback_classify(doc: DocumentRecord, rule_result: ClassifiedDocument) -> ClassifiedDocument:
    """LLM fallback for ambiguous classifications (stub).

    In production, this would call an LLM with the document context.
    For now, returns the rule result with method=llm.
    """
    # TODO: Implement actual LLM call with structured output
    # For now, just mark as hybrid and keep rule results
    result = ClassifiedDocument(
        document_id=doc.document_id,
        appraisal_id=rule_result.appraisal_id,
        asset_name=rule_result.asset_name,
        therapy_area=rule_result.therapy_area,
        lifecycle_stage=rule_result.lifecycle_stage,
        document_type=rule_result.document_type,
        document_role=rule_result.document_role,
        version_status=rule_result.version_status,
        confidentiality=rule_result.confidentiality,
        relevance=rule_result.relevance,
        classification_method=ClassificationMethod.LLM.value,
        classification_confidence=rule_result.classification_confidence,
        classification_status="llm_classified",
        needs_review=True,
        classification_issues=["LLM fallback used (stub)"]
    )
    return result


def run_classification(
    documents: list[DocumentRecord],
    rules_only: bool = False,
    use_llm_fallback: bool = True,
) -> tuple[list[ClassifiedDocument], ClassificationReport]:
    """Run classification on all documents."""
    classified_docs = []
    report = ClassificationReport()
    report.total_documents = len(documents)

    for doc in documents:
        # Rule-based classification
        classified = classify_document(doc)

        # Track method
        if classified.classification_method == ClassificationMethod.RULE.value:
            report.classified_by_rules += 1
        elif classified.classification_method == ClassificationMethod.HYBRID.value:
            report.classified_by_hybrid += 1
            if use_llm_fallback and not rules_only:
                classified = llm_fallback_classify(doc, classified)
                report.classified_by_llm += 1
                report.classified_by_hybrid -= 1

        if classified.needs_review:
            report.needs_review += 1

        # Update counts
        report.counts_by_document_type[classified.document_type] = \
            report.counts_by_document_type.get(classified.document_type, 0) + 1
        report.counts_by_lifecycle_stage[classified.lifecycle_stage] = \
            report.counts_by_lifecycle_stage.get(classified.lifecycle_stage, 0) + 1
        report.counts_by_relevance[classified.relevance] = \
            report.counts_by_relevance.get(classified.relevance, 0) + 1

        if classified.appraisal_id:
            report.appraisal_ids_detected.append(classified.appraisal_id)
        if classified.asset_name:
            report.assets_detected.append(classified.asset_name)
        if classified.classification_issues:
            report.conflicts_detected += 1

        classified_docs.append(classified)

    # Deduplicate
    report.appraisal_ids_detected = list(set(report.appraisal_ids_detected))
    report.assets_detected = list(set(report.assets_detected))

    return classified_docs, report
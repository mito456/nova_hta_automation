"""Tests for document classification and metadata enrichment."""

from __future__ import annotations

import pytest

from hta_predictor.classification import (
    APPRAISAL_ID_PATTERN,
    ClassifiedDocument,
    ClassificationMethod,
    ClassificationReport,
    Confidentiality,
    DocumentRole,
    DocumentType,
    LifecycleStage,
    Relevance,
    VersionStatus,
    classify_confidentiality,
    classify_document,
    classify_document_role,
    classify_document_type,
    classify_lifecycle_stage,
    classify_relevance,
    classify_version_status,
    extract_appraisal_id,
    extract_asset_name,
    llm_fallback_classify,
    run_classification,
    validate_confidentiality,
    validate_document_role,
    validate_document_type,
    validate_lifecycle_stage,
    validate_relevance,
    validate_version_status,
)
from hta_predictor.models import DocumentRecord


class TestAppraisalIdExtraction:
    """Tests for appraisal ID extraction."""

    def test_ta_id(self):
        path = "Technology appraisal guidance/Published/Semaglutide (TA875)/Guidance/doc.pdf"
        assert extract_appraisal_id(path) == "TA875"

    def test_htg_id(self):
        path = "HeathTech guidance/Laparoscopic gastric plication (HTG293)/Guidance/doc.pdf"
        assert extract_appraisal_id(path) == "HTG293"

    def test_id_id(self):
        path = "Technology appraisal guidance/In Development/Orforglipron (ID6516)/Project info/doc.pdf"
        assert extract_appraisal_id(path) == "ID6516"

    def test_gid_ta_id(self):
        path = "Technology appraisal guidance/Awaiting Development/Project information _ Cagrilintide–semaglutide for managing overweight and obesity [GID-TA12443] _ Guidance _ NICE.html"
        assert extract_appraisal_id(path) == "GID-TA12443"

    def test_tsid_id(self):
        path = "Technology appraisal guidance/Topic Prioritisation/Project information _ Semaglutide for treating obesity-related heart failure with preserved ejection fraction [TSID11788] _ Guidance _ NICE.html"
        assert extract_appraisal_id(path) == "TSID11788"

    def test_no_id(self):
        path = "NICE guidelines/Overweight and obesity management/Guidance/doc.pdf"
        assert extract_appraisal_id(path) is None


class TestAssetNameExtraction:
    """Tests for asset name extraction."""

    def test_semaglutide_ta875(self):
        path = "Technology appraisal guidance/Published/Semaglutide (TA875)/Guidance/doc.pdf"
        assert extract_asset_name(path, "TA875") == "Semaglutide"

    def test_semaglutide_7_2mg(self):
        path = "Technology appraisal guidance/In Development/Semaglutide 7.2mg (ID6699)/Project info/doc.pdf"
        assert extract_asset_name(path, "ID6699") == "Semaglutide 7.2mg"

    def test_laparoscopic(self):
        path = "HeathTech guidance/Laparoscopic gastric plication (HTG293)/Guidance/doc.pdf"
        assert extract_asset_name(path, "HTG293") == "Laparoscopic gastric plication"

    def test_orforglipron_sleep_apnoea(self):
        path = "Technology appraisal guidance/Awaiting Development/Orforglipron sleep apnoea (ID6706)/doc.pdf"
        assert extract_asset_name(path, "ID6706") == "Orforglipron sleep apnoea"

    def test_none_when_no_appraisal_id(self):
        path = "NICE guidelines/Overweight and obesity management/Guidance/doc.pdf"
        assert extract_asset_name(path, None) is None

    def test_cleans_html_suffix(self):
        path = "Technology appraisal guidance/Awaiting Development/Project information _ Cagrilintide–semaglutide for managing overweight and obesity [GID-TA12443] _ Guidance _ NICE.html"
        result = extract_asset_name(path, "GID-TA12443")
        assert result == "Project information _ Cagrilintide–semaglutide for managing overweight and obesity"


class TestLifecycleStageClassification:
    """Tests for lifecycle stage classification."""

    def test_published_ta(self):
        path = "Technology appraisal guidance/Published/Semaglutide (TA875)/Guidance/doc.pdf"
        result = classify_lifecycle_stage(path)
        assert result.value == LifecycleStage.PUBLISHED.value
        assert result.confidence >= 0.9

    def test_in_development_ta(self):
        path = "Technology appraisal guidance/In Development/Orforglipron (ID6516)/Project info/doc.pdf"
        result = classify_lifecycle_stage(path)
        assert result.value == LifecycleStage.IN_DEVELOPMENT.value
        assert result.confidence >= 0.9

    def test_awaiting_development_ta(self):
        path = "Technology appraisal guidance/Awaiting Development/Survodutide (ID6752)/doc.pdf"
        result = classify_lifecycle_stage(path)
        assert result.value == LifecycleStage.AWAITING_DEVELOPMENT.value
        assert result.confidence >= 0.9

    def test_topic_prioritisation_ta(self):
        path = "Technology appraisal guidance/Topic Prioritisation/Project information _ TSID11788.html"
        result = classify_lifecycle_stage(path)
        assert result.value == LifecycleStage.TOPIC_PRIORITISATION.value
        assert result.confidence >= 0.9

    def test_nice_guideline(self):
        path = "NICE guidelines/Overweight and obesity management/Guidance/doc.pdf"
        result = classify_lifecycle_stage(path)
        assert result.value == LifecycleStage.GUIDELINE.value
        assert result.confidence >= 0.85

    def test_health_tech_guidance(self):
        path = "HeathTech guidance/Laparoscopic gastric plication (HTG293)/Guidance/doc.pdf"
        result = classify_lifecycle_stage(path)
        assert result.value == LifecycleStage.HEALTH_TECHNOLOGY_GUIDANCE.value
        assert result.confidence >= 0.85

    def test_unknown(self):
        path = "Some/Random/Path/doc.pdf"
        result = classify_lifecycle_stage(path)
        assert result.value == LifecycleStage.UNKNOWN.value
        assert result.confidence <= 0.2


class TestDocumentTypeClassification:
    """Tests for document type classification."""

    def test_final_guidance(self):
        path = "Technology appraisal guidance/Published/Semaglutide (TA875)/Guidance/doc.pdf"
        result = classify_document_type(path, "doc.pdf")
        assert result.value == DocumentType.FINAL_GUIDANCE.value
        assert result.confidence >= 0.8

    def test_draft_guidance(self):
        path = "Technology appraisal guidance/Published/Semaglutide (TA875)/History/Draft guidance/doc.pdf"
        result = classify_document_type(path, "doc.pdf")
        assert result.value == DocumentType.DRAFT_GUIDANCE.value
        assert result.confidence >= 0.8

    def test_information_for_public(self):
        path = "Technology appraisal guidance/Published/Semaglutide (TA875)/Information for the public/doc.pdf"
        result = classify_document_type(path, "doc.pdf")
        assert result.value == DocumentType.INFORMATION_FOR_PUBLIC.value
        assert result.confidence >= 0.9

    def test_committee_papers(self):
        path = "Technology appraisal guidance/Published/Semaglutide (TA875)/Evidence/committee-papers.pdf"
        result = classify_document_type(path, "committee-papers.pdf")
        assert result.value == DocumentType.COMMITTEE_PAPERS.value
        assert result.confidence >= 0.85

    def test_final_appraisal_determination(self):
        path = "Technology appraisal guidance/Published/Semaglutide (TA875)/History/Final draft guidance/final-appraisal-determination.pdf"
        result = classify_document_type(path, "final-appraisal-determination.pdf")
        assert result.value == DocumentType.FINAL_APPRAISAL_DETERMINATION.value
        assert result.confidence >= 0.9

    def test_appraisal_consultation_document(self):
        path = "Technology appraisal guidance/Published/Semaglutide (TA875)/History/Draft guidance/appraisal-consultation.pdf"
        result = classify_document_type(path, "appraisal-consultation.pdf")
        assert result.value == DocumentType.APPRAISAL_CONSULTATION_DOCUMENT.value
        assert result.confidence >= 0.9

    def test_final_scope(self):
        path = "Technology appraisal guidance/Published/Semaglutide (TA875)/History/Invitation to participate/final-scope.pdf"
        result = classify_document_type(path, "final-scope.pdf")
        assert result.value == DocumentType.FINAL_SCOPE.value
        assert result.confidence >= 0.85

    def test_draft_scope(self):
        path = "Technology appraisal guidance/Published/Semaglutide (TA875)/History/Draft Scope Documents/draft-scope.pdf"
        result = classify_document_type(path, "draft-scope.pdf")
        assert result.value == DocumentType.DRAFT_SCOPE.value
        assert result.confidence >= 0.85

    def test_stakeholder_comments(self):
        path = "Technology appraisal guidance/Published/Semaglutide (TA875)/History/Invitation to participate/consultation-comments.pdf"
        result = classify_document_type(path, "consultation-comments.pdf")
        assert result.value == DocumentType.STAKEHOLDER_COMMENTS.value
        assert result.confidence >= 0.85

    def test_equality_impact_assessment(self):
        path = "Technology appraisal guidance/Published/Semaglutide (TA875)/History/Invitation to participate/equality-impact.pdf"
        result = classify_document_type(path, "equality-impact.pdf")
        assert result.value == DocumentType.EQUALITY_IMPACT_ASSESSMENT.value
        assert result.confidence >= 0.85

    def test_resource_impact(self):
        path = "Technology appraisal guidance/Published/Semaglutide (TA875)/Tools and Resources/Resource impact/doc.pdf"
        result = classify_document_type(path, "doc.pdf")
        assert result.value == DocumentType.RESOURCE_IMPACT.value
        assert result.confidence >= 0.85

    def test_implementation_support(self):
        path = "Technology appraisal guidance/Published/Semaglutide (TA875)/Tools and Resources/Implementation Support/doc.pdf"
        result = classify_document_type(path, "doc.pdf")
        assert result.value == DocumentType.IMPLEMENTATION_SUPPORT.value
        assert result.confidence >= 0.85

    def test_project_information(self):
        path = "Technology appraisal guidance/Awaiting Development/Project information _ TSID11788.html"
        result = classify_document_type(path, "Project information _ TSID11788.html")
        assert result.value == DocumentType.PROJECT_INFORMATION.value
        assert result.confidence >= 0.85

    def test_company_submission_awaiting(self):
        path = "Technology appraisal guidance/Awaiting Development/Survodutide (ID6752)/doc.pdf"
        result = classify_document_type(path, "doc.pdf")
        assert result.value == DocumentType.COMPANY_SUBMISSION.value
        assert result.confidence >= 0.7

    def test_evidence_review(self):
        path = "Technology appraisal guidance/Published/Semaglutide (TA875)/Evidence/doc.pdf"
        result = classify_document_type(path, "doc.pdf")
        assert result.value == DocumentType.EVIDENCE_REVIEW.value
        assert result.confidence >= 0.8

    def test_administrative_declaration(self):
        path = "Technology appraisal guidance/Published/Semaglutide (TA875)/History/Declaration of interests/doc.pdf"
        result = classify_document_type(path, "doc.pdf")
        assert result.value == DocumentType.ADMINISTRATIVE.value
        assert result.confidence >= 0.75

    def test_appeal_documents(self):
        path = "Technology appraisal guidance/Published/Naltrexone–bupropion (TA494)/History/Appeal/doc.pdf"
        result = classify_document_type(path, "doc.pdf")
        assert result.value == DocumentType.OTHER.value
        assert result.confidence >= 0.75

    def test_statement_documents(self):
        path = "Technology appraisal guidance/Published/Tirzepatide (TA1026)/History/Statement/doc.pdf"
        result = classify_document_type(path, "doc.pdf")
        assert result.value == DocumentType.OTHER.value
        assert result.confidence >= 0.75

    def test_nice_guidelines_guidance(self):
        path = "NICE guidelines/Overweight and obesity management/Guidance/doc.pdf"
        result = classify_document_type(path, "doc.pdf")
        assert result.value == DocumentType.FINAL_GUIDANCE.value
        assert result.confidence >= 0.85

    def test_nice_guidelines_tools_implementation(self):
        path = "NICE guidelines/Overweight and obesity management/Tools and resources/Implementation support/doc.pdf"
        result = classify_document_type(path, "doc.pdf")
        assert result.value == DocumentType.IMPLEMENTATION_SUPPORT.value
        assert result.confidence >= 0.8

    def test_nice_guidelines_resource_impact(self):
        path = "NICE guidelines/Overweight and obesity management/Tools and resources/Resource impact/doc.pdf"
        result = classify_document_type(path, "doc.pdf")
        assert result.value == DocumentType.RESOURCE_IMPACT.value
        assert result.confidence >= 0.85

    def test_nice_guidelines_public_info(self):
        path = "NICE guidelines/Overweight and obesity management/Information for the public/doc.pdf"
        result = classify_document_type(path, "doc.pdf")
        assert result.value == DocumentType.INFORMATION_FOR_PUBLIC.value
        assert result.confidence >= 0.9


class TestDocumentRoleClassification:
    """Tests for document role classification."""

    def test_final_guidance_primary_decision(self):
        result = classify_document_role(DocumentType.FINAL_GUIDANCE.value, LifecycleStage.PUBLISHED.value)
        assert result.value == DocumentRole.PRIMARY_DECISION.value
        assert result.confidence >= 0.9

    def test_final_appraisal_determination_primary_decision(self):
        result = classify_document_role(DocumentType.FINAL_APPRAISAL_DETERMINATION.value, LifecycleStage.PUBLISHED.value)
        assert result.value == DocumentRole.PRIMARY_DECISION.value
        assert result.confidence >= 0.9

    def test_committee_papers_primary_evidence(self):
        result = classify_document_role(DocumentType.COMMITTEE_PAPERS.value, LifecycleStage.PUBLISHED.value)
        assert result.value == DocumentRole.PRIMARY_EVIDENCE.value
        assert result.confidence >= 0.85

    def test_appraisal_consultation_primary_evidence(self):
        result = classify_document_role(DocumentType.APPRAISAL_CONSULTATION_DOCUMENT.value, LifecycleStage.PUBLISHED.value)
        assert result.value == DocumentRole.PRIMARY_EVIDENCE.value
        assert result.confidence >= 0.85

    def test_evidence_review_primary_evidence(self):
        result = classify_document_role(DocumentType.EVIDENCE_REVIEW.value, LifecycleStage.PUBLISHED.value)
        assert result.value == DocumentRole.PRIMARY_EVIDENCE.value
        assert result.confidence >= 0.85

    def test_company_submission_primary_evidence(self):
        result = classify_document_role(DocumentType.COMPANY_SUBMISSION.value, LifecycleStage.PUBLISHED.value)
        assert result.value == DocumentRole.PRIMARY_EVIDENCE.value
        assert result.confidence >= 0.85

    def test_resource_impact_supporting(self):
        result = classify_document_role(DocumentType.RESOURCE_IMPACT.value, LifecycleStage.PUBLISHED.value)
        assert result.value == DocumentRole.SUPPORTING_EVIDENCE.value
        assert result.confidence >= 0.8

    def test_implementation_support_supporting(self):
        result = classify_document_role(DocumentType.IMPLEMENTATION_SUPPORT.value, LifecycleStage.PUBLISHED.value)
        assert result.value == DocumentRole.SUPPORTING_EVIDENCE.value
        assert result.confidence >= 0.75

    def test_information_for_public_background(self):
        result = classify_document_role(DocumentType.INFORMATION_FOR_PUBLIC.value, LifecycleStage.GUIDELINE.value)
        assert result.value == DocumentRole.BACKGROUND.value
        assert result.confidence >= 0.85

    def test_other_published_supporting(self):
        result = classify_document_role(DocumentType.OTHER.value, LifecycleStage.PUBLISHED.value)
        assert result.value == DocumentRole.SUPPORTING_EVIDENCE.value
        assert result.confidence >= 0.75


class TestVersionStatusClassification:
    """Tests for version status classification."""

    def test_final_guidance_version_final(self):
        path = "Technology appraisal guidance/Published/Semaglutide (TA875)/Guidance/doc.pdf"
        result = classify_version_status(path, DocumentType.FINAL_GUIDANCE.value)
        assert result.value == VersionStatus.FINAL.value

    def test_draft_guidance_version_historical(self):
        path = "Technology appraisal guidance/Published/Semaglutide (TA875)/History/Draft guidance/doc.pdf"
        result = classify_version_status(path, DocumentType.DRAFT_GUIDANCE.value)
        assert result.value == VersionStatus.HISTORICAL.value

    def test_history_folder_historical(self):
        path = "Technology appraisal guidance/Published/Semaglutide (TA875)/History/doc.pdf"
        result = classify_version_status(path, DocumentType.OTHER.value)
        assert result.value == VersionStatus.HISTORICAL.value
        assert result.confidence >= 0.8

    def test_consultation_version_consultation(self):
        path = "Technology appraisal guidance/Published/Semaglutide (TA875)/History/Draft guidance/appraisal-consultation.pdf"
        result = classify_version_status(path, DocumentType.APPRAISAL_CONSULTATION_DOCUMENT.value)
        assert result.value == VersionStatus.CONSULTATION.value

    def test_nice_guidelines_current(self):
        path = "NICE guidelines/Overweight and obesity management/Guidance/doc.pdf"
        result = classify_version_status(path, DocumentType.FINAL_GUIDANCE.value)
        assert result.value == VersionStatus.CURRENT.value

    def test_topic_prioritisation_draft(self):
        path = "Technology appraisal guidance/Topic Prioritisation/doc.pdf"
        result = classify_version_status(path, DocumentType.PROJECT_INFORMATION.value)
        assert result.value == VersionStatus.DRAFT.value


class TestConfidentialityClassification:
    """Tests for confidentiality classification."""

    def test_non_conf_in_filename(self):
        path = "Technology appraisal guidance/Awaiting Development/Orforglipron (ID6516)/34209-Orforglipron-for-Obesity-V1.0-AUG2024-NON-CONF.pdf"
        result = classify_confidentiality(path, "34209-Orforglipron-for-Obesity-V1.0-AUG2024-NON-CONF.pdf")
        assert result.value == Confidentiality.NON_CONFIDENTIAL.value
        assert result.confidence >= 0.9

    def test_public_info_folder(self):
        path = "Technology appraisal guidance/Published/Semaglutide (TA875)/Information for the public/doc.pdf"
        result = classify_confidentiality(path, "doc.pdf")
        assert result.value == Confidentiality.PUBLIC.value
        assert result.confidence >= 0.85

    def test_default_public(self):
        path = "Technology appraisal guidance/Published/Semaglutide (TA875)/Guidance/doc.pdf"
        result = classify_confidentiality(path, "doc.pdf")
        assert result.value == Confidentiality.PUBLIC.value


class TestRelevanceClassification:
    """Tests for relevance classification."""

    def test_final_guidance_high(self):
        result = classify_relevance(DocumentType.FINAL_GUIDANCE.value, LifecycleStage.PUBLISHED.value)
        assert result.value == Relevance.HIGH.value
        assert result.confidence >= 0.9

    def test_final_appraisal_determination_high(self):
        result = classify_relevance(DocumentType.FINAL_APPRAISAL_DETERMINATION.value, LifecycleStage.PUBLISHED.value)
        assert result.value == Relevance.HIGH.value
        assert result.confidence >= 0.9

    def test_committee_papers_high(self):
        result = classify_relevance(DocumentType.COMMITTEE_PAPERS.value, LifecycleStage.PUBLISHED.value)
        assert result.value == Relevance.HIGH.value
        assert result.confidence >= 0.85

    def test_resource_impact_high(self):
        result = classify_relevance(DocumentType.RESOURCE_IMPACT.value, LifecycleStage.PUBLISHED.value)
        assert result.value == Relevance.HIGH.value
        assert result.confidence >= 0.8

    def test_implementation_support_medium(self):
        result = classify_relevance(DocumentType.IMPLEMENTATION_SUPPORT.value, LifecycleStage.GUIDELINE.value)
        assert result.value == Relevance.MEDIUM.value
        assert result.confidence >= 0.75

    def test_information_for_public_medium(self):
        result = classify_relevance(DocumentType.INFORMATION_FOR_PUBLIC.value, LifecycleStage.GUIDELINE.value)
        assert result.value == Relevance.MEDIUM.value
        assert result.confidence >= 0.75

    def test_administrative_exclude(self):
        result = classify_relevance(DocumentType.ADMINISTRATIVE.value, LifecycleStage.PUBLISHED.value)
        assert result.value == Relevance.EXCLUDE.value
        assert result.confidence >= 0.85

    def test_other_published_high(self):
        result = classify_relevance(DocumentType.OTHER.value, LifecycleStage.PUBLISHED.value)
        assert result.value == Relevance.HIGH.value
        assert result.confidence >= 0.75


class TestValidation:
    """Tests for controlled vocabulary validation."""

    def test_validate_lifecycle_stage(self):
        assert validate_lifecycle_stage("published")
        assert validate_lifecycle_stage("in_development")
        assert validate_lifecycle_stage("guideline")
        assert not validate_lifecycle_stage("invalid")

    def test_validate_document_type(self):
        assert validate_document_type("final_guidance")
        assert validate_document_type("draft_guidance")
        assert validate_document_type("committee_papers")
        assert not validate_document_type("invalid")

    def test_validate_document_role(self):
        assert validate_document_role("primary_decision")
        assert validate_document_role("primary_evidence")
        assert validate_document_role("supporting_evidence")
        assert validate_document_role("background")
        assert not validate_document_role("invalid")

    def test_validate_version_status(self):
        assert validate_version_status("final")
        assert validate_version_status("draft")
        assert validate_version_status("historical")
        assert validate_version_status("current")
        assert not validate_version_status("invalid")

    def test_validate_confidentiality(self):
        assert validate_confidentiality("public")
        assert validate_confidentiality("non_confidential")
        assert validate_confidentiality("confidential")
        assert not validate_confidentiality("invalid")

    def test_validate_relevance(self):
        assert validate_relevance("high")
        assert validate_relevance("medium")
        assert validate_relevance("low")
        assert validate_relevance("exclude")
        assert not validate_relevance("invalid")


class TestFullClassification:
    """Integration tests for full document classification."""

    def _make_doc(self, relative_path: str, filename: str = None) -> DocumentRecord:
        if filename is None:
            filename = relative_path.split("/")[-1]
        return DocumentRecord(
            document_id="test_id",
            relative_path=relative_path,
            filename=filename,
            file_type="pdf",
            file_size_bytes=1000,
            sha256="abc123",
            modified_at="2024-01-01T00:00:00+00:00",
            parse_status="complete",
        )

    def test_published_ta_final_guidance(self):
        doc = self._make_doc(
            "Technology appraisal guidance/Published/Semaglutide (TA875)/Guidance/semaglutide-guidance.pdf"
        )
        result = classify_document(doc)
        assert result.appraisal_id == "TA875"
        assert result.asset_name == "Semaglutide"
        assert result.lifecycle_stage == LifecycleStage.PUBLISHED.value
        assert result.document_type == DocumentType.FINAL_GUIDANCE.value
        assert result.document_role == DocumentRole.PRIMARY_DECISION.value
        assert result.version_status == VersionStatus.FINAL.value
        assert result.relevance == Relevance.HIGH.value
        assert result.classification_method == ClassificationMethod.RULE.value

    def test_published_ta_committee_papers(self):
        doc = self._make_doc(
            "Technology appraisal guidance/Published/Semaglutide (TA875)/Evidence/committee-papers.pdf",
            "committee-papers.pdf"
        )
        result = classify_document(doc)
        assert result.document_type == DocumentType.COMMITTEE_PAPERS.value
        assert result.document_role == DocumentRole.PRIMARY_EVIDENCE.value
        assert result.relevance == Relevance.HIGH.value

    def test_history_draft_guidance(self):
        doc = self._make_doc(
            "Technology appraisal guidance/Published/Semaglutide (TA875)/History/Draft guidance/draft-guidance.pdf",
            "draft-guidance.pdf"
        )
        result = classify_document(doc)
        assert result.lifecycle_stage == LifecycleStage.PUBLISHED.value
        assert result.document_type == DocumentType.DRAFT_GUIDANCE.value
        assert result.version_status == VersionStatus.HISTORICAL.value
        assert result.needs_review  # Conflict: published lifecycle but draft type

    def test_nice_guideline_guidance(self):
        doc = self._make_doc(
            "NICE guidelines/Overweight and obesity management/Guidance/guidance.pdf"
        )
        result = classify_document(doc)
        assert result.lifecycle_stage == LifecycleStage.GUIDELINE.value
        assert result.document_type == DocumentType.FINAL_GUIDANCE.value
        assert result.document_role == DocumentRole.PRIMARY_DECISION.value
        assert result.relevance == Relevance.HIGH.value
        assert result.appraisal_id is None

    def test_nice_guideline_implementation_support(self):
        doc = self._make_doc(
            "NICE guidelines/Overweight and obesity management/Tools and resources/Implementation support/doc.pdf"
        )
        result = classify_document(doc)
        assert result.document_type == DocumentType.IMPLEMENTATION_SUPPORT.value
        assert result.document_role == DocumentRole.SUPPORTING_EVIDENCE.value
        assert result.relevance == Relevance.MEDIUM.value

    def test_nice_guideline_resource_impact(self):
        doc = self._make_doc(
            "NICE guidelines/Overweight and obesity management/Tools and resources/Resource impact/doc.pdf"
        )
        result = classify_document(doc)
        assert result.document_type == DocumentType.RESOURCE_IMPACT.value
        assert result.relevance == Relevance.HIGH.value

    def test_awaiting_development_project_info(self):
        doc = self._make_doc(
            "Technology appraisal guidance/Awaiting Development/Project information _ Semaglutide _ TSID11788.html",
            "Project information _ Semaglutide _ TSID11788.html"
        )
        result = classify_document(doc)
        assert result.lifecycle_stage == LifecycleStage.AWAITING_DEVELOPMENT.value
        assert result.document_type == DocumentType.PROJECT_INFORMATION.value
        assert result.appraisal_id == "TSID11788"

    def test_awaiting_development_company_submission(self):
        doc = self._make_doc(
            "Technology appraisal guidance/Awaiting Development/Survodutide (ID6752)/31054-Survodutide-for-Obesity-V1.0-DEC2025-NON-CONF.pdf",
            "31054-Survodutide-for-Obesity-V1.0-DEC2025-NON-CONF.pdf"
        )
        result = classify_document(doc)
        assert result.document_type == DocumentType.COMPANY_SUBMISSION.value
        assert result.confidentiality == Confidentiality.NON_CONFIDENTIAL.value
        assert result.relevance == Relevance.HIGH.value

    def test_in_development_project_info(self):
        doc = self._make_doc(
            "Technology appraisal guidance/In Development/Orforglipron (ID6516)/Project information/Project information _ Orforglipron _ ID6516.html",
            "Project information _ Orforglipron _ ID6516.html"
        )
        result = classify_document(doc)
        assert result.lifecycle_stage == LifecycleStage.IN_DEVELOPMENT.value
        assert result.document_type == DocumentType.PROJECT_INFORMATION.value
        assert result.appraisal_id == "ID6516"

    def test_in_development_admin_docx(self):
        doc = self._make_doc(
            "Technology appraisal guidance/In Development/Orforglipron (ID6516)/Project documents/Declaration of interests/register-of-interests.docx",
            "register-of-interests.docx"
        )
        result = classify_document(doc)
        assert result.document_type == DocumentType.ADMINISTRATIVE.value
        assert result.relevance == Relevance.EXCLUDE.value

    def test_healthtech_guidance(self):
        doc = self._make_doc(
            "HeathTech guidance/Laparoscopic gastric plication (HTG293)/Guidance/laparoscopic-guidance.pdf"
        )
        result = classify_document(doc)
        assert result.lifecycle_stage == LifecycleStage.HEALTH_TECHNOLOGY_GUIDANCE.value
        assert result.document_type == DocumentType.FINAL_GUIDANCE.value
        assert result.appraisal_id == "HTG293"
        assert result.asset_name == "Laparoscopic gastric plication"

    def test_topic_prioritisation(self):
        doc = self._make_doc(
            "Technology appraisal guidance/Topic Prioritisation/Project information _ Setmelanotide _ TSID11827.html",
            "Project information _ Setmelanotide _ TSID11827.html"
        )
        result = classify_document(doc)
        assert result.lifecycle_stage == LifecycleStage.TOPIC_PRIORITISATION.value
        assert result.document_type == DocumentType.PROJECT_INFORMATION.value
        assert result.relevance == Relevance.LOW.value  # Topic prioritisation = low


class TestRunClassification:
    """Tests for run_classification orchestrator."""

    def test_run_classification_rules_only(self):
        docs = [
            DocumentRecord(
                document_id=f"doc_{i}",
                relative_path=f"Technology appraisal guidance/Published/TA875/Guidance/doc{i}.pdf",
                filename=f"doc{i}.pdf",
                file_type="pdf",
                file_size_bytes=1000,
                sha256=f"sha{i}",
                modified_at="2024-01-01T00:00:00+00:00",
                parse_status="complete",
            )
            for i in range(5)
        ]
        classified, report = run_classification(docs, rules_only=True)
        assert len(classified) == 5
        assert report.total_documents == 5
        assert report.classified_by_rules == 5
        assert report.classified_by_llm == 0
        assert report.classified_by_hybrid == 0

    def test_report_counts(self):
        docs = [
            DocumentRecord(
                document_id="doc1",
                relative_path="Technology appraisal guidance/Published/TA875/Guidance/doc.pdf",
                filename="doc.pdf",
                file_type="pdf",
                file_size_bytes=1000,
                sha256="sha1",
                modified_at="2024-01-01T00:00:00+00:00",
                parse_status="complete",
            ),
            DocumentRecord(
                document_id="doc2",
                relative_path="Technology appraisal guidance/Published/TA875/Evidence/committee-papers.pdf",
                filename="committee-papers.pdf",
                file_type="pdf",
                file_size_bytes=1000,
                sha256="sha2",
                modified_at="2024-01-01T00:00:00+00:00",
                parse_status="complete",
            ),
        ]
        classified, report = run_classification(docs, rules_only=True)
        assert report.counts_by_document_type["final_guidance"] == 1
        assert report.counts_by_document_type["committee_papers"] == 1
        assert report.counts_by_lifecycle_stage["published"] == 2
        assert "TA875" in report.appraisal_ids_detected


class TestLLMFallback:
    """Tests for LLM fallback (stub)."""

    def test_llm_fallback_returns_classified(self):
        doc = DocumentRecord(
            document_id="test",
            relative_path="unknown/path.doc",
            filename="path.doc",
            file_type="doc",
            file_size_bytes=1000,
            sha256="abc",
            modified_at="2024-01-01T00:00:00+00:00",
            parse_status="complete",
        )
        rule_result = ClassifiedDocument(
            document_id="test",
            lifecycle_stage="unknown",
            document_type="unknown",
            document_role="unknown",
            version_status="unknown",
            confidentiality="unknown",
            relevance="unknown",
            classification_method=ClassificationMethod.HYBRID.value,
            classification_confidence=0.5,
        )
        result = llm_fallback_classify(doc, rule_result)
        assert result.classification_method == ClassificationMethod.LLM.value
        assert result.classification_status == "llm_classified"
        assert result.needs_review


class TestClassificationReport:
    """Tests for ClassificationReport dataclass."""

    def test_as_json(self):
        report = ClassificationReport(
            total_documents=10,
            classified_by_rules=8,
            classified_by_llm=2,
        )
        data = report.as_json()
        assert data["total_documents"] == 10
        assert data["classified_by_rules"] == 8
        assert data["classified_by_llm"] == 2


class TestClassifiedDocument:
    """Tests for ClassifiedDocument dataclass."""

    def test_as_json(self):
        doc = ClassifiedDocument(
            document_id="test",
            appraisal_id="TA875",
            asset_name="Semaglutide",
            lifecycle_stage="published",
            document_type="final_guidance",
            document_role="primary_decision",
            version_status="final",
            confidentiality="public",
            relevance="high",
            classification_method="rule",
            classification_confidence=0.95,
        )
        data = doc.as_json()
        assert data["document_id"] == "test"
        assert data["appraisal_id"] == "TA875"
        assert data["asset_name"] == "Semaglutide"
        assert data["lifecycle_stage"] == "published"
        assert data["document_type"] == "final_guidance"
        assert data["document_role"] == "primary_decision"
        assert data["version_status"] == "final"
        assert data["confidentiality"] == "public"
        assert data["relevance"] == "high"
        assert data["classification_method"] == "rule"
        assert data["classification_confidence"] == 0.95
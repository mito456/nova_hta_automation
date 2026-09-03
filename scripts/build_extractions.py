#!/usr/bin/env python3
"""Assemble one schema-valid extraction record per appraisal.

Inputs
  data/core/<id>_core.py        tier-1 contract: the 15 core parameters
  data/tables/<ID>_tables.json  ICER estimates and key issues (deterministic pass)
  data/classification_verified.jsonl   document type/stage, M2.5-corrected

Every core quote is re-verified against pages.jsonl before it is written, so a
value whose quote no longer matches is downgraded to not_reported rather than
silently carried forward. Derived counts are computed here, never extracted.

Output: data/records/<ID>_extraction.json
"""
from __future__ import annotations

import importlib, json, re, sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data" / "core"))
sys.path.insert(0, str(ROOT / "data" / "prose"))
from hta_predictor.evidence_utils import verify_quote_detailed, is_meaningful_quote  # noqa: E402

PROSE_MODULE = {"TA875": "ta875_prose", "TA1152": "ta1152_prose", "TA664": "ta664_prose",
                "TA494": "ta494_prose", "TA1026": "ta1026_prose"}
RESTRICTION_ENUM = {
    "bmi_floor", "bmi_band", "ethnicity_adjusted_bmi_threshold", "comorbidity_requirement",
    "comorbidity_count_requirement", "biomarker_requirement", "cardiovascular_risk_requirement",
    "specialist_service_setting", "secondary_care_prescribing_only", "maximum_treatment_duration",
    "stopping_rule_non_response", "commercial_arrangement_condition",
    "phased_implementation_cohorts", "clinical_governance_consent_audit", "research_only",
    "data_submission_to_registry", "grandfathering_clause"}


def build_ground_truth(appraisal: str, pages, pref) -> dict:
    """Assemble ground_truth from the verified prose extraction.

    ground_truth is the target label, so it is sourced from published guidance
    and FADs by design - the leakage guard covers feature branches only.
    """
    import importlib as _il
    prose = _il.import_module(PROSE_MODULE[appraisal]).PROSE
    gt: dict = {}
    restrictions: list[str] = []
    subgroups: dict[str, dict] = {}
    for path, value, dp, pg, quote, conf, who in prose:
        if not path.startswith("ground_truth."):
            continue
        did = pref[dp]
        text = pages.get((did, pg))
        if not text or not verify_quote_detailed(quote, text).verified:
            continue
        rest = path[len("ground_truth."):]
        prov = {"source_document_type": "published_guidance",
                "source_document_stage": "final_publication",
                "page_number": pg, "supporting_quote": quote,
                "value_status": "reported", "asserted_by": who,
                "extraction_confidence": conf, "is_pre_decision": False}
        if rest.startswith("restriction_components."):
            name = rest.split(".", 1)[1]
            if name in RESTRICTION_ENUM and name not in restrictions:
                restrictions.append(name)
        elif rest.startswith("subgroup_level_decisions["):
            label = rest[rest.index("[") + 1:rest.index("]")]
            field = rest.rsplit(".", 1)[1]
            entry = subgroups.setdefault(label, {"subgroup_label": label})
            if field == "decision":
                entry["decision"] = value
            elif field == "icer_cited":
                entry["icer_cited"] = {
                    "value": value if isinstance(value, (int, float)) else None,
                    "currency": "GBP", "per": "QALY", "provenance": prov}
        elif rest == "recommendation_class":
            gt["recommendation_class"] = {"value": value, "provenance": prov}
        elif rest in ("recommendation_rationale", "review_commitment"):
            gt[rest] = {"value": value, "provenance": prov}
        elif rest in ("appeal_lodged", "funding_variation_granted",
                      "population_restricted_vs_scope", "grandfathering_clause_present",
                      "evidence_generation_required"):
            gt[rest] = {"value": bool(value), "provenance": prov}
        elif rest.startswith("phased_rollout_cohorts["):
            start, _, criteria = str(value).partition(":")
            gt.setdefault("phased_rollout_cohorts", []).append({
                "phase": rest[rest.index("[") + 1:rest.index("]")],
                "start": start.strip(), "criteria": criteria.strip() or start.strip(),
                "provenance": prov})
        elif rest == "implementation_period_months":
            gt[rest] = {"value": value if isinstance(value, (int, float)) else None,
                        "unit": "months", "provenance": prov}
    if restrictions:
        gt["restriction_components"] = restrictions
        gt["restriction_count"] = len(restrictions)
    if subgroups:
        gt["subgroup_level_decisions"] = list(subgroups.values())
    return gt


# ------------------------------------------------------------- prose branches
# data/prose/<id>_prose.py holds 192 hand-curated facts, each with a page and a
# quote that verify_quote_detailed can check. Only the 41 ground_truth ones used
# to reach a record: build_ground_truth skipped every other path and the feature
# branches were written as literal {}. The 151 that were dropped are the
# committee's reasoning on comparators, generalisability, weight regain and
# unmet need - the passages a reasoning agent most needs to cite. They are
# mapped below onto fields the schema already defines; a path with no home is
# reported as unmapped rather than invented, so nothing disappears silently.

def _traced(value, prov, **extra):
    """Traced{String,Bool,Number,Enum,Array} envelope - all share this shape."""
    return {"value": value, **extra, "provenance": prov}


_MONEY = re.compile(r"£\s?([\d,]+(?:\.\d+)?)(?:\s*\(([^)]*)\))?")
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def _numbers(value) -> list[float]:
    """Every number in a prose reading; £-prefixed ones win where both appear."""
    if value is None or isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [value]
    money = [float(m[0].replace(",", "")) for m in _MONEY.findall(value)]
    return money or [float(n) for n in _NUMBER.findall(value.replace(",", ""))]


def _number(value):
    nums = _numbers(value)
    return nums[0] if nums else None


def _list(value, sep=";") -> list[str]:
    return [p.strip() for p in str(value).split(sep) if p.strip()]


_RISK_STATUS = ("established CVD", "high cardiovascular risk",
                "high risk of cardiovascular disease")
_BIOMARKERS = ("non-diabetic hyperglycaemia", "prediabetes", "pre-diabetes")


def _bmi_criterion(text: str, prov: dict) -> dict:
    """A BmiCriterion read off the prose wording.

    Sparse by design - only what the sentence states literally is set, and the
    verbatim sentence stays in provenance.supporting_quote. requires_comorbidity
    is left absent where the wording offers a BMI band that needs none
    ("BMI >=30, or >=27 to <30 with >=1 comorbidity"): true would be wrong there.
    """
    c: dict = {"units": "kg/m2"}
    bmis = [b for b in (float(n) for n in re.findall(r"\b\d{2}(?:\.\d+)?\b", text))
            if 15 <= b <= 70]
    if bmis:
        c["bmi_min"] = min(bmis)
    if "comorbid" in text:
        m = re.search(r"(?:>=|at least\s+)\s*(\d+)\s*(?:weight-related\s+)?comorbid", text)
        if m:
            c["min_comorbidity_count"] = int(m.group(1))
        if " or " not in text:
            c["requires_comorbidity"] = True
    low = text.lower()
    for phrase in _RISK_STATUS:
        if phrase.lower() in low:
            c["risk_status_required"] = phrase
            break
    bio = [p for p in _BIOMARKERS if p in low]
    if bio:
        c["biomarker_criteria"] = bio
    c["provenance"] = prov
    return c


# path suffix -> (outcome label, measure) for clinical_evidence.secondary_outcomes,
# whose schema shape is one row per outcome rather than a field per appraisal.
SECONDARY_OUTCOMES = {
    "all_cause_death_hr": ("all-cause death", "hazard_ratio"),
    "non_fatal_mi_hr": ("non-fatal myocardial infarction", "hazard_ratio"),
    "t2dm_incidence": ("type 2 diabetes incidence", "narrative"),
    "glycaemic_reversal_full_population": ("glycaemic status reversal, full trial population",
                                           "percentage_point_difference"),
}
HARD_OUTCOMES = {"mace_hr": ("major adverse cardiovascular events", "hazard_ratio"),
                 "cardiovascular": ("cardiovascular events", None)}
DESIGN_ENUM = {"rct_double_blind", "rct_open_label", "single_arm", "case_series",
               "retrospective_cohort", "registry", "network_of_rcts"}
MODEL_TYPE_ENUM = {"cohort_state_transition", "individual_patient_simulation",
                   "discrete_event_simulation", "partitioned_survival", "decision_tree", "none"}
WEIGHT_REGAIN_ENUM = ("return_to_age_adjusted_expected_weight", "return_to_baseline_weight",
                      "partial_regain", "no_regain_modelled")
PLAIN_ENUMS = {                                   # schema types these as bare strings
    "economic_evidence.model.model_fit_for_purpose":
        {"suitable_for_decision_making", "suitable_with_reservations",
         "not_suitable", "not_assessed"},
    "economic_evidence.extrapolation.risk_equations_validated_for_indication":
        {"validated", "not_validated_committee_noted", "no_alternative_available",
         "not_applicable"},
    "economic_evidence.extrapolation.surrogate_to_outcome_link_accepted":
        {"accepted", "accepted_with_reservations", "rejected", "not_applicable"},
    "economic_evidence.costs.service_delivery_costs_included":
        {"none", "background_gp_nurse_only", "specialist_weight_management_service",
         "nhse_proposed_obesity_management_service", "range_of_scenarios"},
    "appraisal.evaluation_process_type":
        {"full_single_technology_appraisal", "streamlined_evaluation", "terminated_appraisal",
         "review_of_existing_guidance", "interventional_procedure_review"},
}
# prose path -> schema path, where the prose name and the schema name differ
RENAMED = {
    "decision_population.commercial_arrangement_type_changed":
        "decision_population.commercial_arrangement_type",
    "uncertainty_and_reasoning.surrogate_to_outcome_link_accepted":
        "economic_evidence.extrapolation.surrogate_to_outcome_link_accepted",
    "clinical_evidence.trials.trial_duration_criticised":
        "clinical_evidence.trial_duration_criticised",
}
TRACED_BOOL = {
    "decision_population.population_narrowed_vs_scope",
    "decision_population.commercial_arrangement_present",
    "decision_population.unmet_need_asserted",
    "decision_population.service_capacity_concern_raised",
    "decision_population.active_comparator_present",
    "clinical_evidence.indirect_comparison.used",
    "clinical_evidence.indirect_comparison.head_to_head_available",
    "clinical_evidence.longer_term_evidence_expected",
    "clinical_evidence.mechanism_independent_of_weight_loss",
    "clinical_evidence.trial_duration_criticised",
    "economic_evidence.extrapolation.uses_risk_equations",
    "economic_evidence.model.model_implementation_criticised",
    "economic_evidence.costs.service_delivery_cost_contested",
    "economic_evidence.results.all_scenarios_below_threshold",
    "uncertainty_and_reasoning.decision_risk_from_population_size_cited",
    "uncertainty_and_reasoning.uncertainty_tolerated_because_icer_low",
}
TRACED_STRING = {
    "decision_population.care_pathway_position",
    "decision_population.marketing_authorisation_stopping_rule",
    "decision_population.treatment_setting_proposed",
    "decision_population.commercial_arrangement_type",
    "economic_evidence.results.icer_sensitivity_to_qaly",
    "uncertainty_and_reasoning.long_term_effect_uncertainty",
    "uncertainty_and_reasoning.weight_regain_uncertainty",
    "uncertainty_and_reasoning.precedent_cited",
    "uncertainty_and_reasoning.treatment_duration_concern",
}
TRACED_NUMBER = {                                  # schema path -> unit
    "economic_evidence.model.health_states_count": None,
    "economic_evidence.extrapolation.time_to_weight_regain_years": "years",
    "economic_evidence.results.incremental_qaly": "QALYs",
}
TRACED_ARRAY = {                                   # schema path -> separator
    "decision_population.comparators_accepted_by_committee": ";",
    "decision_population.qualifying_comorbidities": ",",
    "economic_evidence.extrapolation.risk_equations_named": ";",
}
TRACED_STRING_LIST = {                             # array of TracedString, appended
    "clinical_evidence.generalisability_concerns",
    "clinical_evidence.evidence_gaps",
    "uncertainty_and_reasoning.uncounted_benefits",
    "uncertainty_and_reasoning.implementation_concerns",
}
# TracedBool fields the schema states positively where the prose states the negative
INVERTED = {"economic_evidence.model.retreatment_not_modelled":
            "economic_evidence.model.retreatment_modelled",
            "economic_evidence.model.no_long_term_stopping_rule":
            "economic_evidence.model.stopping_rule_modelled"}


def _icer(label: str, value: float | None, note: str, who: str, prov: dict) -> dict:
    """One IcerEstimate. The prose label carries whose base case / which subgroup."""
    est: dict = {"value": value, "currency": "GBP", "per": "QALY"}
    if label == "base_case":
        est["base_case_owner"] = {"committee": "committee_preferred", "eag_erg": "eag_erg"}.get(who, "company")
    elif label.endswith("_base_case"):
        est["base_case_owner"] = "eag_erg" if label.startswith("eag") else "company"
    elif label.startswith("vs "):
        est["comparator"] = label[3:]
    elif label.lower().startswith("bmi"):
        head, _, tail = label.partition(",")
        est["subgroup_label"] = head.strip()
        if tail.strip():
            est["scenario_description"] = tail.strip()
    else:
        est["scenario_description"] = label
    if note:                                       # "£6,878 (EAG approach)"
        low = note.lower()
        if "eag" in low or "erg" in low:
            est["base_case_owner"] = "eag_erg"
        elif "company" in low:
            est["base_case_owner"] = "company"
        est["scenario_description"] = note
    if value is None:                              # "cannot be reported here"
        est["price_basis"] = "confidential_comparator_discount"
        prov = {**prov, "value_status": "redacted_commercial_in_confidence"}
    est["provenance"] = prov
    return est


def _icers_from(label: str, value, who: str, prov: dict) -> list[dict]:
    """A prose ICER reading may hold several numbers (a range, or two doses)."""
    if isinstance(value, str):
        pairs = _MONEY.findall(value)
        if pairs:
            return [_icer(label, float(n.replace(",", "")), note, who, prov)
                    for n, note in pairs]
    num = _number(value)
    return [_icer(label, num, "", who, prov)]


def build_prose_branches(appraisal, pages, pref, ver, docs, seen_docs):
    """Map every non-ground_truth prose fact onto a schema-defined field.

    Returns (branches, kept, dropped, unmapped). Quotes are re-verified against
    pages.jsonl exactly as the core parameters are, so an unverifiable fact is
    dropped rather than written. Provenance carries the real document type and
    stage, which is what makes these usable: almost all of this prose is read
    off published guidance, so is_pre_decision is false and the leakage guard
    below reports it - present for reasoning, excluded from features.
    """
    prose = importlib.import_module(PROSE_MODULE[appraisal]).PROSE
    branches = {"appraisal": {}, "decision_population": {}, "clinical_evidence": {},
                "economic_evidence": {}, "uncertainty_and_reasoning": {}}
    trials: dict[str, dict] = {}
    contested = None                        # trials.analysis_set_contested, no trial key
    kept = dropped = 0
    unmapped: list[str] = []

    def branch(path):
        """The dict a dotted schema path hangs off, creating parents as needed."""
        node = branches[path.split(".")[0]]
        for part in path.split(".")[1:-1]:
            node = node.setdefault(part, {})
        return node, path.rsplit(".", 1)[-1]

    for raw_path, value, dp, pg, quote, conf, who in prose:
        if raw_path.startswith("ground_truth."):
            continue
        did = pref[dp]
        text = pages.get((did, pg))
        if not text or not verify_quote_detailed(quote, text).verified:
            dropped += 1
            continue
        row = ver.get(did, {})
        dtype = TYPE_MAP.get(row.get("document_type_verified_value")
                             or row.get("document_type", "other"), "other")
        stage = STAGE_MAP.get(dtype, "submission")
        prov = {"source_document_id": did, "source_document_type": dtype,
                "source_document_stage": stage, "page_number": pg,
                "supporting_quote": quote, "value_status": "reported",
                "asserted_by": who, "extraction_confidence": conf,
                "is_pre_decision": stage in PRE_DECISION}
        d = docs[did]
        seen_docs.setdefault(did, {
            "document_id": did, "document_type": dtype, "document_stage": stage,
            "file_name": d["filename"], "page_count": d["page_count"],
            "pages_read": 0, "parser": "pymupdf"})["pages_read"] += 1

        path = RENAMED.get(raw_path, raw_path)
        # array instances are written name[label]; the label is data, not a field
        m = re.search(r"\[([^\]]*)\]", path)
        label = m.group(1) if m else ""
        bare = re.sub(r"\[[^\]]*\]", "", path)
        placed = True

        if bare in TRACED_BOOL:
            node, key = branch(bare)
            node[key] = _traced(bool(value), prov)
        elif bare in INVERTED:
            node, key = branch(INVERTED[bare])
            node[key] = _traced(not value, prov)
        elif bare in TRACED_STRING:
            node, key = branch(bare)
            node[key] = _traced(str(value), prov)
        elif bare in TRACED_NUMBER:
            node, key = branch(bare)
            unit = TRACED_NUMBER[bare]
            node[key] = _traced(_number(value), prov, **({"unit": unit} if unit else {}))
        elif bare in TRACED_ARRAY:
            node, key = branch(bare)
            node[key] = _traced(_list(value, TRACED_ARRAY[bare]), prov)
        elif bare in TRACED_STRING_LIST:
            node, key = branch(bare)
            node.setdefault(key, []).extend(_traced(v, prov) for v in _list(value))
        elif bare in PLAIN_ENUMS:
            node, key = branch(bare)
            if value in PLAIN_ENUMS[bare]:
                node[key] = value
            else:
                placed = False

        # ---- decision_population ------------------------------------------
        elif bare in ("decision_population.marketing_authorisation_population",
                      "decision_population.scope_population",
                      "decision_population.company_target_population"):
            node, key = branch(bare)
            node[key] = _bmi_criterion(str(value), prov)
        elif bare == "decision_population.comparators_excluded_with_reason":
            head, _, reason = str(value).partition(":")
            branches["decision_population"].setdefault(
                "comparators_excluded_with_reason", []).append({
                    "comparator": re.sub(r"\s+(excluded|rejected)(\s+as\s+sole\s+comparator)?$",
                                         "", head.strip()),
                    "reason": reason.strip() or head.strip(), "provenance": prov})
        elif bare == "decision_population.list_price":
            prices = _numbers(value)
            unit = "GBP per 4-week supply" if "4-week" in str(value) else "GBP per pack"
            branches["decision_population"].setdefault("list_price", []).extend(
                _traced(p, prov, unit=unit) for p in prices)

        # ---- clinical_evidence ---------------------------------------------
        elif bare == "clinical_evidence.primary_endpoint_type":
            branches["clinical_evidence"]["primary_endpoint_type"] = {
                "value": value, "provenance": prov}
        elif bare == "clinical_evidence.trial_population_matches_eligible_population":
            branches["clinical_evidence"]["trial_population_matches_eligible_population"] = {
                "value": value, "provenance": prov}
        elif bare == "clinical_evidence.trials.analysis_set_contested":
            contested = _traced(bool(value), prov)
        elif bare.startswith("clinical_evidence.trials.") and label:
            field = bare.rsplit(".", 1)[-1]
            t = trials.setdefault(label, {"trial_id": label})
            if field == "design":
                # the prose records head-to-head separately; the enum has no such member
                design = str(value).replace("_head_to_head", "")
                if design in DESIGN_ENUM:
                    t["design"], t["provenance"] = design, prov
                else:
                    placed = False
            elif field == "sample_size_total":
                t["sample_size_total"] = _traced(_number(value), prov)
            elif field.endswith("_subgroup_n"):
                t.setdefault("subgroup_sizes", []).append({
                    "label": field[:-len("_subgroup_n")].replace("_", "-") + " subgroup",
                    "n": int(_number(value)), "provenance": prov})
            elif field == "evidence_is_posthoc_subgroup":
                t["evidence_is_posthoc_subgroup"] = _traced(bool(value), prov)
            elif field == "mean_baseline_bmi":
                t["mean_baseline_bmi"] = _traced(_number(value), prov, unit="kg/m2")
            elif field == "follow_up_weeks":
                t["follow_up_weeks"] = _traced(_number(value), prov, unit="weeks")
            elif field == "exclusion_criteria":
                t.setdefault("exclusion_criteria", []).extend(_list(value))
                t.setdefault("provenance", prov)
            elif field == "arms":
                for arm in str(value).split(" vs "):
                    name, _, n = arm.partition("n=")
                    t.setdefault("arm_sizes", []).append({
                        "arm": name.strip().rstrip("("), "provenance": prov,
                        "n": int(n.strip(" )").replace(",", "")) if n else None})
                t.setdefault("provenance", prov)
            elif field == "weight_change_pct":
                nums = _numbers(value)
                t["weight_change_pct"] = _traced(nums[0] if nums else None, prov,
                                                 unit="% body weight change")
                if len(nums) > 1:
                    t["comparator_weight_change_pct"] = _traced(nums[1], prov,
                                                                unit="% body weight change")
                week = re.search(r"week (\d+)", str(value))
                if week:
                    t["follow_up_weeks"] = _traced(float(week.group(1)), prov, unit="weeks")
            else:
                placed = False
        elif bare.startswith("clinical_evidence.weight_outcome."):
            wo = branches["clinical_evidence"].setdefault("weight_outcome",
                                                          {"metric": "pct_body_weight_change"})
            key = ("difference" if bare.endswith("_vs_placebo_pct")
                   else "difference_vs_active_comparator")
            wo[key] = _traced(_number(value), prov, unit="% body weight change")
            week = re.search(r"at (\d+) weeks", quote)
            if week and "timepoint_weeks" not in wo:
                wo["timepoint_weeks"] = _traced(float(week.group(1)), prov, unit="weeks")
        elif bare.startswith("clinical_evidence.secondary_outcomes."):
            field = bare.rsplit(".", 1)[-1]
            outcome, measure = SECONDARY_OUTCOMES.get(field, (field.replace("_", " "), "narrative"))
            diff = re.search(r"([\d.]+)\s*%?\s*difference", str(value))
            row_ = {"outcome": outcome, "measure": measure,
                    "estimate": _traced(float(diff.group(1)) if diff else _number(value), prov)}
            if "statistically significant" in str(value):
                row_["statistically_significant"] = True
            branches["clinical_evidence"].setdefault("secondary_outcomes", []).append(row_)
        elif bare.startswith("clinical_evidence.hard_outcome_effect."):
            field = bare.rsplit(".", 1)[-1]
            endpoint, measure = HARD_OUTCOMES.get(field, (field.replace("_", " "), None))
            hoe = branches["clinical_evidence"].setdefault("hard_outcome_effect", {})
            hoe["endpoint"] = endpoint
            if measure:
                hoe["measure"] = measure
            hoe["estimate"] = _traced(_number(value), prov)
            if "no significant" in str(value):
                hoe["statistically_significant"] = False

        # ---- economic_evidence ---------------------------------------------
        elif bare == "economic_evidence.model.model_type":
            if value in MODEL_TYPE_ENUM:
                branches["economic_evidence"].setdefault("model", {})["model_type"] = value
            else:
                placed = False
        elif bare == "economic_evidence.extrapolation.weight_regain_endpoint":
            found = [e for e in WEIGHT_REGAIN_ENUM if e in str(value)]
            if not found:
                placed = False
            else:
                branches["economic_evidence"].setdefault(
                    "extrapolation", {})["weight_regain_endpoint"] = found[0]
                if len(found) > 1:      # "X (company) vs Y (ERG)" is a base-case contrast
                    branches["economic_evidence"].setdefault("assumption_contrasts", []).append({
                        "model_aspect": "weight regain endpoint",
                        "company_assumption": found[0], "eag_assumption": found[1],
                        "provenance": prov})
        elif bare == "economic_evidence.results.icers":
            branches["economic_evidence"].setdefault("results", {}).setdefault(
                "icers", []).extend(_icers_from(label, value, who, prov))
        elif bare == "economic_evidence.results.scenario_analyses":
            scenarios = branches["economic_evidence"].setdefault(
                "results", {}).setdefault("scenario_analyses", [])
            for est in _icers_from(label, value, who, prov):
                est.pop("scenario_description", None)
                scenarios.append({"scenario_description": label, "assumption_varied": label,
                                  "icer": est, "requested_by": who})

        # ---- uncertainty_and_reasoning --------------------------------------
        elif bare == "uncertainty_and_reasoning.acceptable_icer_threshold_stated":
            branches["uncertainty_and_reasoning"]["acceptable_icer_threshold_stated"] = {
                "value": _number(value), "provenance": prov}
        elif bare == "uncertainty_and_reasoning.innovation_claim.accepted":
            branches["uncertainty_and_reasoning"].setdefault("innovation_claim", {}).update(
                {"accepted": bool(value), "provenance": prov})
        elif bare == "uncertainty_and_reasoning.equality_issues":
            branches["uncertainty_and_reasoning"].setdefault("equality_issues", []).append({
                "issue": str(value), "protected_characteristic": label,
                "raised_by": who, "provenance": prov})
        else:
            placed = False

        if placed:
            kept += 1
        else:
            dropped += 1
            unmapped.append(f"{appraisal} {raw_path}")

    if trials:
        if contested:
            for t in trials.values():               # criticism of the trial programme
                t["analysis_set_contested"] = contested
        branches["clinical_evidence"]["trials"] = list(trials.values())
    elif contested:
        unmapped.append(f"{appraisal} clinical_evidence.trials.analysis_set_contested")
    return branches, kept, dropped, unmapped


FEATURE_BRANCHES = ("core_parameters", "decision_population", "clinical_evidence",
                    "economic_evidence", "uncertainty_and_reasoning")


def leakage_violations(rec: dict) -> list[str]:
    """Feature-branch paths carrying a value read from a post-decision document.

    Scans every branch, not just core_parameters: once the prose facts are
    merged, most of decision_population and clinical_evidence is sourced from
    published guidance, and a guard that only looked at tier 1 would report a
    clean record while the leak sat one level down.
    """
    out: set[str] = set()

    def walk(node, prefix):
        if isinstance(node, dict):
            prov = node.get("provenance")
            if isinstance(prov, dict) and prov.get("is_pre_decision") is False:
                out.add(prefix)
            for k, v in node.items():
                if k != "provenance":
                    walk(v, f"{prefix}.{k}" if prefix else k)
        elif isinstance(node, list):
            for v in node:
                walk(v, prefix)

    for name in FEATURE_BRANCHES:
        walk(rec.get(name, {}), name)
    return sorted(out)

APPRAISALS = {
    "TA875":  ("ta875_core",  "Semaglutide",                   "Novo Nordisk",          "glp1_receptor_agonist"),
    "TA1152": ("ta1152_core", "Semaglutide (cardiovascular)",  "Novo Nordisk",          "glp1_receptor_agonist"),
    "TA664":  ("ta664_core",  "Liraglutide",                   "Novo Nordisk",          "glp1_receptor_agonist"),
    "TA494":  ("ta494_core",  "Naltrexone-bupropion",          "Orexigen Therapeutics", "combination_oral"),
    "TA1026": ("ta1026_core", "Tirzepatide",                   "Eli Lilly",             "dual_gip_glp1_agonist"),
}
CORE_ORDER = ["development_phase", "mechanism", "target_population", "bmi_threshold",
              "comorbidities", "comparator", "mean_weight_loss", "trial_follow_up",
              "safety_profile", "treatment_duration", "weight_regain_assumption",
              "annual_price", "icer", "specialist_service_requirement", "stopping_rule"]
PRE_DECISION = {"pre_referral", "scoping", "submission", "clarification",
                "eag_assessment", "technical_engagement"}
TYPE_MAP = {"final_guidance": "published_guidance", "draft_guidance": "final_draft_guidance",
            "committee_papers": "eag_erg_report", "final_scope": "final_scope",
            "appraisal_consultation_document": "appraisal_consultation_document",
            "final_appraisal_determination": "final_appraisal_determination"}
STAGE_MAP = {"published_guidance": "final_publication", "final_appraisal_determination": "fad_fdg",
             "final_draft_guidance": "fad_fdg", "eag_erg_report": "eag_assessment",
             "final_scope": "scoping", "appraisal_consultation_document": "acd_consultation"}
# a page inside a committee-papers bundle may sit in the company-submission section
SUBMISSION_BUNDLES = {"de6313da": (3, 178), "50818c69": (3, 190), "2be4f2ed": (3, 260),
                      "c29ddfd0": (3, 210), "cfecee1c": (3, 258)}


def main() -> int:
    docs = {json.loads(l)["document_id"]: json.loads(l) for l in open(ROOT / "data/documents.jsonl")}
    pref = {d[:8]: d for d in docs}
    ver = {json.loads(l)["document_id"]: json.loads(l) for l in open(ROOT / "data/classification_verified.jsonl")}

    cores = {a: importlib.import_module(m).CORE for a, (m, _, _, _) in APPRAISALS.items()}
    need = {pref[c[7]] for C in cores.values() for c in C}
    for a, m in PROSE_MODULE.items():                      # every prose source page
        for _path, _v, dp, _pg, _q, _c, _w in importlib.import_module(m).PROSE:
            need.add(pref[dp])
    pages: dict[tuple[str, int], str] = {}
    for l in open(ROOT / "data/pages.jsonl"):
        r = json.loads(l)
        if r["document_id"] in need:
            pages[(r["document_id"], r["page_number"])] = r["text"]

    out_dir = ROOT / "data" / "records"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    unmapped_all: list[str] = []

    for appraisal, (_, tech, company, tclass) in APPRAISALS.items():
        tables = json.loads((ROOT / f"data/tables/{appraisal}_tables.json").read_text())
        core: dict = {}
        dropped = 0
        seen_docs: dict[str, dict] = {}

        for (param, value, num, num_hi, unit, tf, status, dp, pg, quote, conf, who) in cores[appraisal]:
            did = pref[dp]
            text = pages.get((did, pg))
            verified = bool(text) and verify_quote_detailed(quote, text).verified and is_meaningful_quote(quote)
            if not verified and status == "reported":
                dropped += 1
                status, value, num, num_hi = "not_reported", None, None, None

            row = ver.get(did, {})
            raw_type = row.get("document_type_verified_value") or row.get("document_type", "other")
            dtype = TYPE_MAP.get(raw_type, "other")
            stage = STAGE_MAP.get(dtype, "submission")
            lo_hi = SUBMISSION_BUNDLES.get(dp)
            if dtype == "eag_erg_report" and lo_hi and lo_hi[0] <= pg <= lo_hi[1]:
                dtype, stage = "company_submission_document_b", "submission"

            core[param] = {
                "value": value, "value_numeric": num, "value_numeric_high": num_hi,
                "unit": unit, "timeframe": tf, "status": status,
                "provenance": {
                    "source_document_id": did, "source_document_type": dtype,
                    "source_document_stage": stage, "page_number": pg,
                    "supporting_quote": quote, "value_status": status,
                    "asserted_by": who, "extraction_confidence": conf,
                    "is_pre_decision": stage in PRE_DECISION,
                },
            }
            d = docs[did]
            seen_docs.setdefault(did, {
                "document_id": did, "document_type": dtype, "document_stage": stage,
                "file_name": d["filename"], "page_count": d["page_count"],
                "pages_read": 0, "parser": "pymupdf",
            })["pages_read"] += 1

        core = {k: core[k] for k in CORE_ORDER}          # fixed order, every record
        # The table extractor writes its own working fields and reuses
        # base_case_owner where the schema expects an Asserter. Normalise both:
        # an optional string key must be absent rather than null, and "scenario"
        # / "committee_preferred" describe whose BASE CASE it is, not who asserted it.
        OWNER_TO_ASSERTER = {"company": "company", "eag_erg": "eag_erg",
                             "committee_preferred": "committee",
                             "nice_technical_team": "nice_technical_team",
                             "scenario": "company"}
        icers = tables["icers"]
        for i in icers:
            i.pop("column_aligned", None)
            i.pop("plausible_icer", None)
            for k in ("subgroup_label", "comparator", "intervention_dose",
                      "scenario_description", "base_case_owner"):
                if i.get(k) is None:
                    i.pop(k, None)
            prov = i.get("provenance", {})
            for k in ("table_or_figure_ref", "section_reference", "source_document_id"):
                if prov.get(k) is None:
                    prov.pop(k, None)
            prov["asserted_by"] = OWNER_TO_ASSERTER.get(prov.get("asserted_by"), "company")
            # recomputed here, never trusted from the table extractor. The old
            # `pop(...) or __setitem__(...)` short-circuited whenever the popped
            # value was True, so every pre-decision ICER lost the flag entirely.
            prov["is_pre_decision"] = prov.get("source_document_stage") in PRE_DECISION
        # Same normalisation for key issues: an unparsed issue number or section
        # reference is absent, not null.
        key_issues = tables["key_issues"]
        for k in key_issues:
            for f in ("issue_number", "issue_title", "domain", "report_section",
                      "icer_impact_magnitude"):
                if k.get(f) is None:
                    k.pop(f, None)
            kp = k.get("provenance", {})
            for f in ("section_reference", "table_or_figure_ref", "source_document_id"):
                if kp.get(f) is None:
                    kp.pop(f, None)

        prose, prose_kept, prose_dropped, unmapped = build_prose_branches(
            appraisal, pages, pref, ver, docs, seen_docs)
        unmapped_all += unmapped
        dropped += prose_dropped
        econ = prose["economic_evidence"]
        results = econ.setdefault("results", {})
        results["icers"] = icers + results.get("icers", [])

        reported = sum(1 for v in core.values() if v["status"] == "reported")
        redacted = sum(1 for v in core.values() if v["status"].startswith("redacted"))

        rec = {
            "appraisal": {"appraisal_id": appraisal, "technology_name": tech,
                          "company": company, "technology_class": tclass,
                          "guidance_programme": "technology_appraisal",
                          **prose["appraisal"]},
            "core_parameters": core,
            "decision_population": prose["decision_population"],
            "clinical_evidence": prose["clinical_evidence"],
            "economic_evidence": econ,
            "uncertainty_and_reasoning": {
                "key_issues": key_issues,
                "key_issue_count": len(key_issues),
                **prose["uncertainty_and_reasoning"],
            },
            "ground_truth": build_ground_truth(appraisal, pages, pref),
            "extraction_meta": {
                "schema_version": "hta_extraction_schema/2.1.0",
                "extraction_model": "claude-opus-5 acting as the extraction model; "
                                    "tables via pymupdf.find_tables; every quote verified",
                "extraction_timestamp": datetime.now(timezone.utc).isoformat(),
                "documents_ingested": list(seen_docs.values()),
                "core_parameters_reported": reported,
                "fields_populated_count": reported + redacted + len(icers) + prose_kept,
                "fields_redacted_count": redacted + sum(
                    1 for i in results["icers"]
                    if i["provenance"]["value_status"] == "redacted_commercial_in_confidence"),
                "leakage_guard": {},
            },
        }
        # Run over the assembled record so the guard sees every branch, not just
        # tier 1. Most of the prose is read off published guidance, so this is
        # expected to be non-empty: the paths listed are usable for reasoning and
        # citation, and must be excluded when features are built.
        violations = leakage_violations(rec)
        rec["extraction_meta"]["leakage_guard"] = {
            "feature_fields_sourced_only_from_pre_decision_documents": not violations,
            "violation_count": len(violations),
            "violations": violations,
        }
        (out_dir / f"{appraisal}_extraction.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False))
        summary.append((appraisal, tech, reported, redacted,
                        15 - reported - redacted, dropped, len(icers), prose_kept,
                        len(violations)))

    print(f"{'appraisal':<9}{'technology':<26}{'reported':>9}{'redact':>8}{'not_rep':>9}"
          f"{'dropped':>9}{'ICERs':>7}{'prose':>7}{'leak':>6}")
    print("-" * 90)
    for a, t, rep, red, nr, dr, ic, pk, vi in summary:
        print(f"{a:<9}{t[:25]:<26}{str(rep)+'/15':>9}{red:>8}{nr:>9}{dr:>9}{ic:>7}{pk:>7}{vi:>6}")
    if unmapped_all:
        print(f"\n{len(unmapped_all)} prose fact(s) with no schema field - not written:")
        for u in unmapped_all:
            print(f"   {u}")
    print(f"\nwritten -> data/records/<ID>_extraction.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())

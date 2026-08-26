"""TA875 tier-1 core parameters, extracted from PRE-DECISION sources only.

Sources: company submission Document B (bundle de6313da p3-178, stage=submission)
and the final scope (1a176817, stage=scoping). The published guidance is NOT used
here - it is post-decision and belongs to ground_truth.

Entry: (param, value, value_numeric, value_numeric_high, unit, timeframe,
        status, doc_prefix, page, quote, confidence, asserted_by)
"""
SUB = "de6313da"    # company submission inside the committee papers bundle
SCOPE = "1a176817"  # final scope

CORE = [
("development_phase", "Phase III", None, None, None, None, "reported", SUB, 35,
 "STEP 1 was a Phase III, randomised, double-blind, placebo-controlled study in 1,961 adults who were obese (BMI ≥ 30 kg/m2), or overweight (BMI ≥ 27 kg/m2) with at least one weight-related comorbidity, and without diabetes or HbA1c ≥ 6.5%.",
 0.97, "company"),

("mechanism", "GLP-1 receptor agonist; a GLP-1 analogue with 94% sequence homology to human GLP-1", None, None, None, None, "reported", SUB, 18,
 "Semaglutide is a GLP-1 analogue with 94% sequence homology to human GLP-1. Semaglutide acts as a GLP-1 receptor agonist that selectively binds to and activates the GLP-1 receptor, the target for native GLP-1.",
 0.97, "company"),

("target_population", "Adults with a BMI of at least 30 kg/m2 with at least one weight-related comorbidity (narrower than the marketing authorisation)", None, None, None, None, "reported", SUB, 14,
 "Patients with BMI ≥ 30 kg/m2 in the presence of at least one weight-related comorbidity are anticipated to benefit most from pharmacological treatment within SWMS in NHS England clinical practice.",
 0.95, "company"),

("bmi_threshold", "BMI >=30 kg/m2 (obesity), or >=27 to <30 kg/m2 (overweight) with at least one weight-related comorbidity", 30.0, None, "kg/m2", None, "reported", SUB, 36,
 "BMI ≥ 30.0 kg/m2 or ≥ 27.0 kg/m2 with the presence of at least one of the following weight-related comorbidities (treated or untreated): hypertension, dyslipidaemia, obstructive sleep apnoea or cardiovascular disease",
 0.96, "company"),

("comorbidities", "Hypertension, dyslipidaemia, obstructive sleep apnoea or cardiovascular disease", None, None, None, None, "reported", SUB, 36,
 "hypertension, dyslipidaemia, obstructive sleep apnoea or cardiovascular disease",
 0.94, "company"),

("comparator", "Standard management without semaglutide (reduced-calorie diet and increased physical activity); liraglutide for the TA664-eligible subgroup; orlistat (prescription dose)", None, None, None, None, "reported", SUB, 15,
 "Comparator(s) • Standard management without semaglutide (including a reduced calorie diet and increased physical activity) • Liraglutide (for the population for whom liraglutide is recommended in TA664: patients with a BMI ≥ 35 mg/kg2 with prediabetes and high CV risk) • Orlistat (prescription dose)",
 0.96, "company"),

("mean_weight_loss", "-14.8% mean change in body weight at week 68 in the BMI>=30 plus >=1 comorbidity subgroup, vs -2.6% placebo (-14.9% vs -2.5% in the full analysis set)", -14.8, None, "% body weight from baseline", "68 weeks", "reported", SUB, 57,
 "Coprimary end point: change from baseline to Week 68 Mean body weight, % (SD) -14.8 (8.8) -2.6 (8.8) -14.9 (9.1) -2.5 (9.1)",
 0.93, "company"),

("trial_follow_up", "68 weeks of treatment (16-week dose escalation plus 52 weeks), with a further 52-week off-treatment extension", 68.0, None, "weeks", "to week 68", "reported", SUB, 35,
 "The study included an initial 16-week dose-escalation period during which the dose of semaglutide was gradually increased to the maintenance dose of 2.4 mg once weekly. Treatment was continued for an additional 52 weeks until Week 68 (end of treatment).",
 0.96, "company"),

("safety_profile", "Mainly transient, mild or moderate gastrointestinal disorders - nausea (44.2%), diarrhoea (31.5%), vomiting (24.8%), constipation (23.4%); gallbladder disorders more common than placebo; no new safety concerns identified", None, None, None, None, "reported", SUB, 70,
 "As is typical of the GLP-1 receptor agonist drug class99, transient, mild or moderate gastrointestinal disorders were the most frequently reported AEs with semaglutide 2.4 mg.",
 0.95, "company"),

("treatment_duration", "Modelled as a single 2-year course of treatment", 2.0, None, "years", None, "reported", SUB, 19,
 "Average cost of a course of treatment (list price):",
 0.75, "company"),

("weight_regain_assumption", "Weight regain after stopping treatment is modelled; the ICER is sensitive to the rate, with rapid BMI increase treated as an extreme scenario requiring >15% BMI gain within a year of stopping", None, None, None, None, "reported", SUB, 157,
 "The model shows that the added benefit of treatment is sensitive to assumptions regarding patient weight regain with rapid increase in BMI producing an ICER of",
 0.88, "company"),

("annual_price", None, None, None, "GBP per patient per year", None, "redacted_commercial_in_confidence", SUB, 19,
 "1.0mg presentation: £73.25 per pack (4 pre-filled pens)",
 0.9, "company"),

("icer", None, None, None, "GBP per QALY gained", "lifetime horizon", "redacted_commercial_in_confidence", SUB, 149,
 "The ICER scatter plot (Figure 16) showed some degree of uncertainty with regards to the size of the additional QALY gains with semaglutide 2.4 mg.",
 0.85, "company"),

("specialist_service_requirement", "Prescribed in secondary care by a specialist multidisciplinary tier 3 weight management service", None, None, None, None, "reported", SCOPE, 2,
 "it is prescribed in secondary care by a specialist multidisciplinary tier 3 weight management service",
 0.95, "scope"),

("stopping_rule", "A licence stopping rule may apply to non-responders: if less than 5% of initial body weight is lost after 6 months on the maintenance dose, a decision on continuing is required", 5.0, None, "% initial body weight", "at 6 months", "reported", SUB, 11,
 "as part of the MHRA licence, a stopping rule may be applied to ‘non- responders’ of semaglutide 2.4 mg; however, discussions with the Medicines and Healthcare products Regulatory Agency (MHRA) are still ongoing.",
 0.92, "marketing_authorisation"),
]

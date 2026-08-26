"""TA664 (liraglutide) tier-1 core parameters.
Pre-decision sources: company submission (bundle 50818c69), final scope (2484ded7).
ICER from published guidance (00599706) per the agreed sourcing rule - tagged post-decision.
Entry: (param, value, num, num_high, unit, timeframe, status, doc, page, quote, conf, asserted_by)
"""
SUB="50818c69"; FG="00599706"; SCOPE="2484ded7"
CORE=[
("development_phase","Phase 3a (SCALE programme); pivotal trial 1839",None,None,None,None,"reported",SUB,36,
 "Four confirmatory Phase 3a trials - SCALE (Satiety and Clinical Adiposity – Liraglutide Evidence):",0.94,"company"),
("mechanism","Glucagon-like peptide-1 (GLP-1) analogue produced by recombinant DNA technology",None,None,None,None,"reported",SCOPE,2,
 "Liraglutide (Saxenda, Novo Nordisk Limited) is a glucagon-like peptide-1 (GLP-1) analogue produced by recombinant DNA technology in saccharomyces cerevisiae.",0.96,"scope"),
("target_population","Adults with BMI >=35 kg/m2 with non-diabetic hyperglycaemia (prediabetes) at high risk of type 2 diabetes - a subpopulation of the EMA licence",None,None,None,None,"reported",SUB,12,
 "This submission will focus on a subpopulation of the EMA licence which are patients with:",0.92,"company"),
("bmi_threshold","BMI >=30 kg/m2 (obesity), or >=27 to <30 kg/m2 (overweight) with at least one weight-related comorbidity; submission narrowed to BMI >=35",30.0,None,"kg/m2",None,"reported",SUB,12,
 "≥30 kg/m2 (obesity); or • ≥27 kg/m2 to <30 kg/m2 (overweight) in the presence of at least one weight-related comorbidity such as dysglycemia (prediabetes or type 2 diabetes), hypertension, dyslipidaemia or obstructive sleep apnoea.",0.96,"marketing_authorisation"),
("comorbidities","Dysglycaemia (prediabetes or type 2 diabetes), hypertension, dyslipidaemia or obstructive sleep apnoea",None,None,None,None,"reported",SUB,12,
 "dysglycemia (prediabetes or type 2 diabetes), hypertension, dyslipidaemia or obstructive sleep apnoea.",0.94,"marketing_authorisation"),
("comparator","Lifestyle changes without medicines (diet and exercise); orlistat and bariatric surgery not considered alternatives for most people",None,None,None,None,"reported",FG,9,
 "orlistat and bariatric surgery would not be alternatives to liraglutide for most people, and that the appropriate comparator is lifestyle changes without medicines.",0.95,"committee"),
("mean_weight_loss",None,None,None,"% body weight from baseline",None,"not_reported",SUB,36,
 "The main findings of Trial 1839 were published in Pi-Sunyer et al., 2015 (80) and Le Roux et al., 2017 (81).",0.5,"company"),
("trial_follow_up","56 weeks main trial, with a pre-planned 2-year extension for the prediabetes subgroup giving 3 years total",156.0,None,"weeks","3 years total","reported",SUB,36,
 "The main trial was 56 weeks in duration and included patients with obesity (BMI ≥30 kg/m2) or overweight (BMI ≥27 kg/m2 plus comorbidities) both with and without prediabetes (n=3,731 patients in total). In addition, the trial had a pre-planned 2-year extension period for patients with prediabetes at screening (2,254 patients in total)",0.95,"company"),
("safety_profile",None,None,None,None,None,"not_reported",SUB,35,
 "The clinical development programme for liraglutide 3.0mg was designed to assess its efficacy and safety on weight loss and comorbidities associated with obesity.",0.5,"company"),
("treatment_duration","Economic model assumes 2 years of treatment",2.0,None,"years",None,"reported",SUB,21,
 "The economic model assumes 2 years of treatment.",0.96,"company"),
("weight_regain_assumption","Weight returns to baseline over the 3 years after stopping a 2-year course; glucose tolerance reverts to prediabetes after 3 years",3.0,None,"years","3 years after stopping","reported",FG,12,
 "The company assumed that after completing a 2‑year course of liraglutide, weight would gradually increase over the next 3 years. It also assumed that people whose glucose tolerance became normal on treatment would revert to being pre-diabetic after 3 years.",0.95,"company"),
("annual_price","£2,289.00 in year 1 and £2,380.56 in year 2 at list price (pack of 5 pre-filled pens £196.20); a confidential patient access scheme discount applies",2289.0,2380.56,"GBP per patient per year",None,"reported",SUB,21,
 "The annual cost in the 1st year of treatment is £2,289.00 and £2,380.56 in the 2nd year.",0.97,"company"),
("icer","£11,293 per QALY (company base case); £13,569 per QALY (ERG base case), versus diet and exercise",11293.0,13569.0,"GBP per QALY gained","lifetime horizon","reported",FG,14,
 "The company's base-case ICER for liraglutide plus diet and exercise compared with diet and exercise alone was £11,293 per QALY gained.",0.98,"company"),
("specialist_service_requirement","Prescribed in secondary care by a specialist multidisciplinary tier 3 weight management service",None,None,None,None,"reported",FG,8,
 "The committee concluded that a tier 3 service is the appropriate context in which liraglutide would be offered but acknowledged that, at present, access to these services varies.",0.94,"committee"),
("stopping_rule","Discontinue after 12 weeks on the 3.0 mg/day maintenance dose if less than 5% of initial body weight has been lost",5.0,None,"% initial body weight","at 12 weeks","reported",SUB,12,
 "As part of the EMA licence, a stopping rule is applied to ‘non-responders’ of liraglutide 3.0mg, where treatment should be discontinued after 12 weeks on the 3.0mg/day maintenance dose if patients have not lost 5% of their initial body weight.",0.97,"marketing_authorisation"),
]

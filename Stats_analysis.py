import pandas as pd


# ============================================================
# 1. LOAD DATA
# ============================================================

breast_cancer_data = pd.read_csv("breast_cancer_rough_practice_data.csv")

print("\n========== FIRST 5 ROWS ==========")
print(breast_cancer_data.head())

print("\n========== SHAPE ==========")
print(breast_cancer_data.shape)

print("\n========== COLUMNS ==========")
print(breast_cancer_data.columns)

print("\n========== DATA INFO ==========")
breast_cancer_data.info()


# ============================================================
# 2. CHECK MISSING VALUES AND DUPLICATES
# ============================================================

print("\n========== MISSING VALUES ==========")
print(breast_cancer_data.isnull().sum())

print("\n========== DUPLICATES ==========")
print(breast_cancer_data.duplicated().sum())

print("\n========== DESCRIPTIVE STATISTICS ==========")
print(breast_cancer_data.describe())


# ============================================================
# 3. REMOVE DUPLICATES
# ============================================================

breast_cancer_data = breast_cancer_data.drop_duplicates()

print("\n========== SHAPE AFTER REMOVING DUPLICATES ==========")
print(breast_cancer_data.shape)

print("\n========== MISSING VALUES AFTER DUPLICATES ==========")
print(breast_cancer_data.isnull().sum())


# ============================================================
# 4. CONVERT NUMERICAL COLUMNS
# ============================================================

breast_cancer_data["age"] = pd.to_numeric(
    breast_cancer_data["age"],
    errors="coerce"
)

breast_cancer_data["bmi"] = pd.to_numeric(
    breast_cancer_data["bmi"],
    errors="coerce"
)

print("\n========== DATA TYPES AFTER CONVERSION ==========")
breast_cancer_data.info()


# ============================================================
# 5. MISSING VALUE PERCENTAGE
# ============================================================

missing_percentage = (
    breast_cancer_data.isnull().sum()
    / len(breast_cancer_data)
    * 100
)

print("\n========== MISSING VALUE PERCENTAGE ==========")
print(missing_percentage)


# ============================================================
# 6. CLEAN SEX COLUMN
# ============================================================

breast_cancer_data["sex"] = (
    breast_cancer_data["sex"]
    .str.strip()
    .str.lower()
    .replace("f", "female")
    .str.title()
)

print("\n========== SEX ==========")
print(
    breast_cancer_data["sex"]
    .value_counts(dropna=False)
)


# ============================================================
# 7. CLEAN COUNTRY COLUMN
# ============================================================

breast_cancer_data["country"] = (
    breast_cancer_data["country"]
    .str.strip()
)

breast_cancer_data["country"] = (
    breast_cancer_data["country"]
    .replace("india", "India")
)

breast_cancer_data["country"] = (
    breast_cancer_data["country"]
    .replace("U.K.", "UK")
)

print("\n========== COUNTRY ==========")
print(
    breast_cancer_data["country"]
    .value_counts(dropna=False)
)


# ============================================================
# 8. CLEAN FAMILY HISTORY
# ============================================================

breast_cancer_data["family_history"] = (
    breast_cancer_data["family_history"]
    .str.strip()
    .str.lower()
    .str.title()
)

print("\n========== FAMILY HISTORY ==========")
print(
    breast_cancer_data["family_history"]
    .value_counts(dropna=False)
)


# ============================================================
# 9. CLEAN SMOKING
# ============================================================

breast_cancer_data["smoking"] = (
    breast_cancer_data["smoking"]
    .str.strip()
    .str.lower()
    .str.title()
)

print("\n========== SMOKING ==========")
print(
    breast_cancer_data["smoking"]
    .value_counts(dropna=False)
)


# ============================================================
# 10. CLEAN ALCOHOL USE
# ============================================================

breast_cancer_data["alcohol_use"] = (
    breast_cancer_data["alcohol_use"]
    .str.strip()
    .str.lower()
    .str.title()
)

print("\n========== ALCOHOL USE ==========")
print(
    breast_cancer_data["alcohol_use"]
    .value_counts(dropna=False)
)


# ============================================================
# 11. CLEAN PHYSICAL ACTIVITY
# ============================================================

breast_cancer_data["physical_activity"] = (
    breast_cancer_data["physical_activity"]
    .str.strip()
    .str.lower()
    .str.title()
)

print("\n========== PHYSICAL ACTIVITY ==========")
print(
    breast_cancer_data["physical_activity"]
    .value_counts(dropna=False)
)


# ============================================================
# 12. CLEAN SCREENING
# ============================================================

breast_cancer_data["screening"] = (
    breast_cancer_data["screening"]
    .str.strip()
    .str.lower()
    .str.title()
)

print("\n========== SCREENING ==========")
print(
    breast_cancer_data["screening"]
    .value_counts(dropna=False)
)


# ============================================================
# 13. CLEAN CANCER STAGE
# ============================================================

breast_cancer_data["cancer_stage"] = (
    breast_cancer_data["cancer_stage"]
    .str.strip()
    .str.upper()
    .replace({
        "STAGE 1": "I",
        "STAGE I": "I",
        "STAGE 2": "II",
        "STAGE II": "II",
        "STAGE 3": "III",
        "STAGE III": "III",
        "STAGE 4": "IV",
        "STAGE IV": "IV"
    })
)

print("\n========== CANCER STAGE ==========")
print(
    breast_cancer_data["cancer_stage"]
    .value_counts(dropna=False)
)


# ============================================================
# 14. SEX DISTRIBUTION
# ============================================================

print("\n========== SEX DISTRIBUTION ==========")

print(
    breast_cancer_data["sex"]
    .value_counts(dropna=False)
)


# ============================================================
# 15. AGE DESCRIPTIVE STATISTICS
# ============================================================

print("\n========== AGE STATISTICS ==========")

print(
    breast_cancer_data["age"].describe()
)


# ============================================================
# 16. AVERAGE AGE BY CANCER STAGE
# ============================================================

print("\n========== AVERAGE AGE BY CANCER STAGE ==========")

print(
    breast_cancer_data
    .groupby("cancer_stage")["age"]
    .mean()
)


# ============================================================
# 17. CANCER STAGE COUNTS
# ============================================================

print("\n========== CANCER STAGE COUNTS ==========")

print(
    breast_cancer_data["cancer_stage"]
    .value_counts(dropna=False)
)


# ============================================================
# 18. RANDOM VARIABLE
# ============================================================

print("\n========== RANDOM VARIABLE ==========")

print("Random variable X = Cancer Stage")

print("Sample Space:")
print(["I", "II", "III", "IV"])


# ============================================================
# 19. PMF - PROBABILITY MASS FUNCTION
# ============================================================

print("\n========== PMF OF CANCER STAGE ==========")

stage_order = ["I", "II", "III", "IV"]

stage_counts = (
    breast_cancer_data["cancer_stage"]
    .value_counts()
    .reindex(stage_order)
    .fillna(0)
)

pmf = stage_counts / stage_counts.sum()

print(pmf)

print("\nPMF SUM:")
print(pmf.sum())


# ============================================================
# 20. CDF - CUMULATIVE DISTRIBUTION FUNCTION
# ============================================================

print("\n========== CDF OF CANCER STAGE ==========")

cdf = pmf.cumsum()

print(cdf)


# ============================================================
# 21. PROBABILITY OF EACH CANCER STAGE
# ============================================================

print("\n========== STAGE PROBABILITIES ==========")

for stage in stage_order:
    print(
        f"P(Stage {stage}) = {pmf[stage]:.4f}"
    )


# ============================================================
# 22. EXAMPLE CDF PROBABILITIES
# ============================================================

print("\n========== CDF PROBABILITIES ==========")

print(
    "P(X <= II) =",
    cdf["II"]
)

print(
    "P(X <= III) =",
    cdf["III"]
)


# ============================================================
# 23. AGE AS A CONTINUOUS RANDOM VARIABLE
# ============================================================

print("\n========== AGE PROBABILITIES ==========")

prob_age_60_or_less = (
    breast_cancer_data["age"] <= 60
).mean()

prob_age_above_60 = (
    breast_cancer_data["age"] > 60
).mean()

print(
    "P(Age <= 60) =",
    prob_age_60_or_less
)

print(
    "P(Age > 60) =",
    prob_age_above_60
)


# ============================================================
# 24. CONDITIONAL PROBABILITY
# ============================================================

print("\n========== CONDITIONAL PROBABILITY ==========")

print("\nSmoking distribution within each cancer stage:")

conditional_smoking = pd.crosstab(
    breast_cancer_data["cancer_stage"],
    breast_cancer_data["smoking"],
    normalize="index"
)

print(conditional_smoking)


# ============================================================
# 25. P(CURRENT SMOKER | CANCER STAGE III)
# ============================================================

print(
    "\nP(Current Smoker | Stage III) ="
)

stage_iii_data = breast_cancer_data[
    breast_cancer_data["cancer_stage"] == "III"
]

prob_current_given_stage_iii = (
    stage_iii_data["smoking"] == "Current"
).mean()

print(prob_current_given_stage_iii)


# ============================================================
# 26. MULTIPLICATION RULE
# ============================================================

print("\n========== MULTIPLICATION RULE ==========")

prob_stage_iii = (
    breast_cancer_data["cancer_stage"] == "III"
).mean()

prob_current_smoker_given_stage_iii = (
    stage_iii_data["smoking"] == "Current"
).mean()

prob_both = (
    prob_stage_iii
    * prob_current_smoker_given_stage_iii
)

print(
    "P(Stage III) =",
    prob_stage_iii
)

print(
    "P(Current | Stage III) =",
    prob_current_smoker_given_stage_iii
)

print(
    "P(Stage III AND Current) =",
    prob_both
)


# ============================================================
# 27. DIRECT CALCULATION OF JOINT PROBABILITY
# ============================================================

print("\n========== DIRECT JOINT PROBABILITY ==========")

direct_joint_probability = (
    (
        (breast_cancer_data["cancer_stage"] == "III")
        &
        (breast_cancer_data["smoking"] == "Current")
    )
).mean()

print(
    "Direct P(Stage III AND Current) =",
    direct_joint_probability
)


# ============================================================
# 28. INDEPENDENCE CHECK
# ============================================================

print("\n========== INDEPENDENCE CHECK ==========")

prob_current_smoker = (
    breast_cancer_data["smoking"] == "Current"
).mean()

prob_independent = (
    prob_stage_iii
    * prob_current_smoker
)

print(
    "P(Stage III) × P(Current) =",
    prob_independent
)

print(
    "Actual P(Stage III AND Current) =",
    direct_joint_probability
)

print(
    "Difference =",
    abs(
        direct_joint_probability
        - prob_independent
    )
)


# ============================================================
# 29. LAW OF TOTAL PROBABILITY
# ============================================================

print("\n========== LAW OF TOTAL PROBABILITY ==========")

total_probability_current = 0

for stage in stage_order:

    stage_data = breast_cancer_data[
        breast_cancer_data["cancer_stage"] == stage
    ]

    if len(stage_data) == 0:
        continue

    p_stage = len(stage_data) / len(
        breast_cancer_data[
            breast_cancer_data["cancer_stage"].notna()
        ]
    )

    p_current_given_stage = (
        stage_data["smoking"] == "Current"
    ).mean()

    contribution = (
        p_current_given_stage
        * p_stage
    )

    total_probability_current += contribution

    print(
        f"Stage {stage}: "
        f"P(Current|{stage}) = "
        f"{p_current_given_stage:.4f}, "
        f"P({stage}) = {p_stage:.4f}, "
        f"Contribution = {contribution:.4f}"
    )

print(
    "\nP(Current smoker) using Total Probability =",
    total_probability_current
)


# ============================================================
# 30. BAYES' THEOREM
# ============================================================

print("\n========== BAYES' THEOREM ==========")

# We want:
# P(Stage III | Current Smoker)

p_current_given_stage_iii = (
    stage_iii_data["smoking"] == "Current"
).mean()

p_stage_iii = (
    breast_cancer_data["cancer_stage"] == "III"
).mean()

p_current = (
    breast_cancer_data["smoking"] == "Current"
).mean()

bayes_probability = (
    p_current_given_stage_iii
    * p_stage_iii
    / p_current
)

print(
    "P(Stage III | Current Smoker) =",
    bayes_probability
)


# ============================================================
# 31. DIRECT BAYES CHECK
# ============================================================

print("\n========== DIRECT CHECK ==========")

current_smokers = breast_cancer_data[
    breast_cancer_data["smoking"] == "Current"
]

direct_bayes = (
    current_smokers["cancer_stage"] == "III"
).mean()

print(
    "Direct P(Stage III | Current Smoker) =",
    direct_bayes
)


# ============================================================
# 32. AGE BY CANCER STAGE
# ============================================================

print("\n========== AGE BY CANCER STAGE ==========")

print(
    breast_cancer_data
    .groupby("cancer_stage")["age"]
    .agg(["count", "mean", "median", "std", "min", "max"])
)


# ============================================================
# 33. FINAL MISSING VALUE CHECK
# ============================================================

print("\n========== FINAL MISSING VALUES ==========")

print(
    breast_cancer_data.isnull().sum()
)


print("\n========== ANALYSIS COMPLETE ==========")



import matplotlib.pyplot as plt


# ==========================================
# GRAPH 3: SMOKING STATUS
# ==========================================

smoking_counts = (
    breast_cancer_data["smoking"]
    .dropna()
    .astype(str)
    .value_counts()
)

plt.figure(figsize=(8, 5))
plt.bar(smoking_counts.index, smoking_counts.values)

plt.title("Smoking Status Distribution")
plt.xlabel("Smoking Status")
plt.ylabel("Number of Patients")

plt.tight_layout()
plt.show()



# ==========================================
# GRAPH 5: CANCER STAGE
# ==========================================

stage_data = (
    breast_cancer_data["cancer_stage"]
    .dropna()
    .astype(str)
    .str.strip()
    .str.upper()
    .replace({
        "STAGE I": "I",
        "STAGE II": "II",
        "STAGE III": "III",
        "STAGE IV": "IV"
    })
)

stage_counts = stage_data.value_counts()

plt.figure(figsize=(8, 5))
plt.bar(stage_counts.index, stage_counts.values)

plt.title("Cancer Stage Distribution")
plt.xlabel("Cancer Stage")
plt.ylabel("Number of Patients")

plt.tight_layout()
plt.show()

# ==========================================
# GRAPH 6: PHYSICAL ACTIVITY DISTRIBUTION
# ==========================================

activity_counts = (
    breast_cancer_data["physical_activity"]
    .dropna()
    .astype(str)
    .str.strip()
    .value_counts()
)

plt.figure(figsize=(8, 5))
plt.bar(activity_counts.index, activity_counts.values)

plt.title("Physical Activity Distribution")
plt.xlabel("Physical Activity Level")
plt.ylabel("Number of Patients")

plt.tight_layout()
plt.show()


# ==========================================
# GRAPH 7: ALCOHOL USE DISTRIBUTION
# ==========================================

alcohol_counts = (
    breast_cancer_data["alcohol_use"]
    .dropna()
    .astype(str)
    .str.strip()
    .value_counts()
)

plt.figure(figsize=(8, 5))
plt.bar(alcohol_counts.index, alcohol_counts.values)

plt.title("Alcohol Use Distribution")
plt.xlabel("Alcohol Use")
plt.ylabel("Number of Patients")

plt.tight_layout()
plt.show()


# ==========================================
# GRAPH 8: SCREENING STATUS BY CANCER STAGE
# ==========================================

screening_stage = pd.crosstab(
    breast_cancer_data["cancer_stage"].astype(str).str.strip().str.upper(),
    breast_cancer_data["screening"].astype(str).str.strip()
)

plt.figure(figsize=(9, 5))
screening_stage.plot(kind="bar", ax=plt.gca())

plt.title("Screening Status by Cancer Stage")
plt.xlabel("Cancer Stage")
plt.ylabel("Number of Patients")
plt.xticks(rotation=0)
plt.legend(title="Screening Status")

plt.tight_layout()
plt.show()


# ==========================================
# GRAPH 9: SMOKING STATUS BY CANCER STAGE
# ==========================================

smoking_stage = pd.crosstab(
    breast_cancer_data["cancer_stage"].astype(str).str.strip().str.upper(),
    breast_cancer_data["smoking"].astype(str).str.strip()
)

plt.figure(figsize=(9, 5))
smoking_stage.plot(kind="bar", ax=plt.gca())

plt.title("Smoking Status by Cancer Stage")
plt.xlabel("Cancer Stage")
plt.ylabel("Number of Patients")
plt.xticks(rotation=0)
plt.legend(title="Smoking Status")

plt.tight_layout()
plt.show()


# ==========================================
# GRAPH 10: CANCER STAGE VS MORTALITY RATE
# ==========================================

mortality_data = breast_cancer_data.copy()

mortality_data["mortality_rate"] = pd.to_numeric(
    mortality_data["mortality_rate"],
    errors="coerce"
)

mortality_data["stage_clean"] = (
    mortality_data["cancer_stage"]
    .dropna()
    .astype(str)
    .str.strip()
    .str.upper()
    .replace({
        "STAGE I": "I",
        "STAGE II": "II",
        "STAGE III": "III",
        "STAGE IV": "IV"
    })
)

stage_mortality = (
    mortality_data
    .dropna(subset=["stage_clean", "mortality_rate"])
    .groupby("stage_clean")["mortality_rate"]
    .mean()
)

stage_order = ["I", "II", "III", "IV"]
stage_mortality = stage_mortality.reindex(
    [x for x in stage_order if x in stage_mortality.index]
)

plt.figure(figsize=(8, 5))
plt.plot(
    stage_mortality.index,
    stage_mortality.values,
    marker="o"
)

plt.title("Cancer Stage vs Average Mortality Rate")
plt.xlabel("Cancer Stage")
plt.ylabel("Average Mortality Rate")

plt.tight_layout()
plt.show()

# ==========================================
# GRAPH 11: BMI DISTRIBUTION
# ==========================================

bmi_data = pd.to_numeric(
    breast_cancer_data["bmi"],
    errors="coerce"
).dropna()

plt.figure(figsize=(8, 5))
plt.hist(bmi_data, bins=10)

plt.title("BMI Distribution of Patients")
plt.xlabel("BMI")
plt.ylabel("Number of Patients")

plt.tight_layout()
plt.show()


# ==========================================
# GRAPH 12: INCIDENCE RATE DISTRIBUTION
# ==========================================

incidence_data = pd.to_numeric(
    breast_cancer_data["incidence_rate"],
    errors="coerce"
).dropna()

plt.figure(figsize=(8, 5))
plt.hist(incidence_data, bins=10)

plt.title("Cancer Incidence Rate Distribution")
plt.xlabel("Incidence Rate")
plt.ylabel("Number of Patients")

plt.tight_layout()
plt.show()


# ==========================================
# GRAPH 13: AGE VS BMI
# ==========================================

age_bmi = breast_cancer_data.copy()

age_bmi["age"] = pd.to_numeric(
    age_bmi["age"],
    errors="coerce"
)

age_bmi["bmi"] = pd.to_numeric(
    age_bmi["bmi"],
    errors="coerce"
)

age_bmi = age_bmi.dropna(subset=["age", "bmi"])

plt.figure(figsize=(8, 5))
plt.scatter(age_bmi["age"], age_bmi["bmi"])

plt.title("Age vs BMI")
plt.xlabel("Age")
plt.ylabel("BMI")

plt.tight_layout()
plt.show()


# ==========================================
# GRAPH 14: AGE VS MORTALITY RATE
# ==========================================

age_mortality = breast_cancer_data.copy()

age_mortality["age"] = pd.to_numeric(
    age_mortality["age"],
    errors="coerce"
)

age_mortality["mortality_rate"] = pd.to_numeric(
    age_mortality["mortality_rate"],
    errors="coerce"
)

age_mortality = age_mortality.dropna(
    subset=["age", "mortality_rate"]
)

plt.figure(figsize=(8, 5))
plt.scatter(
    age_mortality["age"],
    age_mortality["mortality_rate"]
)

plt.title("Age vs Mortality Rate")
plt.xlabel("Age")
plt.ylabel("Mortality Rate")

plt.tight_layout()
plt.show()


# ==========================================
# GRAPH 15: INCIDENCE RATE VS MORTALITY RATE
# ==========================================

rate_data = breast_cancer_data.copy()

rate_data["incidence_rate"] = pd.to_numeric(
    rate_data["incidence_rate"],
    errors="coerce"
)

rate_data["mortality_rate"] = pd.to_numeric(
    rate_data["mortality_rate"],
    errors="coerce"
)

rate_data = rate_data.dropna(
    subset=["incidence_rate", "mortality_rate"]
)

plt.figure(figsize=(8, 5))
plt.scatter(
    rate_data["incidence_rate"],
    rate_data["mortality_rate"]
)

plt.title("Incidence Rate vs Mortality Rate")
plt.xlabel("Incidence Rate")
plt.ylabel("Mortality Rate")

plt.tight_layout()
plt.show()

# ==========================================
# GRAPH 16: AVERAGE BMI BY CANCER STAGE
# ==========================================

bmi_stage_data = breast_cancer_data.copy()

bmi_stage_data["bmi"] = pd.to_numeric(
    bmi_stage_data["bmi"],
    errors="coerce"
)

bmi_stage_data["stage_clean"] = (
    bmi_stage_data["cancer_stage"]
    .dropna()
    .astype(str)
    .str.strip()
    .str.upper()
    .replace({
        "STAGE I": "I",
        "STAGE II": "II",
        "STAGE III": "III",
        "STAGE IV": "IV"
    })
)

bmi_stage = (
    bmi_stage_data
    .dropna(subset=["stage_clean", "bmi"])
    .groupby("stage_clean")["bmi"]
    .mean()
)

stage_order = ["I", "II", "III", "IV"]
bmi_stage = bmi_stage.reindex(
    [x for x in stage_order if x in bmi_stage.index]
)

plt.figure(figsize=(8, 5))
plt.bar(bmi_stage.index, bmi_stage.values)

plt.title("Average BMI by Cancer Stage")
plt.xlabel("Cancer Stage")
plt.ylabel("Average BMI")

plt.tight_layout()
plt.show()


# ==========================================
# GRAPH 17: AVERAGE AGE BY CANCER STAGE
# ==========================================

age_stage_data = breast_cancer_data.copy()

age_stage_data["age"] = pd.to_numeric(
    age_stage_data["age"],
    errors="coerce"
)

age_stage_data["stage_clean"] = (
    age_stage_data["cancer_stage"]
    .dropna()
    .astype(str)
    .str.strip()
    .str.upper()
    .replace({
        "STAGE I": "I",
        "STAGE II": "II",
        "STAGE III": "III",
        "STAGE IV": "IV"
    })
)

age_stage = (
    age_stage_data
    .dropna(subset=["stage_clean", "age"])
    .groupby("stage_clean")["age"]
    .mean()
)

age_stage = age_stage.reindex(
    [x for x in stage_order if x in age_stage.index]
)

plt.figure(figsize=(8, 5))
plt.bar(age_stage.index, age_stage.values)

plt.title("Average Age by Cancer Stage")
plt.xlabel("Cancer Stage")
plt.ylabel("Average Age")

plt.tight_layout()
plt.show()


# ==========================================
# GRAPH 18: PHYSICAL ACTIVITY BY CANCER STAGE
# ==========================================

'''activity_stage = pd.crosstab(
    breast_cancer_data["cancer_stage"]
    .astype(str)
    .str.strip()
    .str.upper(),
    breast_cancer_data["physical_activity"]
    .astype(str)
    .str.strip()
)

activity_stage.index = activity_stage.index.str.replace(
    "STAGE ", "", regex=False
)

plt.figure(figsize=(9, 5))
activity_stage.plot(kind="bar", ax=plt.gca())

plt.title("Physical Activity by Cancer Stage")
plt.xlabel("Cancer Stage")
plt.ylabel("Number of Patients")
plt.xticks(rotation=0)
plt.legend(title="Physical Activity")

plt.tight_layout()
plt.show()'''


# ==========================================
# GRAPH 19: ALCOHOL USE BY CANCER STAGE
# ==========================================

alcohol_stage = pd.crosstab(
    breast_cancer_data["cancer_stage"]
    .astype(str)
    .str.strip()
    .str.upper(),
    breast_cancer_data["alcohol_use"]
    .astype(str)
    .str.strip()
)

alcohol_stage.index = alcohol_stage.index.str.replace(
    "STAGE ", "", regex=False
)

plt.figure(figsize=(9, 5))
alcohol_stage.plot(kind="bar", ax=plt.gca())

plt.title("Alcohol Use by Cancer Stage")
plt.xlabel("Cancer Stage")
plt.ylabel("Number of Patients")
plt.xticks(rotation=0)
plt.legend(title="Alcohol Use")

plt.tight_layout()
plt.show()


# ==========================================
# GRAPH 20: SCREENING BY SMOKING STATUS
# ==========================================

screening_smoking = pd.crosstab(
    breast_cancer_data["smoking"]
    .astype(str)
    .str.strip(),
    breast_cancer_data["screening"]
    .astype(str)
    .str.strip()
)

plt.figure(figsize=(9, 5))
screening_smoking.plot(kind="bar", ax=plt.gca())

plt.title("Screening Status by Smoking Status")
plt.xlabel("Smoking Status")
plt.ylabel("Number of Patients")
plt.xticks(rotation=0)
plt.legend(title="Screening")

plt.tight_layout()
plt.show()

# ==========================================
# GRAPH 21: FAMILY HISTORY DISTRIBUTION
# ==========================================

family_counts = (
    breast_cancer_data["family_history"]
    .dropna()
    .astype(str)
    .str.strip()
    .value_counts()
)

plt.figure(figsize=(8, 5))
plt.bar(family_counts.index, family_counts.values)

plt.title("Family History Distribution")
plt.xlabel("Family History")
plt.ylabel("Number of Patients")

plt.tight_layout()
plt.show()


# ==========================================
# GRAPH 22: FAMILY HISTORY BY CANCER STAGE
# ==========================================

family_stage = pd.crosstab(
    breast_cancer_data["cancer_stage"]
    .astype(str)
    .str.strip()
    .str.upper(),
    breast_cancer_data["family_history"]
    .astype(str)
    .str.strip()
)

family_stage.index = family_stage.index.str.replace(
    "STAGE ", "", regex=False
)

plt.figure(figsize=(9, 5))
family_stage.plot(kind="bar", ax=plt.gca())

plt.title("Family History by Cancer Stage")
plt.xlabel("Cancer Stage")
plt.ylabel("Number of Patients")
plt.xticks(rotation=0)
plt.legend(title="Family History")

plt.tight_layout()
plt.show()


# ==========================================
# GRAPH 23: MORTALITY RATE DISTRIBUTION
# ==========================================

mortality_data = pd.to_numeric(
    breast_cancer_data["mortality_rate"],
    errors="coerce"
).dropna()

plt.figure(figsize=(8, 5))
plt.hist(mortality_data, bins=10)

plt.title("Mortality Rate Distribution")
plt.xlabel("Mortality Rate")
plt.ylabel("Number of Patients")

plt.tight_layout()
plt.show()


# ==========================================
# GRAPH 24: AVERAGE MORTALITY RATE BY STAGE
# ==========================================

stage_mortality_data = breast_cancer_data.copy()

stage_mortality_data["mortality_rate"] = pd.to_numeric(
    stage_mortality_data["mortality_rate"],
    errors="coerce"
)

stage_mortality_data["stage_clean"] = (
    stage_mortality_data["cancer_stage"]
    .astype(str)
    .str.strip()
    .str.upper()
    .str.replace("STAGE ", "", regex=False)
)

stage_mortality = (
    stage_mortality_data
    .dropna(subset=["mortality_rate"])
    .groupby("stage_clean")["mortality_rate"]
    .mean()
)

stage_order = ["I", "II", "III", "IV"]

stage_mortality = stage_mortality.reindex(
    [x for x in stage_order if x in stage_mortality.index]
)

plt.figure(figsize=(8, 5))
plt.bar(stage_mortality.index, stage_mortality.values)

plt.title("Average Mortality Rate by Cancer Stage")
plt.xlabel("Cancer Stage")
plt.ylabel("Average Mortality Rate")

plt.tight_layout()
plt.show()


# ==========================================
# GRAPH 25: INCIDENCE RATE VS AGE
# ==========================================

incidence_age = breast_cancer_data.copy()

incidence_age["age"] = pd.to_numeric(
    incidence_age["age"],
    errors="coerce"
)

incidence_age["incidence_rate"] = pd.to_numeric(
    incidence_age["incidence_rate"],
    errors="coerce"
)

incidence_age = incidence_age.dropna(
    subset=["age", "incidence_rate"]
)

plt.figure(figsize=(8, 5))
plt.scatter(
    incidence_age["age"],
    incidence_age["incidence_rate"]
)

plt.title("Age vs Incidence Rate")
plt.xlabel("Age")
plt.ylabel("Incidence Rate")

plt.tight_layout()
plt.show()


# ==========================================
# GRAPH 26: BMI VS MORTALITY RATE
# ==========================================

bmi_mortality = breast_cancer_data.copy()

bmi_mortality["bmi"] = pd.to_numeric(
    bmi_mortality["bmi"],
    errors="coerce"
)

bmi_mortality["mortality_rate"] = pd.to_numeric(
    bmi_mortality["mortality_rate"],
    errors="coerce"
)

bmi_mortality = bmi_mortality.dropna(
    subset=["bmi", "mortality_rate"]
)

plt.figure(figsize=(8, 5))
plt.scatter(
    bmi_mortality["bmi"],
    bmi_mortality["mortality_rate"]
)

plt.title("BMI vs Mortality Rate")
plt.xlabel("BMI")
plt.ylabel("Mortality Rate")

plt.tight_layout()
plt.show()


# ==========================================
# GRAPH 27: YEARLY PATIENT COUNT
# ==========================================

year_data = pd.to_numeric(
    breast_cancer_data["year"],
    errors="coerce"
).dropna()

year_counts = year_data.value_counts().sort_index()

plt.figure(figsize=(9, 5))
plt.plot(
    year_counts.index,
    year_counts.values,
    marker="o"
)

plt.title("Number of Patients by Year")
plt.xlabel("Year")
plt.ylabel("Number of Patients")

plt.tight_layout()
plt.show()


# ==========================================
# GRAPH 28: AVERAGE INCIDENCE RATE BY YEAR
# ==========================================

year_incidence_data = breast_cancer_data.copy()

year_incidence_data["year"] = pd.to_numeric(
    year_incidence_data["year"],
    errors="coerce"
)

year_incidence_data["incidence_rate"] = pd.to_numeric(
    year_incidence_data["incidence_rate"],
    errors="coerce"
)

year_incidence = (
    year_incidence_data
    .dropna(subset=["year", "incidence_rate"])
    .groupby("year")["incidence_rate"]
    .mean()
    .sort_index()
)

plt.figure(figsize=(9, 5))
plt.plot(
    year_incidence.index,
    year_incidence.values,
    marker="o"
)

plt.title("Average Incidence Rate by Year")
plt.xlabel("Year")
plt.ylabel("Average Incidence Rate")

plt.tight_layout()
plt.show()


# ==========================================
# GRAPH 29: AVERAGE MORTALITY RATE BY YEAR
# ==========================================

year_mortality_data = breast_cancer_data.copy()

year_mortality_data["year"] = pd.to_numeric(
    year_mortality_data["year"],
    errors="coerce"
)

year_mortality_data["mortality_rate"] = pd.to_numeric(
    year_mortality_data["mortality_rate"],
    errors="coerce"
)

year_mortality = (
    year_mortality_data
    .dropna(subset=["year", "mortality_rate"])
    .groupby("year")["mortality_rate"]
    .mean()
    .sort_index()
)

plt.figure(figsize=(9, 5))
plt.plot(
    year_mortality.index,
    year_mortality.values,
    marker="o"
)

plt.title("Average Mortality Rate by Year")
plt.xlabel("Year")
plt.ylabel("Average Mortality Rate")

plt.tight_layout()
plt.show()


# ==========================================
# GRAPH 30: PHYSICAL ACTIVITY VS BMI
# ==========================================

activity_bmi = breast_cancer_data.copy()

activity_bmi["bmi"] = pd.to_numeric(
    activity_bmi["bmi"],
    errors="coerce"
)

activity_bmi = activity_bmi.dropna(
    subset=["physical_activity", "bmi"]
)

activity_bmi["physical_activity"] = (
    activity_bmi["physical_activity"]
    .astype(str)
    .str.strip()
)

average_bmi_activity = (
    activity_bmi
    .groupby("physical_activity")["bmi"]
    .mean()
)

plt.figure(figsize=(8, 5))
plt.bar(
    average_bmi_activity.index,
    average_bmi_activity.values
)

plt.title("Average BMI by Physical Activity Level")
plt.xlabel("Physical Activity Level")
plt.ylabel("Average BMI")

plt.tight_layout()
plt.show()

# ============================================================
# STATISTICAL ANALYSIS: CORRELATION
# ============================================================

print("\n========================================")
print("CORRELATION ANALYSIS")
print("========================================")

numeric_columns = [
    "age",
    "bmi",
    "incidence_rate",
    "mortality_rate"
]

correlation_data = breast_cancer_data[numeric_columns].copy()

correlation_data = correlation_data.apply(
    pd.to_numeric,
    errors="coerce"
)

correlation_matrix = correlation_data.corr()

print("\nCorrelation Matrix:")
print(correlation_matrix.round(3))

# ============================================================
# CORRELATION HEATMAP
# ============================================================

plt.figure(figsize=(8, 6))

plt.imshow(
    correlation_matrix,
    cmap="coolwarm",
    interpolation="nearest"
)

plt.colorbar(label="Correlation")

plt.xticks(
    range(len(correlation_matrix.columns)),
    correlation_matrix.columns,
    rotation=45
)

plt.yticks(
    range(len(correlation_matrix.index)),
    correlation_matrix.index
)

for i in range(len(correlation_matrix.index)):
    for j in range(len(correlation_matrix.columns)):
        plt.text(
            j,
            i,
            f"{correlation_matrix.iloc[i, j]:.2f}",
            ha="center",
            va="center"
        )

plt.title("Correlation Heatmap of Numerical Variables")
plt.tight_layout()
plt.show()

# ============================================================
# AGE DISTRIBUTION
# ============================================================

plt.figure(figsize=(8, 5))

age_data = pd.to_numeric(
    breast_cancer_data["age"],
    errors="coerce"
).dropna()

plt.hist(
    age_data,
    bins=15,
    edgecolor="black"
)

plt.title("Age Distribution of Patients")
plt.xlabel("Age")
plt.ylabel("Number of Patients")

plt.tight_layout()
plt.show()

# ============================================================
# BMI DISTRIBUTION
# ============================================================

plt.figure(figsize=(8, 5))

bmi_data = pd.to_numeric(
    breast_cancer_data["bmi"],
    errors="coerce"
).dropna()

plt.hist(
    bmi_data,
    bins=15,
    edgecolor="black"
)

plt.title("BMI Distribution of Patients")
plt.xlabel("BMI")
plt.ylabel("Number of Patients")

plt.tight_layout()
plt.show()
# ============================================================
# INCIDENCE RATE DISTRIBUTION
# ============================================================

plt.figure(figsize=(8, 5))

incidence_data = pd.to_numeric(
    breast_cancer_data["incidence_rate"],
    errors="coerce"
).dropna()

plt.hist(
    incidence_data,
    bins=15,
    edgecolor="black"
)

plt.title("Incidence Rate Distribution")
plt.xlabel("Incidence Rate")
plt.ylabel("Number of Patients")

plt.tight_layout()
plt.show()

# ============================================================
# INCIDENCE RATE DISTRIBUTION
# ============================================================

plt.figure(figsize=(8, 5))

incidence_data = pd.to_numeric(
    breast_cancer_data["incidence_rate"],
    errors="coerce"
).dropna()

plt.hist(
    incidence_data,
    bins=15,
    edgecolor="black"
)

plt.title("Incidence Rate Distribution")
plt.xlabel("Incidence Rate")
plt.ylabel("Number of Patients")

plt.tight_layout()
plt.show()

# ============================================================
# MORTALITY RATE DISTRIBUTION
# ============================================================

plt.figure(figsize=(8, 5))

mortality_data = pd.to_numeric(
    breast_cancer_data["mortality_rate"],
    errors="coerce"
).dropna()

plt.hist(
    mortality_data,
    bins=15,
    edgecolor="black"
)

plt.title("Mortality Rate Distribution")
plt.xlabel("Mortality Rate")
plt.ylabel("Number of Patients")

plt.tight_layout()
plt.show()

# ============================================================
# AGE VS BMI
# ============================================================

age_bmi = breast_cancer_data[["age", "bmi"]].copy()

age_bmi["age"] = pd.to_numeric(age_bmi["age"], errors="coerce")
age_bmi["bmi"] = pd.to_numeric(age_bmi["bmi"], errors="coerce")

age_bmi = age_bmi.dropna()

plt.figure(figsize=(8, 5))

plt.scatter(
    age_bmi["age"],
    age_bmi["bmi"],
    alpha=0.6
)

plt.title("Age vs BMI")
plt.xlabel("Age")
plt.ylabel("BMI")

plt.tight_layout()
plt.show()

# ============================================================
# AGE VS INCIDENCE RATE
# ============================================================

age_incidence = breast_cancer_data[
    ["age", "incidence_rate"]
].copy()

age_incidence["age"] = pd.to_numeric(
    age_incidence["age"],
    errors="coerce"
)

age_incidence["incidence_rate"] = pd.to_numeric(
    age_incidence["incidence_rate"],
    errors="coerce"
)

age_incidence = age_incidence.dropna()

plt.figure(figsize=(8, 5))

plt.scatter(
    age_incidence["age"],
    age_incidence["incidence_rate"],
    alpha=0.6
)

plt.title("Age vs Incidence Rate")
plt.xlabel("Age")
plt.ylabel("Incidence Rate")

plt.tight_layout()
plt.show()

# ============================================================
# INCIDENCE RATE VS MORTALITY RATE
# ============================================================

rate_data = breast_cancer_data[
    ["incidence_rate", "mortality_rate"]
].copy()

rate_data["incidence_rate"] = pd.to_numeric(
    rate_data["incidence_rate"],
    errors="coerce"
)

rate_data["mortality_rate"] = pd.to_numeric(
    rate_data["mortality_rate"],
    errors="coerce"
)

rate_data = rate_data.dropna()

plt.figure(figsize=(8, 5))

plt.scatter(
    rate_data["incidence_rate"],
    rate_data["mortality_rate"],
    alpha=0.6
)

plt.title("Incidence Rate vs Mortality Rate")
plt.xlabel("Incidence Rate")
plt.ylabel("Mortality Rate")

plt.tight_layout()
plt.show()
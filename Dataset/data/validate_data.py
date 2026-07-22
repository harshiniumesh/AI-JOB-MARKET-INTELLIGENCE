"""
AI Job Market Intelligence Platform — Data Validation
======================================================
Independently re-checks every CSV in data/raw for:
  - duplicate primary keys
  - orphan foreign keys (FK value not present in referenced PK)
  - NULL foreign keys
  - valid salary ranges (min <= max, both positive)
  - valid dates (parseable, within expected range)
  - skill / company / country / experience mapping consistency

Run: python3 validate_data.py [data_dir]
Exits with non-zero status and prints FAIL lines if any check fails.
"""
import os
import sys
import pandas as pd

DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(__file__), "..", "data", "raw"
)

failures = []
passes = []


def check(label, condition):
    if condition:
        passes.append(label)
    else:
        failures.append(label)


def load(name):
    return pd.read_csv(os.path.join(DATA_DIR, name))


def main():
    dim_date = load("Dim_Date.csv")
    dim_country = load("Dim_Country.csv")
    dim_location = load("Dim_Location.csv")
    dim_industry = load("Dim_Industry.csv")
    dim_company = load("Dim_Company.csv")
    dim_role = load("Dim_Role.csv")
    dim_experience_level = load("Dim_Experience_Level.csv")
    dim_skill = load("Dim_Skill.csv")
    dim_education = load("Dim_Education.csv")
    dim_certification = load("Dim_Certification.csv")
    dim_employment_type = load("Dim_Employment_Type.csv")
    dim_remote_type = load("Dim_Remote_Type.csv")
    dim_skill_meta = load("Dim_Skill_Learning_Metadata.csv")
    dim_project_rec = load("Dim_Project_Recommendation.csv")
    fact = load("Fact_Job_Postings.csv")
    bridge_skills = load("Bridge_Job_Skills.csv")
    bridge_certs = load("Bridge_Job_Certifications.csv")

    # ---------------------------------------------------------------
    # 1. No duplicate primary keys
    # ---------------------------------------------------------------
    pk_tables = [
        ("Dim_Date", dim_date, "date_key"),
        ("Dim_Country", dim_country, "country_id"),
        ("Dim_Location", dim_location, "location_id"),
        ("Dim_Industry", dim_industry, "industry_id"),
        ("Dim_Company", dim_company, "company_id"),
        ("Dim_Role", dim_role, "role_id"),
        ("Dim_Experience_Level", dim_experience_level, "experience_level_id"),
        ("Dim_Skill", dim_skill, "skill_id"),
        ("Dim_Education", dim_education, "education_id"),
        ("Dim_Certification", dim_certification, "certification_id"),
        ("Dim_Employment_Type", dim_employment_type, "employment_type_id"),
        ("Dim_Remote_Type", dim_remote_type, "remote_type_id"),
        ("Dim_Skill_Learning_Metadata", dim_skill_meta, "skill_id"),
        ("Dim_Project_Recommendation", dim_project_rec, "project_id"),
        ("Fact_Job_Postings", fact, "job_id"),
    ]
    for name, df, pk in pk_tables:
        check(f"No duplicate PK in {name}.{pk}", df[pk].is_unique)

    # composite PKs on bridge tables
    check("No duplicate PK in Bridge_Job_Skills (job_id, skill_id)",
          not bridge_skills.duplicated(subset=["job_id", "skill_id"]).any())
    check("No duplicate PK in Bridge_Job_Certifications (job_id, certification_id)",
          not bridge_certs.duplicated(subset=["job_id", "certification_id"]).any())

    # ---------------------------------------------------------------
    # 2 & 3. No orphan / NULL foreign keys
    # ---------------------------------------------------------------
    def check_fk(child_name, child_df, fk_col, parent_name, parent_df, parent_pk):
        check(f"No NULL FK: {child_name}.{fk_col}", child_df[fk_col].notna().all())
        orphan = ~child_df[fk_col].isin(parent_df[parent_pk])
        check(f"No orphan FK: {child_name}.{fk_col} -> {parent_name}.{parent_pk}",
              not orphan.any())

    check_fk("Dim_Location", dim_location, "country_id", "Dim_Country", dim_country, "country_id")
    check_fk("Dim_Company", dim_company, "industry_id", "Dim_Industry", dim_industry, "industry_id")
    check_fk("Dim_Company", dim_company, "headquarters_location_id", "Dim_Location", dim_location, "location_id")
    check_fk("Dim_Certification", dim_certification, "related_skill_id", "Dim_Skill", dim_skill, "skill_id")
    check_fk("Dim_Skill_Learning_Metadata", dim_skill_meta, "skill_id", "Dim_Skill", dim_skill, "skill_id")
    check_fk("Dim_Project_Recommendation", dim_project_rec, "related_skill_id", "Dim_Skill", dim_skill, "skill_id")

    check_fk("Fact_Job_Postings", fact, "posted_date_key", "Dim_Date", dim_date, "date_key")
    check_fk("Fact_Job_Postings", fact, "company_id", "Dim_Company", dim_company, "company_id")
    check_fk("Fact_Job_Postings", fact, "location_id", "Dim_Location", dim_location, "location_id")
    check_fk("Fact_Job_Postings", fact, "role_id", "Dim_Role", dim_role, "role_id")
    check_fk("Fact_Job_Postings", fact, "experience_level_id", "Dim_Experience_Level", dim_experience_level, "experience_level_id")
    check_fk("Fact_Job_Postings", fact, "education_id", "Dim_Education", dim_education, "education_id")
    check_fk("Fact_Job_Postings", fact, "employment_type_id", "Dim_Employment_Type", dim_employment_type, "employment_type_id")
    check_fk("Fact_Job_Postings", fact, "remote_type_id", "Dim_Remote_Type", dim_remote_type, "remote_type_id")

    check_fk("Bridge_Job_Skills", bridge_skills, "job_id", "Fact_Job_Postings", fact, "job_id")
    check_fk("Bridge_Job_Skills", bridge_skills, "skill_id", "Dim_Skill", dim_skill, "skill_id")
    check_fk("Bridge_Job_Certifications", bridge_certs, "job_id", "Fact_Job_Postings", fact, "job_id")
    check_fk("Bridge_Job_Certifications", bridge_certs, "certification_id", "Dim_Certification", dim_certification, "certification_id")

    # ---------------------------------------------------------------
    # 4. Relationship integrity: every job has >=1 skill row
    # ---------------------------------------------------------------
    jobs_with_skills = bridge_skills.job_id.nunique()
    check("Every job posting has at least one mapped skill",
          jobs_with_skills == fact.job_id.nunique())

    # ---------------------------------------------------------------
    # 5. Valid salary ranges
    # ---------------------------------------------------------------
    check("salary_min_usd > 0 for all postings", (fact.salary_min_usd > 0).all())
    check("salary_max_usd > 0 for all postings", (fact.salary_max_usd > 0).all())
    check("salary_min_usd <= salary_max_usd for all postings",
          (fact.salary_min_usd <= fact.salary_max_usd).all())
    check("salary values within plausible bounds (20k-500k USD)",
          fact.salary_min_usd.between(20000, 500000).all()
          and fact.salary_max_usd.between(20000, 500000).all())

    # ---------------------------------------------------------------
    # 6. Valid dates
    # ---------------------------------------------------------------
    parsed = pd.to_datetime(dim_date.full_date, format="%Y-%m-%d", errors="coerce")
    check("Dim_Date.full_date all parseable", parsed.notna().all())
    check("Dim_Date.date_key matches full_date (YYYYMMDD)",
          (dim_date.date_key == parsed.dt.strftime("%Y%m%d").astype(int)).all())
    check("All Fact_Job_Postings.posted_date_key exist in Dim_Date range",
          fact.posted_date_key.isin(dim_date.date_key).all())

    # ---------------------------------------------------------------
    # 7. Skill mappings — every skill_id used in bridge exists, every
    #    skill has learning metadata (1:1 coverage)
    # ---------------------------------------------------------------
    check("Every Dim_Skill row has exactly one Dim_Skill_Learning_Metadata row",
          set(dim_skill.skill_id) == set(dim_skill_meta.skill_id)
          and dim_skill_meta.skill_id.is_unique)

    # ---------------------------------------------------------------
    # 8. Company mappings — every company's industry & HQ location valid
    #    (covered above); additionally check company_size_band is a known value
    # ---------------------------------------------------------------
    valid_bands = {"1-50", "51-200", "201-1000", "1001-5000", "5000+"}
    check("Dim_Company.company_size_band values all valid",
          dim_company.company_size_band.isin(valid_bands).all())

    # ---------------------------------------------------------------
    # 9. Country mappings — every location's country resolves, every
    #    region_group is non-null
    # ---------------------------------------------------------------
    check("Dim_Country.region_group has no nulls", dim_country.region_group.notna().all())
    check("Dim_Location.city non-null OR is_remote_hub flag set",
          (dim_location.city.notna() | (dim_location.is_remote_hub == 1)).all())

    # ---------------------------------------------------------------
    # 10. Experience mappings — sort_order strictly increasing with years
    # ---------------------------------------------------------------
    exp_sorted = dim_experience_level.sort_values("sort_order")
    check("Dim_Experience_Level.min_years_experience increases with sort_order",
          exp_sorted.min_years_experience.is_monotonic_increasing)
    check("Every Fact_Job_Postings.experience_level_id maps to a known level",
          fact.experience_level_id.isin(dim_experience_level.experience_level_id).all())

    # ---------------------------------------------------------------
    # REPORT
    # ---------------------------------------------------------------
    print(f"Data directory: {os.path.abspath(DATA_DIR)}")
    print(f"Checks run: {len(passes) + len(failures)}   Passed: {len(passes)}   Failed: {len(failures)}\n")

    if failures:
        print("FAILED CHECKS:")
        for f in failures:
            print(f"  ✗ {f}")
        print()

    print("Row counts:")
    for name, df, pk in pk_tables:
        print(f"  {name:<32} {len(df):>6} rows")
    print(f"  {'Bridge_Job_Skills':<32} {len(bridge_skills):>6} rows")
    print(f"  {'Bridge_Job_Certifications':<32} {len(bridge_certs):>6} rows")
    print(f"  {'Dim_Country':<32} {len(dim_country):>6} rows")
    print(f"  {'Dim_Employment_Type':<32} {len(dim_employment_type):>6} rows")
    print(f"  {'Dim_Remote_Type':<32} {len(dim_remote_type):>6} rows")

    if failures:
        print(f"\nVALIDATION FAILED: {len(failures)} check(s) did not pass.")
        sys.exit(1)
    else:
        print("\nVALIDATION PASSED: all checks succeeded.")
        sys.exit(0)


if __name__ == "__main__":
    main()

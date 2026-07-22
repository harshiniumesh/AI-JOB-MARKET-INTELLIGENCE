"""
AI Job Market Intelligence Platform — Data Generator
=====================================================
Regenerates the ENTIRE data layer from scratch, deterministically (fixed seed).
Run:  python3 generate_data.py [output_dir]

Produces (in output_dir, default ./data/raw):
  Dim_Date.csv, Dim_Country.csv, Dim_Location.csv, Dim_Industry.csv,
  Dim_Company.csv, Dim_Role.csv, Dim_Experience_Level.csv, Dim_Skill.csv,
  Dim_Education.csv, Dim_Certification.csv, Dim_Employment_Type.csv,
  Dim_Remote_Type.csv, Dim_Skill_Learning_Metadata.csv,
  Dim_Project_Recommendation.csv, Fact_Job_Postings.csv,
  Bridge_Job_Skills.csv, Bridge_Job_Certifications.csv

Every foreign key is drawn from an already-generated dimension's primary key
range, so referential integrity is guaranteed by construction. validate_data.py
re-checks this independently after the fact.
"""
import os
import sys
import random
import datetime
import pandas as pd
import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(__file__), "..", "data", "raw"
)
os.makedirs(OUT_DIR, exist_ok=True)


def save(df: pd.DataFrame, name: str):
    path = os.path.join(OUT_DIR, name)
    df.to_csv(path, index=False)
    print(f"  wrote {name:<34} rows={len(df):>6}  cols={len(df.columns)}")


# ============================================================================
# 1. Dim_Date
# ============================================================================
def build_dim_date():
    start = datetime.date(2023, 1, 1)
    end = datetime.date(2025, 12, 31)
    dates = pd.date_range(start, end, freq="D")
    df = pd.DataFrame({"full_date": dates})
    df["date_key"] = df["full_date"].dt.strftime("%Y%m%d").astype(int)
    df["day_of_week"] = df["full_date"].dt.weekday + 1  # 1=Mon..7=Sun
    df["day_name"] = df["full_date"].dt.day_name()
    df["day_of_month"] = df["full_date"].dt.day
    df["week_of_year"] = df["full_date"].dt.isocalendar().week.astype(int)
    df["month_number"] = df["full_date"].dt.month
    df["month_name"] = df["full_date"].dt.month_name()
    df["quarter"] = df["full_date"].dt.quarter
    df["year"] = df["full_date"].dt.year
    df["year_month"] = df["full_date"].dt.strftime("%Y-%m")
    df["is_weekend"] = df["day_of_week"].isin([6, 7]).astype(int)
    df["full_date"] = df["full_date"].dt.strftime("%Y-%m-%d")
    cols = ["date_key", "full_date", "day_of_week", "day_name", "day_of_month",
            "week_of_year", "month_number", "month_name", "quarter", "year",
            "year_month", "is_weekend"]
    return df[cols]


# ============================================================================
# 2. Dim_Country
# ============================================================================
COUNTRIES = [
    ("United States", "North America", "US"), ("Canada", "North America", "CA"),
    ("Mexico", "North America", "MX"), ("United Kingdom", "Europe", "GB"),
    ("Germany", "Europe", "DE"), ("France", "Europe", "FR"),
    ("Netherlands", "Europe", "NL"), ("Ireland", "Europe", "IE"),
    ("Switzerland", "Europe", "CH"), ("Sweden", "Europe", "SE"),
    ("Spain", "Europe", "ES"), ("Poland", "Europe", "PL"),
    ("India", "APAC", "IN"), ("Singapore", "APAC", "SG"),
    ("Australia", "APAC", "AU"), ("Japan", "APAC", "JP"),
    ("China", "APAC", "CN"), ("South Korea", "APAC", "KR"),
    ("Israel", "Middle East", "IL"), ("United Arab Emirates", "Middle East", "AE"),
    ("Brazil", "South America", "BR"), ("Argentina", "South America", "AR"),
    ("South Africa", "Africa", "ZA"), ("Nigeria", "Africa", "NG"),
    ("New Zealand", "APAC", "NZ"),
]


def build_dim_country():
    rows = []
    for i, (name, region, code) in enumerate(COUNTRIES, start=1):
        rows.append({"country_id": i, "country_name": name,
                     "region_group": region, "country_code": code})
    return pd.DataFrame(rows)


# ============================================================================
# 3. Dim_Location  (city/region within a country; includes remote-hub rows)
# ============================================================================
CITIES = {
    "United States": ["San Francisco", "New York", "Seattle", "Austin", "Boston", "Chicago", "Denver"],
    "Canada": ["Toronto", "Vancouver", "Montreal"],
    "Mexico": ["Mexico City", "Guadalajara"],
    "United Kingdom": ["London", "Manchester", "Edinburgh"],
    "Germany": ["Berlin", "Munich", "Hamburg"],
    "France": ["Paris", "Lyon"],
    "Netherlands": ["Amsterdam"],
    "Ireland": ["Dublin"],
    "Switzerland": ["Zurich"],
    "Sweden": ["Stockholm"],
    "Spain": ["Madrid", "Barcelona"],
    "Poland": ["Warsaw"],
    "India": ["Bengaluru", "Hyderabad", "Pune", "Mumbai"],
    "Singapore": ["Singapore"],
    "Australia": ["Sydney", "Melbourne"],
    "Japan": ["Tokyo"],
    "China": ["Shanghai", "Shenzhen"],
    "South Korea": ["Seoul"],
    "Israel": ["Tel Aviv"],
    "United Arab Emirates": ["Dubai"],
    "Brazil": ["Sao Paulo"],
    "Argentina": ["Buenos Aires"],
    "South Africa": ["Cape Town"],
    "Nigeria": ["Lagos"],
    "New Zealand": ["Auckland"],
}


def build_dim_location(dim_country: pd.DataFrame):
    rows = []
    loc_id = 1
    country_lookup = dict(zip(dim_country.country_name, dim_country.country_id))
    for country, cities in CITIES.items():
        cid = country_lookup[country]
        for city in cities:
            rows.append({"location_id": loc_id, "city": city,
                         "state_or_region": None, "country_id": cid,
                         "is_remote_hub": 0})
            loc_id += 1
        # one country-wide "remote hub" location per country, used for fully-remote postings
        rows.append({"location_id": loc_id, "city": f"Remote - {country}",
                     "state_or_region": None, "country_id": cid,
                     "is_remote_hub": 1})
        loc_id += 1
    return pd.DataFrame(rows)


# ============================================================================
# 4. Dim_Industry
# ============================================================================
INDUSTRIES = [
    "Software & SaaS", "Financial Services", "Healthcare & Life Sciences",
    "E-commerce & Retail", "Autonomous Vehicles", "Cybersecurity",
    "Telecommunications", "Gaming & Entertainment", "Government & Public Sector",
    "Manufacturing & Robotics", "Energy & Utilities", "Consulting",
    "Education Technology", "Media & Advertising", "Semiconductor & Hardware",
]


def build_dim_industry():
    return pd.DataFrame(
        [{"industry_id": i + 1, "industry_name": n} for i, n in enumerate(INDUSTRIES)]
    )


# ============================================================================
# 5. Dim_Company
# ============================================================================
COMPANY_PREFIXES = ["Nexus", "Vertex", "Cortex", "Quantum", "Helix", "Orbit", "Lumen",
                     "Catalyst", "Synth", "Nimbus", "Vector", "Pulse", "Axiom", "Zenith",
                     "Meridian", "Apex", "Beacon", "Cascade", "Delta", "Echo", "Forge",
                     "Granite", "Horizon", "Ion", "Juniper", "Kinetic", "Lattice", "Mosaic",
                     "Nova", "Onyx", "Prism", "Quartz", "Ridge", "Solstice", "Talon",
                     "Umbra", "Vantage", "Wavelength", "Xylo", "Yonder"]
COMPANY_SUFFIXES = ["AI", "Labs", "Systems", "Technologies", "Analytics", "Robotics",
                     "Dynamics", "Networks", "Intelligence", "Data", "Works", "Cloud"]
SIZE_BANDS = ["1-50", "51-200", "201-1000", "1001-5000", "5000+"]


def build_dim_company(dim_industry, dim_location, n=150):
    names = set()
    rows = []
    industry_ids = dim_industry.industry_id.tolist()
    # bias headquarters toward non-remote-hub locations
    hq_candidates = dim_location[dim_location.is_remote_hub == 0].location_id.tolist()
    cid = 1
    while len(rows) < n:
        name = f"{random.choice(COMPANY_PREFIXES)}{random.choice(COMPANY_SUFFIXES)}"
        if name in names:
            continue
        names.add(name)
        rows.append({
            "company_id": cid,
            "company_name": name,
            "industry_id": random.choice(industry_ids),
            "company_size_band": random.choices(SIZE_BANDS, weights=[30, 30, 25, 10, 5])[0],
            "founded_year": random.randint(1998, 2023),
            "headquarters_location_id": random.choice(hq_candidates),
            "is_ai_native": 1 if random.random() < 0.35 else 0,
        })
        cid += 1
    return pd.DataFrame(rows)


# ============================================================================
# 6. Dim_Role
# ============================================================================
ROLES = [
    ("Machine Learning Engineer", "Engineering"),
    ("Data Scientist", "Analytics"),
    ("Data Analyst", "Analytics"),
    ("Data Engineer", "Engineering"),
    ("MLOps Engineer", "Engineering"),
    ("AI Research Scientist", "Research"),
    ("Computer Vision Engineer", "Engineering"),
    ("NLP Engineer", "Engineering"),
    ("AI Product Manager", "Product"),
    ("Business Intelligence Analyst", "Analytics"),
    ("AI Ethics & Policy Specialist", "Governance"),
    ("Prompt Engineer", "Engineering"),
    ("Analytics Engineer", "Engineering"),
    ("Applied Scientist", "Research"),
    ("AI Solutions Architect", "Engineering"),
]


def build_dim_role():
    return pd.DataFrame([
        {"role_id": i + 1, "role_name": n, "role_family": f} for i, (n, f) in enumerate(ROLES)
    ])


# ============================================================================
# 7. Dim_Experience_Level
# ============================================================================
EXPERIENCE_LEVELS = [
    ("Entry", 0, 1), ("Mid", 3, 2), ("Senior", 5, 3), ("Lead", 8, 4), ("Executive", 12, 5),
]


def build_dim_experience_level():
    return pd.DataFrame([
        {"experience_level_id": i + 1, "experience_level_name": n,
         "min_years_experience": y, "sort_order": s}
        for i, (n, y, s) in enumerate(EXPERIENCE_LEVELS)
    ])


# ============================================================================
# 8. Dim_Skill
# ============================================================================
SKILLS = [
    ("Python", "Language"), ("R", "Language"), ("SQL", "Language"), ("Java", "Language"),
    ("Scala", "Language"), ("Julia", "Language"),
    ("PyTorch", "Framework"), ("TensorFlow", "Framework"), ("Keras", "Framework"),
    ("scikit-learn", "Framework"), ("Hugging Face Transformers", "Framework"),
    ("LangChain", "Framework"), ("Spark", "Framework"), ("Airflow", "Framework"),
    ("dbt", "Framework"), ("Kubeflow", "Framework"),
    ("AWS", "Cloud"), ("Azure", "Cloud"), ("Google Cloud Platform", "Cloud"),
    ("Snowflake", "Cloud"), ("Databricks", "Cloud"),
    ("PostgreSQL", "Database"), ("MongoDB", "Database"), ("Redis", "Database"),
    ("Elasticsearch", "Database"), ("Vector Databases", "Database"),
    ("Docker", "Tool"), ("Kubernetes", "Tool"), ("Git", "Tool"), ("MLflow", "Tool"),
    ("Tableau", "Tool"), ("Power BI", "Tool"), ("Jupyter", "Tool"), ("Terraform", "Tool"),
    ("Deep Learning", "Concept"), ("Natural Language Processing", "Concept"),
    ("Computer Vision", "Concept"), ("Reinforcement Learning", "Concept"),
    ("Generative AI", "Concept"), ("Large Language Models", "Concept"),
    ("Statistical Modeling", "Concept"), ("A/B Testing", "Concept"),
    ("Time Series Analysis", "Concept"), ("Feature Engineering", "Concept"),
    ("Model Deployment", "Concept"), ("Data Visualization", "Concept"),
    ("ETL Pipeline Design", "Concept"), ("Distributed Computing", "Concept"),
    ("Communication", "Soft Skill"), ("Stakeholder Management", "Soft Skill"),
    ("Technical Writing", "Soft Skill"), ("Cross-functional Collaboration", "Soft Skill"),
    ("Problem Solving", "Soft Skill"), ("Mentorship", "Soft Skill"),
    ("Project Management", "Soft Skill"), ("Business Acumen", "Soft Skill"),
    ("Prompt Engineering", "Concept"), ("MLOps", "Concept"),
    ("Data Governance", "Concept"), ("Model Explainability (XAI)", "Concept"),
]


def build_dim_skill():
    return pd.DataFrame([
        {"skill_id": i + 1, "skill_name": n, "skill_category": c}
        for i, (n, c) in enumerate(SKILLS)
    ])


# ============================================================================
# 9. Dim_Education
# ============================================================================
EDUCATION_LEVELS = [
    ("No Formal Requirement", 1), ("Bootcamp / Certificate", 2), ("Associate Degree", 3),
    ("Bachelor's Degree", 4), ("Master's Degree", 5), ("PhD", 6),
]


def build_dim_education():
    return pd.DataFrame([
        {"education_id": i + 1, "education_level": n, "sort_order": s}
        for i, (n, s) in enumerate(EDUCATION_LEVELS)
    ])


# ============================================================================
# 10. Dim_Certification
# ============================================================================
CERTIFICATIONS = [
    ("AWS Certified Machine Learning – Specialty", "Amazon Web Services", "AWS"),
    ("Google Cloud Professional ML Engineer", "Google", "Google Cloud Platform"),
    ("Microsoft Certified: Azure AI Engineer Associate", "Microsoft", "Azure"),
    ("TensorFlow Developer Certificate", "Google", "TensorFlow"),
    ("Databricks Certified Machine Learning Associate", "Databricks", "Databricks"),
    ("Certified Analytics Professional (CAP)", "INFORMS", "Statistical Modeling"),
    ("Deep Learning Specialization", "DeepLearning.AI", "Deep Learning"),
    ("NLP Specialization", "DeepLearning.AI", "Natural Language Processing"),
    ("Tableau Desktop Specialist", "Salesforce/Tableau", "Tableau"),
    ("Microsoft Certified: Power BI Data Analyst Associate", "Microsoft", "Power BI"),
    ("SnowPro Core Certification", "Snowflake", "Snowflake"),
    ("Certified Kubernetes Administrator (CKA)", "CNCF", "Kubernetes"),
    ("HashiCorp Certified: Terraform Associate", "HashiCorp", "Terraform"),
    ("dbt Analytics Engineering Certification", "dbt Labs", "dbt"),
    ("MLOps Specialization", "DeepLearning.AI", "MLOps"),
    ("Generative AI with LLMs", "DeepLearning.AI", "Large Language Models"),
    ("Certified Scrum Product Owner (CSPO)", "Scrum Alliance", "Project Management"),
    ("SAS Certified Data Scientist", "SAS Institute", "Statistical Modeling"),
    ("Certified Information Systems Security Professional (CISSP)", "ISC2", "Data Governance"),
    ("Google Data Analytics Professional Certificate", "Google", "Data Visualization"),
]


def build_dim_certification(dim_skill):
    skill_lookup = dict(zip(dim_skill.skill_name, dim_skill.skill_id))
    rows = []
    for i, (name, org, related_skill) in enumerate(CERTIFICATIONS, start=1):
        rows.append({
            "certification_id": i, "certification_name": name,
            "issuing_organization": org,
            "related_skill_id": skill_lookup[related_skill],
        })
    return pd.DataFrame(rows)


# ============================================================================
# 11. Dim_Employment_Type
# ============================================================================
def build_dim_employment_type():
    types = ["Full-time", "Part-time", "Contract", "Internship", "Freelance"]
    return pd.DataFrame([{"employment_type_id": i + 1, "employment_type_name": t}
                          for i, t in enumerate(types)])


# ============================================================================
# 12. Dim_Remote_Type
# ============================================================================
def build_dim_remote_type():
    types = ["Remote", "Hybrid", "Onsite"]
    return pd.DataFrame([{"remote_type_id": i + 1, "remote_type_name": t}
                          for i, t in enumerate(types)])


# ============================================================================
# 13. Dim_Skill_Learning_Metadata (1:1 with Dim_Skill)
# ============================================================================
DIFFICULTY = ["Beginner", "Intermediate", "Advanced"]
TRENDS = ["Rising Fast", "Rising", "Stable", "Declining"]
RESOURCE_TYPES = ["Online Course", "Official Documentation", "Bootcamp",
                  "University Program", "Interactive Tutorial", "Certification Program"]


def build_skill_learning_metadata(dim_skill):
    rows = []
    for _, s in dim_skill.iterrows():
        difficulty = random.choices(DIFFICULTY, weights=[30, 45, 25])[0]
        base_weeks = {"Beginner": (1, 4), "Intermediate": (4, 10), "Advanced": (8, 20)}[difficulty]
        rows.append({
            "skill_id": s.skill_id,
            "avg_learning_time_weeks": random.randint(*base_weeks),
            "difficulty_level": difficulty,
            "demand_trend": random.choices(TRENDS, weights=[25, 35, 30, 10])[0],
            "avg_salary_premium_usd": random.randint(1000, 18000),
            "primary_resource_type": random.choice(RESOURCE_TYPES),
        })
    return pd.DataFrame(rows)


# ============================================================================
# 14. Dim_Project_Recommendation
# ============================================================================
PROJECT_TEMPLATES = [
    ("Build a Real-Time Fraud Detection Model", "Modeling"),
    ("End-to-End MLOps Pipeline with CI/CD", "MLOps"),
    ("Fine-Tune an LLM for Domain Q&A", "Generative AI"),
    ("Customer Churn Prediction Dashboard", "Analytics"),
    ("Image Classification with Transfer Learning", "Computer Vision"),
    ("Build a RAG-based Chatbot", "Generative AI"),
    ("Time Series Forecasting for Demand Planning", "Modeling"),
    ("A/B Testing Framework for Product Experiments", "Analytics"),
    ("Deploy a Model as a REST API", "MLOps"),
    ("Sentiment Analysis on Social Media Streams", "NLP"),
    ("Recommender System from Scratch", "Modeling"),
    ("Data Pipeline with Airflow + dbt", "Data Engineering"),
    ("Interactive Power BI Sales Dashboard", "Analytics"),
    ("Object Detection for Retail Shelf Monitoring", "Computer Vision"),
    ("Explainable AI Report for a Credit Model", "Governance"),
]


def build_project_recommendation(dim_skill, n=40):
    skill_ids = dim_skill.skill_id.tolist()
    rows = []
    for i in range(1, n + 1):
        title, ptype = random.choice(PROJECT_TEMPLATES)
        rows.append({
            "project_id": i,
            "project_title": f"{title} #{i}" if i > len(PROJECT_TEMPLATES) else title,
            "related_skill_id": random.choice(skill_ids),
            "difficulty_level": random.choice(DIFFICULTY),
            "estimated_hours": random.choice([5, 10, 15, 20, 30, 40, 60]),
            "project_type": ptype,
        })
    return pd.DataFrame(rows)


# ============================================================================
# 15. Fact_Job_Postings
# ============================================================================
def build_fact_job_postings(dim_date, dim_company, dim_location, dim_role,
                             dim_experience_level, dim_education, dim_employment_type,
                             dim_remote_type, n=5000):
    date_keys = dim_date.date_key.tolist()
    date_weights = np.linspace(0.4, 1.0, len(date_keys))  # more recent = more postings
    date_weights = date_weights / date_weights.sum()

    company_ids = dim_company.company_id.tolist()
    location_ids = dim_location.location_id.tolist()
    remote_hub_ids = set(dim_location[dim_location.is_remote_hub == 1].location_id)

    role_ids = dim_role.role_id.tolist()
    role_titles = dict(zip(dim_role.role_id, dim_role.role_name))

    exp_ids = dim_experience_level.experience_level_id.tolist()
    exp_weights = [30, 35, 22, 9, 4]  # entry-heavy, executive rare

    edu_ids = dim_education.education_id.tolist()
    employment_ids = dim_employment_type.employment_type_id.tolist()
    employment_weights = [78, 6, 10, 4, 2]

    remote_ids = dim_remote_type.remote_type_id.tolist()
    remote_weights = [40, 35, 25]

    # base salary bands per experience sort_order (rough US-market anchor, USD)
    exp_sort = dict(zip(dim_experience_level.experience_level_id, dim_experience_level.sort_order))
    base_salary_by_sort = {1: (65000, 95000), 2: (95000, 135000), 3: (135000, 180000),
                            4: (170000, 230000), 5: (210000, 320000)}

    rows = []
    for job_id in range(1, n + 1):
        date_key = int(np.random.choice(date_keys, p=date_weights))
        company_id = random.choice(company_ids)
        role_id = random.choice(role_ids)
        exp_id = random.choices(exp_ids, weights=exp_weights)[0]
        edu_id = random.choice(edu_ids)
        employment_id = random.choices(employment_ids, weights=employment_weights)[0]
        remote_id = random.choices(remote_ids, weights=remote_weights)[0]

        # if remote_type is "Remote" (id 1), bias location toward a remote-hub row
        if remote_id == 1 and random.random() < 0.6:
            location_id = random.choice(list(remote_hub_ids))
        else:
            location_id = random.choice([l for l in location_ids if l not in remote_hub_ids])

        lo, hi = base_salary_by_sort[exp_sort[exp_id]]
        salary_min = int(round(random.randint(lo, hi) / 500) * 500)
        salary_max = int(round((salary_min + random.randint(8000, 40000)) / 500) * 500)

        is_open = random.random() < 0.28
        days_to_fill = None if is_open else random.randint(7, 90)
        applicant_count = random.randint(2, 450)

        rows.append({
            "job_id": job_id,
            "posted_date_key": date_key,
            "company_id": company_id,
            "location_id": location_id,
            "role_id": role_id,
            "experience_level_id": exp_id,
            "education_id": edu_id,
            "employment_type_id": employment_id,
            "remote_type_id": remote_id,
            "job_title": role_titles[role_id],
            "salary_min_usd": salary_min,
            "salary_max_usd": salary_max,
            "salary_currency_original": "USD",
            "days_to_fill": days_to_fill,
            "applicant_count": applicant_count,
            "is_still_open": int(is_open),
        })
    return pd.DataFrame(rows)


# ============================================================================
# 16. Bridge_Job_Skills
# ============================================================================
def build_bridge_job_skills(fact_jobs, dim_skill, min_skills=3, max_skills=7):
    skill_ids = dim_skill.skill_id.tolist()
    rows = []
    for job_id in fact_jobs.job_id:
        k = random.randint(min_skills, max_skills)
        chosen = random.sample(skill_ids, k)
        for skill_id in chosen:
            rows.append({
                "job_id": job_id,
                "skill_id": skill_id,
                "is_required_skill": 1 if random.random() < 0.75 else 0,
            })
    return pd.DataFrame(rows)


# ============================================================================
# 17. Bridge_Job_Certifications  (not every job requires a certification)
# ============================================================================
def build_bridge_job_certifications(fact_jobs, dim_certification, coverage=0.35):
    cert_ids = dim_certification.certification_id.tolist()
    rows = []
    sample_jobs = fact_jobs.sample(frac=coverage, random_state=SEED)
    for job_id in sample_jobs.job_id:
        k = random.randint(1, 2)
        chosen = random.sample(cert_ids, k)
        for cert_id in chosen:
            rows.append({
                "job_id": job_id,
                "certification_id": cert_id,
                "is_required": 1 if random.random() < 0.5 else 0,
            })
    return pd.DataFrame(rows)


# ============================================================================
# MAIN
# ============================================================================
def main():
    print(f"Generating data into: {os.path.abspath(OUT_DIR)}\n(seed={SEED})\n")

    dim_date = build_dim_date();                          save(dim_date, "Dim_Date.csv")
    dim_country = build_dim_country();                    save(dim_country, "Dim_Country.csv")
    dim_location = build_dim_location(dim_country);       save(dim_location, "Dim_Location.csv")
    dim_industry = build_dim_industry();                  save(dim_industry, "Dim_Industry.csv")
    dim_company = build_dim_company(dim_industry, dim_location); save(dim_company, "Dim_Company.csv")
    dim_role = build_dim_role();                          save(dim_role, "Dim_Role.csv")
    dim_experience_level = build_dim_experience_level();  save(dim_experience_level, "Dim_Experience_Level.csv")
    dim_skill = build_dim_skill();                        save(dim_skill, "Dim_Skill.csv")
    dim_education = build_dim_education();                save(dim_education, "Dim_Education.csv")
    dim_certification = build_dim_certification(dim_skill); save(dim_certification, "Dim_Certification.csv")
    dim_employment_type = build_dim_employment_type();    save(dim_employment_type, "Dim_Employment_Type.csv")
    dim_remote_type = build_dim_remote_type();            save(dim_remote_type, "Dim_Remote_Type.csv")
    dim_skill_learning_metadata = build_skill_learning_metadata(dim_skill)
    save(dim_skill_learning_metadata, "Dim_Skill_Learning_Metadata.csv")
    dim_project_recommendation = build_project_recommendation(dim_skill)
    save(dim_project_recommendation, "Dim_Project_Recommendation.csv")

    fact_job_postings = build_fact_job_postings(
        dim_date, dim_company, dim_location, dim_role, dim_experience_level,
        dim_education, dim_employment_type, dim_remote_type, n=5000
    )
    save(fact_job_postings, "Fact_Job_Postings.csv")

    bridge_job_skills = build_bridge_job_skills(fact_job_postings, dim_skill)
    save(bridge_job_skills, "Bridge_Job_Skills.csv")

    bridge_job_certifications = build_bridge_job_certifications(fact_job_postings, dim_certification)
    save(bridge_job_certifications, "Bridge_Job_Certifications.csv")

    print("\nDone. 17 CSV files written.")


if __name__ == "__main__":
    main()

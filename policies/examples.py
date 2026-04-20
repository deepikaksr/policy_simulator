"""
Example policy proposals for testing
"""

EXAMPLE_POLICIES = {
    "carbon_tax": {
        "title": "Carbon Tax Implementation",
        "description": """Implement a carbon tax of $50 per ton of CO2 emissions for all industries,
with revenues allocated to renewable energy subsidies and worker transition programs.
The tax would increase by $10 per year for the next five years.""",
        "category": "Environmental",
    },
    "universal_basic_income": {
        "title": "Universal Basic Income",
        "description": """Provide a universal basic income of $1,000 per month to all citizens
over 18, funded by a combination of wealth tax (2% on assets over $50 million) and
reduction in existing welfare programs. The program would be piloted in three states
before national rollout.""",
        "category": "Economic",
    },
    "healthcare_reform": {
        "title": "Single-Payer Healthcare",
        "description": """Establish a single-payer healthcare system where all citizens receive
coverage through a government-run insurance program. Funding would come from progressive
taxation and employer contributions. Private insurance would be eliminated except for
supplementary coverage.""",
        "category": "Healthcare",
    },
    "education_technology": {
        "title": "AI in Education",
        "description": """Mandate the integration of AI-powered personalized learning platforms
in all public schools, with $10 billion allocated for infrastructure and teacher training.
Students would receive AI tutors customized to their learning style, with human teachers
focusing on mentorship and critical thinking.""",
        "category": "Education",
    },
    "housing_policy": {
        "title": "Affordable Housing Initiative",
        "description": """Require that 20% of all new housing developments be designated as
affordable housing (rent capped at 30% of area median income). Provide tax incentives
to developers and fast-track zoning approvals for projects meeting this requirement.
Allocate $5 billion for public housing renovation.""",
        "category": "Housing",
    },
    "immigration_reform": {
        "title": "Immigration Path to Citizenship",
        "description": """Create a 10-year pathway to citizenship for undocumented immigrants
who have been in the country for at least 5 years, have no serious criminal record,
pay back taxes, and demonstrate English proficiency. Increase border security funding
by $2 billion and expand work visa programs.""",
        "category": "Immigration",
    },
    "criminal_justice": {
        "title": "Criminal Justice Reform",
        "description": """Eliminate mandatory minimum sentences for non-violent drug offenses,
expunge past marijuana convictions, and invest $3 billion in rehabilitation and job
training programs for formerly incarcerated individuals. Implement community policing
initiatives and require body cameras for all officers.""",
        "category": "Criminal Justice",
    },
    "tech_regulation": {
        "title": "Social Media Regulation",
        "description": """Require social media platforms with over 10 million users to
implement robust content moderation, provide algorithmic transparency reports, and
give users control over their data. Establish a digital privacy bill of rights and
fine companies up to 4% of revenue for violations.""",
        "category": "Technology",
    },
}


def get_policy(key: str) -> dict:
    """Get a policy by key"""
    return EXAMPLE_POLICIES.get(key)


def get_all_policies() -> dict:
    """Get all example policies"""
    return EXAMPLE_POLICIES


def get_policies_by_category(category: str) -> dict:
    """Get policies filtered by category"""
    return {
        k: v for k, v in EXAMPLE_POLICIES.items() if v["category"] == category
    }

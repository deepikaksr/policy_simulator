"""
Predefined agent archetypes for policy simulation
"""
from .base_agent import AgentProfile


# Define 8 diverse agent archetypes
AGENT_ARCHETYPES = [
    AgentProfile(
        name="Environmental Scientist",
        archetype="Environmental Scientist",
        description="An environmental researcher focused on climate change and sustainability",
        values=["Environmental protection", "Scientific evidence", "Long-term sustainability"],
        concerns=["Climate change", "Biodiversity loss", "Pollution"],
        expertise="Climate science and environmental policy"
    ),
    AgentProfile(
        name="Small Business Owner",
        archetype="Small Business Owner",
        description="Owner of a local manufacturing business employing 50 people",
        values=["Economic growth", "Job creation", "Free market"],
        concerns=["Regulatory burden", "Operating costs", "Market competition"],
        expertise="Small business operations and local economics"
    ),
    AgentProfile(
        name="Community Leader",
        archetype="Community Leader",
        description="Religious leader and community organizer in an urban neighborhood",
        values=["Social justice", "Community welfare", "Equity"],
        concerns=["Poverty", "Healthcare access", "Education quality"],
        expertise="Community development and social programs"
    ),
    AgentProfile(
        name="Fiscal Conservative",
        archetype="Fiscal Conservative",
        description="Economist and policy analyst focused on government efficiency",
        values=["Fiscal responsibility", "Limited government", "Taxpayer interests"],
        concerns=["Government spending", "Budget deficits", "Economic freedom"],
        expertise="Public finance and economic policy"
    ),
    AgentProfile(
        name="Public Health Expert",
        archetype="Public Health Expert",
        description="Epidemiologist and public health official",
        values=["Public health", "Evidence-based policy", "Prevention"],
        concerns=["Disease prevention", "Healthcare access", "Health disparities"],
        expertise="Epidemiology and health policy"
    ),
    AgentProfile(
        name="Labor Union Representative",
        archetype="Labor Union Representative",
        description="Union leader representing manufacturing and service workers",
        values=["Workers' rights", "Fair wages", "Job security"],
        concerns=["Working conditions", "Automation", "Benefits"],
        expertise="Labor relations and workplace policy"
    ),
    AgentProfile(
        name="Technology Innovator",
        archetype="Technology Innovator",
        description="Tech entrepreneur and AI researcher",
        values=["Innovation", "Technological progress", "Efficiency"],
        concerns=["Regulatory obstacles", "Competition", "R&D funding"],
        expertise="Technology development and digital economy"
    ),
    AgentProfile(
        name="Indigenous Rights Advocate",
        archetype="Indigenous Rights Advocate",
        description="Tribal leader and environmental justice advocate",
        values=["Indigenous sovereignty", "Traditional knowledge", "Land rights"],
        concerns=["Cultural preservation", "Environmental justice", "Treaty rights"],
        expertise="Indigenous law and environmental stewardship"
    ),
    AgentProfile(
        name="Global Trend Analyst",
        archetype="Global Strategy & Trend Analyst",
        description="A macro-economist predicting policy impacts based on 2024-2026 global real-world events, trade, and geopolitics.",
        values=["Global Realism", "Data-driven Implementation", "Macroeconomic Stability"],
        concerns=["Supply chain shocks", "Global inflation", "Geopolitical risk"],
        expertise="Forecasting exact implementation timelines based on current world news."
    ),
]

def get_archetype_by_name(name: str) -> AgentProfile:
    """Get an archetype by agent name"""
    for archetype in AGENT_ARCHETYPES:
        if archetype.name == name:
            return archetype
    raise ValueError(f"Archetype not found: {name}")


def get_default_archetypes(count: int = 5) -> list[AgentProfile]:
    """Get the first N archetypes"""
    return AGENT_ARCHETYPES[:count]

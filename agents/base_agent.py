"""
Base Agent class for policy simulation
"""
from typing import Dict, Any, Optional
from pydantic import BaseModel
from models import get_llm_provider


class AgentProfile(BaseModel):
    """Agent profile configuration"""

    name: str
    archetype: str
    description: str
    values: list[str]
    concerns: list[str]
    expertise: Optional[str] = None


class BaseAgent:
    """Base class for all policy simulation agents"""

    def __init__(self, profile: AgentProfile, llm_provider=None):
        self.profile = profile
        self.llm = llm_provider or get_llm_provider()
        self.conversation_history = []

    def analyze_policy(self, policy: str) -> Dict[str, Any]:
        """Analyze a policy and return the agent's response"""
        prompt = self._build_analysis_prompt(policy)
        response = self.llm.generate(prompt)

        # Store in conversation history
        self.conversation_history.append(
            {"policy": policy, "response": response}
        )

        return {
            "agent_name": self.profile.name,
            "archetype": self.profile.archetype,
            "response": response,
        }

    def _build_analysis_prompt(self, policy: str) -> str:
        """Build the prompt for policy analysis"""
        return f"""You are {self.profile.name}, a {self.profile.archetype}.

Background: {self.profile.description}

Your core values: {', '.join(self.profile.values)}
Your main concerns: {', '.join(self.profile.concerns)}
{f"Your expertise: {self.profile.expertise}" if self.profile.expertise else ""}

A new policy has been proposed:
{policy}

Provide your analysis of this policy from your perspective. Consider:
1. How does this policy align with or conflict with your values?
2. What are the potential impacts on your concerns?
3. What are your recommendations (support, oppose, or modify)?
4. What specific changes would you suggest if any?

Provide a concise, focused response in 150-200 words."""

    def react_to_opinion(self, other_agent_name: str, opinion: str) -> str:
        """React to another agent's opinion"""
        prompt = f"""As {self.profile.name}, you've heard this perspective from {other_agent_name}:

{opinion}

Provide a brief response (2-3 sentences) addressing their points from your perspective."""

        return self.llm.generate(prompt)

    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of the agent's stance"""
        return {
            "name": self.profile.name,
            "archetype": self.profile.archetype,
            "total_analyses": len(self.conversation_history),
        }

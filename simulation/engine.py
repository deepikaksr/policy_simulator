"""
Policy Simulation Engine
"""
from typing import List, Dict, Any
from datetime import datetime
import pandas as pd
from agents import BaseAgent, AgentProfile
from models import get_llm_provider


class PolicySimulation:
    """Main simulation engine for policy impact analysis"""

    def __init__(self, agent_profiles: List[AgentProfile], llm_provider=None):
        self.llm = llm_provider or get_llm_provider()
        self.agents = [BaseAgent(profile, self.llm) for profile in agent_profiles]
        self.results = []
        self.policy_text = ""

    def run_simulation(self, policy_text: str, rounds: int = 1) -> List[Dict[str, Any]]:
        """
        Run the policy simulation

        Args:
            policy_text: The policy to analyze
            rounds: Number of discussion rounds (1 = initial analysis only)

        Returns:
            List of agent responses
        """
        self.policy_text = policy_text
        self.results = []

        # Round 1: Initial analysis by all agents
        round_results = []
        for agent in self.agents:
            response = agent.analyze_policy(policy_text)
            response["round"] = 1
            response["timestamp"] = datetime.now().isoformat()
            round_results.append(response)

        self.results.extend(round_results)

        # Additional rounds: Agents can react to each other
        for round_num in range(2, rounds + 1):
            round_results = self._run_discussion_round(round_num)
            self.results.extend(round_results)

        return self.results

    def _run_discussion_round(self, round_num: int) -> List[Dict[str, Any]]:
        """Run a single discussion round where agents react to each other"""
        round_results = []

        for i, agent in enumerate(self.agents):
            # Pick another agent's opinion to react to
            other_agent_idx = (i + 1) % len(self.agents)
            other_agent = self.agents[other_agent_idx]

            # Get the last response from the other agent
            last_response = self.results[-len(self.agents) + other_agent_idx]["response"]

            # Generate reaction
            reaction = agent.react_to_opinion(
                other_agent.profile.name, last_response
            )

            round_results.append({
                "agent_name": agent.profile.name,
                "archetype": agent.profile.archetype,
                "response": reaction,
                "round": round_num,
                "timestamp": datetime.now().isoformat(),
                "replying_to": other_agent.profile.name,
            })

        return round_results

    def get_summary_stats(self) -> Dict[str, Any]:
        """Get summary statistics of the simulation"""
        if not self.results:
            return {}

        return {
            "total_responses": len(self.results),
            "num_agents": len(self.agents),
            "num_rounds": max(r["round"] for r in self.results),
            "agent_names": [agent.profile.name for agent in self.agents],
        }

    def export_to_dataframe(self) -> pd.DataFrame:
        """Export results to a pandas DataFrame"""
        return pd.DataFrame(self.results)

    def get_consensus_analysis(self) -> str:
        """Use LLM to analyze consensus among agents"""
        if not self.results:
            return "No simulation results available."

        # Get initial responses only
        initial_responses = [r for r in self.results if r["round"] == 1]

        summary = "\n\n".join([
            f"{r['agent_name']} ({r['archetype']}): {r['response']}"
            for r in initial_responses
        ])

        prompt = f"""Based on the following responses from diverse stakeholders to a policy proposal, provide a consensus analysis:

Policy: {self.policy_text}

Responses:
{summary}

Provide:
1. Areas of agreement (if any)
2. Major points of disagreement
3. Common concerns across different perspectives
4. Overall sentiment (support/oppose/mixed)
5. Suggested modifications that might achieve broader consensus

Keep your analysis concise (200-250 words)."""

        return self.llm.generate(prompt)

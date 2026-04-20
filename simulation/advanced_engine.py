"""
Advanced Policy Simulation Engine with Dynamic Agent Interactions
"""
from typing import List, Dict, Any, Optional
from datetime import datetime
import pandas as pd
import json
from agents import BaseAgent, AgentProfile
from models import get_llm_provider


class ConversationMessage:
    """Represents a message in the conversation"""
    def __init__(self, agent_name: str, archetype: str, content: str, 
                 message_type: str = "statement", replying_to: Optional[str] = None,
                 round_num: int = 1):
        self.agent_name = agent_name
        self.archetype = archetype
        self.content = content
        self.message_type = message_type  # statement, question, answer, opinion_change, conclusion
        self.replying_to = replying_to
        self.round_num = round_num
        self.timestamp = datetime.now().isoformat()
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent_name": self.agent_name,
            "archetype": self.archetype,
            "content": self.content,
            "message_type": self.message_type,
            "replying_to": self.replying_to,
            "round": self.round_num,
            "timestamp": self.timestamp
        }


class AgentState:
    """Tracks an agent's state throughout the conversation"""
    def __init__(self, agent: BaseAgent):
        self.agent = agent
        self.initial_opinion: Optional[str] = None
        self.current_opinion: Optional[str] = None
        self.opinion_changed: bool = False
        self.questions_asked: List[str] = []
        self.questions_answered: List[str] = []
        self.conclusion: Optional[str] = None
        self.sentiment: str = "neutral"  # support, oppose, neutral, mixed
        self.confidence: float = 0.5  # 0.0 to 1.0
        
    def update_opinion(self, new_opinion: str, sentiment: str, confidence: float):
        """Update agent's opinion and track if it changed"""
        if self.current_opinion and new_opinion != self.current_opinion:
            self.opinion_changed = True
        self.current_opinion = new_opinion
        self.sentiment = sentiment
        self.confidence = confidence


class AdvancedPolicySimulation:
    """
    Advanced simulation engine with dynamic agent interactions.
    
    Features:
    - Agents engage in natural conversation
    - Can ask questions to specific agents
    - Can change opinions based on discussion
    - Generate individual conclusions
    - Produce overall group consensus
    """
    
    def __init__(self, agent_profiles: List[AgentProfile], llm_provider=None):
        self.llm = llm_provider or get_llm_provider()
        self.agents = [BaseAgent(profile, self.llm) for profile in agent_profiles]
        self.agent_states = {agent.profile.name: AgentState(agent) for agent in self.agents}
        self.conversation_history: List[ConversationMessage] = []
        self.policy_text: str = ""
        self.group_conclusion: Optional[str] = None
        
    def run_simulation(self, policy_text: str, rounds: int = 3) -> Dict[str, Any]:
        """
        Run the advanced policy simulation
        
        Args:
            policy_text: The policy to analyze
            rounds: Number of discussion rounds
            
        Returns:
            Dictionary containing full conversation, agent states, and conclusions
        """
        self.policy_text = policy_text
        self.conversation_history = []
        
        # Round 1: Initial opinions from all agents
        self._run_initial_round()
        
        # Rounds 2+: Dynamic discussion
        for round_num in range(2, rounds + 1):
            self._run_dynamic_discussion_round(round_num)
        
        # Generate individual agent conclusions
        self._generate_agent_conclusions()
        
        # Generate overall group conclusion
        self._generate_group_conclusion()
        
        return {
            "conversation": [msg.to_dict() for msg in self.conversation_history],
            "agent_states": self._get_agent_states_dict(),
            "group_conclusion": self.group_conclusion,
            "policy": policy_text
        }
    
    def _run_initial_round(self):
        """Round 1: Each agent provides initial analysis"""
        for agent in self.agents:
            # Generate initial analysis
            response = self._generate_initial_analysis(agent)
            
            # Parse sentiment and confidence
            sentiment, confidence = self._analyze_sentiment(response)
            
            # Update agent state
            state = self.agent_states[agent.profile.name]
            state.initial_opinion = response
            state.current_opinion = response
            state.sentiment = sentiment
            state.confidence = confidence
            
            # Add to conversation
            msg = ConversationMessage(
                agent_name=agent.profile.name,
                archetype=agent.profile.archetype,
                content=response,
                message_type="initial_opinion",
                round_num=1
            )
            self.conversation_history.append(msg)
    
    def _generate_initial_analysis(self, agent: BaseAgent) -> str:
        """Generate initial policy analysis for an agent"""
        prompt = f"""You are {agent.profile.name}, a {agent.profile.archetype}.

Background: {agent.profile.description}

Your core values: {', '.join(agent.profile.values)}
Your main concerns: {', '.join(agent.profile.concerns)}
{f"Your expertise: {agent.profile.expertise}" if agent.profile.expertise else ""}

A new policy has been proposed:
{self.policy_text}

Provide your detailed analysis of this policy. Include:
1. Your initial stance (strongly support, support, neutral, oppose, strongly oppose)
2. Key reasons for your position based on your values and concerns
3. Potential positive and negative impacts
4. Specific aspects you support or oppose
5. Confidence level in your assessment (high/medium/low)

Provide a thoughtful, detailed response in 200-300 words."""
        
        return self.llm.generate(prompt)
    
    def _run_dynamic_discussion_round(self, round_num: int):
        """Run a dynamic discussion round where agents naturally interact"""
        # Get recent conversation context
        recent_messages = self.conversation_history[-min(10, len(self.conversation_history)):]
        conversation_context = self._format_conversation_context(recent_messages)
        
        # Each agent decides what to do: ask question, respond, or change opinion
        for agent in self.agents:
            state = self.agent_states[agent.profile.name]
            
            # Decide what action to take
            action = self._decide_agent_action(agent, conversation_context, state)
            
            if action["type"] == "ask_question":
                target_agent = action.get("target_agent")
                if target_agent:
                    self._handle_agent_question(agent, target_agent, conversation_context, round_num)
                else:
                    self._handle_general_comment(agent, conversation_context, round_num)
            elif action["type"] == "respond":
                target_agent = action.get("target_agent")
                target_message = action.get("target_message", "their previous point")
                if target_agent:
                    self._handle_agent_response(agent, target_agent, target_message, conversation_context, round_num)
                else:
                    self._handle_general_comment(agent, conversation_context, round_num)
            elif action["type"] == "change_opinion":
                self._handle_opinion_change(agent, conversation_context, state, round_num)
            elif action["type"] == "challenge":
                target_agent = action.get("target_agent")
                target_message = action.get("target_message", "their view")
                if target_agent:
                    self._handle_challenge(agent, target_agent, target_message, conversation_context, round_num)
                else:
                    self._handle_general_comment(agent, conversation_context, round_num)
            else:
                # Add meaningful comment
                self._handle_general_comment(agent, conversation_context, round_num)
    
    def _decide_agent_action(self, agent: BaseAgent, context: str, state: AgentState) -> Dict[str, Any]:
        """Decide what action an agent should take next"""
        prompt = f"""You are {agent.profile.name}, a {agent.profile.archetype}.

Your values: {', '.join(agent.profile.values)}
Your concerns: {', '.join(agent.profile.concerns)}

Current conversation:
{context}

Your current opinion: {state.current_opinion[:200] if state.current_opinion else "Not yet formed"}

Based on the conversation so far, decide what you should do next. Choose ONE action:

1. **ask_question**: If you have a genuine question or doubt about another agent's perspective that would help you understand better. Specify which agent.

2. **respond**: If you want to respond to a specific point another agent made. Specify which agent and message.

3. **change_opinion**: If the discussion has genuinely changed your view on the policy. Only choose this if you truly changed your mind.

4. **challenge**: If you disagree strongly with another agent and want to challenge their reasoning. Specify which agent.

5. **comment**: If you want to add a general observation or insight.

Respond with a JSON object. Examples:

For asking a question:
{{"type": "ask_question", "target_agent": "Dr. Sarah Chen", "reason": "Want to understand environmental impact"}}

For responding to a point:
{{"type": "respond", "target_agent": "Marcus Johnson", "target_message": "his concern about costs", "reason": "Want to address cost concerns"}}

For challenging:
{{"type": "challenge", "target_agent": "James Wright", "target_message": "his argument about fiscal impact", "reason": "Disagree with fiscal analysis"}}

For changing opinion:
{{"type": "change_opinion", "reason": "New information convinced me"}}

For general comment:
{{"type": "comment", "reason": "Adding perspective"}}

Available agents: {[a.profile.name for a in self.agents if a.profile.name != agent.profile.name]}

Your JSON response:"""
        
        try:
            response = self.llm.generate(prompt)
            # Try to parse as JSON
            import json
            action = json.loads(response)
            return action
        except:
            # Default to general comment if parsing fails
            return {"type": "comment", "reason": "Adding to discussion"}
    
    def _handle_agent_question(self, agent: BaseAgent, target_agent_name: str, 
                               context: str, round_num: int):
        """Agent asks a question to another agent"""
        target_agent = next((a for a in self.agents if a.profile.name == target_agent_name), None)
        if not target_agent:
            return
        
        # Generate question
        prompt = f"""You are {agent.profile.name}, a {agent.profile.archetype}.

You want to ask {target_agent_name} ({target_agent.profile.archetype}) a question about their perspective on the policy.

Recent conversation:
{context}

Formulate a specific, genuine question that shows you're trying to understand their viewpoint better. Make it constructive and professional."""
        
        question = self.llm.generate(prompt)
        
        # Add question to conversation
        msg = ConversationMessage(
            agent_name=agent.profile.name,
            archetype=agent.profile.archetype,
            content=f"❓ **Question to {target_agent_name}**: {question}",
            message_type="question",
            replying_to=target_agent_name,
            round_num=round_num
        )
        self.conversation_history.append(msg)
        
        # Target agent answers the question
        self._handle_question_answer(target_agent, agent, question, context, round_num)
    
    def _handle_question_answer(self, agent: BaseAgent, asking_agent: BaseAgent,
                                question: str, context: str, round_num: int):
        """Agent answers a question from another agent"""
        prompt = f"""You are {agent.profile.name}, a {agent.profile.archetype}.

{asking_agent.profile.name} asked you:
"{question}"

Recent conversation context:
{context}

Provide a thoughtful, detailed answer to their question from your perspective. Be respectful and address their concerns genuinely."""
        
        answer = self.llm.generate(prompt)
        
        msg = ConversationMessage(
            agent_name=agent.profile.name,
            archetype=agent.profile.archetype,
            content=f"💬 **Reply to {asking_agent.profile.name}**: {answer}",
            message_type="answer",
            replying_to=asking_agent.profile.name,
            round_num=round_num
        )
        self.conversation_history.append(msg)
    
    def _handle_agent_response(self, agent: BaseAgent, target_agent_name: str,
                               target_message: str, context: str, round_num: int):
        """Agent responds to another agent's point"""
        prompt = f"""You are {agent.profile.name}, a {agent.profile.archetype}.

You want to respond to {target_agent_name}'s point about:
"{target_message[:200]}..."

Recent conversation:
{context}

Provide your response. You can:
- Agree and add supporting points
- Respectfully disagree with reasoning
- Offer a different perspective
- Build on their idea"""
        
        response = self.llm.generate(prompt)
        
        msg = ConversationMessage(
            agent_name=agent.profile.name,
            archetype=agent.profile.archetype,
            content=response,
            message_type="response",
            replying_to=target_agent_name,
            round_num=round_num
        )
        self.conversation_history.append(msg)
    
    def _handle_opinion_change(self, agent: BaseAgent, context: str, 
                               state: AgentState, round_num: int):
        """Agent changes their opinion based on discussion"""
        prompt = f"""You are {agent.profile.name}, a {agent.profile.archetype}.

Your original opinion was:
{state.initial_opinion[:300]}

After hearing the discussion:
{context}

You realize your view has changed. Explain:
1. What changed your mind
2. Your new position on the policy
3. Why you changed your stance

Be honest about how the discussion influenced you."""
        
        new_opinion = self.llm.generate(prompt)
        sentiment, confidence = self._analyze_sentiment(new_opinion)
        
        # Update state
        state.update_opinion(new_opinion, sentiment, confidence)
        
        msg = ConversationMessage(
            agent_name=agent.profile.name,
            archetype=agent.profile.archetype,
            content=f"🔄 **Changed Opinion**: {new_opinion}",
            message_type="opinion_change",
            round_num=round_num
        )
        self.conversation_history.append(msg)
    
    def _handle_challenge(self, agent: BaseAgent, target_agent_name: str,
                         target_message: str, context: str, round_num: int):
        """Agent challenges another agent's reasoning"""
        prompt = f"""You are {agent.profile.name}, a {agent.profile.archetype}.

You respectfully challenge {target_agent_name}'s view:
"{target_message[:200]}..."

Explain:
1. Why you disagree with their reasoning
2. Your counter-arguments based on your expertise
3. Evidence or logic that supports your view

Keep it professional and constructive."""
        
        challenge = self.llm.generate(prompt)
        
        msg = ConversationMessage(
            agent_name=agent.profile.name,
            archetype=agent.profile.archetype,
            content=f"⚡ **Challenge to {target_agent_name}**: {challenge}",
            message_type="challenge",
            replying_to=target_agent_name,
            round_num=round_num
        )
        self.conversation_history.append(msg)
    
    def _handle_general_comment(self, agent: BaseAgent, context: str, round_num: int):
        """Agent adds a general comment to the discussion"""
        prompt = f"""You are {agent.profile.name}, a {agent.profile.archetype}.

Recent conversation:
{context}

Add a meaningful comment to the discussion. This could be:
- A new insight about the policy
- A connection between different viewpoints
- A suggestion for compromise
- An observation about the discussion
- A concern that hasn't been addressed

Keep it relevant and constructive."""
        
        comment = self.llm.generate(prompt)
        
        msg = ConversationMessage(
            agent_name=agent.profile.name,
            archetype=agent.profile.archetype,
            content=comment,
            message_type="comment",
            round_num=round_num
        )
        self.conversation_history.append(msg)
    
    def _generate_agent_conclusions(self):
        """Generate final conclusion for each agent"""
        for agent in self.agents:
            state = self.agent_states[agent.profile.name]
            
            # Get all messages from this agent
            agent_messages = [msg for msg in self.conversation_history 
                            if msg.agent_name == agent.profile.name]
            
            # Format conversation for context
            conversation_summary = "\n\n".join([
                f"{msg.message_type}: {msg.content[:150]}" 
                for msg in agent_messages
            ])
            
            prompt = f"""You are {agent.profile.name}, a {agent.profile.archetype}.

Policy: {self.policy_text}

Your participation in the discussion:
{conversation_summary}

Based on the entire discussion, provide your FINAL CONCLUSION:

1. **Final Position**: Do you support, oppose, or suggest modifications to this policy?
2. **Key Reasons**: What are your main reasons for this position?
3. **Confidence Level**: How confident are you in this assessment? (high/medium/low)
4. **Key Insight**: What was the most important thing you learned from this discussion?
5. **Recommendation**: What would you tell policymakers?

Provide a clear, concise conclusion (150-200 words)."""
            
            conclusion = self.llm.generate(prompt)
            state.conclusion = conclusion
            
            # Add conclusion as final message
            msg = ConversationMessage(
                agent_name=agent.profile.name,
                archetype=agent.profile.archetype,
                content=f"📋 **FINAL CONCLUSION**: {conclusion}",
                message_type="conclusion",
                round_num=99  # Special round for conclusions
            )
            self.conversation_history.append(msg)
    
    def _generate_group_conclusion(self):
        """Generate overall group consensus based on all discussions"""
        # Get all initial opinions and final conclusions
        initial_opinions = []
        final_conclusions = []
        
        for agent in self.agents:
            state = self.agent_states[agent.profile.name]
            if state.initial_opinion:
                initial_opinions.append(f"{agent.profile.name} (Initial): {state.initial_opinion[:200]}")
            if state.conclusion:
                final_conclusions.append(f"{agent.profile.name} (Final): {state.conclusion[:200]}")
        
        # Get key discussion points
        key_messages = [msg for msg in self.conversation_history 
                       if msg.message_type in ["question", "answer", "challenge", "opinion_change"]]
        discussion_highlights = "\n\n".join([
            f"{msg.agent_name}: {msg.content[:150]}" 
            for msg in key_messages[:10]  # Top 10 key interactions
        ])
        
        prompt = f"""You are an expert policy analyst summarizing a multi-stakeholder discussion.

Policy: {self.policy_text}

Initial Stakeholder Views:
{'\n\n'.join(initial_opinions)}

Final Stakeholder Conclusions:
{'\n\n'.join(final_conclusions)}

Key Discussion Points:
{discussion_highlights}

Provide a comprehensive GROUP CONCLUSION:

1. **Overall Consensus**: Is there general agreement or disagreement? What's the majority view?

2. **Key Areas of Agreement**: What did most stakeholders agree on?

3. **Major Points of Disagreement**: What were the main conflicting viewpoints?

4. **Opinion Shifts**: Did anyone change their mind? What caused the change?

5. **Critical Concerns**: What issues were raised most frequently?

6. **Practical Recommendations**: What specific changes to the policy would satisfy most stakeholders?

7. **Implementation Challenges**: What obstacles might arise in implementing this policy?

8. **Final Verdict**: Overall, should this policy be implemented as-is, modified, or rejected?

Provide a thorough analysis (300-400 words)."""
        
        self.group_conclusion = self.llm.generate(prompt)
    
    def _analyze_sentiment(self, text: str) -> tuple:
        """Analyze sentiment of a response"""
        prompt = f"""Analyze the sentiment of this policy response:

{text[:300]}

Classify as ONE of: strongly_support, support, neutral, oppose, strongly_oppose

Also provide confidence level: high, medium, low

Respond in format: sentiment, confidence"""
        
        try:
            response = self.llm.generate(prompt).lower().strip()
            parts = response.split(',')
            sentiment = parts[0].strip()
            confidence = parts[1].strip() if len(parts) > 1 else "medium"
            
            # Map confidence to float
            confidence_map = {"high": 0.9, "medium": 0.6, "low": 0.3}
            confidence_val = confidence_map.get(confidence, 0.5)
            
            return sentiment, confidence_val
        except:
            return "neutral", 0.5
    
    def _format_conversation_context(self, messages: List[ConversationMessage]) -> str:
        """Format recent messages for context"""
        return "\n\n".join([
            f"{msg.agent_name} ({msg.archetype}): {msg.content[:200]}"
            for msg in messages
        ])
    
    def _get_agent_states_dict(self) -> Dict[str, Any]:
        """Convert agent states to dictionary"""
        return {
            name: {
                "initial_opinion": state.initial_opinion,
                "current_opinion": state.current_opinion,
                "opinion_changed": state.opinion_changed,
                "conclusion": state.conclusion,
                "sentiment": state.sentiment,
                "confidence": state.confidence
            }
            for name, state in self.agent_states.items()
        }
    
    def export_to_dataframe(self) -> pd.DataFrame:
        """Export conversation to DataFrame"""
        return pd.DataFrame([msg.to_dict() for msg in self.conversation_history])
    
    def get_summary_stats(self) -> Dict[str, Any]:
        """Get summary statistics"""
        total_messages = len(self.conversation_history)
        questions = len([m for m in self.conversation_history if m.message_type == "question"])
        answers = len([m for m in self.conversation_history if m.message_type == "answer"])
        opinion_changes = len([m for m in self.conversation_history if m.message_type == "opinion_change"])
        challenges = len([m for m in self.conversation_history if m.message_type == "challenge"])
        
        # Count opinions changed
        opinions_changed = sum(1 for state in self.agent_states.values() if state.opinion_changed)
        
        return {
            "total_messages": total_messages,
            "num_agents": len(self.agents),
            "questions_asked": questions,
            "answers_given": answers,
            "opinion_changes": opinion_changes,
            "challenges_made": challenges,
            "agents_changed_opinion": opinions_changed,
            "message_types": {
                msg_type: len([m for m in self.conversation_history if m.message_type == msg_type])
                for msg_type in set(m.message_type for m in self.conversation_history)
            }
        }

"""
Group Discussion Simulation Engine
Mimics a real-time multi-agent conversation with dynamic interactions
"""
from typing import List, Dict, Any, Optional
from datetime import datetime
import pandas as pd
import random
from agents import BaseAgent, AgentProfile
from models import get_llm_provider


class GDMessage:
    """Represents a message in the group discussion"""
    def __init__(self, agent_name: str, archetype: str, content: str, 
                 msg_type: str = "statement", in_response_to: Optional[int] = None,
                 round_num: int = 1, message_id: int = 0):
        self.agent_name = agent_name
        self.archetype = archetype
        self.content = content
        self.msg_type = msg_type  # statement, question, response, challenge, agreement, disagreement, conclusion
        self.in_response_to = in_response_to  # ID of message being responded to
        self.round_num = round_num
        self.message_id = message_id
        self.timestamp = datetime.now().isoformat()
        self.responses: List[int] = []  # IDs of messages responding to this
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "message_id": self.message_id,
            "agent_name": self.agent_name,
            "archetype": self.archetype,
            "content": self.content,
            "msg_type": self.msg_type,
            "in_response_to": self.in_response_to,
            "round": self.round_num,
            "timestamp": self.timestamp
        }


class AgentMind:
    """Tracks an agent's mental state during the discussion"""
    def __init__(self, agent: BaseAgent):
        self.agent = agent
        self.initial_stance: Optional[str] = None
        self.current_stance: Optional[str] = None
        self.has_changed_mind: bool = False
        self.key_points_made: List[str] = []
        self.questions_asked: List[str] = []
        self.agents_responded_to: List[str] = []
        self.final_position: Optional[str] = None
        self.emotional_state: str = "neutral"  # engaged, frustrated, convinced, skeptical
        
    def update_stance(self, new_stance: str, reason: str = ""):
        if self.current_stance and new_stance != self.current_stance:
            self.has_changed_mind = True
        self.current_stance = new_stance


class GroupDiscussionSimulation:
    """
    Simulates a real group discussion where agents interact dynamically.
    
    Key Features:
    - Agents can interrupt/respond to any previous point
    - Multiple agents can engage on the same topic
    - Natural back-and-forth conversation flow
    - Agents track who said what and respond accordingly
    - Real-time opinion evolution
    """
    
    def __init__(self, agent_profiles: List[AgentProfile], llm_provider=None, ui_callback=None):
        self.llm = llm_provider or get_llm_provider()
        self.ui_callback = ui_callback
        self.agents = [BaseAgent(profile, self.llm) for profile in agent_profiles]
        self.agent_minds = {agent.profile.name: AgentMind(agent) for agent in self.agents}
        self.messages: List[GDMessage] = []
        self.policy_text: str = ""
        self.message_counter = 0
        self.group_conclusion: Optional[str] = None
        
    def run_discussion(self, policy_text: str, duration_rounds: int = 3) -> Dict[str, Any]:
        """
        Run a group discussion simulation
        
        Args:
            policy_text: The policy being discussed
            duration_rounds: How many discussion cycles to run
        
        Returns:
            Full conversation, agent mind states, and conclusions
        """
        self.policy_text = policy_text
        self.messages = []
        self.message_counter = 0
        
        # Phase 1: Opening Statements (all agents share initial views)
        self._opening_statements()
        
        # Phase 2: Interactive Discussion
        for round_num in range(2, duration_rounds + 2):
            self._discussion_round(round_num)
        
        # Phase 3: Closing Statements (each agent summarizes final position)
        self._closing_statements()
        
        # Generate overall consensus
        self._synthesize_conclusion()
        
        return {
            "messages": [msg.to_dict() for msg in self.messages],
            "agent_minds": self._get_minds_dict(),
            "group_conclusion": self.group_conclusion,
            "policy": policy_text,
            "discussion_stats": self._get_stats()
        }
    
    def _opening_statements(self):
        """Each agent gives their opening statement on the policy"""
        for agent in self.agents:
            prompt = f"""You are {agent.profile.name}, a {agent.profile.archetype}.

Your Profile:
- Values: {', '.join(agent.profile.values)}
- Concerns: {', '.join(agent.profile.concerns)}
{f"- Expertise: {agent.profile.expertise}" if agent.profile.expertise else ""}

Policy Under Discussion:
{self.policy_text}

This is a high-stakes GROUP DISCUSSION in the 2024-2026 timeframe. Give your OPENING STATEMENT (2-3 sentences):
1. State your initial position clearly (support/oppose/need more info)
2. Mention your primary concern, grounding it in realistic socio-economic, geopolitical, or logistical data.
3. If you are a Global Strategist, base your timeline on recent world news.

CRITICAL INSTRUCTIONS: SPEAK STRICTLY IN CHARACTER. DO NOT use generic AI filler phrases. Be sharp, opinionated, and highly authentic."""
            
            response = self.llm.generate(prompt)
            
            msg = GDMessage(
                agent_name=agent.profile.name,
                archetype=agent.profile.archetype,
                content=response,
                msg_type="opening",
                round_num=1,
                message_id=self._next_id()
            )
            self.messages.append(msg)
            if hasattr(self, 'ui_callback') and self.ui_callback:
                self.ui_callback(msg.to_dict())
            
            # Update agent's mind
            mind = self.agent_minds[agent.profile.name]
            mind.initial_stance = response
            mind.current_stance = response
    
    def _discussion_round(self, round_num: int):
        """Run an interactive discussion round"""
        # Get conversation context
        recent_msgs = self.messages[-10:] if len(self.messages) > 10 else self.messages
        context = self._format_threaded_context()
        
        # Each agent decides whether to speak and what to say
        # Randomize order to simulate natural interruptions
        speaking_order = random.sample(self.agents, len(self.agents))
        
        for agent in speaking_order:
            mind = self.agent_minds[agent.profile.name]
            
            # Decide if this agent wants to speak
            should_speak = self._should_agent_speak(agent, mind, context)
            
            if should_speak:
                # Decide what to say
                action = self._choose_discussion_action(agent, mind, context)
                self._execute_action(agent, action, round_num, mind)
    
    def _should_agent_speak(self, agent: BaseAgent, mind: AgentMind, context: str) -> bool:
        """Decide if an agent should speak now"""
        prompt = f"""You are {agent.profile.name}, a {agent.profile.archetype}.

Current discussion context:
{context}

Your last contribution: {mind.key_points_made[-1] if mind.key_points_made else "None yet"}

Agents who have spoken recently: {mind.agents_responded_to[-3:] if mind.agents_responded_to else "N/A"}

Do you want to speak now? Consider:
- Do you have something meaningful to add?
- Has someone said something you want to respond to?
- Have you been too quiet or too talkative?

Reply with ONLY "YES" or "NO"."""
        
        try:
            response = self.llm.generate(prompt).strip().upper()
            return "YES" in response
        except:
            # Default to True to ensure participation
            return True
    
    def _choose_discussion_action(self, agent: BaseAgent, mind: AgentMind, context: str) -> Dict[str, Any]:
        """Choose what type of contribution to make"""
        # Identify messages this agent hasn't responded to
        my_messages = [m for m in self.messages if m.agent_name == agent.profile.name]
        others_messages = [m for m in self.messages if m.agent_name != agent.profile.name]
        
        # Get recent messages from others
        recent_others = others_messages[-5:] if len(others_messages) > 5 else others_messages
        
        prompt = f"""You are {agent.profile.name}, a {agent.profile.archetype}.

Recent messages from other agents:
{chr(10).join([f"{m.agent_name}: {m.content[:100]}..." for m in recent_others[-3:]])}

Your current stance: {mind.current_stance[:100] if mind.current_stance else "Forming opinion"}

What do you want to do? Choose ONE:

1. **RESPOND** to a specific agent's point
2. **ASK** a question to a specific agent
3. **AGREE** with someone's point and add to it
4. **DISAGREE** and explain why
5. **CHALLENGE** someone's reasoning
6. **CHANGE** your position (if convinced)
7. **ADD** a new observation
8. **PASS** (say nothing this round)

Reply in format: ACTION: [choice] | TARGET: [agent name or N/A] | REASON: [brief reason]"""
        
        try:
            response = self.llm.generate(prompt)
            # Parse the response
            action = self._parse_action_response(response, recent_others)
            return action
        except:
            # Default to adding a comment
            return {"type": "add", "target": None, "reason": "Contributing to discussion"}
    
    def _parse_action_response(self, response: str, recent_msgs: List[GDMessage]) -> Dict[str, Any]:
        """Parse the action choice from LLM response"""
        response_upper = response.upper()
        
        # Determine action type
        if "RESPOND" in response_upper:
            action_type = "respond"
        elif "ASK" in response_upper:
            action_type = "ask"
        elif "AGREE" in response_upper:
            action_type = "agree"
        elif "DISAGREE" in response_upper:
            action_type = "disagree"
        elif "CHALLENGE" in response_upper:
            action_type = "challenge"
        elif "CHANGE" in response_upper:
            action_type = "change"
        elif "PASS" in response_upper:
            action_type = "pass"
        else:
            action_type = "add"
        
        # Try to extract target agent
        target = None
        target_msg_id = None
        for msg in reversed(recent_msgs):
            if msg.agent_name in response:
                target = msg.agent_name
                target_msg_id = msg.message_id
                break
        
        return {
            "type": action_type,
            "target": target,
            "target_msg_id": target_msg_id,
            "context": response
        }
    
    def _execute_action(self, agent: BaseAgent, action: Dict[str, Any], 
                       round_num: int, mind: AgentMind):
        """Execute the chosen discussion action"""
        action_type = action.get("type", "add")
        target = action.get("target")
        target_msg_id = action.get("target_msg_id")
        
        if action_type == "pass":
            return
        
        # Build appropriate prompt based on action
        if action_type == "respond":
            content = self._generate_response(agent, target, target_msg_id)
            msg_type = "response"
        elif action_type == "ask":
            content = self._generate_question(agent, target)
            msg_type = "question"
        elif action_type == "agree":
            content = self._generate_agreement(agent, target, target_msg_id)
            msg_type = "agreement"
        elif action_type == "disagree":
            content = self._generate_disagreement(agent, target, target_msg_id)
            msg_type = "disagreement"
        elif action_type == "challenge":
            content = self._generate_challenge(agent, target, target_msg_id)
            msg_type = "challenge"
        elif action_type == "change":
            content = self._generate_opinion_change(agent, mind)
            msg_type = "opinion_change"
            mind.has_changed_mind = True
        else:  # add
            content = self._generate_contribution(agent)
            msg_type = "statement"
        
        # Create message
        msg_id = self._next_id()
        msg = GDMessage(
            agent_name=agent.profile.name,
            archetype=agent.profile.archetype,
            content=content,
            msg_type=msg_type,
            in_response_to=target_msg_id,
            round_num=round_num,
            message_id=msg_id
        )
        self.messages.append(msg)
        if hasattr(self, 'ui_callback') and self.ui_callback:
            self.ui_callback(msg.to_dict())
        
        # Link as response
        if target_msg_id:
            for m in self.messages:
                if m.message_id == target_msg_id:
                    m.responses.append(msg_id)
                    break
        
        # Update agent mind
        mind.key_points_made.append(content)
        if target:
            mind.agents_responded_to.append(target)
    
    def _generate_response(self, agent: BaseAgent, target: Optional[str], 
                          target_msg_id: Optional[int]) -> str:
        """Generate a response to another agent"""
        target_content = ""
        if target_msg_id:
            for msg in self.messages:
                if msg.message_id == target_msg_id:
                    target_content = msg.content
                    break
        
        prompt = f"""You are {agent.profile.name}, a {agent.profile.archetype}.

{f"You are responding to {target} who said: {target_content[:200]}..." if target else "You are adding to the discussion"}

Policy: {self.policy_text}

Your values: {', '.join(agent.profile.values)}
{f"Your expertise: {agent.profile.expertise}" if agent.profile.expertise else ""}

Respond directly to their point. You must ground your argument in real-world data or realistic constraints (2024-2026).
- If relevant, factor in global trends, news, or macroeconomic impact.
- Do NOT be overly polite or generic. Speak passionately in character.
- Do NOT sound like an AI assistant.

Keep it conversational and sharp (2-3 sentences)."""
        
        return self.llm.generate(prompt)
    
    def _generate_question(self, agent: BaseAgent, target: Optional[str]) -> str:
        """Generate a question to another agent"""
        prompt = f"""You are {agent.profile.name}, a {agent.profile.archetype}.

{f"You want to ask {target} a question." if target else "You want to ask the group a question."}

Policy: {self.policy_text}

Formulate a specific, genuine question that will help you understand their perspective better. Make it constructive."""
        
        return self.llm.generate(prompt)
    
    def _generate_agreement(self, agent: BaseAgent, target: Optional[str],
                           target_msg_id: Optional[int]) -> str:
        """Generate agreement with another agent's point"""
        target_content = ""
        if target_msg_id:
            for msg in self.messages:
                if msg.message_id == target_msg_id:
                    target_content = msg.content
                    break
        
        prompt = f"""You are {agent.profile.name}, a {agent.profile.archetype}.

You agree with {target if target else 'another participant'} who said: {target_content[:150]}...

Express your agreement and add your own perspective or supporting point from your expertise.

Your values: {', '.join(agent.profile.values)}

Keep it brief (2 sentences)."""
        
        return self.llm.generate(prompt)
    
    def _generate_disagreement(self, agent: BaseAgent, target: Optional[str],
                              target_msg_id: Optional[int]) -> str:
        """Generate respectful disagreement"""
        target_content = ""
        if target_msg_id:
            for msg in self.messages:
                if m.message_id == target_msg_id:
                    target_content = msg.content
                    break
        
        prompt = f"""You are {agent.profile.name}, a {agent.profile.archetype}.

You respectfully disagree with {target if target else 'a point made'}: {target_content[:150]}...

Explain why you disagree, based on your values ({', '.join(agent.profile.values)}).
Be respectful but clear about your concerns.

Keep it constructive (2-3 sentences)."""
        
        return self.llm.generate(prompt)
    
    def _generate_challenge(self, agent: BaseAgent, target: Optional[str],
                           target_msg_id: Optional[int]) -> str:
        """Generate a challenge to someone's reasoning"""
        target_content = ""
        if target_msg_id:
            for msg in self.messages:
                if msg.message_id == target_msg_id:
                    target_content = msg.content
                    break
        
        prompt = f"""You are {agent.profile.name}, a {agent.profile.archetype}.

You want to challenge {target if target else 'a point'}: {target_content[:150]}...

Point out a flaw in their reasoning, missing consideration, or potential negative consequence.
Use your expertise ({agent.profile.expertise if agent.profile.expertise else 'your experience'}).

Be professional but direct (2-3 sentences)."""
        
        return self.llm.generate(prompt)
    
    def _generate_opinion_change(self, agent: BaseAgent, mind: AgentMind) -> str:
        """Generate an opinion change statement"""
        prompt = f"""You are {agent.profile.name}, a {agent.profile.archetype}.

Your original view: {mind.initial_stance[:150] if mind.initial_stance else 'Initial stance'}

After hearing the discussion, you've changed your mind about the policy.

Explain:
1. What convinced you to change
2. Your new position
3. What you learned from others

Be honest and specific (3-4 sentences)."""
        
        new_stance = self.llm.generate(prompt)
        mind.current_stance = new_stance
        return f"🔄 CHANGED MY VIEW: {new_stance}"
    
    def _generate_contribution(self, agent: BaseAgent) -> str:
        """Generate a general contribution to discussion"""
        prompt = f"""You are {agent.profile.name}, a {agent.profile.archetype}.

Add a new insight, observation, or concern about the policy that hasn't been mentioned yet.

Your expertise: {agent.profile.expertise if agent.profile.expertise else 'General perspective'}
Your values: {', '.join(agent.profile.values)}

CRITICAL INSTRUCTIONS: Ground your point in realistic 2024-2026 constraints (economic, technical, or global). If you analyze timelines, factor in current world events. Do NOT sound like an AI. Be opinionated and direct (2-3 sentences)."""
        
        return self.llm.generate(prompt)
    
    def _closing_statements(self):
        """Each agent gives their final statement"""
        for agent in self.agents:
            mind = self.agent_minds[agent.profile.name]
            
            # Get summary of discussion
            my_contributions = [m.content for m in self.messages if m.agent_name == agent.profile.name]
            
            prompt = f"""You are {agent.profile.name}, a {agent.profile.archetype}.

The group discussion is ending. Give your CLOSING STATEMENT:

Your contributions during discussion:
{chr(10).join(my_contributions[-3:]) if my_contributions else "Shared initial thoughts"}

Policy: {self.policy_text}

Provide:
1. Your FINAL POSITION (support/oppose/modify)
2. Key reasons grounded in realistic constraints, timelines, or local/global economic data.
3. One key takeaway from the discussion.

CRITICAL INSTRUCTIONS: Speak forcefully in character. DO NOT use generic AI phrases like "In summary". Give an assertive, grounded final word (3-4 sentences)."""
            
            response = self.llm.generate(prompt)
            mind.final_position = response
            
            msg = GDMessage(
                agent_name=agent.profile.name,
                archetype=agent.profile.archetype,
                content=f"📋 FINAL POSITION: {response}",
                msg_type="closing",
                round_num=99,
                message_id=self._next_id()
            )
            self.messages.append(msg)
            if hasattr(self, 'ui_callback') and self.ui_callback:
                self.ui_callback(msg.to_dict())
    
    def _synthesize_conclusion(self):
        """Generate overall group consensus"""
        # Collect all opening and closing statements
        openings = []
        closings = []
        
        for msg in self.messages:
            if msg.msg_type == "opening":
                openings.append(f"{msg.agent_name}: {msg.content}")
            elif msg.msg_type == "closing":
                closings.append(f"{msg.agent_name}: {msg.content}")
        
        # Get key discussion moments
        key_moments = [m for m in self.messages if m.msg_type in ["opinion_change", "challenge", "agreement"]]
        key_moments_text = chr(10).join([f"{m.agent_name} ({m.msg_type}): {m.content[:100]}..." for m in key_moments[:5]])
        
        prompt = f"""As an expert moderator, synthesize this group discussion:

POLICY: {self.policy_text}

OPENING STATEMENTS:
{chr(10).join(openings)}

CLOSING STATEMENTS:
{chr(10).join(closings)}

KEY DISCUSSION MOMENTS:
{key_moments_text}

Provide a GROUP CONCLUSION covering:

1. **Overall Consensus**: Did the group reach agreement?
2. **Major Agreements**: What did most participants agree on?
3. **Persistent Disagreements**: What issues remained unresolved?
4. **Opinion Changes**: Did anyone change their mind?
5. **Key Insights**: Most important realizations from discussion
6. **Policy Recommendation**: Should it be implemented, modified, or rejected?

Write as a comprehensive analysis (300-400 words)."""
        
        self.group_conclusion = self.llm.generate(prompt)
    
    def _format_threaded_context(self) -> str:
        """Format recent messages with threading info"""
        recent = self.messages[-8:] if len(self.messages) > 8 else self.messages
        formatted = []
        
        for msg in recent:
            prefix = ""
            if msg.in_response_to:
                # Find the message being responded to
                for m in self.messages:
                    if m.message_id == msg.in_response_to:
                        prefix = f"[Replying to {m.agent_name}] "
                        break
            
            formatted.append(f"{prefix}{msg.agent_name}: {msg.content[:80]}...")
        
        return chr(10).join(formatted)
    
    def _next_id(self) -> int:
        """Get next message ID"""
        self.message_counter += 1
        return self.message_counter
    
    def _get_minds_dict(self) -> Dict[str, Any]:
        """Convert agent minds to dictionary"""
        return {
            name: {
                "initial_stance": mind.initial_stance,
                "current_stance": mind.current_stance,
                "final_position": mind.final_position,
                "has_changed_mind": mind.has_changed_mind,
                "key_points_count": len(mind.key_points_made),
                "questions_asked": len(mind.questions_asked)
            }
            for name, mind in self.agent_minds.items()
        }
    
    def _get_stats(self) -> Dict[str, Any]:
        """Get discussion statistics"""
        msg_types = {}
        for msg in self.messages:
            msg_types[msg.msg_type] = msg_types.get(msg.msg_type, 0) + 1
        
        opinion_changes = sum(1 for m in self.messages if m.msg_type == "opinion_change")
        
        return {
            "total_messages": len(self.messages),
            "message_types": msg_types,
            "opinion_changes": opinion_changes,
            "agents_who_changed_mind": sum(1 for mind in self.agent_minds.values() if mind.has_changed_mind),
            "total_agents": len(self.agents)
        }
    
    def export_to_dataframe(self) -> pd.DataFrame:
        """Export messages to DataFrame"""
        return pd.DataFrame([msg.to_dict() for msg in self.messages])

"""
Unit tests for agent functionality
"""
import pytest
from agents import BaseAgent, AgentProfile


def test_agent_profile_creation():
    """Test creating an agent profile"""
    profile = AgentProfile(
        name="Test Agent",
        archetype="Test Archetype",
        description="A test agent",
        values=["value1", "value2"],
        concerns=["concern1", "concern2"],
    )

    assert profile.name == "Test Agent"
    assert profile.archetype == "Test Archetype"
    assert len(profile.values) == 2
    assert len(profile.concerns) == 2


def test_agent_initialization():
    """Test agent initialization"""
    profile = AgentProfile(
        name="Test Agent",
        archetype="Test Archetype",
        description="A test agent",
        values=["value1"],
        concerns=["concern1"],
    )

    agent = BaseAgent(profile)

    assert agent.profile.name == "Test Agent"
    assert len(agent.conversation_history) == 0


def test_build_analysis_prompt():
    """Test prompt building"""
    profile = AgentProfile(
        name="Test Agent",
        archetype="Test Archetype",
        description="A test agent",
        values=["value1"],
        concerns=["concern1"],
    )

    agent = BaseAgent(profile)
    prompt = agent._build_analysis_prompt("Test policy")

    assert "Test Agent" in prompt
    assert "Test Archetype" in prompt
    assert "Test policy" in prompt
    assert "value1" in prompt
    assert "concern1" in prompt


# Note: Testing LLM calls would require mocking
# For actual LLM tests, use integration tests with real API calls

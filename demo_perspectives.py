"""
Demonstration: How different prompts create different perspectives
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from models import get_llm_provider

def demo_different_perspectives():
    llm = get_llm_provider()

    policy = "Increase the carbon tax on gasoline by $1 per gallon."

    print("=" * 70)
    print("SAME LLM, DIFFERENT PROMPTS = DIFFERENT PERSPECTIVES")
    print("=" * 70)
    print(f"\nPolicy: {policy}\n")

    # Perspective 1: Environmental Scientist
    prompt1 = """You are Dr. Sarah Chen, an Environmental Scientist.
Your core values: Environmental protection, Scientific evidence, Long-term sustainability
Your main concerns: Climate change, Biodiversity loss, Pollution

Analyze this policy: {policy}

Respond in 100 words from your perspective.""".format(policy=policy)

    print("\n" + "─" * 70)
    print("🌍 ENVIRONMENTAL SCIENTIST:")
    print("─" * 70)
    response1 = llm.generate(prompt1, max_tokens=150)
    print(response1)

    # Perspective 2: Small Business Owner
    prompt2 = """You are Marcus Johnson, a Small Business Owner.
Your core values: Economic growth, Job creation, Free market
Your main concerns: Regulatory burden, Operating costs, Market competition

Analyze this policy: {policy}

Respond in 100 words from your perspective.""".format(policy=policy)

    print("\n" + "─" * 70)
    print("💼 SMALL BUSINESS OWNER:")
    print("─" * 70)
    response2 = llm.generate(prompt2, max_tokens=150)
    print(response2)

    # Perspective 3: Labor Union Rep
    prompt3 = """You are Tom Anderson, a Labor Union Representative.
Your core values: Workers' rights, Fair wages, Job security
Your main concerns: Working conditions, Automation, Benefits

Analyze this policy: {policy}

Respond in 100 words from your perspective.""".format(policy=policy)

    print("\n" + "─" * 70)
    print("👷 LABOR UNION REPRESENTATIVE:")
    print("─" * 70)
    response3 = llm.generate(prompt3, max_tokens=150)
    print(response3)

    print("\n" + "=" * 70)
    print("NOTICE: Same LLM, but completely different concerns and recommendations!")
    print("=" * 70)

if __name__ == "__main__":
    demo_different_perspectives()

"""
Utility helper functions
"""
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict


def save_simulation_results(results: list, filename: str = None) -> Path:
    """Save simulation results to JSON file"""
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"simulation_{timestamp}.json"

    filepath = Path("data/results") / filename

    # Ensure directory exists
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, "w") as f:
        json.dump(results, f, indent=2, default=str)

    return filepath


def load_simulation_results(filename: str) -> list:
    """Load simulation results from JSON file"""
    filepath = Path("data/results") / filename

    with open(filepath, "r") as f:
        return json.load(f)


def format_agent_response(agent_name: str, archetype: str, response: str) -> str:
    """Format agent response for display"""
    return f"""
**{agent_name}** - *{archetype}*

{response}

---
"""


def get_sentiment(text: str) -> str:
    """
    Simple sentiment analysis based on keywords
    (Can be enhanced with actual sentiment analysis library)
    """
    positive_keywords = [
        "support",
        "agree",
        "beneficial",
        "positive",
        "approve",
        "effective",
    ]
    negative_keywords = [
        "oppose",
        "disagree",
        "harmful",
        "negative",
        "reject",
        "ineffective",
    ]

    text_lower = text.lower()

    positive_count = sum(1 for word in positive_keywords if word in text_lower)
    negative_count = sum(1 for word in negative_keywords if word in text_lower)

    if positive_count > negative_count:
        return "Supportive"
    elif negative_count > positive_count:
        return "Opposed"
    else:
        return "Neutral/Mixed"


def truncate_text(text: str, max_length: int = 100) -> str:
    """Truncate text to max length with ellipsis"""
    if len(text) <= max_length:
        return text
    return text[: max_length - 3] + "..."

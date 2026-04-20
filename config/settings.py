"""
Configuration settings for the Policy Impact Simulator
"""
from pydantic_settings import BaseSettings
from typing import Literal


class Settings(BaseSettings):
    """Application settings loaded from environment variables"""

    # LLM Provider Configuration
    llm_provider: Literal["groq", "ollama", "gemini"] = "groq"
    groq_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434"
    gemini_api_key: str = ""

    # Model Configuration
    default_model: str = "mixtral-8x7b-32768"
    temperature: float = 0.7
    max_tokens: int = 1024

    # Simulation Settings
    max_agents: int = 8
    simulation_rounds: int = 3

    # Logging
    log_level: str = "INFO"

    class Config:
        env_file = ".env"
        case_sensitive = False


# Global settings instance
settings = Settings()

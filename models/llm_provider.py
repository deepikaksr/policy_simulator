"""
LLM Provider abstraction layer
"""
from abc import ABC, abstractmethod
from typing import Optional
from config import settings


class LLMProvider(ABC):
    """Abstract base class for LLM providers"""

    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate a response from the LLM"""
        pass


class GroqProvider(LLMProvider):
    """Groq API provider"""

    def __init__(self, api_key: Optional[str] = None):
        from groq import Groq

        self.client = Groq(api_key=api_key or settings.groq_api_key)
        self.model = settings.default_model

    def generate(self, prompt: str, **kwargs) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=kwargs.get("temperature", settings.temperature),
            max_tokens=kwargs.get("max_tokens", settings.max_tokens),
        )
        return response.choices[0].message.content


class OllamaProvider(LLMProvider):
    """Ollama local provider"""

    def __init__(self, base_url: Optional[str] = None):
        import ollama

        self.client = ollama.Client(host=base_url or settings.ollama_base_url)
        self.model = settings.default_model

    def generate(self, prompt: str, **kwargs) -> str:
        response = self.client.generate(
            model=self.model,
            prompt=prompt,
            options={
                "temperature": kwargs.get("temperature", settings.temperature),
                "num_predict": kwargs.get("max_tokens", settings.max_tokens),
            },
        )
        return response["response"]


class GeminiProvider(LLMProvider):
    """Google Gemini provider"""

    def __init__(self, api_key: Optional[str] = None):
        import google.generativeai as genai

        genai.configure(api_key=api_key or settings.gemini_api_key)
        self.model = genai.GenerativeModel(settings.default_model)

    def generate(self, prompt: str, **kwargs) -> str:
        response = self.model.generate_content(
            prompt,
            generation_config={
                "temperature": kwargs.get("temperature", settings.temperature),
                "max_output_tokens": kwargs.get("max_tokens", settings.max_tokens),
            },
        )
        return response.text


def get_llm_provider(provider: Optional[str] = None) -> LLMProvider:
    """Factory function to get the appropriate LLM provider"""
    provider = provider or settings.llm_provider

    providers = {
        "groq": GroqProvider,
        "ollama": OllamaProvider,
        "gemini": GeminiProvider,
    }

    if provider not in providers:
        raise ValueError(f"Unknown provider: {provider}")

    return providers[provider]()

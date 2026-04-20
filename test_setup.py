"""
Quick test to verify Groq API connection
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import settings
from models import get_llm_provider

def test_groq_connection():
    print("Testing Groq API connection...")
    print(f"LLM Provider: {settings.llm_provider}")
    print(f"Model: {settings.default_model}")
    print(f"API Key configured: {'Yes' if settings.groq_api_key else 'No'}")

    try:
        llm = get_llm_provider()
        print("\n✓ LLM provider initialized successfully")

        # Test a simple prompt
        print("\nTesting simple prompt...")
        response = llm.generate("Say 'Hello, I am working!' in one sentence.", max_tokens=50)
        print(f"\n✓ API Response: {response}")
        print("\n✅ Setup verified! Your Groq API is working correctly.")
        return True
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        print("\nTroubleshooting:")
        print("1. Check if your API key in .env is correct")
        print("2. Verify you have internet connection")
        print("3. Check Groq API status at https://status.groq.com")
        return False

if __name__ == "__main__":
    test_groq_connection()

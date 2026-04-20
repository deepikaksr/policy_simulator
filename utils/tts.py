from google import genai
from google.genai import types
import wave
import io
import os
from config import settings

def generate_speech(text: str, archetype: str = "Unknown", agent_name: str = "Unknown") -> bytes:
    """
    Generate speech from text using Gemini TTS API.
    
    Args:
        text: The text to convert to speech
        archetype: The agent's archetype to select an appropriate voice
        agent_name: The agent's name for logging/debugging
        
    Returns:
        Bytes of the generated WAV audio
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        api_key = settings.gemini_api_key
        
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in .env file. Please add it to see audio icons and hear speech.")

    client = genai.Client(api_key=api_key)
    
    # Mapping archetypes to voices
    voice_map = {
        "Environmental Scientist": "Leda",
        "Small Business Owner": "Iapetus",
        "Community Leader": "Orus",
        "Fiscal Conservative": "Fenrir",
        "Public Health Expert": "Algenib",
        "Labor Union Representative": "Charon",
        "Technology Innovator": "Puck",
        "Indigenous Rights Advocate": "Aoede",
        "Global Strategy & Trend Analyst": "Orus",
        "Local Farmer": "Iapetus"
    }
    
    voice_name = voice_map.get(archetype, "Aoede") # Default to Aoede
    
    # Optional: You can add tone instructions to the text
    # e.g., "Say thoughtfully: {text}"
    contents = f"Say naturally: {text}"
    
    try:
        # print(f"DEBUG: Requesting TTS for archetype {archetype} using voice {voice_name}")
        response = client.models.generate_content(
            model="gemini-2.5-flash-preview-tts",
            contents=contents,
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(
                            voice_name=voice_name,
                        )
                    )
                ),
            )
        )
        
        # Extract the audio data
        if not response.candidates or not response.candidates[0].content.parts:
            raise ValueError("No audio candidates returned from Gemini API")
            
        audio_data = response.candidates[0].content.parts[0].inline_data.data
        # print(f"DEBUG: Successfully got {len(audio_data)} bytes from API")
        
        # Convert raw PCM to WAV format
        # Parameters: 24kHz, 16-bit, Mono
        buffer = io.BytesIO()
        with wave.open(buffer, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2) # 2 bytes for 16-bit
            wf.setframerate(24000)
            wf.writeframes(audio_data)
        
        return buffer.getvalue()
    except Exception as e:
        print(f"Error generating speech for {agent_name}: {str(e)}")
        raise e

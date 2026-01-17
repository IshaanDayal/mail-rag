"""
Configuration module for managing API keys and settings.

Reads API key from .env file.
"""

import os
from pathlib import Path
from dotenv import load_dotenv


def get_api_key() -> str:
    """
    Load API key from .env file.
    
    Returns:
        API key string
        
    Raises:
        ValueError: If API key is not found in .env file
    """
    env_path = Path(".env")
    if not env_path.exists():
        raise ValueError("Please create a .env file with GEMINI_API_KEY=your_key")
    
    load_dotenv(env_path)
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in .env file")
        
    return api_key.strip()
                 

def get_gemini_api_key() -> str:
    """
    Get Gemini API key, raising an error if not found.
    
    Returns:
        Gemini API key string
        
    Raises:
        ValueError: If API key cannot be found
    """
    api_key = load_api_key("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "Gemini API key not found. Please set it using one of:\n"
            "  1. Environment variable: export GEMINI_API_KEY='your-key'\n"
            "  2. .env file: Create .env with GEMINI_API_KEY=your-key\n"
            "  3. config.txt: Create config.txt with GEMINI_API_KEY=your-key\n"
            "  4. api_key.txt: Create api_key.txt with just your API key"
        )
    return api_key

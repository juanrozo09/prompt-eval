"""Model initialisation for all supported providers."""

import logging
import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

logger = logging.getLogger(__name__)

PROVIDER_MODELS = {
    "anthropic": "anthropic:claude-sonnet-4-6",
    "openai": "openai:gpt-4o-mini",
    "groq": "groq:llama-3.1-8b-instant",
    "gemini": "google_genai:gemini-2.5-flash",
    "ollama": "ollama:llama3.2",
}

# Env var required for each provider's API key. Ollama needs none (local server).
REQUIRED_API_KEYS = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "groq": "GROQ_API_KEY",
    "gemini": "GOOGLE_API_KEY",
    "ollama": None,
}

# Required env var keyed by the langchain-style provider prefix (used for --judge specs,
# which are raw "provider:model" strings rather than PROVIDER_MODELS shorthand keys).
LANGCHAIN_PROVIDER_KEYS = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "groq": "GROQ_API_KEY",
    "google_genai": "GOOGLE_API_KEY",
    "ollama": None,
}


def get_model(provider: str):
    """Return an initialised chat model for `provider`, or None if its API key is missing."""
    if provider not in PROVIDER_MODELS:
        logger.warning("Unknown provider '%s', skipping.", provider)
        return None

    required_key = REQUIRED_API_KEYS[provider]
    if required_key and not os.environ.get(required_key):
        logger.warning(
            "Skipping provider '%s': missing %s in environment.", provider, required_key
        )
        return None

    try:
        return init_chat_model(PROVIDER_MODELS[provider], temperature=0)
    except Exception as exc:
        logger.warning("Skipping provider '%s': failed to initialise (%s).", provider, exc)
        return None

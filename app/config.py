# Model configurations
# Keeping this separate makes it easier to add/remove models later

from .providers import (
    MockOpenAI_GPT52, MockOpenAI_GPT5Mini,
    MockAnthropic_Claude35Sonnet, MockAnthropic_Claude3Haiku,
    MockGemini_3ProPreview, MockGemini_3Flash,
    MockGemini_25Pro, MockGemini_25Flash
)

# All available models
MODELS = {
    # OpenAI GPT-5 series
    "gpt-5.2": MockOpenAI_GPT52(),
    "gpt-5-mini": MockOpenAI_GPT5Mini(),
    # Anthropic Claude 3.5 series
    "claude-3.5-sonnet": MockAnthropic_Claude35Sonnet(),
    "claude-3-haiku": MockAnthropic_Claude3Haiku(),
    # Google Gemini 3 & 2.5 series
    "gemini-3-pro-preview": MockGemini_3ProPreview(),
    "gemini-3-flash-preview": MockGemini_3Flash(),
    "gemini-2.5-pro": MockGemini_25Pro(),
    "gemini-2.5-flash": MockGemini_25Flash()
}

# Token limits and windows
TOKEN_LIMIT = 100  # Max tokens per window
TIME_WINDOW = 60   # Window size in seconds  
COOLDOWN_TIME = 60 # Recovery time in seconds

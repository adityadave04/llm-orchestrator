import abc
import time
from .models import ModelMetadata, ModelCapability

# --- Custom Error Types for Better Error Handling ---
class RateLimitError(Exception):
    """Raised when API rate limit is exceeded"""
    pass

# --- 1. LLM Abstraction Interface ---
class LLMProvider(abc.ABC):
    def __init__(self, model_name: str, metadata: ModelMetadata):
        self.model_name = model_name
        self.metadata = metadata
    
    @abc.abstractmethod
    async def generate(self, prompt: str) -> dict:
        """Returns specific dictionary: {'content': str, 'tokens': int}"""
        pass

# --- 2. Mock Providers ---
# NOTE: In a real app we'd call the actual APIs (OpenAI/Anthropic/Google).
# Using mocks here to support the test requirements for deterministic failure patterns.
# The "trigger_*" keywords let us test fallback logic without flaky random failures

# OpenAI Models (2026 - GPT-5.2 series)
class MockOpenAI_GPT52(LLMProvider):
    def __init__(self):
        metadata = ModelMetadata(
            provider="openai",
            model_name="gpt-5.2",
            capabilities=[ModelCapability.CODING, ModelCapability.REASONING, ModelCapability.WRITING, ModelCapability.LONG_CONTEXT],
            cost_per_1k_tokens=1.75,  # $1.75 input + $14 output avg
            avg_latency_ms=2500,
            quality_score=9.8,
            max_tokens=128000
        )
        super().__init__("gpt-5.2", metadata)
    
    async def generate(self, prompt: str):
        if "trigger_timeout" in prompt.lower() and "gpt-5.2" in prompt.lower():
            raise TimeoutError("OpenAI Gateway Timeout")
        if "trigger_rate_limit" in prompt.lower() and "gpt-5.2" in prompt.lower():
            raise RateLimitError("OpenAI Rate Limit Exceeded")
        return {"content": f"GPT-5.2 Response to: {prompt}", "tokens": 35}

class MockOpenAI_GPT5Mini(LLMProvider):
    def __init__(self):
        metadata = ModelMetadata(
            provider="openai",
            model_name="gpt-5-mini",
            capabilities=[ModelCapability.GENERAL, ModelCapability.WRITING, ModelCapability.CODING],
            cost_per_1k_tokens=0.25,  # $0.25 input + $2 output avg
            avg_latency_ms=600,
            quality_score=8.2,
            max_tokens=128000
        )
        super().__init__("gpt-5-mini", metadata)
    
    async def generate(self, prompt: str):
        if "trigger_timeout" in prompt.lower() and "gpt-5-mini" in prompt.lower():
            raise TimeoutError("OpenAI Gateway Timeout")
        return {"content": f"GPT-5 mini Response to: {prompt}", "tokens": 22}

# Anthropic Claude Models (Latest)
class MockAnthropic_Claude35Sonnet(LLMProvider):
    def __init__(self):
        metadata = ModelMetadata(
            provider="anthropic",
            model_name="claude-3.5-sonnet",
            capabilities=[ModelCapability.CODING, ModelCapability.REASONING, ModelCapability.LONG_CONTEXT, ModelCapability.WRITING],
            cost_per_1k_tokens=3.0,
            avg_latency_ms=1800,
            quality_score=9.5,
            max_tokens=200000
        )
        super().__init__("claude-3.5-sonnet", metadata)
    
    async def generate(self, prompt: str):
        if "trigger_rate_limit" in prompt.lower() and "claude" in prompt.lower():
            raise RateLimitError("Anthropic Rate Limit")
        return {"content": f"Claude 3.5 Sonnet Response to: {prompt}", "tokens": 28}

class MockAnthropic_Claude3Haiku(LLMProvider):
    def __init__(self):
        metadata = ModelMetadata(
            provider="anthropic",
            model_name="claude-3-haiku",
            capabilities=[ModelCapability.GENERAL, ModelCapability.WRITING, ModelCapability.CODING],
            cost_per_1k_tokens=0.25,
            avg_latency_ms=400,
            quality_score=8.0,
            max_tokens=200000
        )
        super().__init__("claude-3-haiku", metadata)
    
    async def generate(self, prompt: str):
        if "trigger_timeout" in prompt.lower() and "claude" in prompt.lower():
            raise TimeoutError("Anthropic Timeout")
        return {"content": f"Claude 3 Haiku Response to: {prompt}", "tokens": 18}

# Google Gemini Models (2026 - Latest)
class MockGemini_3ProPreview(LLMProvider):
    def __init__(self):
        metadata = ModelMetadata(
            provider="google",
            model_name="gemini-3-pro-preview",
            capabilities=[ModelCapability.REASONING, ModelCapability.CODING, ModelCapability.LONG_CONTEXT, ModelCapability.WRITING],
            cost_per_1k_tokens=2.0,  # $2 input + $12 output avg (<=200k tokens)
            avg_latency_ms=2200,
            quality_score=9.7,
            max_tokens=200000
        )
        super().__init__("gemini-3-pro-preview", metadata)
    
    async def generate(self, prompt: str):
        if "trigger_rate_limit" in prompt.lower() and "gemini" in prompt.lower():
            raise RateLimitError("Gemini Rate Limit")
        return {"content": f"Gemini 3 Pro Preview Response to: {prompt}", "tokens": 32}

class MockGemini_3Flash(LLMProvider):
    def __init__(self):
        metadata = ModelMetadata(
            provider="google",
            model_name="gemini-3-flash-preview",
            capabilities=[ModelCapability.GENERAL, ModelCapability.WRITING, ModelCapability.CODING, ModelCapability.REASONING],
            cost_per_1k_tokens=0.50,  # $0.50 input + $3 output avg
            avg_latency_ms=700,
            quality_score=8.8,
            max_tokens=1000000
        )
        super().__init__("gemini-3-flash-preview", metadata)
    
    async def generate(self, prompt: str):
        if "trigger_timeout" in prompt.lower() and "gemini" in prompt.lower():
            raise TimeoutError("Gemini Timeout")
        return {"content": f"Gemini 3 Flash Preview Response to: {prompt}", "tokens": 24}

class MockGemini_25Pro(LLMProvider):
    def __init__(self):
        metadata = ModelMetadata(
            provider="google",
            model_name="gemini-2.5-pro",
            capabilities=[ModelCapability.CODING, ModelCapability.REASONING, ModelCapability.WRITING],
            cost_per_1k_tokens=1.25,  # $1.25 input + $10 output avg
            avg_latency_ms=1900,
            quality_score=9.2,
            max_tokens=200000
        )
        super().__init__("gemini-2.5-pro", metadata)
    
    async def generate(self, prompt: str):
        if "trigger_rate_limit" in prompt.lower() and "gemini" in prompt.lower():
            raise RateLimitError("Gemini Rate Limit")
        return {"content": f"Gemini 2.5 Pro Response to: {prompt}", "tokens": 27}

class MockGemini_25Flash(LLMProvider):
    def __init__(self):
        metadata = ModelMetadata(
            provider="google",
            model_name="gemini-2.5-flash",
            capabilities=[ModelCapability.GENERAL, ModelCapability.WRITING, ModelCapability.CODING],
            cost_per_1k_tokens=0.30,  # $0.30 input + $2.50 output avg
            avg_latency_ms=500,
            quality_score=8.4,
            max_tokens=1000000
        )
        super().__init__("gemini-2.5-flash", metadata)
    
    async def generate(self, prompt: str):
        if "trigger_error" in prompt.lower() and "gemini" in prompt.lower():
            raise RuntimeError("Gemini Service Error")
        return {"content": f"Gemini 2.5 Flash Response to: {prompt}", "tokens": 20}
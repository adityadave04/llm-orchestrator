from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from enum import Enum

class Preference(str, Enum):
    SPEED = "speed"
    COST = "cost"
    BALANCED = "balanced"
    QUALITY = "quality"

class PromptRequest(BaseModel):
    user_id: str
    text: str
    preference: Optional[Preference] = Preference.BALANCED

class LLMResponse(BaseModel):
    provider: str
    model: str
    content: str
    usage: Dict[str, int]  # e.g., {"input": 10, "output": 20}
    fallback_reasons: Optional[List[str]] = None
    intent: Optional[str] = None

class ModelCapability(str, Enum):
    CODING = "coding"
    WRITING = "writing"
    GENERAL = "general"
    LONG_CONTEXT = "long_context"
    REASONING = "reasoning"

class ModelMetadata(BaseModel):
    provider: str
    model_name: str
    capabilities: List[ModelCapability]
    cost_per_1k_tokens: float  # In cents
    avg_latency_ms: int
    quality_score: float  # 0-10 scale
    max_tokens: int
    supports_streaming: bool = True
import time
import logging
from typing import List, Dict, Tuple, Optional
from .providers import RateLimitError, LLMProvider
from .models import Preference, ModelCapability
from .config import MODELS, TOKEN_LIMIT, TIME_WINDOW, COOLDOWN_TIME

# Configure logging
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

# WARNING: In-memory storage means this won't survive server restarts
# TODO: Maybe use Redis or a DB if we need persistence?
# For now keeping it simple since requirements didn't specify persistence

# Rolling time window tracking
# Structure: {'model_name': [{'timestamp': float, 'tokens': int}, ...]}
MODEL_USAGE_HISTORY: Dict[str, List[Dict]] = {model: [] for model in MODELS.keys()}

# Persistent aggregate usage tracking (for total billing/stats)
MODEL_TOTAL_USAGE: Dict[str, int] = {model: 0 for model in MODELS.keys()}

# Cooldown tracking
MODEL_COOLDOWNS: Dict[str, float] = {model: 0 for model in MODELS.keys()}

# Note: Not thread-safe! If we deploy with multiple workers, we'd need shared state
# (Redis, memcached, etc). Fine for single-process deployment though

class Orchestrator:
    
    # --- Intent Identification (Deterministic) ---
    def identify_intent(self, text: str) -> ModelCapability:
        # Simple keyword matching - fast and deterministic as required
        # Could use a proper classifier but that would defeat the "no external LLM" requirement
        text = text.lower()
        if "code" in text or "python" in text or "function" in text or "debug" in text:
            return ModelCapability.CODING
        elif "summarize" in text or "explain" in text or "write" in text:
            return ModelCapability.WRITING
        elif len(text) > 2000: # arbitrary cutoff
            return ModelCapability.LONG_CONTEXT
        return ModelCapability.GENERAL

    # --- Rolling Window Token Tracking ---
    def get_tokens_in_window(self, model_name: str) -> int:
        """Calculate tokens used in the current time window"""
        current_time = time.time()
        cutoff_time = current_time - TIME_WINDOW
        
        # Clean up old entries to prevent memory growth
        # This modifies the global dict... not ideal but works for now
        MODEL_USAGE_HISTORY[model_name] = [
            entry for entry in MODEL_USAGE_HISTORY[model_name]
            if entry['timestamp'] > cutoff_time
        ]
        
        # Sum tokens in current window
        return sum(entry['tokens'] for entry in MODEL_USAGE_HISTORY[model_name])
    
    # --- Model Scoring Based on Preference ---
    def score_model(self, model: LLMProvider, intent: ModelCapability, preference: Preference) -> float:
        """Score a model based on capabilities and user preference"""
        metadata = model.metadata
        score = 0.0
        
        # Capability match bonus
        if intent in metadata.capabilities:
            score += 30 # Big boost for matching capability
        elif ModelCapability.GENERAL in metadata.capabilities:
            score += 15 # Fallback boost
        
        # Preference-based scoring (0-40 points)
        if preference == Preference.COST:
            # Invert cost: cheaper is better
            max_cost = 3.0
            score += 40 * (1 - min(metadata.cost_per_1k_tokens, max_cost) / max_cost)
        elif preference == Preference.SPEED:
            # Invert latency: faster is better
            max_latency = 2500
            score += 40 * (1 - min(metadata.avg_latency_ms, max_latency) / max_latency)
        elif preference == Preference.QUALITY:
            score += 40 * (metadata.quality_score / 10.0)
        else:  # BALANCED
            # Mix of all three: 30% cost, 30% speed, 40% quality
            cost_score = 1 - min(metadata.cost_per_1k_tokens, 3.0) / 3.0
            speed_score = 1 - min(metadata.avg_latency_ms, 2500) / 2500
            quality_score = metadata.quality_score / 10.0
            score += 40 * (0.3 * cost_score + 0.3 * speed_score + 0.4 * quality_score)
        
        # Quality baseline (always matters a little bit)
        score += 30 * (metadata.quality_score / 10.0)
        
        return score
    
    # --- Routing Logic ---
    def get_candidate_models(self, intent: ModelCapability, preference: Preference) -> List[Tuple[str, LLMProvider]]:
        """Get candidate models sorted by preference and availability"""
        candidates = []
        current_time = time.time()

        # Score and filter all models
        for model_name, model in MODELS.items():
            # Skip if in cooldown
            if MODEL_COOLDOWNS[model_name] > current_time:
                logger.info(f"Skipping {model_name}: In Cooldown until {MODEL_COOLDOWNS[model_name] - current_time:.1f}s")
                continue
            
            # Check rolling window token usage
            tokens_used = self.get_tokens_in_window(model_name)
            if tokens_used >= TOKEN_LIMIT:
                logger.warning(f"Skipping {model_name}: Token limit reached ({tokens_used}/{TOKEN_LIMIT})")
                continue
            
            # Score the model
            score = self.score_model(model, intent, preference)
            candidates.append((model_name, model, score))
        
        # Sort by score (descending)
        candidates.sort(key=lambda x: x[2], reverse=True)
        
        return [(name, model) for name, model, score in candidates]

    # --- Token Usage & Cooldown Trigger ---
    def update_usage(self, model_name: str, tokens: int):
        """Add token usage to rolling window history"""
        current_time = time.time()
        
        # Update rolling window
        MODEL_USAGE_HISTORY[model_name].append({
            'timestamp': current_time,
            'tokens': tokens
        })
        
        # Update aggregate usage
        MODEL_TOTAL_USAGE[model_name] += tokens
        
        # Check if we need to trigger cooldown
        tokens_in_window = self.get_tokens_in_window(model_name)
        logger.info(f"Usage update for {model_name}: {tokens_in_window}/{TOKEN_LIMIT} tokens in window")
        
        if tokens_in_window > TOKEN_LIMIT:
            MODEL_COOLDOWNS[model_name] = current_time + COOLDOWN_TIME
            logger.warning(f"TRIGGER COOLDOWN: {model_name} for {COOLDOWN_TIME}s - Token limit exceeded")

    # --- Fallback Strategy with Error Differentiation ---
    async def process_request(self, text: str, preference: Preference = Preference.BALANCED):
        intent = self.identify_intent(text)
        candidates = self.get_candidate_models(intent, preference)
        
        fallback_reasons = []
        
        if not candidates:
            return {
                "error": "No available models (all in cooldown or at token limit).",
                "fallback_reasons": fallback_reasons
            }

        # Try models in order (Fallback loop with error differentiation)
        for model_name, provider in candidates:
            try:
                logger.info(f"Attempting request with model: {model_name} (provider: {provider.metadata.provider})")
                result = await provider.generate(text)
                
                # Update usage tracking
                self.update_usage(model_name, result['tokens'])
                
                logger.info(f"Successfully generated response with {model_name}. Tokens used: {result['tokens']}")
                return {
                    "provider": provider.metadata.provider,
                    "model": model_name,
                    "intent": intent.value,
                    "content": result['content'],
                    "usage": {"total_tokens": result['tokens']},
                    "fallback_reasons": fallback_reasons if fallback_reasons else None
                }
            
            except TimeoutError as e:
                # Timeout: Try next immediately (no cooldown needed for transient errors)
                reason = f"{model_name}: Timeout - {str(e)}"
                logger.warning(f"Timeout error: {reason}. Falling back immediately...")
                fallback_reasons.append(reason)
                continue
            
            except RateLimitError as e:
                # Rate limit: Trigger cooldown and try next  
                reason = f"{model_name}: Rate limit exceeded - {str(e)}"
                logger.warning(f"Rate limit error: {reason}. Triggering cooldown...")
                MODEL_COOLDOWNS[model_name] = time.time() + COOLDOWN_TIME
                fallback_reasons.append(reason)
                continue
            
            except RuntimeError as e:
                # System error (e.g., GPU OOM): Try next
                reason = f"{model_name}: System error - {str(e)}"
                logger.error(f"System error: {reason}. Falling back...")
                fallback_reasons.append(reason)
                continue
            
            except Exception as e:
                # Unknown error: Log and continue
                reason = f"{model_name}: Unknown error - {str(e)}"
                logger.error(f"Unexpected error: {reason}. Falling back...", exc_info=True)
                fallback_reasons.append(reason)
                continue
        
        logger.error(f"All model attempts failed. Total attempts: {len(fallback_reasons)}")
        return {
            "error": "All attempts failed.",
            "fallback_reasons": fallback_reasons
        }
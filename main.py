from fastapi import FastAPI, HTTPException, status
from fastapi.responses import JSONResponse
from app.models import PromptRequest, LLMResponse, Preference
from app.orchestration import Orchestrator
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="LLM Orchestration API",
    description="Production-grade orchestration layer. Handles routing, fallback, and tracking.",
    version="1.0.0"
)
orchestrator = Orchestrator()

@app.get("/")
async def root():
    # Simple connectivity check
    return {"status": "online", "service": "LLM Orchestrator"}

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

@app.post(
    "/generate",
    response_model=None,
    tags=["Generation"],
    summary="Generate LLM response",
    description="""Generate a response using the best available LLM model based on your preferences.
    
    The orchestrator will:
    1. Identify the intent of your prompt (coding, writing, general, etc.)
    2. Select the best model based on your preference (speed/cost/quality/balanced)
    3. Route to available models (excluding those in cooldown)
    4. Automatically fallback to alternatives if the primary model fails
    5. Track token usage and trigger cooldowns when limits are exceeded
    
    **Supported Models (2026):**
    - OpenAI: GPT-5.2, GPT-5 Mini
    - Google: Gemini 3 Pro Preview, Gemini 3 Flash, Gemini 2.5 Pro, Gemini 2.5 Flash
    - Anthropic: Claude 3.5 Sonnet, Claude 3 Haiku
    """,
    responses={
        200: {
            "description": "Successful response from LLM",
            "content": {
                "application/json": {
                    "example": {
                        "provider": "google",
                        "model": "gemini-3-flash-preview",
                        "intent": "coding",
                        "content": "Here's a Python function that solves your problem...",
                        "usage": 24,
                        "fallback_reasons": None
                    }
                }
            }
        },
        400: {"description": "Invalid request"},
        503: {"description": "All models unavailable or in cooldown"}
    },
    openapi_extra={
        "requestBody": {
            "content": {
                "application/json": {
                    "examples": {
                        "coding_request": {
                            "summary": "Coding request with speed preference",
                            "value": {
                                "user_id": "user123",
                                "text": "Write a Python function to sort a list of dictionaries by a specific key",
                                "preference": "speed"
                            }
                        },
                        "writing_request": {
                            "summary": "Writing request with quality preference",
                            "value": {
                                "user_id": "user456",
                                "text": "Explain quantum computing in simple terms",
                                "preference": "quality"
                            }
                        },
                        "cost_optimized": {
                            "summary": "General request optimized for cost",
                            "value": {
                                "user_id": "user789",
                                "text": "What is the capital of France?",
                                "preference": "cost"
                            }
                        }
                    }
                }
            }
        }
    }
)
async def generate_response(request: PromptRequest):
    """
    Generate an AI response with intelligent routing and automatic fallback.
    
    Args:
        request: PromptRequest containing user_id, text prompt, and optional preference
        
    Returns:
        JSON response with provider, model, content, usage stats, and any fallback reasons
        
    Raises:
        HTTPException: If all models are unavailable
    """
    logger.info(f"Received generation request from user: {request.user_id}, preference: {request.preference}")
    
    try:
        result = await orchestrator.process_request(request.text, request.preference)
        
        # Check if request failed completely
        if "error" in result:
            logger.error(f"Request failed for user {request.user_id}: {result['error']}")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail={
                    "error": result["error"],
                    "fallback_reasons": result.get("fallback_reasons", [])
                }
            )
        
        logger.info(f"Request completed successfully for user {request.user_id} using {result.get('model')}")
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error processing request for user {request.user_id}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
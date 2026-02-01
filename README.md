# LLM Orchestration Layer

## Overview
This project implements a production-grade **LLM orchestration layer** using **FastAPI**.  
It coordinates multiple LLM providers and models with intelligent routing, fallback handling,
token usage tracking, and cooldown control.

The implementation prioritizes **deterministic behavior, clarity, and testability** over
maximum optimization, as required by the assignment.

---

## Key Features

- **Unified LLM Abstraction**
  - Clean adapter interface for LLM providers
  - Normalized responses and error handling
  - Deterministic mock providers for testing failures

- **Deterministic Intent Identification**
  - Rule-based intent classification (no external LLM calls)
  - Fully testable and predictable
  - Used directly by routing logic

- **Intelligent Routing**
  - Selects the best model based on:
    - intent
    - user preference (speed / cost / quality / balanced)
    - model capabilities
    - cooldown and token usage state
  - Routing logic is side-effect free and config-driven

- **Fallback Strategy**
  - Automatic retry with alternative models on failure
  - Different behavior for timeouts vs rate limits vs system errors
  - Prevents infinite retries and oscillation
  - Records fallback reasons for transparency

- **Token Usage Tracking**
  - Tracks token usage per request
  - Aggregates usage per model
  - Uses rolling time windows

- **Cooldown Mechanism**
  - Triggers cooldown when token thresholds are exceeded
  - Models in cooldown are excluded from routing
  - Cooldown automatically expires after a fixed duration

---

## Project Structure

```text
llm_orchestrator/
├── main.py                # FastAPI entry point
├── requirements.txt       # Dependencies
├── README.md
└── app/
    ├── config.py          # Model registry and limits
    ├── models.py          # Pydantic schemas and enums
    ├── orchestration.py   # Routing, fallback, cooldown logic
    └── providers.py       # LLM adapters and mock providers


API Usage--
POST /generate
Endpoint: http://localhost:8000/generate

Request Body--
{
  "user_id": "user123",
  "text": "Write a Python function to reverse a string",
  "preference": "speed"
}

Fields-
user_id (string) – Identifier for the caller (used for logging/tracing)
text (string) – User prompt
preference (optional) – One of:
speed
cost
quality
balanced (default)

Example Response--
{
  "provider": "google",
  "model": "gemini-3-flash-preview",
  "intent": "coding",
  "content": "Here is a Python function that reverses a string...",
  "usage": {
    "total_tokens": 24
  },
  "fallback_reasons": null
}

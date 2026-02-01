# LLM Orchestration Layer

## Objective
This project implements a production-grade LLM orchestration layer using FastAPI. It coordinates multiple LLM providers (OpenAI, Anthropic, Local) with intelligent routing, fallback mechanisms, usage tracking, and cooldown controls.

## Features
* **Unified LLM Abstraction:** A clean adapter interface that normalizes responses from different providers.
* **Deterministic Intent Identification:** Classifies user prompts (e.g., "coding" vs. "writing") without relying on external LLMs.
* **Intelligent Routing:** Selects the best provider based on intent and availability, avoiding models that are currently in cooldown.
* **Fallback Strategy:** Automatically retries with alternative providers if the primary model fails or times out.
* **Token Usage Tracking:** Tracks token consumption per request and aggregates usage per model.
* **Cooldown Mechanism:** Automatically disables models that exceed token thresholds within a specific time window.

## Project Structure
```text
llm_orchestrator/
├── main.py                # API Entry point
├── requirements.txt       # Project dependencies
└── app/
    ├── models.py          # Pydantic data schemas
    ├── orchestration.py   # Core logic (Routing, Fallback, Cooldown)
    └── providers.py       # LLM Adapters and Mocks
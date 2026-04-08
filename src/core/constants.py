"""Required constants across the files"""

from typing import Optional
import os
from dotenv import load_dotenv
load_dotenv()

# =============================================================================
# Application metadata
# =============================================================================
title = 'rl-cas'
version = '1.0'
api_prefix = '/rl-cas'
docs_url = api_prefix + '/swagger'
redocs_url = api_prefix + '/redoc'
open_api_url = api_prefix + 'openapi.json'
port = 8080

# =============================================================================
# API Keys
# =============================================================================
# The hackathon injects API_KEY (LiteLLM proxy key); local dev uses OPENAI_API_KEY.
# Accept either, preferring the hackathon-injected one so the proxy registers usage.
openai_api_key = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")

# Optional: override to any OpenAI-compatible base URL (e.g. Azure, vLLM,
# Hugging Face Inference, hackathon LiteLLM proxy). When unset the standard
# OpenAI endpoint is used.
openai_base_url = os.getenv("API_BASE_URL", None)

# =============================================================================
# Mock business backend (consumed by business tools)
# =============================================================================
mock_api_base_url = os.getenv("mock_api_base_url", "http://localhost:8000")
mock_api_prefix = "/rl-cas"  # matches mock/core/constants.py:mock_prefix
mock_http_timeout_seconds = 5.0
mock_http_max_retries = 3
mock_http_pool_connections = 20
mock_http_pool_maxsize = 20

# =============================================================================
# RL Environment — action space
# =============================================================================
env_max_steps = 15
env_action_dim = 13

# Discrete action registry: id -> (type, name)
# type ∈ {"tool", "terminal", "meta"}
#
# Action 12 (consult_llm) is available for external agents that wish to
# delegate a decision to the in-env oracle. The LLM-primary agent avoids it
# since the LLM IS the agent — selecting it would be the LLM asking itself.
action_registry = {
    0: ("tool", "invoke_order_service"),
    1: ("tool", "invoke_refund_service"),
    2: ("tool", "invoke_customer_service"),
    3: ("tool", "invoke_auth_service"),
    4: ("tool", "invoke_logistics_service"),
    5: ("tool", "invoke_inventory_service"),
    6: ("tool", "invoke_knowledge_base"),
    7: ("terminal", "resolve_query"),
    8: ("terminal", "request_customer_information"),
    9: ("terminal", "route_to_billing_department"),
    10: ("terminal", "route_to_technical_support"),
    11: ("terminal", "escalate_to_human_agent"),
    12: ("meta", "consult_llm"),
}

# Tool name -> observation vector index (0..6)
tool_name_to_index = {
    "invoke_order_service": 0,
    "invoke_refund_service": 1,
    "invoke_customer_service": 2,
    "invoke_auth_service": 3,
    "invoke_logistics_service": 4,
    "invoke_inventory_service": 5,
    "invoke_knowledge_base": 6,
}

# Category → allowed tool sets for irrelevant-tool penalty.
# "safe" tools (customer_service, knowledge_base) are always allowed (read-only).
# "complex" allows everything.
_ALWAYS_SAFE_TOOLS = {"invoke_customer_service", "invoke_knowledge_base"}
category_allowed_tools = {
    "order_status": _ALWAYS_SAFE_TOOLS | {"invoke_order_service", "invoke_logistics_service"},
    "refund":       _ALWAYS_SAFE_TOOLS | {"invoke_order_service", "invoke_refund_service"},
    "account":      _ALWAYS_SAFE_TOOLS | {"invoke_auth_service"},
    "auth":         _ALWAYS_SAFE_TOOLS | {"invoke_auth_service"},
    "shipping":     _ALWAYS_SAFE_TOOLS | {"invoke_logistics_service"},
    "inventory":    _ALWAYS_SAFE_TOOLS | {"invoke_inventory_service"},
    "policy":       _ALWAYS_SAFE_TOOLS,
    "complex":      set(tool_name_to_index.keys()),  # all tools allowed
}

# Customer tier one-hot encoding
customer_tier_encoding = {
    "bronze": [1.0, 0.0, 0.0],
    "silver": [0.0, 1.0, 0.0],
    "gold":   [0.0, 0.0, 1.0],
}

# =============================================================================
# Reward calculator weights
# =============================================================================
reward_resolution_success = 10.0
reward_resolution_failure = -5.0
reward_efficiency_weight = 2.0
reward_redundant_tool_penalty = -1.0
reward_sentiment_positive = 3.0
reward_sentiment_negative = -2.0
reward_correct_escalation = 5.0
reward_wrong_escalation = -8.0
reward_speed_bonus = 1.0
reward_speed_threshold = 3
reward_step_penalty = -0.1
reward_oracle_consult_cost = -0.6
reward_irrelevant_tool_penalty = -2.0
reward_tool_failure_penalty = -0.5
reward_correct_info_request = 1.5
reward_unnecessary_info_request = -2.0
reward_missing_id_tool_call = -1.5

# =============================================================================
# Task scoring bounds — ensure scores are strictly in (0, 1)
# =============================================================================
# Hackathon requires task scores to be strictly between 0 and 1 (exclusive).
# Use these epsilon values to clamp scores away from exact 0.0 and 1.0.
task_score_epsilon_min = 0.01  # Minimum score (>0.0)
task_score_epsilon_max = 0.99  # Maximum score (<1.0)

# =============================================================================
# Data layer — query & knowledge base
# =============================================================================
data_queries_dir = "data/queries"
data_training_queries_file = "data/queries/training_queries.json"
data_evaluation_queries_file = "data/queries/evaluation_queries.json"

num_training_queries = 1000
num_evaluation_queries = 100
query_intent_types = [
    "order_status", "refund", "account", "auth",
    "shipping", "inventory", "policy", "complex",
]

# =============================================================================
# LLM — OpenAI decision engine
# =============================================================================
llm_model = os.getenv("MODEL_NAME")
llm_temperature = 0.3
llm_max_output_tokens = 1024

API_KEY: Optional[str] = os.getenv("HF_TOKEN") or os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")
API_BASE_URL: str = os.getenv("API_BASE_URL")
MODEL_NAME: str = os.getenv("MODEL_NAME")
EPISODES_PER_TASK: int = int(os.getenv("EPISODES_PER_TASK", "5"))
BENCHMARK: str = "rl-cas"


# =============================================================================
# Artifact paths
# =============================================================================
logs_dir = "logs"

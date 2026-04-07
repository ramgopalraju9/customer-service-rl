"""Required constants across the files"""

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
# RL Environment — action / observation space
# =============================================================================
env_max_steps = 15
# Observation layout (13 sub-vectors, summing to env_observation_dim = 307):
#   query_embedding(256) + tools_invoked(7) + tool_result_status(7)
#   + step_number(1) + urgency(1) + customer_tier(3) + tool_result_count(1)
#   + resolution_confidence(1) + context_features(4) + category_encoding(8)
#   + oracle_advice(12) + last_tool_failed(1) + ids_present(5) = 307
# The oracle_advice sub-vector is a one-hot over actions 0–11 populated the
# step AFTER the policy selects action 12 (consult_llm); zero otherwise.
# ids_present flags tell the agent whether structured IDs (ORD-, TRK-, etc.)
# were found in the customer query, enabling it to decide when to request info.
env_observation_dim = 307
env_action_dim = 13

# Observation sub-vector sizes (must sum to env_observation_dim)
obs_query_embedding_dim = 256  # OpenAI text-embedding-3-small (dimensions=256)
obs_tools_invoked_dim = 7
obs_tool_result_status_dim = 7  # per-tool: -1.0 fail, 0.0 uncalled, 1.0 success
obs_step_number_dim = 1
obs_urgency_dim = 1
obs_customer_tier_dim = 3
obs_tool_result_count_dim = 1
obs_resolution_confidence_dim = 1
obs_context_features_dim = 4
obs_category_encoding_dim = 8  # one-hot over 8 query intent types
obs_oracle_advice_dim = 12  # one-hot over non-meta actions 0–11
obs_last_tool_failed_dim = 1  # 1.0 if last tool call returned success=false
obs_ids_present_dim = 5  # binary flags: order_id, tracking_id, customer_id, product_id, email

# Discrete action registry: id -> (type, name)
# type ∈ {"tool", "terminal", "meta"}
#
# Action 12 (consult_llm) is the policy-primary hackathon architecture's
# meta-action: the policy delegates the next decision to an in-env LLM oracle
# (see src/service/environment/llm_oracle.py). The oracle's suggested action
# is surfaced as a one-hot feature in the NEXT observation, so the policy
# still decides whether to follow the advice. Consulting charges a reward
# penalty (reward_oracle_consult_cost) so the policy learns when delegation
# is worth it.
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
# Cost applied whenever the policy picks action 12 (consult_llm). Tuned so
# the oracle is strictly unprofitable on easy queries (where a direct tool
# call nets more) but net-positive on ambiguous queries (where an uninformed
# terminal incurs a larger failure penalty). Swept during training; see the
# plan's verification §4.
reward_oracle_consult_cost = -0.6
# Penalty for calling a tool that doesn't match the query's intent category.
# Tuned to outweigh the step penalty (-0.1) and make irrelevant calls costly
# without overwhelming the resolution reward (+10).
reward_irrelevant_tool_penalty = -2.0
# Penalty when a tool call returns success=false (missing ID, wrong context).
reward_tool_failure_penalty = -0.5
# Reward for correctly requesting missing info when required IDs are absent.
reward_correct_info_request = 1.5
# Penalty for requesting info when the customer already provided the required ID.
reward_unnecessary_info_request = -2.0
# Penalty for calling an ID-requiring tool when the required ID is absent.
reward_missing_id_tool_call = -1.5

# =============================================================================
# Data layer — query & knowledge base
# =============================================================================
data_queries_dir = "data/queries"
data_training_queries_file = "data/queries/training_queries.json"
data_evaluation_queries_file = "data/queries/evaluation_queries.json"
data_kb_articles_dir = "data/knowledge_base/articles"
data_kb_index_file = "data/knowledge_base/index.pkl"

num_training_queries = 1000
num_evaluation_queries = 100
num_kb_articles = 90
query_intent_types = [
    "order_status", "refund", "account", "auth",
    "shipping", "inventory", "policy", "complex",
]

# =============================================================================
# LLM — OpenAI decision engine
# =============================================================================
llm_provider = "openai"
llm_model = os.getenv("MODEL_NAME", "gpt-4o-mini")
openai_embedding_model = "text-embedding-3-small"
embedding_cache_file = "data/embeddings_cache.json"
llm_temperature = 0.3
llm_max_output_tokens = 1024

# =============================================================================
# Orchestration (LangGraph business process)
# =============================================================================
orch_max_tool_invocations = 10
orch_enable_streaming = True

# =============================================================================
# SAC training hyperparameters
# =============================================================================
sac_learning_rate = 3.0e-4
sac_gamma = 0.99
sac_tau = 0.005
sac_alpha = 0.2
sac_auto_tune_alpha = True
sac_batch_size = 256
sac_buffer_capacity = 100_000

sac_hidden_dims = [256, 256]
sac_log_std_min = -20.0
sac_log_std_max = 2.0

training_total_episodes = 5000
training_update_frequency = 1
training_eval_frequency = 100
training_checkpoint_frequency = 500
training_device = os.getenv("training_device", "cuda")

evaluation_num_episodes = 10
evaluation_deterministic = True

# =============================================================================
# Artifact paths
# =============================================================================
checkpoints_dir = "checkpoints"
logs_dir = "logs"
metrics_dir = "metrics"
training_metrics_file = "metrics/training_metrics.json"

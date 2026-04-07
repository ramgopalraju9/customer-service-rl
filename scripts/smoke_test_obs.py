#!/usr/bin/env python3
"""Quick smoke test: build observation, check shape, verify ids_present."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.constants import env_observation_dim
from src.schemas.query import QueryData
from src.service.data.query_repository import QueryRepository
from src.service.environment.episode_manager import EpisodeManager
from src.service.environment.observation_builder import ObservationBuilder
from src.service.environment.state_manager import StateManager

repo = QueryRepository()
em = EpisodeManager(query_repository=repo)
ob = ObservationBuilder(episode_manager=em)

# Test 1: query WITH order ID
q1 = QueryData(
    query_text="Where is my order ORD-12345?",
    category="order_status",
    customer_tier="gold",
    urgency_score=0.8,
    required_tools=["invoke_order_service", "invoke_logistics_service"],
)
sm1 = StateManager(query_data=q1, max_steps=15)
obs1 = ob.build(sm1)
vec1 = obs1.to_numpy()
print(f"Test 1 - query WITH ORD-id:")
print(f"  obs shape: {vec1.shape} (expected: ({env_observation_dim},))")
print(f"  ids_present: {obs1.ids_present}")
assert vec1.shape == (env_observation_dim,), f"Shape mismatch: {vec1.shape}"
assert obs1.ids_present[0] == 1.0, "order_id should be 1.0"
print(f"  PASS\n")

# Test 2: query WITHOUT order ID
q2 = QueryData(
    query_text="Where is my order? I placed it last week.",
    category="order_status",
    customer_tier="bronze",
    urgency_score=0.5,
    required_tools=["invoke_order_service", "invoke_logistics_service"],
)
sm2 = StateManager(query_data=q2, max_steps=15)
obs2 = ob.build(sm2)
vec2 = obs2.to_numpy()
print(f"Test 2 - query WITHOUT ORD-id:")
print(f"  obs shape: {vec2.shape}")
print(f"  ids_present: {obs2.ids_present}")
assert obs2.ids_present[0] == 0.0, "order_id should be 0.0"
print(f"  PASS\n")

# Test 3: query with tracking ID and email
q3 = QueryData(
    query_text="Track shipment TRK-999888 for john@example.com",
    category="shipping",
    customer_tier="silver",
    urgency_score=0.6,
    required_tools=["invoke_logistics_service"],
)
sm3 = StateManager(query_data=q3, max_steps=15)
obs3 = ob.build(sm3)
print(f"Test 3 - query with TRK-id and email:")
print(f"  ids_present: {obs3.ids_present}")
assert obs3.ids_present[1] == 1.0, "tracking_id should be 1.0"
assert obs3.ids_present[4] == 1.0, "email should be 1.0"
print(f"  PASS\n")

print("All smoke tests PASSED!")


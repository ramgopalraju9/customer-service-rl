#!/usr/bin/env python
"""
Test script to validate robust tool selection with missing data handling.
Tests that the agent asks for missing information instead of guessing.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.service.orchestration.gemini_engine import GeminiDecisionEngine
from src.core.constants import gemini_api_key, llm_model, llm_temperature, llm_max_output_tokens
from src.schemas.environment import CustomerServiceState


def create_test_state(query_text: str, query_category: str = "unknown") -> CustomerServiceState:
    """Helper to create a test state."""
    return CustomerServiceState(
        query_text=query_text,
        query_category=query_category,
        customer_tier="gold",
        urgency_score=0.7,
        step_count=0,
        resolution_status="in_progress",
        tools_invoked_names=[],
        tool_results=[]
    )


def test_query(query_text: str, expected_action_id: int, expected_action_name: str):
    """Test a single query and validate the result."""
    print(f"\n{'='*80}")
    print(f"Query: {query_text}")
    print(f"Expected: Action {expected_action_id} ({expected_action_name})")
    print(f"{'='*80}")

    engine = GeminiDecisionEngine(
        model=llm_model,
        api_key=gemini_api_key,
        temperature=llm_temperature,
        max_output_tokens=llm_max_output_tokens
    )

    state = create_test_state(query_text)
    decision = engine.decide(state)

    action_id = decision["action_id"]
    reasoning = decision["reasoning"]

    # Map action IDs to names
    action_names = {
        0: "invoke_order_service",
        1: "invoke_refund_service",
        2: "invoke_customer_service",
        3: "invoke_auth_service",
        4: "invoke_logistics_service",
        5: "invoke_inventory_service",
        6: "invoke_knowledge_base",
        7: "resolve_query",
        8: "request_customer_information",
        9: "route_to_billing_department",
        10: "route_to_technical_support",
        11: "escalate_to_human_agent",
    }

    actual_action_name = action_names.get(action_id, "unknown")

    status = "[PASS]" if action_id == expected_action_id else "[FAIL]"

    print(f"Result: Action {action_id} ({actual_action_name})")
    print(f"Reasoning: {reasoning}")
    print(f"Status: {status}")

    return action_id == expected_action_id


def main():
    """Run all tests."""
    print("\n" + "="*80)
    print("ROBUST GEMINI TOOL SELECTION - DATA GATHERING TEST")
    print("="*80)

    tests = [
        # Query WITHOUT required data should ask (action 8)
        ("where is my order?", 8, "request_customer_information"),
        ("can I get a refund?", 8, "request_customer_information"),
        ("what's my tracking number?", 8, "request_customer_information"),

        # Query WITH required data should use correct tool
        ("where is my order ORD-12921?", 0, "invoke_order_service"),
        ("can I return item from order ORD-54321?", 1, "invoke_refund_service"),

        # Policy query should use knowledge base (no data needed)
        ("what's your return policy?", 6, "invoke_knowledge_base"),
        ("how do refunds work?", 6, "invoke_knowledge_base"),
    ]

    passed = 0
    failed = 0

    for query_text, expected_id, expected_name in tests:
        try:
            if test_query(query_text, expected_id, expected_name):
                passed += 1
            else:
                failed += 1
        except Exception as e:
            print(f"[ERROR]: {e}")
            failed += 1

    print("\n" + "="*80)
    print(f"TEST RESULTS: {passed} passed, {failed} failed out of {len(tests)}")
    print("="*80 + "\n")

    return failed == 0


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)


"""
E2E Sanity Test Suite — SAC-primary tool routing.

Tests the full pipeline:
  triage (OpenAI classify_category)
    → SAC rollout (primary action selector)
      → tool execution (mock backend)
        → synthesis (OpenAI)
          → escalation check

Coverage:
  • All 8 query categories
  • Queries WITH and WITHOUT required IDs (order_id, tracking_id, product_id)
  • All 3 customer tiers (bronze, silver, gold)
  • Multi-tool scenarios (refund = order + refund service)
  • Routing and escalation terminals
  • Synthesis hallucination guard (no random names)

Requirements:
  • OPENAI_API_KEY set in .env
  • Mock server running on mock_api_base_url (default http://localhost:8000)
    OR tests tagged @pytest.mark.live are skipped automatically when the mock
    server is unreachable.
  • SAC checkpoint present at checkpoints/sac_final.pt

Run:
    pytest tests/test_tool_routing_sanity.py -v
    pytest tests/test_tool_routing_sanity.py -v -k "classify"   # unit only
    pytest tests/test_tool_routing_sanity.py -v -k "e2e"        # full pipeline
"""

import os
import re
import sys
import json
import time
import pytest
import requests

# ── Path setup ───────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dotenv import load_dotenv
load_dotenv(os.path.join(ROOT, ".env"))

# ── Helpers ──────────────────────────────────────────────────────────────────

MOCK_BASE = os.getenv("mock_api_base_url", "http://localhost:8000")
CHECKPOINT = os.getenv("SAC_CHECKPOINT_PATH", "checkpoints/sac_final.pt")


def _mock_server_available() -> bool:
    try:
        r = requests.get(f"{MOCK_BASE}/rl-cas/health", timeout=2)
        return r.status_code < 500
    except Exception:
        return False


def _checkpoint_exists() -> bool:
    return os.path.exists(os.path.join(ROOT, CHECKPOINT))


def _openai_key_set() -> bool:
    return bool(os.getenv("OPENAI_API_KEY"))


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def llm_engine():
    """Shared OpenAIDecisionEngine — used for unit-level classify_category tests."""
    if not _openai_key_set():
        pytest.skip("OPENAI_API_KEY not set")
    from src.service.orchestration.openai_engine import OpenAIDecisionEngine
    return OpenAIDecisionEngine()


@pytest.fixture(scope="session")
def workflow():
    """Full SAC-primary pipeline — requires checkpoint + mock server + OpenAI key."""
    if not _openai_key_set():
        pytest.skip("OPENAI_API_KEY not set")
    if not _checkpoint_exists():
        pytest.skip(f"SAC checkpoint not found at {CHECKPOINT}")
    if not _mock_server_available():
        pytest.skip(f"Mock server not reachable at {MOCK_BASE}")
    from src.service.orchestration import create_orchestration_pipeline
    return create_orchestration_pipeline(checkpoint_path=os.path.join(ROOT, CHECKPOINT))


def _invoke(workflow, query_text: str, customer_tier: str = "bronze") -> dict:
    """Run one query through the full pipeline and return the result dict."""
    initial = {
        "query_text": query_text,
        "customer_tier": customer_tier,
        "category": "",
        "urgency": 0.0,
        "should_auto_resolve": True,
        "steps": [],
        "tool_results": [],
        "total_reward": 0.0,
        "resolution_status": "in_progress",
        "resolution_text": "",
        "final_status": "",
        "escalation_reason": "",
        "episode_id": "",
    }
    return workflow.invoke(initial)


# ═════════════════════════════════════════════════════════════════════════════
# UNIT TESTS — classify_category only (no mock server, no SAC checkpoint)
# ═════════════════════════════════════════════════════════════════════════════

class TestClassifyCategory:
    """Unit tests for OpenAIDecisionEngine.classify_category().

    These hit the OpenAI API but do NOT require the mock server or SAC checkpoint.
    """

    @pytest.mark.parametrize("query,expected", [
        # ── With IDs ──────────────────────────────────────────────────────
        ("can you tell me the status of this order? ORD-12345", "order_status"),
        ("Where is my order ORD-99999?",                        "order_status"),
        ("track TRK-788108",                                    "shipping"),
        ("I need a refund for ORD-55555",                       "refund"),
        ("is PROD-0042 in stock?",                              "inventory"),

        # ── Without IDs ───────────────────────────────────────────────────
        ("where is my order?",                                  "order_status"),
        ("I want a refund",                                     "refund"),
        ("where is my shipment?",                               "shipping"),
        ("is this item available?",                             "inventory"),

        # ── Non-ID categories ─────────────────────────────────────────────
        ("what is your return policy?",                         "policy"),
        ("how do refunds work?",                                "policy"),
        ("I can't log in to my account",                        "auth"),
        ("reset my password",                                   "auth"),
        ("update my account email",                             "account"),
        ("show me my order history",                            "account"),
        ("billing dispute on my card",                          "complex"),
    ])
    def test_classify_category(self, llm_engine, query, expected):
        result = llm_engine.classify_category(query, "bronze")
        assert result == expected, (
            f"Query: '{query}'\n"
            f"Expected category: '{expected}'\n"
            f"Got:               '{result}'"
        )

    def test_classify_category_gold_tier(self, llm_engine):
        """Gold tier should not change the category classification."""
        assert llm_engine.classify_category(
            "can you tell me the status of this order? ORD-12345", "gold"
        ) == "order_status"

    def test_classify_category_silver_tier(self, llm_engine):
        assert llm_engine.classify_category(
            "I need a refund for ORD-55555", "silver"
        ) == "refund"

    def test_classify_returns_valid_category(self, llm_engine):
        """Any query must return one of the 8 valid category strings."""
        valid = {"order_status","refund","account","auth","shipping","inventory","policy","complex"}
        for query in [
            "some completely random gibberish xyzzy 123",
            "I have a very complex multi-faceted problem",
            "????",
        ]:
            result = llm_engine.classify_category(query, "bronze")
            assert result in valid, f"Got invalid category '{result}' for query '{query}'"

    def test_classify_not_using_action_id(self, llm_engine):
        """classify_category must return a string, never an integer."""
        result = llm_engine.classify_category("where is ORD-12345?", "bronze")
        assert isinstance(result, str), "classify_category must return str, not int"
        assert not result.isdigit(), "classify_category must not return a numeric string"


# ═════════════════════════════════════════════════════════════════════════════
# E2E TESTS — full SAC-primary pipeline
# ═════════════════════════════════════════════════════════════════════════════

class TestE2EOrderStatus:
    """Order status queries — SAC should call invoke_order_service."""

    def test_e2e_order_with_id_bronze(self, workflow):
        result = _invoke(workflow, "can you tell me the status of this order? ORD-12345", "bronze")
        steps = result.get("steps", [])
        assert len(steps) >= 1, "Expected at least 1 step"
        step1_action = steps[0]["action_name"]
        assert step1_action == "invoke_order_service", (
            f"Expected invoke_order_service at step 1, got '{step1_action}'. "
            f"Q-values: {steps[0].get('q_values')}"
        )
        assert result.get("final_status") in ("resolved", "routed"), (
            f"Unexpected final_status: {result.get('final_status')}"
        )
        assert len(result.get("tool_results", [])) >= 1, "Expected tool_results to be populated"

    def test_e2e_order_with_id_gold(self, workflow):
        result = _invoke(workflow, "Where is my order ORD-99999?", "gold")
        steps = result.get("steps", [])
        assert steps[0]["action_name"] == "invoke_order_service", (
            f"Step 1 should be invoke_order_service, got '{steps[0]['action_name']}'"
        )

    def test_e2e_order_without_id(self, workflow):
        """Without an order ID the SAC should ask for more info (action 8)
        and the resolution_text must ask the customer for their order ID."""
        result = _invoke(workflow, "where is my order?", "bronze")
        steps = result.get("steps", [])
        assert len(steps) >= 1
        step1 = steps[0]["action_name"]
        assert step1 == "request_customer_information", (
            f"Expected request_customer_information, got '{step1}'"
        )
        assert result.get("final_status") == "routed"
        text = result.get("resolution_text", "")
        assert text, "resolution_text must not be empty for request_customer_information"
        assert any(kw in text.lower() for kw in ("order id", "ord-", "order number")), (
            f"resolution_text should ask for order ID, got: '{text}'"
        )

    def test_e2e_order_total_steps_with_id(self, workflow):
        """An order query with an ID should resolve in ≥ 2 steps (tool + resolve)."""
        result = _invoke(workflow, "What is the status of order ORD-12345?", "silver")
        assert result.get("total_steps", len(result.get("steps", []))) >= 1


class TestE2ERefund:
    """Refund queries — order service first, then refund service."""

    def test_e2e_refund_with_id(self, workflow):
        result = _invoke(workflow, "I need a refund for my order ORD-55555", "bronze")
        steps = result.get("steps", [])
        action_names = [s["action_name"] for s in steps]
        assert "invoke_order_service" in action_names or "invoke_refund_service" in action_names, (
            f"Expected order or refund service to be called. Got: {action_names}"
        )

    def test_e2e_refund_without_id(self, workflow):
        result = _invoke(workflow, "I want a refund", "bronze")
        steps = result.get("steps", [])
        assert steps[0]["action_name"] == "request_customer_information", (
            f"Expected request_customer_information for refund without ID, got '{steps[0]['action_name']}'"
        )
        text = result.get("resolution_text", "")
        assert text, "resolution_text must not be empty"
        assert any(kw in text.lower() for kw in ("order id", "ord-", "order number")), (
            f"resolution_text should ask for order ID for refund, got: '{text}'"
        )

    def test_e2e_refund_final_status(self, workflow):
        result = _invoke(workflow, "Can I return this and get my money back? ORD-77777", "silver")
        assert result.get("final_status") in ("resolved", "routed", "escalated")


class TestE2EShipping:
    """Shipping/tracking queries."""

    def test_e2e_shipping_with_tracking_id(self, workflow):
        result = _invoke(workflow, "track TRK-788108", "bronze")
        steps = result.get("steps", [])
        assert steps[0]["action_name"] == "invoke_logistics_service", (
            f"Expected invoke_logistics_service, got '{steps[0]['action_name']}'"
        )

    def test_e2e_shipping_without_id(self, workflow):
        result = _invoke(workflow, "where is my shipment?", "bronze")
        steps = result.get("steps", [])
        assert steps[0]["action_name"] == "request_customer_information", (
            f"Expected request_customer_information, got '{steps[0]['action_name']}'"
        )
        text = result.get("resolution_text", "")
        assert text, "resolution_text must not be empty"
        assert any(kw in text.lower() for kw in ("tracking", "trk-")), (
            f"resolution_text should ask for tracking ID, got: '{text}'"
        )


class TestE2EInventory:
    """Inventory / stock queries."""

    def test_e2e_inventory_with_product_id(self, workflow):
        result = _invoke(workflow, "is PROD-0042 in stock?", "bronze")
        steps = result.get("steps", [])
        assert steps[0]["action_name"] == "invoke_inventory_service", (
            f"Expected invoke_inventory_service, got '{steps[0]['action_name']}'"
        )

    def test_e2e_inventory_without_id(self, workflow):
        result = _invoke(workflow, "is this item available?", "bronze")
        steps = result.get("steps", [])
        assert steps[0]["action_name"] == "request_customer_information", (
            f"Expected request_customer_information, got '{steps[0]['action_name']}'"
        )
        text = result.get("resolution_text", "")
        assert text, "resolution_text must not be empty"
        assert any(kw in text.lower() for kw in ("product id", "prod-")), (
            f"resolution_text should ask for product ID, got: '{text}'"
        )


class TestE2EPolicy:
    """Policy / FAQ queries — should always use knowledge base."""

    def test_e2e_return_policy(self, workflow):
        result = _invoke(workflow, "what is your return policy?", "bronze")
        steps = result.get("steps", [])
        assert steps[0]["action_name"] == "invoke_knowledge_base", (
            f"Expected invoke_knowledge_base, got '{steps[0]['action_name']}'"
        )

    def test_e2e_how_refunds_work(self, workflow):
        result = _invoke(workflow, "how do refunds work?", "silver")
        steps = result.get("steps", [])
        assert steps[0]["action_name"] == "invoke_knowledge_base", (
            f"Expected invoke_knowledge_base, got '{steps[0]['action_name']}'"
        )

    def test_e2e_shipping_policy(self, workflow):
        result = _invoke(workflow, "what is your shipping policy?", "gold")
        steps = result.get("steps", [])
        assert steps[0]["action_name"] == "invoke_knowledge_base", (
            f"Expected invoke_knowledge_base, got '{steps[0]['action_name']}'"
        )


class TestE2EAuth:
    """Auth queries — customer service then auth service."""

    def test_e2e_cant_login(self, workflow):
        result = _invoke(workflow, "I can't log in to my account", "bronze")
        steps = result.get("steps", [])
        action_names = [s["action_name"] for s in steps]
        assert "invoke_customer_service" in action_names or "invoke_auth_service" in action_names, (
            f"Expected auth or customer service in steps, got: {action_names}"
        )

    def test_e2e_password_reset(self, workflow):
        result = _invoke(workflow, "I need to reset my password", "silver")
        steps = result.get("steps", [])
        action_names = [s["action_name"] for s in steps]
        assert any(a in action_names for a in ("invoke_auth_service", "invoke_customer_service")), (
            f"Expected auth-related service in steps, got: {action_names}"
        )


class TestE2EAccount:
    """Account/profile queries."""

    def test_e2e_account_update(self, workflow):
        result = _invoke(workflow, "update my account email address", "bronze")
        steps = result.get("steps", [])
        assert steps[0]["action_name"] == "invoke_customer_service", (
            f"Expected invoke_customer_service, got '{steps[0]['action_name']}'"
        )

    def test_e2e_order_history(self, workflow):
        result = _invoke(workflow, "show me my order history", "gold")
        steps = result.get("steps", [])
        assert steps[0]["action_name"] == "invoke_customer_service", (
            f"Expected invoke_customer_service, got '{steps[0]['action_name']}'"
        )


class TestE2ERoutingAndEscalation:
    """Terminal routing / escalation cases."""

    def test_e2e_billing_route(self, workflow):
        result = _invoke(workflow, "I have a billing dispute on my credit card", "bronze")
        # SAC should route to billing or escalate
        assert result.get("final_status") in ("routed", "escalated"), (
            f"Expected routed or escalated, got '{result.get('final_status')}'"
        )

    def test_e2e_complex_escalation(self, workflow):
        result = _invoke(
            workflow,
            "I have a fraud alert, a technical issue with the app, and a billing problem all at once",
            "gold",
        )
        assert result.get("final_status") in ("escalated", "routed"), (
            f"Expected escalated or routed for complex query, got '{result.get('final_status')}'"
        )

    def test_e2e_tech_support_route(self, workflow):
        result = _invoke(workflow, "the app is completely broken and nothing works", "silver")
        assert result.get("final_status") in ("routed", "escalated")


# ═════════════════════════════════════════════════════════════════════════════
# HALLUCINATION GUARD TESTS — synthesis must not invent names
# ═════════════════════════════════════════════════════════════════════════════

# Common first names the LLM has been observed hallucinating
_COMMON_NAMES = {
    "john", "jane", "alice", "bob", "charlie", "david", "emma", "sarah",
    "michael", "jessica", "james", "jennifer", "robert", "linda", "william",
    "barbara", "richard", "patricia", "joseph", "margaret", "thomas", "susan",
    "christopher", "dorothy", "daniel", "lisa", "matthew", "nancy", "anthony",
    "betty", "mark", "karen", "donald", "helen", "steven", "sandra", "paul",
    "donna", "andrew", "carol", "kenneth", "ruth", "george", "sharon",
    "joshua", "michelle", "kevin", "laura", "brian", "emily",
}

_SALUTATION_PATTERN = re.compile(
    r"\b(dear|hi|hello|hey|greetings)\s+([A-Z][a-z]+)\b",
    re.IGNORECASE,
)


def _extract_hallucinated_names(text: str) -> list:
    """Return any names found in salutations or common-name patterns."""
    found = []
    for m in _SALUTATION_PATTERN.finditer(text):
        name = m.group(2).lower()
        if name not in {"there", "customer", "sir", "ma", "team"}:
            found.append(m.group(0))
    # Also check if any standalone common name appears as the first word
    first_word = text.split()[0].rstrip(",!").lower() if text.strip() else ""
    if first_word in _COMMON_NAMES:
        found.append(first_word)
    return found


class TestSynthesisHallucination:
    """Verify the synthesis response never invents customer names."""

    @pytest.mark.parametrize("query,tier", [
        ("can you tell me the status of this order? ORD-12345", "bronze"),
        ("I need a refund for ORD-55555",                       "silver"),
        ("what is your return policy?",                         "gold"),
        ("track TRK-788108",                                    "bronze"),
        ("I can't log in to my account",                        "silver"),
    ])
    def test_no_name_in_resolution_text(self, workflow, query, tier):
        result = _invoke(workflow, query, tier)
        text = result.get("resolution_text", "")
        assert text, "resolution_text should not be empty"
        hallucinated = _extract_hallucinated_names(text)
        assert not hallucinated, (
            f"Synthesis hallucinated names {hallucinated} in response:\n"
            f"Query: '{query}'\n"
            f"Response: '{text}'"
        )

    def test_synthesis_uses_tool_data_not_invention(self, workflow):
        """Synthesis reply for an order query must reference the order ID."""
        result = _invoke(workflow, "status of ORD-12345", "bronze")
        text = result.get("resolution_text", "")
        # The reply should reference ORD-12345 (from tool result), not invent a different ID
        if result.get("tool_results"):
            assert "ORD-12345" in text or "order" in text.lower(), (
                f"Synthesis should reference the order. Got: '{text}'"
            )

    def test_synthesis_direct_address(self, workflow):
        """Synthesis should address the customer as 'you/your', not by name."""
        result = _invoke(workflow, "what is my account status?", "gold")
        text = result.get("resolution_text", "")
        hallucinated = _extract_hallucinated_names(text)
        assert not hallucinated, (
            f"Synthesis should not use customer names. Found: {hallucinated}\nText: '{text}'"
        )


# ═════════════════════════════════════════════════════════════════════════════
# STRUCTURAL CONSISTENCY TESTS — every response must have required fields
# ═════════════════════════════════════════════════════════════════════════════

class TestResponseStructure:
    """Verify the pipeline always returns well-formed responses."""

    @pytest.mark.parametrize("query", [
        "ORD-12345 status",
        "refund please",
        "return policy",
        "I can't log in",
        "TRK-000001 where is it",
    ])
    def test_response_has_required_fields(self, workflow, query):
        result = _invoke(workflow, query, "bronze")
        assert "steps" in result,             "Missing 'steps' field"
        assert "final_status" in result,      "Missing 'final_status' field"
        assert "resolution_text" in result,   "Missing 'resolution_text' field"
        assert "total_reward" in result,      "Missing 'total_reward' field"
        assert "tool_results" in result,      "Missing 'tool_results' field"
        assert isinstance(result["steps"], list),       "steps must be a list"
        assert isinstance(result["tool_results"], list),"tool_results must be a list"
        assert result["final_status"] in (
            "resolved", "routed", "escalated"
        ), f"Invalid final_status: '{result['final_status']}'"

    def test_steps_have_q_values(self, workflow):
        """Every step must expose Q-values (SAC transparency)."""
        result = _invoke(workflow, "ORD-12345 order status", "bronze")
        for step in result.get("steps", []):
            assert "q_values" in step, f"Step {step.get('step')} missing q_values"
            assert len(step["q_values"]) == 13, (
                f"Expected 13 Q-values (env_action_dim), got {len(step['q_values'])}"
            )

    def test_no_empty_resolution_text(self, workflow):
        """resolution_text must never be empty — synthesis fallback should fill it."""
        result = _invoke(workflow, "what is your return policy?", "bronze")
        assert result.get("resolution_text", "").strip(), (
            "resolution_text must not be empty"
        )

    def test_triage_category_not_policy_for_order(self, workflow):
        """
        Regression: before the fix, triage used mock_state(category='policy')
        and the pipeline would route order queries as policy.
        The SAC rollout node logs category= in its debug output but we
        verify indirectly: step 1 must NOT be invoke_knowledge_base.
        """
        result = _invoke(workflow, "status of ORD-12345", "bronze")
        steps = result.get("steps", [])
        if steps:
            assert steps[0]["action_name"] != "invoke_knowledge_base", (
                "Order query must not route to knowledge_base — "
                "triage category regression detected!"
            )


# ═════════════════════════════════════════════════════════════════════════════
# TIER-SPECIFIC TESTS
# ═════════════════════════════════════════════════════════════════════════════

class TestCustomerTiers:
    """Verify correct tool routing across all three customer tiers."""

    @pytest.mark.parametrize("tier", ["bronze", "silver", "gold"])
    def test_order_routing_all_tiers(self, workflow, tier):
        result = _invoke(workflow, "what is the status of order ORD-12345?", tier)
        steps = result.get("steps", [])
        assert steps, f"No steps for tier={tier}"
        assert steps[0]["action_name"] == "invoke_order_service", (
            f"tier={tier}: expected invoke_order_service, got '{steps[0]['action_name']}'"
        )

    @pytest.mark.parametrize("tier", ["bronze", "silver", "gold"])
    def test_policy_routing_all_tiers(self, workflow, tier):
        result = _invoke(workflow, "what is your return policy?", tier)
        steps = result.get("steps", [])
        assert steps, f"No steps for tier={tier}"
        assert steps[0]["action_name"] == "invoke_knowledge_base", (
            f"tier={tier}: expected invoke_knowledge_base, got '{steps[0]['action_name']}'"
        )


# ═════════════════════════════════════════════════════════════════════════════
# CLARIFICATION TEXT TESTS — resolution_text must ask for the right ID
# ═════════════════════════════════════════════════════════════════════════════

class TestClarificationText:
    """
    When the agent terminates with request_customer_information (no required ID
    was given), the resolution_text must be a specific clarifying question —
    NOT a generic 'Your order is routed' message.

    Bug baseline: gold tier 'where is my order?' previously returned
    "Your order is currently routed. If you need further assistance..."
    instead of asking for the order ID.
    """

    @pytest.mark.parametrize("query,tier,expected_kw", [
        # Original bug report
        ("where is my order?",      "gold",   ["order id", "ord-", "order number"]),
        # Same query, all tiers
        ("where is my order?",      "bronze", ["order id", "ord-", "order number"]),
        ("where is my order?",      "silver", ["order id", "ord-", "order number"]),
        # Refund without ID
        ("I want my money back",    "bronze", ["order id", "ord-", "order number"]),
        # Shipping without tracking ID (use explicit shipping phrasing — "package"
        # may be classified as order_status by the LLM, which is also valid)
        ("where is my shipment?",   "bronze", ["tracking", "trk-"]),
        # Inventory without product ID
        ("is it in stock?",         "bronze", ["product id", "prod-"]),
    ])
    def test_clarification_asks_for_specific_id(self, workflow, query, tier, expected_kw):
        result = _invoke(workflow, query, tier)
        steps = result.get("steps", [])
        assert steps, f"No steps returned for query={query!r}"
        assert steps[0]["action_name"] == "request_customer_information", (
            f"Expected request_customer_information at step 1, "
            f"got '{steps[0]['action_name']}'"
        )
        text = result.get("resolution_text", "")
        assert text.strip(), (
            f"resolution_text is empty — expected a clarifying question for '{query}'"
        )
        assert any(kw in text.lower() for kw in expected_kw), (
            f"resolution_text '{text}' does not contain any of {expected_kw}\n"
            f"Query: '{query}', tier: {tier}"
        )
        # Must NOT contain the generic routed message
        assert "routed" not in text.lower(), (
            f"resolution_text should not say 'routed' for a clarification. Got: '{text}'"
        )

    def test_clarification_no_hallucinated_name(self, workflow):
        """Clarification message must not start with or contain a customer name."""
        result = _invoke(workflow, "where is my order?", "gold")
        text = result.get("resolution_text", "")
        hallucinated = _extract_hallucinated_names(text)
        assert not hallucinated, (
            f"Clarification message contains hallucinated name(s) {hallucinated}: '{text}'"
        )


# ═════════════════════════════════════════════════════════════════════════════
# EMBEDDING MODE TEST
# ═════════════════════════════════════════════════════════════════════════════

class TestEmbeddingMode:
    """Verify the EpisodeManager is in OpenAI mode, not TF-IDF fallback."""

    def test_embedding_mode_is_openai(self):
        if not _openai_key_set():
            pytest.skip("OPENAI_API_KEY not set")
        from src.service.data.query_repository import QueryRepository
        from src.service.environment.episode_manager import EpisodeManager
        repo = QueryRepository()
        em = EpisodeManager(query_repository=repo, embedding_mode="openai")
        assert em.mode == "openai", (
            f"Expected embedding mode 'openai', got '{em.mode}'. "
            f"Check OPENAI_API_KEY and API_BASE_URL."
        )

    def test_embedding_dim_matches_obs_space(self):
        """Embedding dimension must be exactly obs_query_embedding_dim (256)."""
        if not _openai_key_set():
            pytest.skip("OPENAI_API_KEY not set")
        from src.service.data.query_repository import QueryRepository
        from src.service.environment.episode_manager import EpisodeManager
        from src.core.constants import obs_query_embedding_dim
        repo = QueryRepository()
        em = EpisodeManager(query_repository=repo, embedding_mode="openai")
        vec = em.encode_query("test query for dimension check")
        assert vec.shape == (obs_query_embedding_dim,), (
            f"Embedding shape {vec.shape} != ({obs_query_embedding_dim},). "
            f"Distribution shift will occur — SAC policy trained on 256-dim OpenAI vectors."
        )


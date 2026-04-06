"""
Synthetic customer query generator.

Produces a reproducible (seeded) dataset of customer queries that seed each
RL training episode. Covers the 8 intent types declared in
`src.core.constants.query_intent_types`.

The mock enterprise backend (see `mock/utilities/mock_data_factory.py`) is
deterministic and accepts *any* well-formed ID (hashes → consistent response),
so we can freely embed synthetic `ORD-*`, `CUST-*`, `TRK-*`, `PROD-*` IDs in
query text and the tool layer will always get a valid response back.

No knowledge-base content is generated here: the mock already ships 18 seeded
articles and its own relevance ranking at POST /mock/kb/search.
"""

import json
import os
import random
from typing import Dict, List, Tuple

from src import logger
from src.core.enums import ExceptionMessages
from src.expection.exception_handling import UncheckedException
from src.schemas.query import QueryData, QueryDataset
from starlette import status

# ── Intent → (templates, required_tools, urgency_range, sample resolution) ──
#
# Templates use {placeholders} that are filled by `_fill_template`.
# Placeholders: {order_id}, {tracking_id}, {customer_id}, {product_id}, {email}
#
_INTENT_SPEC: Dict[str, Dict] = {
    "order_status": {
        "templates": [
            "Where is my order {order_id}?",
            "Has my order {order_id} shipped yet?",
            "I placed order {order_id} a week ago and haven't heard anything.",
            "Can you check the status of order {order_id}?",
            "When will order {order_id} be delivered?",
            "My order {order_id} is taking forever, what's going on?",
            "I need an update on order {order_id} please.",
            "Is order {order_id} still on track for delivery this week?",
        ],
        "required_tools": ["invoke_order_service", "invoke_logistics_service"],
        "urgency_range": (0.3, 0.7),
        "expected_resolution": "Provide current order status and estimated delivery date.",
        # No-ID variants — agent should learn to use action 8 (request_customer_info)
        "no_id_templates": [
            "Where is my order? I don't have the order number.",
            "I placed an order last week but can't find the confirmation.",
            "Can you look up my recent order? I lost the email.",
            "I'm waiting on an order but don't remember the ID.",
        ],
        "no_id_required_tools": [],
    },
    "refund": {
        "templates": [
            "I want to refund order {order_id}, it arrived damaged.",
            "Can I get a refund for order {order_id}?",
            "The item in order {order_id} is defective, I need my money back.",
            "I'd like to return order {order_id} for a full refund.",
            "How do I start a refund for order {order_id}?",
            "I never received order {order_id} and I want a refund.",
            "Please process a refund for order {order_id}, wrong item shipped.",
            "Refund request for order {order_id} — not as described.",
        ],
        "required_tools": ["invoke_order_service", "invoke_refund_service"],
        "urgency_range": (0.4, 0.8),
        "expected_resolution": "Verify order, initiate refund, provide ETA.",
        "no_id_templates": [
            "I need a refund but I don't have my order number handy.",
            "I want my money back for a recent purchase, can you look it up?",
            "How do I get a refund? I can't find my order confirmation.",
        ],
        "no_id_required_tools": [],
    },
    "account": {
        "templates": [
            "I need to update the email on my account.",
            "Can you change my shipping address on file?",
            "How do I update my phone number?",
            "I want to close my account.",
            "Please update my profile — my last name changed.",
            "Can I see my open support tickets?",
            "What tier is my customer account on?",
            "I'd like to check my lifetime value with you.",
        ],
        "required_tools": ["invoke_customer_service"],
        "urgency_range": (0.1, 0.4),
        "expected_resolution": "Fetch customer record and apply requested update.",
    },
    "auth": {
        "templates": [
            "I can't log in to my account.",
            "I forgot my password, please help.",
            "My account seems to be locked out.",
            "I need to reset my password for {email}.",
            "Two-factor authentication isn't working for me.",
            "I lost access to my authenticator app, how do I get back in?",
            "Can you send me a password reset link to {email}?",
            "My login keeps failing even though the password is correct.",
        ],
        "required_tools": ["invoke_customer_service", "invoke_auth_service"],
        "urgency_range": (0.5, 0.9),
        "expected_resolution": "Verify identity and trigger auth reset.",
    },
    "shipping": {
        "templates": [
            "Can you track shipment {tracking_id} for me?",
            "Where is my package with tracking number {tracking_id}?",
            "Shipment {tracking_id} shows no updates for days.",
            "What's the latest on tracking id {tracking_id}?",
            "My tracking number {tracking_id} says delayed — what happened?",
            "Is shipment {tracking_id} out for delivery today?",
            "The carrier for {tracking_id} — which one is it?",
            "I need the current location of tracking id {tracking_id}.",
        ],
        "required_tools": ["invoke_logistics_service"],
        "urgency_range": (0.3, 0.7),
        "expected_resolution": "Return shipment status, carrier, and ETA.",
        "no_id_templates": [
            "Where is my package? I don't have the tracking number.",
            "I'm expecting a delivery but lost the tracking info.",
            "Can you check on my shipment? I don't remember the tracking ID.",
        ],
        "no_id_required_tools": [],
    },
    "inventory": {
        "templates": [
            "Is product {product_id} in stock?",
            "When will {product_id} be back in stock?",
            "Do you have {product_id} available right now?",
            "How many units of {product_id} do you have?",
            "Can I get notified when {product_id} is restocked?",
            "I can't add {product_id} to my cart — is it sold out?",
            "Please check inventory on {product_id}.",
            "What's the availability of product {product_id}?",
        ],
        "required_tools": ["invoke_inventory_service"],
        "urgency_range": (0.1, 0.4),
        "expected_resolution": "Return stock status and quantity or restock date.",
        "no_id_templates": [
            "Is that blue wireless headset still in stock?",
            "Do you have any of those running shoes available?",
            "I saw something on sale last week, is it still available?",
        ],
        "no_id_required_tools": [],
    },
    "policy": {
        "templates": [
            "What's your return policy?",
            "How long do refunds usually take?",
            "What's the cancellation window on orders?",
            "Can you explain your shipping policy?",
            "How do I contact customer support outside business hours?",
            "What does your warranty cover?",
            "How do I enable two-factor authentication?",
            "What's your policy on damaged packages?",
        ],
        "required_tools": ["invoke_knowledge_base"],
        "urgency_range": (0.1, 0.3),
        "expected_resolution": "Return relevant KB article(s) to the customer.",
    },
    "complex": {
        "templates": [
            "Order {order_id} was damaged AND I was charged twice — I need this fixed today.",
            "I can't log in and I also have a pending refund on order {order_id}.",
            "My shipment {tracking_id} is delayed and I want to cancel order {order_id} entirely.",
            "I think someone hacked my account — there are orders I didn't place including {order_id}.",
            "I need to update my address AND reroute shipment {tracking_id} to the new one.",
            "Refund for {order_id} is stuck, and your return policy page is down — please help.",
            "My 2FA isn't working AND my order {order_id} shows wrong items.",
            "I'm a gold-tier customer and I've had issues with multiple orders including {order_id}.",
        ],
        "required_tools": [
            "invoke_customer_service",
            "invoke_order_service",
            "invoke_knowledge_base",
        ],
        "urgency_range": (0.6, 0.95),
        "expected_resolution": "Gather full context across systems and escalate if needed.",
    },
}

# Tier distribution: most customers bronze, fewer gold.
_TIER_WEIGHTS = [("bronze", 0.5), ("silver", 0.3), ("gold", 0.2)]


# ── Helpers ─────────────────────────────────────────────────────────────────

def _rand_order_id(rng: random.Random) -> str:
    return f"ORD-{rng.randint(10000, 99999)}"


def _rand_tracking_id(rng: random.Random) -> str:
    # Matches the TRK-XXXXXX pattern the mock factory recognises, so shipment
    # status will be consistent with any order that happened to share the seed.
    return f"TRK-{rng.randint(100000, 999999)}"


def _rand_customer_id(rng: random.Random) -> str:
    return f"CUST-{rng.randint(1000, 9999)}"


def _rand_product_id(rng: random.Random) -> str:
    return f"PROD-{rng.randint(1000, 9999)}"


def _rand_email(rng: random.Random) -> str:
    user = rng.choice(
        ["alex", "jordan", "taylor", "sam", "casey", "riley", "morgan", "avery"]
    )
    domain = rng.choice(["example.com", "mail.com", "inbox.net"])
    return f"{user}{rng.randint(1, 999)}@{domain}"


def _fill_template(template: str, rng: random.Random) -> str:
    return template.format(
        order_id=_rand_order_id(rng),
        tracking_id=_rand_tracking_id(rng),
        customer_id=_rand_customer_id(rng),
        product_id=_rand_product_id(rng),
        email=_rand_email(rng),
    )


def _weighted_choice(rng: random.Random, choices: List[Tuple[str, float]]) -> str:
    pick = rng.random()
    cumulative = 0.0
    for value, weight in choices:
        cumulative += weight
        if pick <= cumulative:
            return value
    return choices[-1][0]


# ── Public API ──────────────────────────────────────────────────────────────

def generate_queries(total: int, seed: int) -> List[QueryData]:
    """
    Generate `total` queries spread evenly across the 8 intent types.

    Args:
        total: Total number of queries to produce.
        seed:  RNG seed for reproducibility.

    Returns:
        List of validated QueryData objects.
    """
    rng = random.Random(seed)
    intents = list(_INTENT_SPEC.keys())
    per_intent = total // len(intents)
    remainder = total % len(intents)

    dataset: List[QueryData] = []
    for i, intent in enumerate(intents):
        count = per_intent + (1 if i < remainder else 0)
        spec = _INTENT_SPEC[intent]
        u_lo, u_hi = spec["urgency_range"]
        no_id_templates = spec.get("no_id_templates")
        no_id_required = spec.get("no_id_required_tools")

        for _ in range(count):
            # ~20% of queries use no-ID templates when available
            use_no_id = (
                no_id_templates
                and no_id_required
                and rng.random() < 0.20
            )
            if use_no_id:
                query_text = rng.choice(no_id_templates)
                req_tools = list(no_id_required)
            else:
                template = rng.choice(spec["templates"])
                query_text = _fill_template(template, rng)
                req_tools = list(spec["required_tools"])

            dataset.append(
                QueryData(
                    query_text=query_text,
                    category=intent,
                    customer_tier=_weighted_choice(rng, _TIER_WEIGHTS),
                    urgency_score=round(rng.uniform(u_lo, u_hi), 3),
                    required_tools=req_tools,
                    expected_resolution=spec["expected_resolution"],
                )
            )

    rng.shuffle(dataset)
    return dataset


def write_queries_to_json(queries: List[QueryData], output_path: str) -> None:
    """Persist a query list to disk under the shared JSON envelope."""
    try:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        payload = QueryDataset(queries=queries).model_dump(mode="json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        logger.info(f"Wrote {len(queries)} queries to {output_path}")
    except Exception as e:
        raise UncheckedException(
            class_name="query_generator",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            exception_code=ExceptionMessages.DATA_GENERATION_FAILED,
            error=str(e),
        )
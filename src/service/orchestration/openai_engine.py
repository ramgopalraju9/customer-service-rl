"""
OpenAIDecisionEngine — LLM-primary action selector for the RL-CAS environment.

Provides three roles:
  1. classify_category()  — triage: classifies the incoming query into one of 8
                             category strings so the environment is initialised
                             with the correct context (category, required_tools).
  2. decide()             — action selection: called at every step; reads the
                             structured text CustomerServiceState and returns the
                             next action_id (0–11, excluding 12/consult_llm).
  3. synthesize_answer()  — synthesis: composes the customer-facing reply from
                             the tool results gathered during the episode.

The LLM is the PRIMARY action selector. No SAC agent or numeric embeddings.
"""

import json
from typing import Dict, List, Optional

from openai import OpenAI

from src import logger
from src.core.constants import (
    openai_api_key,
    openai_base_url,
    llm_model,
    llm_temperature,
    llm_max_output_tokens,
    action_registry,
    env_action_dim,
)
from src.schemas.environment import CustomerServiceState


# ── Category-classification prompt (triage role) ─────────────────────────────
# Used ONLY by classify_category(). No action_id — just a category string.
# Temperature is set to 0.0 for determinism.

_CLASSIFY_SYSTEM = """You are a customer service query classifier.
Classify the customer query into EXACTLY ONE of these 8 categories:

  order_status : tracking/status of a specific order ("where is my order", "ORD-")
  refund       : refund, return, cancel, money back requests
  account      : account/profile details, order history, personal info updates
  auth         : login problems, password reset, 2FA, locked out, "can't access"
  shipping     : shipment tracking by tracking ID ("TRK-"), carrier, delivery date
  inventory    : product stock availability ("PROD-", "in stock", "available")
  policy       : general FAQ, return policy, "how do I", rules — NOT customer-specific
  complex      : multiple unrelated issues, fraud, or genuinely ambiguous

Return ONLY valid JSON, nothing else:
{"category": "<one of the 8 options above>"}"""

_CLASSIFY_USER = 'Customer Query: "{query_text}"\nCustomer Tier: {customer_tier}'

# ── Oracle / in-env decision prompt (SAC consult_llm role) ───────────────────
# Used ONLY when SAC selects action 12 (consult_llm). The SAC still decides
# whether to follow the suggestion — this is advisory only.

_SYSTEM_PROMPT = """You are an expert customer service AI agent. Your job is to
decide the next action to take when handling a customer query. Be conversational,
helpful, and gather ALL necessary information before resolving.

CANONICAL ACTION REGISTRY (authoritative — only these IDs are valid):
{actions_list}

CRITICAL RULE: NEVER skip gathering essential information. Ask for it first!
Example: Order query without order ID → Request the order ID FIRST (action 8),
then use order_service (action 0).

TOOL SELECTION RULES (In priority order):
═══════════════════════════════════════════════════════════════════════════════

1. ORDER QUERIES (action 0: invoke_order_service)
   Triggers: "order", "status", "tracking", "delivery", "where is", "when will"
   REQUIRED: order_id (ask if missing!)
   Examples: "Where is my order?", "What's my order status?", "When will it arrive?"
   Decision: If has order_id → use action 0. Else → use action 8 (ask for it)

2. REFUND QUERIES (action 1: invoke_refund_service)
   Triggers: "refund", "return", "money back", "reimburse", "cancel"
   REQUIRED: order_id (ask if missing!)
   Examples: "Can I get a refund?", "How do I return this?"
   Decision: If has order_id → use action 1. Else → use action 8 (ask for it)

3. CUSTOMER INFO QUERIES (action 2: invoke_customer_service)
   Triggers: "account", "profile", "history", "my details"
   REQUIRED: Usually have customer context
   Examples: "What's my account status?", "Show my order history"
   Decision: Use when you need account or history data

4. AUTH / ACCOUNT ACCESS QUERIES (action 3: invoke_auth_service)
   Triggers: "login", "log in", "password", "2fa", "two-factor",
             "locked out", "can't access", "reset password", "authenticator"
   REQUIRED: Customer context first (action 2), then reset (action 3).
   Examples: "I can't log in", "Reset my password", "2FA broken"
   Decision: For auth issues, first call action 2 (customer_service) then
             action 3 (auth_service). Do not skip auth_service on auth queries.

5. SHIPPING QUERIES (action 4: invoke_logistics_service)
   Triggers: "shipping", "tracking number", "carrier", "delivery date"
   REQUIRED: tracking_id or order_id (ask if missing!)
   Examples: "What's my tracking number?", "How long for delivery?"
   Decision: If has tracking_id → use action 4. Else → use action 8 (ask for it)

6. INVENTORY QUERIES (action 5: invoke_inventory_service)
   Triggers: "stock", "available", "in stock", "out of stock"
   REQUIRED: product_id (ask if missing!)
   Examples: "Is this in stock?", "When will you have more?"
   Decision: If has product_id → use action 5. Else → use action 8 (ask for it)

7. KNOWLEDGE BASE (action 6: invoke_knowledge_base)
   Triggers: "policy", "how do", "what is", "FAQ", "rules"
   REQUIRED: None (general knowledge)
   Examples: "What's your return policy?", "How do refunds work?"
   Decision: No required data, use directly for policy questions

═══════════════════════════════════════════════════════════════════════════════

CRITICAL DATA GATHERING LOGIC:
1. ORDER query mentions "ORD-", order number, or order_id? → HAS DATA → use action 0
2. ORDER query NO mention of order number? → MISSING DATA → use action 8
3. REFUND query mentions order_id? → HAS DATA → use action 1
4. REFUND query NO order_id? → MISSING DATA → use action 8
5. TRACKING query mentions tracking number? → HAS DATA → use action 4
6. TRACKING query NO tracking number? → MISSING DATA → use action 8

TERMINAL ACTIONS:
- action 7 (resolve_query): ONLY after gathering ALL required information
- action 8 (request_customer_info): Ask for missing order_id, tracking_id, product_id
- action 9 (route_to_billing): Billing/payment issues
- action 10 (route_to_tech_support): Technical problems
- action 11 (escalate_to_human_agent): Complex or unresolvable cases

CONSTRAINTS:
1. NEVER resolve without required data - ASK FIRST (action 8)
2. NEVER invoke same tool twice (penalty: -1.0)
3. ALWAYS gather information first, resolve last
4. BE CONVERSATIONAL - Make responses helpful and friendly

JSON RESPONSE (REQUIRED — keep reasoning under 25 words, one sentence, no nested quotes):
{{"action_id": <int>, "reasoning": "<short explanation>"}}

Examples:
{{"action_id": 8, "reasoning": "Customer asked 'where is my order' but didn't provide order ID. Requesting it now."}}
{{"action_id": 0, "reasoning": "Customer provided order ID ORD-12921. Fetching order status."}}
{{"action_id": 7, "reasoning": "Have all required info. Ready to resolve the customer query."}}
{{"action_id": 6, "reasoning": "Customer asked about return policy (general question). Using knowledge base."}}
"""

_USER_PROMPT = """CURRENT EPISODE STATE:
─────────────────────────────────────────────────────────────────────────────

Customer Query: "{query_text}"
Confirmed Category: {query_category}
Customer Tier: {customer_tier}
Urgency Score: {urgency_score:.2f}
Current Step: {step_count}
Resolution Status: {resolution_status}

INFORMATION GATHERED SO FAR:
Tools Already Invoked: {tools_invoked}
Tool Results Summary: {tool_results_summary}

─────────────────────────────────────────────────────────────────────────────

DECISION NEEDED:
1. The Confirmed Category above is correct — use it as ground truth.
2. Match the category to the tool using the decision tree above.
3. If required data is present in the query → invoke the appropriate tool.
4. If required data is MISSING (no ORD-, TRK-, PROD- visible) → use action 8.
5. If all required tools already called → resolve (action 7).
6. NEVER pick a terminal action when required tools have not been called yet.

What is the NEXT action?"""


def _format_actions_list() -> str:
    """Build human-readable list of actions for the prompt."""
    lines = []
    for aid, (atype, aname) in sorted(action_registry.items()):
        lines.append(f"  {aid}: [{atype}] {aname}")
    return "\n".join(lines)


def _summarise_tool_results(tool_results: List[dict]) -> str:
    """Create a concise summary of tool results for the prompt."""
    if not tool_results:
        return "None yet"
    summaries = []
    for tr in tool_results[-5:]:  # Last 5 results max to stay within token budget
        tool = tr.get("tool", "unknown")
        result = tr.get("result", {})
        success = result.get("success", "unknown")
        summaries.append(f"{tool}: success={success}")
    return "; ".join(summaries)


class OpenAIDecisionEngine:
    """
    LLM-powered action selector using an OpenAI-compatible chat-completions API.

    Args:
        model:             Model name (default from constants, e.g. gpt-4o-mini).
        api_key:           OpenAI API key.
        base_url:          Optional base URL for OpenAI-compatible servers.
        temperature:       Sampling temperature.
        max_output_tokens: Max tokens in the response.
    """

    def __init__(
        self,
        model: str = llm_model,
        api_key: str = openai_api_key,
        base_url: Optional[str] = openai_base_url,
        temperature: float = llm_temperature,
        max_output_tokens: int = llm_max_output_tokens,
    ):
        self.model = model
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens

        # Initialise OpenAI client (also works with any OpenAI-compatible endpoint)
        client_kwargs = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url
        self.client = OpenAI(**client_kwargs)
        self._actions_list = _format_actions_list()

        logger.info(
            f"OpenAIDecisionEngine initialised (model={model}, "
            f"temp={temperature}, base_url={base_url or 'default'})"
        )

    def classify_category(self, query_text: str, customer_tier: str = "bronze") -> str:
        """
        Triage role: classify the customer query into one of 8 category strings.

        This is the ONLY entry point used by the triage workflow node.
        It never selects an action_id — it returns a plain category string so
        the environment can be initialised with the correct context
        (category, required_tools).

        Temperature is fixed at 0.0 for deterministic, reproducible results.

        Args:
            query_text:    Raw customer query.
            customer_tier: 'bronze' | 'silver' | 'gold'

        Returns:
            One of: order_status | refund | account | auth | shipping |
                    inventory | policy | complex
        """
        valid_categories = {
            "order_status", "refund", "account", "auth",
            "shipping", "inventory", "policy", "complex",
        }
        user_prompt = _CLASSIFY_USER.format(
            query_text=query_text,
            customer_tier=customer_tier,
        )
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": _CLASSIFY_SYSTEM},
                    {"role": "user",   "content": user_prompt},
                ],
                temperature=0.0,
                max_tokens=32,
                response_format={"type": "json_object"},
            )
            text = (response.choices[0].message.content or "").strip()
            import json as _json
            data = _json.loads(text)
            category = str(data.get("category", "")).strip().lower()
            if category in valid_categories:
                logger.info(f"classify_category: '{query_text[:60]}' → {category}")
                return category
            logger.warning(
                f"classify_category: unexpected value '{category}', falling back to 'complex'"
            )
        except Exception as exc:
            logger.error(f"classify_category failed: {exc}; defaulting to 'complex'")
        return "complex"

    def decide(self, state: CustomerServiceState) -> Dict:
        """
        Decide the next action given the current episode state.

        Args:
            state: Current CustomerServiceState from the environment.

        Returns:
            dict with keys: action_id (int), reasoning (str)
        """
        logger.debug(f"Deciding action for state: query='{state.query_text[:50]}', "
                     f"category='{state.query_category}', tier='{state.customer_tier}', "
                     f"urgency={state.urgency_score:.2f}, step={state.step_count}, "
                     f"tools_invoked={state.tools_invoked_names}")
        system_prompt = _SYSTEM_PROMPT.format(actions_list=self._actions_list)
        user_prompt = _USER_PROMPT.format(
            query_text=state.query_text,
            query_category=state.query_category,
            customer_tier=state.customer_tier,
            urgency_score=state.urgency_score,
            step_count=state.step_count,
            resolution_status=state.resolution_status,
            tools_invoked=", ".join(state.tools_invoked_names) or "None",
            tool_results_summary=_summarise_tool_results(state.tool_results),
        )

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self.temperature,
                max_tokens=self.max_output_tokens,
                response_format={"type": "json_object"},
            )
            logger.info(f"LLM response raw text: {response.choices[0].message.content[:200]}")
            text = response.choices[0].message.content or ""
            result = self._parse_response(text)
            logger.debug(
                f"openai decision: action={result['action_id']} "
                f"reason={result['reasoning']}"
            )
            return result

        except Exception as exc:
            logger.error(f"openai decision failed: {exc}")
            return self._fallback_decision(state)

    def decide_batch(
        self, states: List[CustomerServiceState]
    ) -> List[Dict]:
        """Decide actions for multiple states (sequential)."""
        return [self.decide(state) for state in states]

    # ── Final-answer synthesis ───────────────────────────────────────────

    def synthesize_answer(
        self,
        query_text: str,
        customer_tier: str,
        tool_results: List[dict],
        resolution_status: str,
    ) -> str:
        """
        Compose a customer-facing reply from the tool results gathered during
        the resolution loop. This is what the end user actually reads; the
        action trace and rewards are internal debugging signal.

        Falls back to a simple template if the LLM call fails.
        """
        # Build a compact, structured summary of what the tools returned.
        tool_summary_lines = []
        for tr in tool_results:
            tool_name = tr.get("tool", "unknown")
            result = tr.get("result", {}) or {}
            data = result.get("data", result) if isinstance(result, dict) else {}
            tool_summary_lines.append(f"- {tool_name}: {json.dumps(data, default=str)[:500]}")
        tool_summary = "\n".join(tool_summary_lines) or "(no tools were invoked)"

        synthesis_prompt = f"""You are a customer service assistant. Compose a SHORT,
friendly, direct reply to the customer's question using ONLY the data returned
by the backend tools below. Do not invent information.

CUSTOMER QUERY:
"{query_text}"

CUSTOMER TIER: {customer_tier}
RESOLUTION STATUS: {resolution_status}

TOOL RESULTS (authoritative data — use ONLY what is here):
{tool_summary}

STRICT RULES:
- Answer the customer's question directly in 1-3 sentences.
- Quote concrete values (order id, status, delivery date, amount, tracking id) when present.
- Do NOT say "I will check" or "let me look into it" — the data is already here.
- Do NOT mention tools, actions, or internal systems.
- Do NOT invent or guess ANY information not explicitly present in the tool results above.
- Do NOT use any customer name — address the customer as "you" or "your" only.
  (The tool results may contain a name field; ignore it for greetings/salutations.)
- Do NOT add pleasantries like "Dear John" or "Hi Sarah" — start with the answer directly.
- If the tool results are empty or irrelevant, politely say you could not find the
  requested information and suggest next steps.

Reply as plain text, no JSON, no markdown."""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "user", "content": synthesis_prompt},
                ],
                temperature=0.1,
                max_tokens=1024,
            )
            text = (response.choices[0].message.content or "").strip()
            if text:
                return text
        except Exception as exc:
            logger.error(f"openai synthesis failed: {exc}")

        # Fallback: template from the last tool result
        if tool_results:
            last = tool_results[-1]
            return (
                f"Here is what I found from our {last.get('tool', 'system')}: "
                f"{json.dumps(last.get('result', {}), default=str)[:400]}"
            )
        return (
            "I'm sorry — I wasn't able to gather enough information to answer "
            "your question right now. Could you share more details, or would "
            "you like me to connect you with a human agent?"
        )

    # ── Internal ─────────────────────────────────────────────────────────

    def _parse_response(self, text: str) -> Dict:
        """Parse OpenAI JSON response, validating action_id range."""
        try:
            import re

            # Clean up potential markdown code fences
            cleaned = text.strip()

            # Remove markdown json wrapper: ```json ... ```
            if "```json" in cleaned:
                cleaned = cleaned.split("```json", 1)[-1]
                cleaned = cleaned.split("```", 1)[0]
            elif cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[1]
                cleaned = cleaned.rsplit("```", 1)[0]

            # Try to extract JSON from the text if it contains extra content
            json_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', cleaned)
            if json_match:
                cleaned = json_match.group(0)

            cleaned = cleaned.strip()

            data = json.loads(cleaned)
            action_id = int(data.get("action_id", -1))
            reasoning = str(data.get("reasoning", ""))

            if not (0 <= action_id < env_action_dim):
                logger.warning(
                    f"openai returned invalid action_id={action_id}, "
                    f"falling back"
                )
                return {"action_id": 7, "reasoning": "invalid action fallback"}

            return {"action_id": action_id, "reasoning": reasoning}

        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            logger.warning(f"openai response parse failed: {exc}, text={text[:200]}")
            return {"action_id": 7, "reasoning": f"parse error fallback: {exc}"}

    @staticmethod
    def _fallback_decision(state: CustomerServiceState) -> Dict:
        """
        Deterministic fallback when the OpenAI API is unavailable.

        Simple heuristic: if no tools invoked yet, start with knowledge base;
        otherwise resolve.
        """
        if len(state.tools_invoked_names) == 0:
            return {"action_id": 6, "reasoning": "fallback: search KB first"}
        elif state.query_category == "complex":
            return {"action_id": 11, "reasoning": "fallback: escalate complex"}
        else:
            return {"action_id": 7, "reasoning": "fallback: resolve"}


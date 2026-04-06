"""
CLI entry point for interactive demo — resolve a single customer query
via the policy-primary LangGraph pipeline.

The trained SAC agent picks every action. Gemini is used only for:
  - Triage (query classification)
  - In-env oracle (when SAC selects action 12: consult_llm)
  - Response synthesis (composing the customer-facing answer)

Usage:
    python scripts/demo.py \
        --query "Where is my order ORD-12345?" \
        --tier gold \
        --checkpoint checkpoints/sac_final.pt
"""

import argparse
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import logger


def main():
    parser = argparse.ArgumentParser(
        description="RL-CAS Demo — Policy-primary query resolution"
    )
    parser.add_argument("--query", type=str, required=True, help="Customer query text")
    parser.add_argument(
        "--tier", type=str, default="bronze",
        choices=["bronze", "silver", "gold"],
        help="Customer tier",
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Path to a trained SAC checkpoint (.pt file)",
    )
    args = parser.parse_args()

    logger.info("=== RL-CAS Demo CLI (policy-primary) ===")
    logger.info(f"query:      {args.query}")
    logger.info(f"tier:       {args.tier}")
    logger.info(f"checkpoint: {args.checkpoint}")

    from src.service.orchestration import create_orchestration_pipeline

    workflow = create_orchestration_pipeline(checkpoint_path=args.checkpoint)

    initial_state = {
        "query_text": args.query,
        "customer_tier": args.tier,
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

    result = workflow.invoke(initial_state)

    # ── Pretty-print results ─────────────────────────────────────────────
    print("\n" + "=" * 70)
    print(f"  FINAL STATUS:  {result.get('final_status', 'unknown')}")
    print(f"  TOTAL REWARD:  {result.get('total_reward', 0):.2f}")
    print(f"  TOTAL STEPS:   {len(result.get('steps', []))}")
    if result.get("escalation_reason"):
        print(f"  ESCALATION:    {result['escalation_reason']}")
    print("=" * 70)

    if result.get("resolution_text"):
        print("\nCustomer-facing answer:")
        print(f"  {result['resolution_text']}")

    print("\nStep-by-step trace:")
    for step in result.get("steps", []):
        oracle_marker = " [oracle]" if step.get("oracle_consulted") else ""
        advice_str = ""
        if step.get("oracle_advice") is not None:
            advice_str = f" advice={step['oracle_advice']}"

        print(
            f"  Step {step['step']}: [{step['action_type']}] {step['action_name']}"
            f" (reward={step['reward']:.2f}){oracle_marker}{advice_str}"
        )

        # Print Q-values if present
        q_vals = step.get("q_values")
        if q_vals:
            top_3 = sorted(enumerate(q_vals), key=lambda x: x[1], reverse=True)[:3]
            q_str = ", ".join(f"a{i}={v:.2f}" for i, v in top_3)
            print(f"         Q-values (top 3): {q_str}")

    print(f"\n{json.dumps(result, indent=2, default=str)}")


if __name__ == "__main__":
    main()

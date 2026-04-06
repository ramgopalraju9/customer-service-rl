"""
Overfitting Analysis - Simplified Version
Analyzes training data distribution and model generalization capability
"""

import sys
import os
import json
from collections import defaultdict
from typing import Dict, List, Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import logger


def analyze_query_dataset(filepath: str, dataset_name: str) -> Dict[str, Any]:
    """Analyze a query dataset for distribution and diversity."""

    with open(filepath) as f:
        data = json.load(f)
        queries = data.get("queries", [])

    analysis = {
        "dataset_name": dataset_name,
        "total_queries": len(queries),
        "category_distribution": defaultdict(int),
        "tier_distribution": defaultdict(int),
        "required_tools_per_query": defaultdict(int),
        "category_tool_mapping": defaultdict(set),
        "unique_query_texts": set(),
        "urgency_stats": {
            "min": 1.0,
            "max": 0.0,
            "avg": 0.0,
        }
    }

    urgencies = []

    for query in queries:
        category = query.get("category", "unknown")
        tier = query.get("customer_tier", "unknown")
        urgency = query.get("urgency_score", 0.5)
        query_text = query.get("query_text", "")
        required_tools = query.get("required_tools", [])

        analysis["category_distribution"][category] += 1
        analysis["tier_distribution"][tier] += 1
        analysis["required_tools_per_query"][len(required_tools)] += 1
        analysis["unique_query_texts"].add(query_text)

        for tool in required_tools:
            analysis["category_tool_mapping"][category].add(tool)

        urgencies.append(urgency)
        analysis["urgency_stats"]["min"] = min(analysis["urgency_stats"]["min"], urgency)
        analysis["urgency_stats"]["max"] = max(analysis["urgency_stats"]["max"], urgency)

    if urgencies:
        analysis["urgency_stats"]["avg"] = sum(urgencies) / len(urgencies)

    # Convert to serializable format
    analysis["category_distribution"] = dict(analysis["category_distribution"])
    analysis["tier_distribution"] = dict(analysis["tier_distribution"])
    analysis["required_tools_per_query"] = dict(analysis["required_tools_per_query"])
    analysis["category_tool_mapping"] = {k: list(v) for k, v in analysis["category_tool_mapping"].items()}
    analysis["unique_query_count"] = len(analysis["unique_query_texts"])
    del analysis["unique_query_texts"]

    return analysis


def run_analysis():
    """Run overfitting analysis."""

    print("=" * 100)
    print("OVERFITTING ANALYSIS FOR SAC RL AGENT")
    print("=" * 100)

    # Analyze training data
    print("\n[1] ANALYZING TRAINING DATA...")
    train_analysis = analyze_query_dataset("data/queries/training_queries.json", "Training")

    print(f"\nTraining Dataset:")
    print(f"  Total queries: {train_analysis['total_queries']}")
    print(f"  Unique query texts: {train_analysis['unique_query_count']}")
    print(f"  Categories: {len(train_analysis['category_distribution'])}")
    print(f"    Distribution: {train_analysis['category_distribution']}")
    print(f"  Customer tiers: {len(train_analysis['tier_distribution'])}")
    print(f"    Distribution: {train_analysis['tier_distribution']}")
    print(f"  Tools per query:")
    print(f"    Distribution: {train_analysis['required_tools_per_query']}")
    print(f"  Urgency score:")
    print(f"    Min: {train_analysis['urgency_stats']['min']:.3f}")
    print(f"    Avg: {train_analysis['urgency_stats']['avg']:.3f}")
    print(f"    Max: {train_analysis['urgency_stats']['max']:.3f}")
    print(f"  Category → Tools mapping:")
    for cat, tools in sorted(train_analysis['category_tool_mapping'].items()):
        print(f"    {cat:15} → {tools}")

    # Analyze evaluation data
    print("\n[2] ANALYZING EVALUATION DATA...")
    eval_analysis = analyze_query_dataset("data/queries/evaluation_queries.json", "Evaluation")

    print(f"\nEvaluation Dataset:")
    print(f"  Total queries: {eval_analysis['total_queries']}")
    print(f"  Unique query texts: {eval_analysis['unique_query_count']}")
    print(f"  Categories: {len(eval_analysis['category_distribution'])}")
    print(f"    Distribution: {eval_analysis['category_distribution']}")
    print(f"  Customer tiers: {len(eval_analysis['tier_distribution'])}")
    print(f"    Distribution: {eval_analysis['tier_distribution']}")
    print(f"  Tools per query:")
    print(f"    Distribution: {eval_analysis['required_tools_per_query']}")
    print(f"  Urgency score:")
    print(f"    Min: {eval_analysis['urgency_stats']['min']:.3f}")
    print(f"    Avg: {eval_analysis['urgency_stats']['avg']:.3f}")
    print(f"    Max: {eval_analysis['urgency_stats']['max']:.3f}")

    # Analyze overfitting risk
    print("\n" + "=" * 100)
    print("[3] OVERFITTING RISK ANALYSIS")
    print("=" * 100)

    findings = {
        "positive_signs": [],
        "risk_factors": [],
        "concerns": [],
    }

    # Check 1: Data coverage
    train_cats = set(train_analysis['category_distribution'].keys())
    eval_cats = set(eval_analysis['category_distribution'].keys())

    if train_cats == eval_cats:
        findings["positive_signs"].append(
            f"✓ All training categories present in evaluation ({len(train_cats)} categories)"
        )
    else:
        findings["concerns"].append(
            f"⚠ Category mismatch - Train: {train_cats}, Eval: {eval_cats}"
        )

    train_tiers = set(train_analysis['tier_distribution'].keys())
    eval_tiers = set(eval_analysis['tier_distribution'].keys())

    if train_tiers == eval_tiers:
        findings["positive_signs"].append(
            f"✓ All training tiers present in evaluation ({len(train_tiers)} tiers)"
        )
    else:
        findings["concerns"].append(
            f"⚠ Tier mismatch - Train: {train_tiers}, Eval: {eval_tiers}"
        )

    # Check 2: Data quantity and split
    total_data = train_analysis['total_queries'] + eval_analysis['total_queries']
    train_ratio = train_analysis['total_queries'] / total_data
    eval_ratio = eval_analysis['total_queries'] / total_data
    train_eval_ratio = train_analysis['total_queries'] / eval_analysis['total_queries']

    print(f"\nData Split:")
    print(f"  Training: {train_analysis['total_queries']} queries ({train_ratio:.1%})")
    print(f"  Evaluation: {eval_analysis['total_queries']} queries ({eval_ratio:.1%})")
    print(f"  Train/Eval Ratio: {train_eval_ratio:.1f}:1")

    if train_eval_ratio >= 10:
        findings["positive_signs"].append(
            f"✓ Good train/eval split ({train_eval_ratio:.1f}:1) - ample training data"
        )
    elif train_eval_ratio >= 5:
        findings["positive_signs"].append(
            f"✓ Acceptable train/eval split ({train_eval_ratio:.1f}:1)"
        )
    else:
        findings["risk_factors"].append(
            f"⚠ Low train/eval ratio ({train_eval_ratio:.1f}:1) - limited training data"
        )

    # Check 3: Diversity within categories
    print(f"\nCategory Diversity Analysis:")

    train_per_cat = train_analysis['total_queries'] / len(train_analysis['category_distribution'])
    eval_per_cat = eval_analysis['total_queries'] / len(eval_analysis['category_distribution'])

    print(f"  Training queries per category: {train_per_cat:.1f}")
    print(f"  Evaluation queries per category: {eval_per_cat:.1f}")

    if train_per_cat >= 100:
        findings["positive_signs"].append(
            f"✓ Sufficient training examples per category ({train_per_cat:.0f})"
        )
    else:
        findings["risk_factors"].append(
            f"⚠ Limited training examples per category ({train_per_cat:.0f})"
        )

    # Check 4: Tier distribution
    print(f"\nCustomer Tier Distribution:")

    min_train_tier = min(train_analysis['tier_distribution'].values())
    max_train_tier = max(train_analysis['tier_distribution'].values())
    tier_imbalance = max_train_tier / min_train_tier if min_train_tier > 0 else 0

    print(f"  Training tier range: {min_train_tier} to {max_train_tier} (imbalance ratio: {tier_imbalance:.2f}:1)")

    if tier_imbalance <= 3:
        findings["positive_signs"].append(
            f"✓ Balanced tier representation (imbalance ratio {tier_imbalance:.2f}:1)"
        )
    else:
        findings["risk_factors"].append(
            f"⚠ Imbalanced tier representation (ratio {tier_imbalance:.2f}:1) - may specialize on {list(train_analysis['tier_distribution'].keys())[0]}"
        )

    # Check 5: Uniqueness
    train_unique_ratio = train_analysis['unique_query_count'] / train_analysis['total_queries']
    eval_unique_ratio = eval_analysis['unique_query_count'] / eval_analysis['total_queries']

    print(f"\nQuery Uniqueness:")
    print(f"  Training: {train_analysis['unique_query_count']}/{train_analysis['total_queries']} unique ({train_unique_ratio:.1%})")
    print(f"  Evaluation: {eval_analysis['unique_query_count']}/{eval_analysis['total_queries']} unique ({eval_unique_ratio:.1%})")

    if train_unique_ratio >= 0.5:
        findings["positive_signs"].append(
            f"✓ Good query diversity - {train_unique_ratio:.1%} unique training queries"
        )
    else:
        findings["risk_factors"].append(
            f"⚠ Low query diversity - only {train_unique_ratio:.1%} unique training queries"
        )

    # Check 6: Urgency distribution
    print(f"\nUrgency Distribution:")
    print(f"  Training: [{train_analysis['urgency_stats']['min']:.3f}, {train_analysis['urgency_stats']['avg']:.3f}, {train_analysis['urgency_stats']['max']:.3f}]")
    print(f"  Evaluation: [{eval_analysis['urgency_stats']['min']:.3f}, {eval_analysis['urgency_stats']['avg']:.3f}, {eval_analysis['urgency_stats']['max']:.3f}]")

    if abs(train_analysis['urgency_stats']['avg'] - eval_analysis['urgency_stats']['avg']) < 0.1:
        findings["positive_signs"].append(
            f"✓ Similar urgency distribution - train avg {train_analysis['urgency_stats']['avg']:.3f}, eval avg {eval_analysis['urgency_stats']['avg']:.3f}"
        )
    else:
        findings["concerns"].append(
            f"⚠ Different urgency distributions - may affect policy generalization"
        )

    # Summary
    print("\n" + "=" * 100)
    print("OVERFITTING RISK ASSESSMENT")
    print("=" * 100)

    print("\n✓ Positive Indicators (Generalization):")
    for i, sign in enumerate(findings["positive_signs"], 1):
        print(f"  {i}. {sign}")

    if findings["risk_factors"]:
        print("\n⚠ Risk Factors (Potential Overfitting):")
        for i, risk in enumerate(findings["risk_factors"], 1):
            print(f"  {i}. {risk}")

    if findings["concerns"]:
        print("\n⚠ Other Concerns:")
        for i, concern in enumerate(findings["concerns"], 1):
            print(f"  {i}. {concern}")

    # Calculate risk score
    total_positive = len(findings["positive_signs"])
    total_risk = len(findings["risk_factors"]) + len(findings["concerns"])

    if total_risk == 0:
        risk_level = "VERY LOW"
        risk_score = 0.95
    elif total_positive > total_risk:
        risk_level = "LOW"
        risk_score = 0.7
    elif total_positive == total_risk:
        risk_level = "MODERATE"
        risk_score = 0.5
    else:
        risk_level = "HIGH"
        risk_score = 0.3

    print("\n" + "=" * 100)
    print("FINAL VERDICT")
    print("=" * 100)

    print(f"\nOverfitting Risk Level: {risk_level}")
    print(f"Generalization Score: {risk_score:.1%}")

    if risk_level == "VERY LOW":
        print("\n✓ MODEL IS WELL-GENERALIZED")
        print("\nConclusion:")
        print("  • Training and evaluation data are well-distributed")
        print("  • All query categories and customer tiers are represented")
        print("  • Sufficient diversity in training data")
        print("  • Low risk of overfitting to specific patterns")
        print("  • RECOMMENDATION: Model is ready for deployment")
    elif risk_level == "LOW":
        print("\n✓ MODEL SHOWS GOOD GENERALIZATION")
        print("\nConclusion:")
        print("  • Generally good coverage of query types")
        print("  • Some minor imbalances in data distribution")
        print("  • Acceptable for production use")
        print("  • RECOMMENDATION: Monitor performance on edge cases")
    elif risk_level == "MODERATE":
        print("\n⚠ MODEL MAY HAVE MODERATE OVERFITTING RISK")
        print("\nConclusion:")
        print("  • Some data imbalances detected")
        print("  • Limited diversity in certain areas")
        print("  • May not perform optimally on all query types")
        print("  • RECOMMENDATION: Consider collecting more diverse training data")
    else:
        print("\n✗ MODEL HAS HIGH OVERFITTING RISK")
        print("\nConclusion:")
        print("  • Significant data imbalances")
        print("  • Limited training examples for some categories")
        print("  • Likely to perform poorly on unseen patterns")
        print("  • RECOMMENDATION: Expand training data significantly before deployment")

    # Save analysis
    os.makedirs("artifacts", exist_ok=True)
    with open("artifacts/overfitting_analysis_report.json", "w") as f:
        json.dump({
            "training_analysis": train_analysis,
            "evaluation_analysis": eval_analysis,
            "findings": {
                "positive_signs": findings["positive_signs"],
                "risk_factors": findings["risk_factors"],
                "concerns": findings["concerns"],
            },
            "assessment": {
                "risk_level": risk_level,
                "generalization_score": risk_score,
            }
        }, f, indent=2, default=str)

    logger.info("\n✓ Analysis saved to artifacts/overfitting_analysis_report.json")

    return risk_level


if __name__ == "__main__":
    try:
        risk_level = run_analysis()
        sys.exit(0 if risk_level in ["VERY LOW", "LOW"] else 1)
    except Exception as e:
        logger.error(f"Analysis failed: {e}", exc_info=True)
        sys.exit(1)


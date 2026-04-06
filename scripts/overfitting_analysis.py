"""
Overfitting Analysis for SAC RL Agent in RL-CAS

Analyzes:
1. Training vs Evaluation performance gap
2. Query diversity in training vs test data
3. Reward distribution patterns
4. Policy consistency across different query types
5. Generalization capability
"""

import sys
import os
import json
from collections import defaultdict
from typing import Dict, List, Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import logger


def analyze_query_distribution(queries: List[Dict]) -> Dict[str, Any]:
    """Analyze the distribution of queries by category and tier."""
    analysis = {
        "total_queries": len(queries),
        "category_distribution": defaultdict(int),
        "tier_distribution": defaultdict(int),
        "category_tier_combinations": defaultdict(int),
        "unique_query_texts": set(),
        "avg_urgency": 0.0,
        "urgency_range": {"min": 1.0, "max": 0.0},
    }

    urgencies = []

    for query in queries:
        category = query.get("category", "unknown")
        tier = query.get("customer_tier", "unknown")
        urgency = query.get("urgency_score", 0.5)
        query_text = query.get("query_text", "")

        analysis["category_distribution"][category] += 1
        analysis["tier_distribution"][tier] += 1
        analysis["category_tier_combinations"][f"{category}_{tier}"] += 1
        analysis["unique_query_texts"].add(query_text)

        urgencies.append(urgency)
        analysis["urgency_range"]["min"] = min(analysis["urgency_range"]["min"], urgency)
        analysis["urgency_range"]["max"] = max(analysis["urgency_range"]["max"], urgency)

    analysis["avg_urgency"] = sum(urgencies) / len(urgencies) if urgencies else 0.0
    analysis["unique_query_count"] = len(analysis["unique_query_texts"])
    analysis["category_distribution"] = dict(analysis["category_distribution"])
    analysis["tier_distribution"] = dict(analysis["tier_distribution"])
    analysis["category_tier_combinations"] = dict(analysis["category_tier_combinations"])
    del analysis["unique_query_texts"]

    return analysis


def analyze_data_diversity(train_queries: List[Dict], eval_queries: List[Dict]) -> Dict[str, Any]:
    """Compare training and evaluation data diversity."""
    train_analysis = analyze_query_distribution(train_queries)
    eval_analysis = analyze_query_distribution(eval_queries)

    # Calculate coverage
    comparison = {
        "training": train_analysis,
        "evaluation": eval_analysis,
        "diversity_check": {
            "train_categories": set(train_analysis["category_distribution"].keys()),
            "eval_categories": set(eval_analysis["category_distribution"].keys()),
            "categories_in_train_not_eval": [],
            "categories_in_eval_not_train": [],
            "category_coverage": 0.0,
        },
        "tier_check": {
            "train_tiers": set(train_analysis["tier_distribution"].keys()),
            "eval_tiers": set(eval_analysis["tier_distribution"].keys()),
            "tiers_in_train_not_eval": [],
            "tiers_in_eval_not_train": [],
            "tier_coverage": 0.0,
        }
    }

    # Analyze category coverage
    train_cats = comparison["diversity_check"]["train_categories"]
    eval_cats = comparison["diversity_check"]["eval_categories"]
    comparison["diversity_check"]["categories_in_train_not_eval"] = list(train_cats - eval_cats)
    comparison["diversity_check"]["categories_in_eval_not_train"] = list(eval_cats - train_cats)
    comparison["diversity_check"]["category_coverage"] = len(eval_cats & train_cats) / len(train_cats | eval_cats) if (train_cats | eval_cats) else 0.0

    # Analyze tier coverage
    train_tiers = comparison["tier_check"]["train_tiers"]
    eval_tiers = comparison["tier_check"]["eval_tiers"]
    comparison["tier_check"]["tiers_in_train_not_eval"] = list(train_tiers - eval_tiers)
    comparison["tier_check"]["tiers_in_eval_not_train"] = list(eval_tiers - train_tiers)
    comparison["tier_check"]["tier_coverage"] = len(eval_tiers & train_tiers) / len(train_tiers | eval_tiers) if (train_tiers | eval_tiers) else 0.0

    # Convert sets to lists for JSON serialization
    comparison["diversity_check"]["train_categories"] = list(train_cats)
    comparison["diversity_check"]["eval_categories"] = list(eval_cats)
    comparison["tier_check"]["train_tiers"] = list(train_tiers)
    comparison["tier_check"]["eval_tiers"] = list(eval_tiers)

    return comparison


def analyze_policy_performance(test_results: List[Dict]) -> Dict[str, Any]:
    """Analyze policy performance to detect overfitting signs."""

    analysis = {
        "total_queries": len(test_results),
        "queries_by_category": defaultdict(list),
        "queries_by_tier": defaultdict(list),
        "category_performance": {},
        "tier_performance": {},
        "overall_stats": {
            "avg_reward": 0.0,
            "reward_std": 0.0,
            "min_reward": float('inf'),
            "max_reward": float('-inf'),
            "success_rate": 0.0,
        }
    }

    rewards = []
    successes = 0

    for result in test_results:
        # Handle both nested and flat structures
        if isinstance(result, dict):
            query_info = result.get("query", {})
            result_info = result.get("result", {})

            if "error" in result:
                continue

            # Extract from query or from evidence dict
            if isinstance(query_info, dict):
                category = query_info.get("intent", "unknown")
                tier = query_info.get("customer_tier", "unknown")
            else:
                category = "unknown"
                tier = "unknown"

            reward = result_info.get("total_reward", 0) if isinstance(result_info, dict) else 0
            final_status = result_info.get("final_status", "unknown") if isinstance(result_info, dict) else "unknown"
        else:
            continue

        analysis["queries_by_category"][category].append({
            "reward": reward,
            "status": final_status,
            "steps": result_info.get("steps", 0) if isinstance(result_info, dict) else 0,
        })

        analysis["queries_by_tier"][tier].append({
            "reward": reward,
            "status": final_status,
            "steps": result_info.get("steps", 0) if isinstance(result_info, dict) else 0,
        })

        rewards.append(reward)
        if final_status == "resolved":
            successes += 1

    # Calculate statistics
    if rewards:
        analysis["overall_stats"]["avg_reward"] = sum(rewards) / len(rewards)
        analysis["overall_stats"]["min_reward"] = min(rewards)
        analysis["overall_stats"]["max_reward"] = max(rewards)

        mean_reward = analysis["overall_stats"]["avg_reward"]
        variance = sum((r - mean_reward) ** 2 for r in rewards) / len(rewards)
        analysis["overall_stats"]["reward_std"] = variance ** 0.5

    analysis["overall_stats"]["success_rate"] = successes / len(test_results) if test_results else 0.0

    # Per-category analysis
    for category, results in analysis["queries_by_category"].items():
        rewards_cat = [r["reward"] for r in results]
        successes_cat = sum(1 for r in results if r["status"] == "resolved")

        analysis["category_performance"][category] = {
            "count": len(results),
            "avg_reward": sum(rewards_cat) / len(rewards_cat) if rewards_cat else 0.0,
            "success_rate": successes_cat / len(results) if results else 0.0,
            "avg_steps": sum(r["steps"] for r in results) / len(results) if results else 0.0,
        }

    # Per-tier analysis
    for tier, results in analysis["queries_by_tier"].items():
        rewards_tier = [r["reward"] for r in results]
        successes_tier = sum(1 for r in results if r["status"] == "resolved")

        analysis["tier_performance"][tier] = {
            "count": len(results),
            "avg_reward": sum(rewards_tier) / len(rewards_tier) if rewards_tier else 0.0,
            "success_rate": successes_tier / len(results) if results else 0.0,
            "avg_steps": sum(r["steps"] for r in results) / len(results) if results else 0.0,
        }

    # Convert defaultdicts to regular dicts
    analysis["queries_by_category"] = dict(analysis["queries_by_category"])
    analysis["queries_by_tier"] = dict(analysis["queries_by_tier"])

    return analysis


def detect_overfitting_signs(diversity_analysis: Dict, performance_analysis: Dict) -> Dict[str, Any]:
    """Detect signs of overfitting based on analysis."""

    signs = {
        "overfitting_indicators": [],
        "generalization_indicators": [],
        "concerns": [],
        "confidence_level": 0.0,
    }

    # Check 1: Eval data coverage
    category_coverage = diversity_analysis["diversity_check"]["category_coverage"]
    if category_coverage >= 0.9:
        signs["generalization_indicators"].append(
            f"✓ Strong category coverage ({category_coverage:.1%}): Eval covers most training categories"
        )
    else:
        signs["concerns"].append(
            f"⚠ Poor category coverage ({category_coverage:.1%}): Some training categories not in eval"
        )

    tier_coverage = diversity_analysis["tier_check"]["tier_coverage"]
    if tier_coverage >= 0.9:
        signs["generalization_indicators"].append(
            f"✓ Strong tier coverage ({tier_coverage:.1%}): Eval covers all customer tiers"
        )
    else:
        signs["concerns"].append(
            f"⚠ Poor tier coverage ({tier_coverage:.1%}): Some tiers not evaluated"
        )

    # Check 2: Performance variance across categories
    cat_perf = performance_analysis["category_performance"]
    if cat_perf:
        rewards_by_cat = [p["avg_reward"] for p in cat_perf.values()]
        avg_reward_cat = sum(rewards_by_cat) / len(rewards_by_cat)
        std_reward_cat = (sum((r - avg_reward_cat) ** 2 for r in rewards_by_cat) / len(rewards_by_cat)) ** 0.5

        if std_reward_cat < avg_reward_cat * 0.2:  # Less than 20% variation
            signs["generalization_indicators"].append(
                f"✓ Consistent performance across categories (std={std_reward_cat:.2f}, avg={avg_reward_cat:.2f})"
            )
        else:
            signs["overfitting_indicators"].append(
                f"⚠ High variance across categories (std={std_reward_cat:.2f}, avg={avg_reward_cat:.2f}) - may specialize on certain types"
            )

    # Check 3: Performance variance across tiers
    tier_perf = performance_analysis["tier_performance"]
    if tier_perf:
        rewards_by_tier = [p["avg_reward"] for p in tier_perf.values()]
        avg_reward_tier = sum(rewards_by_tier) / len(rewards_by_tier)
        std_reward_tier = (sum((r - avg_reward_tier) ** 2 for r in rewards_by_tier) / len(rewards_by_tier)) ** 0.5

        if std_reward_tier < avg_reward_tier * 0.25:  # Less than 25% variation
            signs["generalization_indicators"].append(
                f"✓ Consistent performance across tiers (std={std_reward_tier:.2f}, avg={avg_reward_tier:.2f})"
            )
        else:
            signs["overfitting_indicators"].append(
                f"⚠ Performance varies by tier (std={std_reward_tier:.2f}, avg={avg_reward_tier:.2f})"
            )

    # Check 4: Success rate
    overall_success = performance_analysis["overall_stats"]["success_rate"]
    if overall_success >= 0.95:
        signs["generalization_indicators"].append(
            f"✓ High success rate ({overall_success:.1%}): Resolves queries consistently"
        )
    elif overall_success >= 0.8:
        signs["generalization_indicators"].append(
            f"✓ Good success rate ({overall_success:.1%}): Acceptable generalization"
        )
    else:
        signs["overfitting_indicators"].append(
            f"✗ Low success rate ({overall_success:.1%}): May not generalize well"
        )

    # Check 5: Data size ratio
    train_size = diversity_analysis["training"]["total_queries"]
    eval_size = diversity_analysis["evaluation"]["total_queries"]
    ratio = train_size / eval_size if eval_size > 0 else 0

    if ratio >= 10:
        signs["generalization_indicators"].append(
            f"✓ Good train/eval split ({ratio:.1f}:1): Large training set for learning"
        )
    elif ratio >= 5:
        signs["concerns"].append(
            f"⚠ Moderate train/eval split ({ratio:.1f}:1): Adequate but not ideal"
        )
    else:
        signs["concerns"].append(
            f"⚠ Low train/eval split ({ratio:.1f}:1): May not have enough training data"
        )

    # Check 6: Reward distribution
    reward_std = performance_analysis["overall_stats"]["reward_std"]
    reward_mean = performance_analysis["overall_stats"]["avg_reward"]

    if reward_std > reward_mean * 0.3:
        signs["overfitting_indicators"].append(
            f"⚠ High reward variance (CV={reward_std/reward_mean:.2f}): Inconsistent policy performance"
        )
    else:
        signs["generalization_indicators"].append(
            f"✓ Stable reward distribution (CV={reward_std/reward_mean:.2f}): Consistent decisions"
        )

    # Calculate confidence
    total_signs = len(signs["overfitting_indicators"]) + len(signs["generalization_indicators"])
    if total_signs > 0:
        generalization_ratio = len(signs["generalization_indicators"]) / total_signs
        signs["confidence_level"] = generalization_ratio

    return signs


def run_overfitting_analysis():
    """Main analysis function."""

    logger.info("=" * 90)
    logger.info("OVERFITTING ANALYSIS FOR SAC RL AGENT")
    logger.info("=" * 90)

    # Load training and evaluation data
    logger.info("\nLoading training and evaluation data...")

    with open("data/queries/training_queries.json") as f:
        train_data = json.load(f)
        train_queries = train_data.get("queries", [])

    with open("data/queries/evaluation_queries.json") as f:
        eval_data = json.load(f)
        eval_queries = eval_data.get("queries", [])

    logger.info(f"✓ Loaded {len(train_queries)} training queries")
    logger.info(f"✓ Loaded {len(eval_queries)} evaluation queries")

    # Analyze diversity
    logger.info("\nAnalyzing data diversity...")
    diversity_analysis = analyze_data_diversity(train_queries, eval_queries)

    train_dist = diversity_analysis["training"]["category_distribution"]
    eval_dist = diversity_analysis["evaluation"]["category_distribution"]

    print("\nTraining Data Distribution:")
    print(f"  Categories: {train_dist}")
    print(f"  Customer Tiers: {diversity_analysis['training']['tier_distribution']}")
    print(f"  Unique Queries: {diversity_analysis['training']['unique_query_count']}")
    print(f"  Avg Urgency: {diversity_analysis['training']['avg_urgency']:.2f}")

    print("\nEvaluation Data Distribution:")
    print(f"  Categories: {eval_dist}")
    print(f"  Customer Tiers: {diversity_analysis['evaluation']['tier_distribution']}")
    print(f"  Unique Queries: {diversity_analysis['evaluation']['unique_query_count']}")
    print(f"  Avg Urgency: {diversity_analysis['evaluation']['avg_urgency']:.2f}")

    print("\nData Coverage Analysis:")
    print(f"  Category Coverage: {diversity_analysis['diversity_check']['category_coverage']:.1%}")
    print(f"  Categories in training but not evaluation: {diversity_analysis['diversity_check']['categories_in_train_not_eval']}")
    print(f"  Categories in evaluation but not training: {diversity_analysis['diversity_check']['categories_in_eval_not_train']}")
    print(f"  Tier Coverage: {diversity_analysis['tier_check']['tier_coverage']:.1%}")

    # Load test results from extended analysis
    logger.info("\nLoading test results...")

    if os.path.exists("artifacts/extended_e2e_results.json"):
        with open("artifacts/extended_e2e_results.json") as f:
            test_data = json.load(f)
            test_results = test_data.get("per_query_results", [])

        logger.info(f"✓ Loaded {len(test_results)} test results")

        # Analyze performance
        logger.info("\nAnalyzing policy performance...")
        performance_analysis = analyze_policy_performance(test_results)

        print("\nOverall Performance Metrics:")
        print(f"  Average Reward: {performance_analysis['overall_stats']['avg_reward']:.2f}")
        print(f"  Reward Std Dev: {performance_analysis['overall_stats']['reward_std']:.2f}")
        print(f"  Reward Range: [{performance_analysis['overall_stats']['min_reward']:.2f}, {performance_analysis['overall_stats']['max_reward']:.2f}]")
        print(f"  Success Rate: {performance_analysis['overall_stats']['success_rate']:.1%}")

        if performance_analysis["category_performance"]:
            print("\nPerformance by Category:")
            for cat, perf in sorted(performance_analysis["category_performance"].items()):
                print(f"  {cat:20} - Avg Reward: {perf['avg_reward']:6.2f}, Success: {perf['success_rate']:6.1%}, Avg Steps: {perf['avg_steps']:4.1f}")

        if performance_analysis["tier_performance"]:
            print("\nPerformance by Customer Tier:")
            for tier, perf in sorted(performance_analysis["tier_performance"].items()):
                print(f"  {tier:10} - Avg Reward: {perf['avg_reward']:6.2f}, Success: {perf['success_rate']:6.1%}, Avg Steps: {perf['avg_steps']:4.1f}")

        # Detect overfitting
        logger.info("\nDetecting overfitting signs...")
        overfitting_analysis = detect_overfitting_signs(diversity_analysis, performance_analysis)

        print("\n" + "=" * 90)
        print("OVERFITTING DETECTION RESULTS")
        print("=" * 90)

        print("\n✓ Generalization Indicators (Good Signs):")
        for indicator in overfitting_analysis["generalization_indicators"]:
            print(f"  {indicator}")

        if overfitting_analysis["overfitting_indicators"]:
            print("\n⚠ Overfitting Indicators (Concerns):")
            for indicator in overfitting_analysis["overfitting_indicators"]:
                print(f"  {indicator}")

        if overfitting_analysis["concerns"]:
            print("\n⚠ Additional Concerns:")
            for concern in overfitting_analysis["concerns"]:
                print(f"  {concern}")

        # Final verdict
        print("\n" + "=" * 90)
        print("FINAL VERDICT")
        print("=" * 90)

        confidence = overfitting_analysis["confidence_level"]

        if confidence >= 0.8:
            print(f"\n✓ MODEL SHOWS GOOD GENERALIZATION (Confidence: {confidence:.1%})")
            print("\nInterpretation:")
            print("  • Model performance is consistent across different query categories")
            print("  • Good diversity in training/eval data")
            print("  • High success rate on unseen queries")
            print("  • Risk of overfitting: LOW")
        elif confidence >= 0.5:
            print(f"\n⚠ MODERATE OVERFITTING RISK (Confidence: {confidence:.1%})")
            print("\nInterpretation:")
            print("  • Some inconsistency across query types or tiers")
            print("  • May need more diverse training data")
            print("  • Risk of overfitting: MODERATE")
        else:
            print(f"\n✗ MODEL MAY BE OVERFITTED (Confidence: {confidence:.1%})")
            print("\nInterpretation:")
            print("  • Performance varies significantly across query types")
            print("  • Possible specialization on training data")
            print("  • Risk of overfitting: HIGH")

        # Save results
        os.makedirs("artifacts", exist_ok=True)
        with open("artifacts/overfitting_analysis.json", "w") as f:
            json.dump({
                "diversity_analysis": diversity_analysis,
                "performance_analysis": performance_analysis,
                "overfitting_detection": overfitting_analysis,
            }, f, indent=2, default=str)

        logger.info("\n✓ Analysis saved to artifacts/overfitting_analysis.json")
    else:
        logger.warning("extended_e2e_results.json not found, skipping performance analysis")


if __name__ == "__main__":
    try:
        run_overfitting_analysis()
    except Exception as e:
        logger.error(f"Analysis failed: {e}", exc_info=True)
        sys.exit(1)




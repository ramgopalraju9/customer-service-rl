#!/usr/bin/env python
"""
Verification script for Option A implementation.
Tests that the GeminiDecisionEngine is properly configured with gemini-2.0-flash-exp.
"""

import sys
from pathlib import Path

# Add workspace root to path
workspace_root = Path(__file__).parent.parent
sys.path.insert(0, str(workspace_root))

def verify_model_constant():
    """Verify the model constant is updated."""
    from src.core.constants import llm_model
    assert llm_model == "gemini-2.0-flash-exp", f"Expected gemini-2.0-flash-exp, got {llm_model}"
    print(f"✅ Model constant: {llm_model}")
    return True

def verify_engine_import():
    """Verify the GeminiDecisionEngine imports successfully."""
    from src.service.orchestration.gemini_engine import GeminiDecisionEngine
    print("✅ GeminiDecisionEngine imported successfully")
    return True

def verify_engine_initialization():
    """Verify the engine initializes with correct model."""
    from src.service.orchestration.gemini_engine import GeminiDecisionEngine
    from src.core.constants import gemini_api_key, llm_model, llm_temperature, llm_max_output_tokens

    # Initialize with default constants
    engine = GeminiDecisionEngine(
        model=llm_model,
        api_key=gemini_api_key,
        temperature=llm_temperature,
        max_output_tokens=llm_max_output_tokens
    )

    assert engine.model == "gemini-2.0-flash-exp", f"Engine model mismatch: {engine.model}"
    assert engine.temperature == 0.3, f"Temperature mismatch: {engine.temperature}"
    assert engine.max_output_tokens == 256, f"Max tokens mismatch: {engine.max_output_tokens}"

    print(f"✅ GeminiDecisionEngine initialized with:")
    print(f"   - Model: {engine.model}")
    print(f"   - Temperature: {engine.temperature}")
    print(f"   - Max output tokens: {engine.max_output_tokens}")
    return True

def verify_docstring():
    """Verify docstrings mention correct model."""
    from src.service.orchestration import gemini_engine

    module_doc = gemini_engine.__doc__
    assert "2.0 Flash" in module_doc, "Module docstring missing 2.0 Flash reference"
    print("✅ Module docstring updated correctly")

    class_doc = gemini_engine.GeminiDecisionEngine.__doc__
    assert "2.0 Flash" in class_doc, "Class docstring missing 2.0 Flash reference"
    print("✅ Class docstring updated correctly")
    return True

def main():
    """Run all verification checks."""
    print("\n" + "="*70)
    print("OPTION A IMPLEMENTATION VERIFICATION")
    print("="*70 + "\n")

    checks = [
        ("Model Constant", verify_model_constant),
        ("Engine Import", verify_engine_import),
        ("Engine Initialization", verify_engine_initialization),
        ("Documentation", verify_docstring),
    ]

    passed = 0
    failed = 0

    for check_name, check_func in checks:
        try:
            print(f"\n[{check_name}]")
            if check_func():
                passed += 1
        except Exception as e:
            print(f"❌ {check_name} FAILED: {e}")
            failed += 1
            import traceback
            traceback.print_exc()

    print("\n" + "="*70)
    print(f"RESULTS: {passed} passed, {failed} failed")
    print("="*70 + "\n")

    return failed == 0

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)



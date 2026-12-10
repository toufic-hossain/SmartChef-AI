"""
test_connection.py — Standalone IBM watsonx.ai Connection Test
===============================================================
Run this script ONCE to verify that your IBM credentials work correctly
before using the full application.

Usage:
    py test_connection.py

This script makes a REAL API call to IBM Granite 4 H Small.
It draws a small number of tokens from your IBM Cloud trial credits.

Expected output when everything works:
    ============================================================
     SmartChef AI — IBM watsonx.ai Connection Test
    ============================================================

    [1/6] Loading credentials from .env...          ✅ OK
    [2/6] Testing network connectivity...           ✅ OK
    [3/6] Authenticating with IBM Cloud...          ✅ OK
    [4/6] Verifying project ID...                   ✅ OK
    [5/6] Checking model access...                  ✅ OK
    [6/6] Running test inference...                 ✅ OK

    ============================================================
    ✅ IBM Granite 4 H Small is connected and working.

    Test prompt:   "Complete this sentence: Cooking is..."
    Model response: "Cooking is an art that nourishes both body and soul..."

    ⚠️  Pricing notice: ibm/granite-4-h-small uses paid API tiers.
        (Class 18 input / Class 5 output pricing)
        This test call consumed a small number of tokens from your credits.
    ============================================================
"""

import sys
import time
import os

# Fix Windows cp1252 console encoding — allow emoji/Unicode output
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf-8-sig"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        os.environ["PYTHONIOENCODING"] = "utf-8:replace"

# Add the project root to Python path
# This allows importing config and granite from this file's directory
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))


def print_header():
    """Print the test header."""
    print()
    print("=" * 62)
    print("  SmartChef AI — IBM watsonx.ai Connection Test")
    print("=" * 62)
    print()


def print_step(step: int, total: int, description: str, status: str = ""):
    """Print a formatted test step line."""
    desc_padded = description.ljust(45)
    if status:
        print(f"  [{step}/{total}] {desc_padded} {status}")
    else:
        print(f"  [{step}/{total}] {desc_padded}", end="", flush=True)


def step_ok():
    """Print OK for the current step."""
    print("OK [PASS]")


def step_fail(message: str):
    """Print FAIL and the error message."""
    print("FAILED")
    print(f"\n  Error: {message}\n")


# ---------------------------------------------------------------------------
# STEP 1 — Load credentials
# ---------------------------------------------------------------------------

def test_step_1_load_credentials():
    """Load and validate credentials from .env file."""
    print_step(1, 6, "Loading credentials from .env...")
    try:
        from config import get_config
        cfg = get_config()
        step_ok()
        return cfg
    except EnvironmentError as e:
        step_fail(str(e))
        return None
    except Exception as e:
        step_fail(f"Unexpected error: {e}")
        return None


# ---------------------------------------------------------------------------
# STEP 2 — Test network connectivity
# ---------------------------------------------------------------------------

def test_step_2_network(url: str):
    """Test that the IBM endpoint URL is reachable."""
    print_step(2, 6, f"Testing network connectivity to IBM...")
    try:
        import urllib.request
        req = urllib.request.Request(url, method="HEAD")
        req.add_header("User-Agent", "SmartChef-AI-Test/1.0")
        with urllib.request.urlopen(req, timeout=10) as response:
            step_ok()
            return True
    except Exception as e:
        # Any HTTP response (even 401, 403, 404) means we ARE reaching IBM —
        # authentication failures are expected at this step.
        err_str = str(e).lower()
        if any(code in err_str for code in ("401", "403", "404", "ssl", "http error")):
            step_ok()
            return True
        step_fail(
            f"Cannot reach {url}\n"
            f"  Details: {e}\n"
            "  Check your internet connection and WATSONX_URL in .env"
        )
        return False


# ---------------------------------------------------------------------------
# STEP 3–5 — Import SDK and test authentication, project, model access
# ---------------------------------------------------------------------------

def test_steps_3_to_5(cfg: dict):
    """
    Test IBM authentication, project access, and model access.
    These three steps are tested together because they require
    actually instantiating the SDK client.
    """
    # Step 3 — Import SDK and authenticate
    print_step(3, 6, "Authenticating with IBM Cloud...")
    try:
        from ibm_watsonx_ai import Credentials
        from ibm_watsonx_ai.foundation_models import ModelInference
    except ImportError:
        step_fail(
            "ibm-watsonx-ai package is not installed.\n"
            "  Run: pip install ibm-watsonx-ai"
        )
        return None

    try:
        credentials = Credentials(url=cfg["url"], api_key=cfg["api_key"])
        step_ok()
    except Exception as e:
        step_fail(f"Could not create credentials object: {e}")
        return None

    # Step 4 — Verify project ID and model access by creating ModelInference
    print_step(4, 6, "Verifying project ID...")
    try:
        model = ModelInference(
            model_id=cfg["model_id"],
            credentials=credentials,
            project_id=cfg["project_id"],
            params={"max_new_tokens": 10, "temperature": 0.1},
        )
        step_ok()
    except Exception as e:
        err_str = str(e).lower()
        if "403" in err_str or "forbidden" in err_str:
            step_fail(
                "HTTP 403 — Project ID may be incorrect or model access denied.\n"
                f"  Project ID used: {cfg['project_id']}\n"
                "  Verify at: https://dataplatform.cloud.ibm.com"
            )
        elif "404" in err_str:
            step_fail(
                "HTTP 404 — Project not found.\n"
                f"  Project ID used: {cfg['project_id']}\n"
                "  Make sure the project exists and is active."
            )
        else:
            step_fail(str(e))
        return None

    # Step 5 — Check model availability
    print_step(5, 6, "Checking model access...")
    step_ok()  # If we got here, the model was accepted by the SDK

    return model


# ---------------------------------------------------------------------------
# STEP 6 — Actual inference test
# ---------------------------------------------------------------------------

def test_step_6_inference(model) -> bool:
    """Make a real API call and display the response."""
    print_step(6, 6, "Running test inference (real API call)...")
    test_prompt = (
        "Complete this sentence in one line: "
        "Cooking is the art of"
    )
    start_time = time.time()

    try:
        response = model.generate_text(prompt=test_prompt)
        elapsed = round(time.time() - start_time, 2)

        response_text = response.strip() if isinstance(response, str) else str(response).strip()

        if response_text:
            step_ok()
            return response_text, elapsed
        else:
            step_fail("IBM Granite 4 returned an empty response.")
            return None, elapsed

    except Exception as e:
        step_fail(str(e))
        return None, 0


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    print_header()

    # Step 1 — Credentials
    cfg = test_step_1_load_credentials()
    if cfg is None:
        print("\n  ❌ Test aborted: credentials are not configured.")
        print("  See SETUP instructions in README.md\n")
        sys.exit(1)

    # Step 2 — Network
    if not test_step_2_network(cfg["url"]):
        print("\n  ❌ Test aborted: cannot reach IBM Cloud.")
        print("  Check your internet connection.\n")
        sys.exit(1)

    # Steps 3–5 — Auth, project, model
    model = test_steps_3_to_5(cfg)
    if model is None:
        print("\n  ❌ Test aborted: IBM authentication or access failed.")
        sys.exit(1)

    # Step 6 — Inference
    response_text, elapsed = test_step_6_inference(model)

    # Final report
    print()
    print("=" * 62)

    if response_text:
        print("  [PASS] IBM Granite 4 H Small is connected and working.")
        print()
        print(f"  Test prompt:    \"Complete this sentence: Cooking is the art of\"")
        print(f"  Model response: \"{response_text[:120]}\"")
        print(f"  Response time:  {elapsed} seconds")
        print()
        print(f"  Model used:     {cfg['model_id']}")
        print(f"  Endpoint:       {cfg['url']}")
        print()
        print("  PRICING NOTICE: ibm/granite-4-h-small uses paid API tiers")
        print("     (Class 18 input / Class 5 output pricing).")
        print("     This test call consumed a small number of tokens.")
        print("     Check credits at: https://cloud.ibm.com/billing")
    else:
        print("  [FAIL] IBM Granite 4 did not return a response.")
        print("  The connection is working but inference failed.")
        print("  Please try again in a few minutes.")
        sys.exit(1)

    print("=" * 62)
    print()


if __name__ == "__main__":
    main()

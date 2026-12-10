"""
config.py — Credential Management
===================================
This is the ONLY file in SmartChef AI that reads environment variables.

Why have a separate config.py?
    Security rule: credentials must be in ONE place only.
    If every file read its own environment variables, you would have to
    change multiple files whenever a variable name changes, and it would
    be easy to accidentally expose a secret. config.py is the single
    source of truth.

How credentials are loaded (two environments):

    1. Local development (your laptop):
       - You fill in .env with your real credentials
       - config.py loads them using python-dotenv
       - Your .env is in .gitignore and NEVER uploaded to GitHub

    2. Streamlit Community Cloud (deployed app):
       - You add secrets in the Streamlit dashboard (Settings → Secrets)
       - Streamlit makes them available via st.secrets
       - config.py tries st.secrets first, then falls back to .env

Public function:
    get_config() -> dict
        Returns a dictionary with keys:
            "api_key"    → your WATSONX_API_KEY
            "project_id" → your WATSONX_PROJECT_ID
            "url"        → your WATSONX_URL
            "model_id"   → your WATSONX_MODEL_ID

        Raises EnvironmentError with a clear message if any key is missing.
        Never raises for missing keys silently.
"""

import os
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# _REQUIRED_VARS maps environment variable name → friendly description
# Used to produce helpful error messages when a variable is missing.
# ---------------------------------------------------------------------------
_REQUIRED_VARS = {
    "WATSONX_API_KEY": (
        "Your IBM Cloud API key.\n"
        "  How to get it: IBM Cloud → Manage → Access (IAM) → API Keys → Create"
    ),
    "WATSONX_PROJECT_ID": (
        "Your watsonx.ai Project ID.\n"
        "  How to get it: open your project at dataplatform.cloud.ibm.com "
        "→ Manage tab → General → Project ID"
    ),
    "WATSONX_URL": (
        "Your watsonx.ai regional endpoint URL.\n"
        "  Example: https://us-south.ml.cloud.ibm.com\n"
        "  Other regions: https://eu-de.ml.cloud.ibm.com (Frankfurt), "
        "https://eu-gb.ml.cloud.ibm.com (London)"
    ),
    "WATSONX_MODEL_ID": (
        "The IBM Granite model ID.\n"
        "  Default value: ibm/granite-4-h-small\n"
        "  This is already pre-filled in .env.example"
    ),
}


def _read_value(key: str) -> str | None:
    """
    Try to read a single variable from st.secrets first, then from environment.

    Why try st.secrets first?
        When the app is deployed on Streamlit Community Cloud, credentials
        are stored in the Streamlit dashboard — not in .env files.
        On a local machine, st.secrets is not available, so we fall back
        to the .env file.

    Args:
        key: The variable name, e.g. "WATSONX_API_KEY"

    Returns:
        The string value, or None if not found anywhere.
    """
    # Attempt 1: Streamlit Cloud secrets
    # We import streamlit inside the function to avoid crashing if
    # streamlit is not installed (e.g. during pytest runs)
    try:
        import streamlit as st
        # st.secrets raises KeyError if the key does not exist
        value = st.secrets.get(key)
        if value:
            return str(value)
    except Exception:
        # Streamlit is not available or secrets are not configured
        pass

    # Attempt 2: .env file (loaded by load_dotenv) or system environment
    return os.getenv(key)


def get_config() -> dict:
    """
    Load and validate all required IBM watsonx.ai credentials.

    This function:
        1. Loads the .env file (if it exists) so environment variables
           become available via os.getenv().
        2. Reads each required variable from st.secrets or the environment.
        3. Checks that all four variables have non-empty values.
        4. Returns a clean dictionary of credentials.

    Returns:
        dict with keys: "api_key", "project_id", "url", "model_id"

    Raises:
        EnvironmentError: If any required variable is missing or empty,
                          with a specific message explaining how to fix it.

    Example usage in granite.py:
        from config import get_config
        cfg = get_config()
        credentials = Credentials(url=cfg["url"], api_key=cfg["api_key"])
    """
    # Load .env file into the process environment.
    # load_dotenv() is safe to call even if .env does not exist —
    # it simply does nothing in that case.
    load_dotenv(override=False)

    missing = []
    values = {}

    for env_var, help_text in _REQUIRED_VARS.items():
        value = _read_value(env_var)

        # Streamlit Community Cloud is on the public internet. For an IBM
        # watsonx.ai instance in Dallas (us-south), use the public endpoint
        # by default when WATSONX_URL is not explicitly configured.
        if env_var == "WATSONX_URL" and (not value or not value.strip()):
            value = "https://us-south.ml.cloud.ibm.com"

        if not value or not value.strip():
            missing.append((env_var, help_text))
        else:
            values[env_var] = value.strip()

    # If any variables are missing, raise a single clear error listing ALL of them
    if missing:
        lines = [
            "SmartChef AI: IBM credentials are not fully configured.",
            "",
            "The following required environment variables are missing or empty:",
            "",
        ]
        for env_var, help_text in missing:
            lines.append(f"  ❌  {env_var}")
            lines.append(f"      {help_text}")
            lines.append("")
        lines += [
            "How to fix this:",
            "  1. Copy .env.example to .env",
            "     (Windows: copy .env.example .env)",
            "     (Mac/Linux: cp .env.example .env)",
            "  2. Open .env in any text editor",
            "  3. Fill in your real credentials after each = sign",
            "  4. Save the file and restart the app",
            "",
            "Security reminder: NEVER commit .env to GitHub.",
            "                   The .env file is in .gitignore for your protection.",
        ]
        raise EnvironmentError("\n".join(lines))

    # Validate the IBM endpoint before passing it to the SDK.
    # A malformed Streamlit secret otherwise surfaces later as:
    # "url must start with https://".
    endpoint = values.get("WATSONX_URL", "").strip().rstrip("/")

    # Accept common Dallas region labels and a bare hostname from Secrets.
    # Streamlit Cloud must use the public HTTPS endpoint, not a private URL.
    if endpoint.lower() in {"dallas", "us-south"}:
        endpoint = "https://us-south.ml.cloud.ibm.com"
    elif endpoint.lower() == "us-south.ml.cloud.ibm.com":
        endpoint = "https://us-south.ml.cloud.ibm.com"

    if endpoint and not endpoint.lower().startswith("https://"):
        raise EnvironmentError(
            "Invalid WATSONX_URL in Streamlit Secrets. "
            "For IBM watsonx.ai Dallas, set "
            'WATSONX_URL = "https://us-south.ml.cloud.ibm.com"'
        )
    if endpoint:
        values["WATSONX_URL"] = endpoint

    # Return a clean dict with friendly key names
    # (lowercase, no WATSONX_ prefix) for easy use in other modules
    return {
        "api_key":    values["WATSONX_API_KEY"],
        "project_id": values["WATSONX_PROJECT_ID"],
        "url":        values["WATSONX_URL"],
        "model_id":   values["WATSONX_MODEL_ID"],
    }

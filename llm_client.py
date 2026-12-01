
import os
import streamlit as st
from google import genai
from google.genai import types


# -----------------------------
# Configuration
# -----------------------------

DEFAULT_MODEL = "gemini-3.5-flash-lite"

# HTTP timeout is in milliseconds
HTTP_TIMEOUT_MS = 15000

# Interactions API timeout is in seconds
REQUEST_TIMEOUT_SECONDS = 25


# -----------------------------
# API Key
# -----------------------------

def get_api_key():
    try:
        key = st.secrets.get("GEMINI_API_KEY")
        if key:
            return key
    except Exception:
        pass

    return os.getenv("GEMINI_API_KEY")


def get_model_name():
    return os.getenv("GEMINI_MODEL", DEFAULT_MODEL)


# -----------------------------
# Prompt Builder
# -----------------------------

def build_prompt(question, context, chat_history=None):

    history_text = ""

    if chat_history:
        history_text = "\n".join(
            f"{msg['role'].upper()}: {msg['content']}"
            for msg in chat_history[-6:]
        )

    return f"""
You are CreditLens AI, an educational credit-risk assistant.

PROJECT:
CreditLens demonstrates credit default prediction using
Decision Tree, Random Forest and XGBoost, with SHAP and LIME.

LATEST PREDICTION CONTEXT:
{context}

PREVIOUS CHAT:
{history_text}

USER QUESTION:
{question}

RULES:
- Explain concepts in simple language.
- Never invent prediction values or customer details.
- The model score is NOT a calibrated default probability.
- SHAP and LIME explain model behaviour, not proven causes.
- Never guarantee credit approval or rejection.
- Salary is not an input to the risk prediction model.
- Do not ask for sensitive financial information.
- CreditLens is an educational prototype, not a lending system.

Keep your answer clear and concise.
"""


# -----------------------------
# Gemini Request
# -----------------------------

def ask_gemini(question, context, chat_history=None):

    api_key = get_api_key()

    if not api_key:
        return "Gemini API key is missing. Check .streamlit/secrets.toml."

    if not question or not question.strip():
        return "Please enter a question."

    model_name = get_model_name()

    try:
        # Disable automatic SDK retries.
        http_options = types.HttpOptions(
            timeout=HTTP_TIMEOUT_MS,
            retry_options=types.HttpRetryOptions(
                attempts=1
            )
        )

        client = genai.Client(
            api_key=api_key,
            http_options=http_options
        )

        prompt = build_prompt(
            question,
            context,
            chat_history
        )

        print(f"CreditLens: Sending request to {model_name}...")

        response = client.interactions.create(
            model=model_name,
            input=prompt,
            timeout=REQUEST_TIMEOUT_SECONDS,
            automatic_continuation=False,
            store=False
        )

        answer = response.output_text

        if answer and answer.strip():
            print("CreditLens: Response received.")
            return answer.strip()

        return "Gemini returned an empty response. Please try again."

    except Exception as error:

        print("CreditLens Gemini Error:", repr(error))

        error_text = str(error).upper()

        if any(x in error_text for x in [
            "TIMEOUT", "TIMED OUT", "DEADLINE"
        ]):
            return (
                "Request timed out. Gemini did not respond quickly "
                "enough. Please try again later."
            )

        if "503" in error_text or "UNAVAILABLE" in error_text:
            return (
                "Gemini is temporarily busy. Please try again later."
            )

        if "429" in error_text or "RESOURCE_EXHAUSTED" in error_text:
            return (
                "Gemini API quota or rate limit reached. "
                "Check your API usage."
            )

        if any(x in error_text for x in [
            "401", "403", "UNAUTHENTICATED", "PERMISSION_DENIED"
        ]):
            return (
                "API authentication failed. Check your Gemini API key."
            )

        if "404" in error_text or "NOT_FOUND" in error_text:
            return (
                f"Model {model_name} is unavailable. "
                "Check your configured model."
            )

        return (
            "CreditLens AI could not generate a response. "
            "Check the Ubuntu terminal for the technical error."
        )

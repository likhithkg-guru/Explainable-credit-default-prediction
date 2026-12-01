
import streamlit as st
import pandas as pd


def save_prediction_context(
    model_name,
    frame,
    score,
    band,
    shap_df,
    lime_df,
    explainer
):
    """
    Save the latest prediction and its explanations
    for the AI Credit Assistant.
    """

    st.session_state["assistant_context"] = {
        "model_name": model_name,
        "inputs": frame.iloc[0].to_dict(),
        "score": float(score),
        "band": str(band),
        "shap": shap_df.to_dict(orient="records"),
        "lime": lime_df.to_dict(orient="records"),
        "shap_units": getattr(explainer, "units", "unknown"),
        "base_value": float(explainer.base_value),
    }


def get_prediction_context():
    """Return the latest saved prediction context."""

    return st.session_state.get("assistant_context")


def format_prediction_context():
    """Format the latest prediction for the AI assistant."""

    context = get_prediction_context()

    if not context:
        return (
            "No previous prediction is available. "
            "Answer using general credit education only. "
            "Do not invent customer data or prediction results."
        )

    lines = [
        "LATEST CREDITLENS MODEL PREDICTION",
        f"Model: {context['model_name']}",
        f"Risk score: {context['score']:.4f}",
        f"Risk band: {context['band']}",
        "",
        "CUSTOMER INPUTS:"
    ]

    for feature, value in context["inputs"].items():
        lines.append(f"{feature}: {value}")

    lines.extend([
        "",
        "TOP SHAP FEATURES:"
    ])

    for item in context["shap"][:10]:
        lines.append(
            f"{item['feature']}: "
            f"value={item['feature_value']}, "
            f"SHAP={item['shap_value']:.5f}"
        )

    lines.extend([
        "",
        "LIME EXPLANATION:"
    ])

    for item in context["lime"][:10]:
        lines.append(
            f"{item['rule']}: weight={item['weight']:.5f}"
        )

    lines.extend([
        "",
        f"SHAP units: {context['shap_units']}",
        f"SHAP base value: {context['base_value']}",
        "",
        "IMPORTANT:",
        "- This is an educational prototype.",
        "- The model score is not a calibrated default probability.",
        "- SHAP and LIME describe model behavior, not proven causes.",
        "- Do not guarantee credit approval or rejection.",
        "- Salary is not an input to this risk model."
    ])

    return "\n".join(lines)


def clear_prediction_context():
    """Clear the saved prediction context."""

    st.session_state.pop("assistant_context", None)

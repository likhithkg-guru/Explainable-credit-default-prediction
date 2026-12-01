
import streamlit as st

from assistant_context import format_prediction_context
from llm_client import ask_gemini


def assistant_page():

    st.title("🤖 AI Credit Assistant")

    st.caption(
        "Your AI-powered guide to understanding credit risk "
        "and financial concepts."
    )

    st.info(
        "Educational assistant only. CreditLens is not a credit "
        "decision system. Avoid entering personal or sensitive "
        "financial information."
    )

    # Check whether a prediction is available
    prediction_exists = (
        st.session_state.get("assistant_context") is not None
    )

    if prediction_exists:
        st.success(
            "Latest prediction found! The assistant can explain "
            "your model output and explanations."
        )
    else:
        st.warning(
            "No prediction found yet. You can still ask general "
            "credit education questions."
        )

    # Initialize chat history
    if "assistant_chat_history" not in st.session_state:
        st.session_state["assistant_chat_history"] = []

    # Suggested questions
    st.subheader("💡 Suggested Questions")

    suggestions = [
        "Explain my credit risk prediction.",
        "What does SHAP explain?",
        "What is the difference between SHAP and LIME?",
        "How can repayment history affect credit risk?",
        "What is credit utilization?"
    ]

    for question in suggestions:
        if st.button(question, key=f"suggestion_{question}"):
            st.session_state["assistant_pending_question"] = question

    st.divider()

    # Display previous messages
    for message in st.session_state["assistant_chat_history"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    user_question = st.chat_input(
        "Ask anything about your credit prediction..."
    )

    if user_question:
        st.session_state["assistant_pending_question"] = user_question

    # Process a submitted question
    question = st.session_state.pop(
        "assistant_pending_question", None
    )

    if question:
        st.session_state["assistant_chat_history"].append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        context = format_prediction_context()

        with st.chat_message("assistant"):
            with st.spinner("CreditLens AI is thinking..."):
                answer = ask_gemini(
                    question=question,
                    context=context,
                    chat_history=st.session_state[
                        "assistant_chat_history"
                    ][:-1]
                )

            st.markdown(answer)

        st.session_state["assistant_chat_history"].append({
            "role": "assistant",
            "content": answer
        })

    # Clear chat button
    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state["assistant_chat_history"] = []
        st.session_state.pop("assistant_pending_question", None)
        st.rerun()

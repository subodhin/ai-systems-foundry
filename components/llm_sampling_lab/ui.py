
import streamlit as st
import pandas as pd

from components.llm_sampling_lab.sampling import (
    TOKENS,
    LOGITS,
    softmax,
    apply_top_k,
    apply_top_p,
    sample_token
)


def render_sampling_lab():

    st.header("LLM Sampling Lab")

    st.write(
        "Experiment with temperature, Top-K and Top-P "
        "to understand LLM token selection."
    )

    st.info(
        "Educational simulator using predefined token probabilities."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        temperature = st.slider(
            "Temperature",
            0.1, 2.0, 1.0, 0.1
        )

    with col2:
        top_k_enabled = st.checkbox("Enable Top-K", value=True)
        top_k = st.slider("Top-K", 1, len(TOKENS), 3)

    with col3:
        top_p_enabled = st.checkbox("Enable Top-P", value=True)
        top_p = st.slider("Top-P", 0.1, 1.0, 0.8, 0.05)

    original_probabilities = softmax(LOGITS, temperature)

    final_probabilities = original_probabilities.copy()

    if top_k_enabled:
        final_probabilities = apply_top_k(
            final_probabilities, top_k
        )

    if top_p_enabled:
        final_probabilities = apply_top_p(
            final_probabilities, top_p
        )

    dataframe = pd.DataFrame({
        "Token": TOKENS,
        "Before Filtering": original_probabilities,
        "After Filtering": final_probabilities
    })

    st.subheader("Token Probability Distribution")

    st.bar_chart(dataframe.set_index("Token"))

    st.dataframe(dataframe, use_container_width=True)

    surviving_tokens = sum(
        probability > 0 for probability in final_probabilities
    )

    st.metric(
        "Remaining Candidate Tokens",
        surviving_tokens
    )

    st.subheader("Generate Next Token")

    if st.button("Sample Token"):

        selected_token = sample_token(
            TOKENS, final_probabilities
        )

        st.success(
            f"Selected next token: {selected_token}"
        )

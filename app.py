import streamlit as st

from pipeline.pipeline import run_research_pipeline

st.set_page_config(page_title="Multi-Agent Research Assistant", page_icon="🔎")

st.title("🔎 Multi-Agent Research Assistant")
st.caption(
    "The search agent finds sources, the reader agent reads the top one in "
    "full, the writer drafts a report, and the critic reviews it."
)

topic = st.text_input("Research topic", placeholder="What is LangGraph?")
run_clicked = st.button("Run Research", type="primary", disabled=not topic.strip())

if run_clicked:
    try:
        with st.spinner("Searching, reading, writing, and reviewing..."):
            result = run_research_pipeline(topic.strip())
    except Exception as e:
        st.error(f"The pipeline failed: {e}")
    else:
        st.subheader("Report")
        st.markdown(result["report"])

        st.subheader("Critique")
        st.markdown(result["feedback"])

        with st.expander("Search agent notes"):
            st.markdown(result["search_results"])

        with st.expander("Scrape agent notes"):
            st.markdown(result["scraped_content"])

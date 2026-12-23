import os
from datetime import date

# Switch off CrewAI's tracking and tracing prompts (must be set before importing crewai)
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
os.environ["CREWAI_TRACING_ENABLED"] = "false"

import streamlit as st

from research_agent import run_research

st.set_page_config(page_title="AI Research Agent", page_icon="🔎")
st.title("🔎 AI Research Agent")
st.write("Enter a topic. The agent searches the web and writes a report.")


def get_api_key():
    """Read the Groq key from Streamlit secrets. It is never written in the code."""
    try:
        return st.secrets["GROQ_API_KEY"]
    except (KeyError, FileNotFoundError):
        return None


api_key = get_api_key()
if not api_key:
    st.error("GROQ_API_KEY is missing. Add it in your app's Settings → Secrets.")
    st.stop()

topic = st.text_input("Research topic", placeholder="e.g. Solar energy in Pakistan")

if st.button("Write report", type="primary"):
    if not topic.strip():
        st.warning("Please enter a topic first.")
    else:
        with st.spinner("Researching... this can take a minute or two."):
            try:
                st.session_state.report = run_research(topic.strip(), api_key)
                st.session_state.topic = topic.strip()
            except Exception as error:
                if "rate_limit" in str(error).lower() or "ratelimit" in str(error).lower():
                    st.error("Groq's free limit was reached. Wait a minute and try again.")
                else:
                    st.error(f"Something went wrong: {error}")

# session_state keeps the report on screen when the page reruns (e.g. after download)
if "report" in st.session_state:
    st.divider()
    st.markdown(st.session_state.report)
    st.download_button(
        "Download report",
        data=st.session_state.report,
        file_name=f"report-{date.today()}.md",
        mime="text/markdown",
    )
    st.caption("AI can make mistakes. Check important facts using the source links.")

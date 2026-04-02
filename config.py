import os
import streamlit as st

ANTHROPIC_API_KEY = st.secrets.get("ANTHROPIC_API_KEY", os.getenv("ANTHROPIC_API_KEY"))
DEFAULT_MODEL = "claude-haiku-4-5"
MAX_TOKENS = 4096
BATCH_SIZE = 10
MAX_RESPONSE_LENGTH = 2000

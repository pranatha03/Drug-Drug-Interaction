"""Photo of a strip or box -> ingredient names -> patient confirms -> exact match to the model's drug list."""
import streamlit as st

import llm
from chatbot import ALIASES


def photo_picker(engine):
    """Returns (question or None, names that could not be checked)."""
    with st.expander("Upload photos of your medicine strips or boxes"):
        st.caption("Photos are sent to Google Gemini. Leave out names and prescriptions.")
        files = st.file_uploader("Photos showing the ingredient names", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
        if st.button("Read names", disabled=not files):
            names = []
            with st.spinner("Reading the photos…"):
                for f in files:
                    found = llm.read_names(f.getvalue(), f.type)
                    if found:
                        names += found
                    else:
                        st.warning(f"Could not read {f.name}. Type its ingredient names in the box below.")
            st.session_state.photo_names = "\n".join(dict.fromkeys(names))
        if "photo_names" not in st.session_state:
            return None, []
        text = st.text_area("Check these against your strips and correct them (one per line)", key="photo_names")
        if not st.button("These are correct, show results"):
            return None, []
        matched, unchecked = [], []
        for name in (n.strip().upper() for n in text.splitlines() if n.strip()):
            drug = ALIASES.get(name, name)  # exact match only: no spelling guesses from a photo
            if drug in engine.vocab:
                matched.append(drug)
            else:
                unchecked.append(name)
        matched = list(dict.fromkeys(matched))
        if len(matched) < 2:
            st.error(f"At least 2 recognised medicines are needed. Recognised: {', '.join(matched) or 'none'}. "
                     f"Not checked: {', '.join(unchecked) or 'none'}.")
            return None, []
        return f"What problems are reported with {', '.join(matched)}", unchecked

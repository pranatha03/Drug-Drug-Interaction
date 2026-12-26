import streamlit as st

import llm
import ui
from photo_input import photo_picker

EXAMPLES = {
    "What problems are reported?": "What problems are reported with Humira, methotrexate and rituximab for a 60 year old woman?",
    "Which medicine matters most?": "Which medicine matters most?",
    "Patterns in the reports": "Show patterns in the reports for this combination",
    "Do they interact?": "Do any of these medicines interact?",
    "Patient groups": "What do the patient groups look like?",
    "How does this work?": "How does this work?",
}
GLOSSARY = {
    "Report": "A note sent to the US FDA by a patient, doctor or company when someone had a problem while taking a medicine. A report does not prove the medicine caused the problem.",
    "Neural network": "A kind of AI model that learns patterns from many examples. Here it learned from about 40,000 reports.",
    "“about 28 in 100”": "Out of 100 reports like this one, about 28 mention that problem. It is not your personal chance.",
    "Pattern / “times as often”": "How much more often a problem is mentioned with a group of medicines than in an average report.",
    "Patient groups (clusters)": "Groups of reports that look alike (similar age, number of medicines, problems). Found automatically by an algorithm.",
    "DDInter": "A public database of known interactions between pairs of medicines.",
    "Disease-like terms": "Some reported ‘problems’ are really the illness the medicine treats (e.g. ‘rheumatoid arthritis’). I hide these in simple mode.",
}


def render(engine):
    ui.hero("Ask the model", "Describe the medicines in your own words, or pick them from a list. Answers come from the project's data, not from guesswork.")
    plain = st.toggle("Explain in simple words", value=True,
                      help="Turn off to see technical terms, probabilities and the full tables.")
    ui.note("Experimental student project built on public FDA adverse-event reports. It is <b>not medical advice</b> and it does not tell you "
            "your own risk. Always ask a doctor or pharmacist about your medicines.", warn=True)

    use_ai = st.toggle("Explain with AI", value=False,
                       help="Sends your question and the result to Google Gemini, an outside AI service. Do not type names or other personal details.")
    if "chat" not in st.session_state:
        st.session_state.chat = [{"role": "assistant", "content": engine._pgreet({}, "") if plain else engine._greet({}, "")}]
        st.session_state.ctx = None
    if st.button("🗑️ Clear chat", key="clear_chat"):
        del st.session_state["chat"]; st.rerun()

    pending, unchecked = photo_picker(engine)
    with st.expander("Pick medicines from a list (no typing needed)"):
        meds = st.multiselect("Medicines (choose 2 or more)", engine.vocab, key="pick_meds")
        c1, c2 = st.columns(2)
        age = c1.number_input("Age (0 = unknown)", 0, 110, 0, key="pick_age")
        sex = c2.radio("Sex", ["Female", "Male", "Prefer not to say"], horizontal=True, key="pick_sex")
        if st.button("Show what reports say", disabled=len(meds) < 2):
            who = ({"Female": "woman", "Male": "man"}.get(sex, "person"))
            pending = f"What problems are reported with {', '.join(meds)}" + (f" for a {age} year old {who}" if age else f" for a {who}")
    with st.expander("What do these words mean?"):
        for k, v in GLOSSARY.items():
            st.markdown(f"**{k}** — {v}")

    cols, clicked = st.columns(3), None
    for i, (label, q) in enumerate(EXAMPLES.items()):
        if cols[i % 3].button(label, width="stretch", key=f"ex_{i}"):
            clicked = q

    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    q = st.chat_input("Type medicines, e.g. “paracetamol, codeine and tramadol, 70 year old man”") or pending or clicked
    if q:
        with st.chat_message("user"):
            st.markdown(q)
        with st.spinner("Checking the reports…"):
            answer, st.session_state.ctx = engine.reply(q, st.session_state.ctx, plain=plain)
        with st.chat_message("assistant"):
            if unchecked and q == pending:
                answer = f"**Not checked (not in this app's drug list): {', '.join(unchecked)}**\n\n{answer}"
            if llm.URGENT.search(q):
                answer = llm.URGENT_MSG
                st.error(answer)
            else:
                simple = llm.simplify(q, answer) if use_ai and plain else None
                if simple:
                    with st.expander("Original result from the project's data"):
                        st.markdown(answer)
                    answer = simple + "\n\n_Written by AI from the project's results. It can make mistakes._"
                elif use_ai and plain:
                    st.caption("The AI explanation is unavailable, so this is the original result.")
                st.markdown(answer)
        st.session_state.chat += [{"role": "user", "content": q}, {"role": "assistant", "content": answer}]

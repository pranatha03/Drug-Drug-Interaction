"""Rewrites the engine's answer in simple language. The LLM adds no facts of its own."""
import base64
import re
import requests
import streamlit as st

URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
MODEL = "gemini-3.1-flash-lite"

SYSTEM = """You explain a drug-combination report to a patient with no medical training.
Rules:
- Use ONLY the facts in RESULT. Never add side effects, interactions, causes or advice from your own knowledge.
- Keep every number, medicine name and severity level exactly as given.
- Say which medicines were checked. If the patient named one that is not in RESULT, say it was NOT checked.
- Never say a medicine or combination is safe. Never tell the patient to start, stop or change a dose.
- Report counts are not the patient's personal risk.
- Use short sentences and everyday words, under 180 words, in the patient's language.
- End by telling them to ask a doctor or pharmacist."""

URGENT = re.compile(r"chest pain|can'?t breathe|cannot breathe|difficulty breathing|unconscious|fainted|seizure|overdose|"
                    r"took too (many|much)|swelling of (the )?(face|throat|tongue)|severe bleeding|suicid|kill myself", re.I)
URGENT_MSG = ("**This may be an emergency. Call your local emergency number (112 in India) or go to the nearest "
              "hospital now.** Do not wait for this app.")


def simplify(question, result):
    """Returns the simple version, or None so the caller can show the original result."""
    try:
        r = requests.post(URL, timeout=30, headers={"Authorization": f"Bearer {st.secrets['GEMINI_API_KEY']}"}, json={
            "model": MODEL, "temperature": 0.2, "reasoning_effort": "low", "max_completion_tokens": 1500,
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": f"PATIENT QUESTION:\n{question}\n\nRESULT:\n{result}"}]})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip() or None
    except Exception as e:
        print("LLM unavailable:", type(e).__name__, e)
        return None


READ = ("This is a photo of a medicine strip or box. List only the active ingredient (generic) names printed on it, "
        "one per line, without strengths or salt words. Do not guess from the brand name, colour or shape. "
        "If no ingredient name is clearly readable, reply NONE.")


def read_names(image_bytes, mime):
    """Returns the ingredient names read from one photo, [] if unreadable, None if the service failed."""
    try:
        data = f"data:{mime};base64,{base64.b64encode(image_bytes).decode()}"
        r = requests.post(URL, timeout=60, headers={"Authorization": f"Bearer {st.secrets['GEMINI_API_KEY']}"}, json={
            "model": MODEL, "temperature": 0,
            "messages": [{"role": "user", "content": [{"type": "text", "text": READ},
                                                      {"type": "image_url", "image_url": {"url": data}}]}]})
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"]
        return [n for line in text.splitlines() if (n := line.strip(" -*•.").upper()) and n != "NONE"]
    except Exception as e:
        print("Photo reading failed:", type(e).__name__, e)
        return None

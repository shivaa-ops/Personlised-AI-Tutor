import os

import google.generativeai as genai
from dotenv import load_dotenv

try:
    import sympy as sp
except ImportError:
    sp = None

try:
    from pint import UnitRegistry
except ImportError:
    UnitRegistry = None

try:
    from pptx import Presentation
except ImportError:
    Presentation = None

try:
    from gtts import gTTS
except ImportError:
    gTTS = None

try:
    from streamlit_mic_recorder import mic_recorder
except ImportError:
    mic_recorder = None

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "").strip()
if GOOGLE_API_KEY:
    genai.configure(api_key=GOOGLE_API_KEY)

DB_FAISS_PATH = "faiss_index_turbo"
NOTES_FILE_PATH = "notes_store.json"
SECTIONS_ROOT_PATH = "sections_data"
DEFAULT_SECTION_ID = "general"
SECTION_INDEX_DIRNAME = "faiss_index"
SECTION_NOTES_FILENAME = "notes_store.json"
SECTION_META_FILENAME = "meta.json"
SECTION_QUIZ_HISTORY_FILENAME = "quiz_history.json"

DEFAULT_USER_PROFILE = {
    "difficulty": "medium",
    "level": "intermediate",
    "style": "balanced",
    "goal": "exam-prep",
}

UNIT_SYNONYMS = {
    "ohm": "ohm",
    "ohms": "ohm",
    "omega": "ohm",
    "volt": "volt",
    "volts": "volt",
    "amp": "ampere",
    "amps": "ampere",
    "sec": "second",
    "secs": "second",
    "hr": "hour",
    "hrs": "hour",
}

if UnitRegistry is not None:
    UREG = UnitRegistry()
else:
    UREG = None

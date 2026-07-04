import json
import os
import re
import shutil
import zipfile
from datetime import datetime

from config import (
    DEFAULT_SECTION_ID,
    DEFAULT_USER_PROFILE,
    SECTION_INDEX_DIRNAME,
    SECTION_META_FILENAME,
    SECTION_NOTES_FILENAME,
    SECTION_QUIZ_HISTORY_FILENAME,
    SECTIONS_ROOT_PATH,
)


def ensure_sections_root():
    os.makedirs(SECTIONS_ROOT_PATH, exist_ok=True)


def slugify(text):
    lowered = (text or "").strip().lower()
    cleaned = re.sub(r"[^a-z0-9]+", "-", lowered)
    cleaned = cleaned.strip("-")
    return cleaned or DEFAULT_SECTION_ID


def get_section_dir(section_id):
    ensure_sections_root()
    return os.path.join(SECTIONS_ROOT_PATH, section_id)


def get_section_meta_path(section_id):
    return os.path.join(get_section_dir(section_id), SECTION_META_FILENAME)


def get_section_index_path(section_id):
    return os.path.join(get_section_dir(section_id), SECTION_INDEX_DIRNAME)


def get_section_notes_path(section_id):
    return os.path.join(get_section_dir(section_id), SECTION_NOTES_FILENAME)


def get_section_quiz_history_path(section_id):
    return os.path.join(get_section_dir(section_id), SECTION_QUIZ_HISTORY_FILENAME)


def _read_json(path, default_value):
    if not os.path.exists(path):
        return default_value
    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except Exception:
        return default_value


def _write_json(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)


def create_section(section_name):
    ensure_sections_root()
    base = slugify(section_name)
    candidate = base
    suffix = 2

    while os.path.exists(get_section_dir(candidate)):
        candidate = f"{base}-{suffix}"
        suffix += 1

    section_dir = get_section_dir(candidate)
    os.makedirs(section_dir, exist_ok=True)

    meta = {
        "id": candidate,
        "name": section_name.strip() if section_name and section_name.strip() else candidate,
        "created_at": datetime.utcnow().isoformat(),
        "profile": dict(DEFAULT_USER_PROFILE),
        "progress": {
            "topic_scores": {},
            "recommended_difficulty": DEFAULT_USER_PROFILE["difficulty"],
        },
    }
    _write_json(get_section_meta_path(candidate), meta)
    return meta


def ensure_default_section():
    default_dir = get_section_dir(DEFAULT_SECTION_ID)
    if os.path.exists(default_dir):
        return
    create_section(DEFAULT_SECTION_ID)


def list_sections():
    ensure_sections_root()
    ensure_default_section()

    sections = []
    for section_id in os.listdir(SECTIONS_ROOT_PATH):
        section_dir = get_section_dir(section_id)
        if not os.path.isdir(section_dir):
            continue
        meta = get_section_meta(section_id)
        sections.append(meta)

    sections.sort(key=lambda item: item.get("created_at", ""), reverse=False)
    return sections


def get_section_meta(section_id):
    meta_path = get_section_meta_path(section_id)
    meta = _read_json(meta_path, {})

    if not isinstance(meta, dict) or not meta:
        meta = {
            "id": section_id,
            "name": section_id,
            "created_at": datetime.utcnow().isoformat(),
            "profile": dict(DEFAULT_USER_PROFILE),
            "progress": {
                "topic_scores": {},
                "recommended_difficulty": DEFAULT_USER_PROFILE["difficulty"],
            },
        }

    meta.setdefault("id", section_id)
    meta.setdefault("name", section_id)
    meta.setdefault("profile", dict(DEFAULT_USER_PROFILE))
    for key, value in DEFAULT_USER_PROFILE.items():
        meta["profile"].setdefault(key, value)
    meta.setdefault("progress", {"topic_scores": {}, "recommended_difficulty": DEFAULT_USER_PROFILE["difficulty"]})
    meta["progress"].setdefault("topic_scores", {})
    meta["progress"].setdefault("recommended_difficulty", DEFAULT_USER_PROFILE["difficulty"])

    _write_json(meta_path, meta)
    return meta


def update_section_profile(section_id, difficulty, level, style, goal):
    meta = get_section_meta(section_id)
    meta["profile"] = {
        "difficulty": difficulty,
        "level": level,
        "style": style,
        "goal": goal,
    }
    _write_json(get_section_meta_path(section_id), meta)
    return meta["profile"]


def update_topic_score(section_id, topic, score):
    meta = get_section_meta(section_id)
    topic_name = (topic or "general").strip().lower() or "general"

    topic_scores = meta["progress"].setdefault("topic_scores", {})
    history = topic_scores.get(topic_name, [])
    history.append(float(score))
    topic_scores[topic_name] = history[-5:]

    recent_scores = topic_scores[topic_name]
    avg_score = sum(recent_scores) / len(recent_scores)

    if avg_score >= 0.8:
        recommended = "hard"
    elif avg_score < 0.5:
        recommended = "easy"
    else:
        recommended = "medium"

    meta["progress"]["recommended_difficulty"] = recommended
    _write_json(get_section_meta_path(section_id), meta)
    return recommended


def get_effective_difficulty(section_id):
    meta = get_section_meta(section_id)
    explicit = (meta.get("profile", {}) or {}).get("difficulty", DEFAULT_USER_PROFILE["difficulty"])
    recommended = (meta.get("progress", {}) or {}).get("recommended_difficulty", explicit)

    if explicit == "adaptive":
        return recommended
    return explicit


def load_quiz_history(section_id):
    history_path = get_section_quiz_history_path(section_id)
    return _read_json(history_path, []) if os.path.exists(history_path) else []


def get_section_progress_summary(section_id):
    history = load_quiz_history(section_id)
    if not isinstance(history, list):
        history = []

    attempt_count = len(history)
    avg_score = 0.0
    if attempt_count:
        avg_score = sum(float(item.get("score", 0.0)) for item in history) / attempt_count

    latest = history[-1] if history else {}
    return {
        "attempt_count": attempt_count,
        "average_score": avg_score,
        "latest": latest,
    }


def export_section_to_zip(section_id, output_zip_path):
    section_dir = get_section_dir(section_id)
    if not os.path.isdir(section_dir):
        return False, "Section not found."

    parent = os.path.dirname(output_zip_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    with zipfile.ZipFile(output_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(section_dir):
            for name in files:
                full_path = os.path.join(root, name)
                rel_path = os.path.relpath(full_path, section_dir)
                archive_path = os.path.join(section_id, rel_path)
                zf.write(full_path, arcname=archive_path)
    return True, output_zip_path


def import_section_from_zip(zip_path):
    if not os.path.exists(zip_path):
        return False, "Zip file not found.", None

    ensure_sections_root()
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = [name for name in zf.namelist() if name and not name.endswith("/")]
        if not names:
            return False, "Zip has no files.", None

        top_parts = [name.split("/", 1)[0].strip() for name in names if "/" in name]
        if not top_parts:
            return False, "Zip must contain a top-level section folder.", None

        source_id = top_parts[0]
        target_id = source_id
        suffix = 2
        while os.path.exists(get_section_dir(target_id)):
            target_id = f"{source_id}-{suffix}"
            suffix += 1

        temp_extract_dir = os.path.join(SECTIONS_ROOT_PATH, f"_tmp_import_{datetime.utcnow().strftime('%Y%m%d%H%M%S')}")
        os.makedirs(temp_extract_dir, exist_ok=True)
        zf.extractall(temp_extract_dir)

    source_dir = os.path.join(temp_extract_dir, source_id)
    if not os.path.isdir(source_dir):
        shutil.rmtree(temp_extract_dir, ignore_errors=True)
        return False, "Zip structure is invalid.", None

    target_dir = get_section_dir(target_id)
    shutil.move(source_dir, target_dir)
    shutil.rmtree(temp_extract_dir, ignore_errors=True)

    meta = get_section_meta(target_id)
    if meta.get("id") != target_id:
        meta["id"] = target_id
        if meta.get("name") == source_id:
            meta["name"] = target_id
        _write_json(get_section_meta_path(target_id), meta)

    return True, "Section imported successfully.", target_id

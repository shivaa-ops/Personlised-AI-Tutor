import json
import os
from datetime import datetime

import streamlit as st

from config import NOTES_FILE_PATH
from sections_manager import get_section_notes_path


def resolve_notes_path(section_id=None):
    if section_id:
        return get_section_notes_path(section_id)
    return NOTES_FILE_PATH


def load_notes(section_id=None):
    notes_path = resolve_notes_path(section_id)
    if not os.path.exists(notes_path):
        if section_id and os.path.exists(NOTES_FILE_PATH):
            notes_path = NOTES_FILE_PATH
        else:
            return []

    try:
        with open(notes_path, "r", encoding="utf-8") as file:
            data = json.load(file)
            if isinstance(data, dict):
                return data.get("notes", [])
            return []
    except Exception:
        return []


def save_notes(notes, section_id=None):
    notes_path = resolve_notes_path(section_id)
    payload = {
        "format": "ai_tutor_notes_v1",
        "last_updated": datetime.utcnow().isoformat(),
        "notes": notes,
    }
    parent_dir = os.path.dirname(notes_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    with open(notes_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)


def add_note(title, content, tags, section_id=None):
    notes = load_notes(section_id)
    timestamp = datetime.utcnow().isoformat()
    notes.append(
        {
            "id": timestamp,
            "title": title.strip() if title else "Untitled",
            "content": content.strip(),
            "tags": [tag.strip() for tag in tags if tag.strip()],
            "created_at": timestamp,
        }
    )
    save_notes(notes, section_id)


def update_note(note_id, title, content, tags, section_id=None):
    notes = load_notes(section_id)
    updated = False
    for note in notes:
        if note.get("id") == note_id:
            note["title"] = title.strip() if title else "Untitled"
            note["content"] = content.strip()
            note["tags"] = [tag.strip() for tag in tags if tag.strip()]
            note["updated_at"] = datetime.utcnow().isoformat()
            updated = True
            break

    if updated:
        save_notes(notes, section_id)
    return updated


def delete_note(note_id, section_id=None):
    notes = load_notes(section_id)
    filtered_notes = [note for note in notes if note.get("id") != note_id]
    if len(filtered_notes) != len(notes):
        save_notes(filtered_notes, section_id)
        return True
    return False


def notes_to_markdown(notes):
    lines = ["# AI Tutor Notes", ""]
    for note in notes:
        lines.append(f"## {note.get('title', 'Untitled')}")
        lines.append("")
        lines.append(f"- Created: {note.get('created_at', 'Unknown')}")
        if note.get("updated_at"):
            lines.append(f"- Updated: {note.get('updated_at')}")
        tags = note.get("tags", [])
        if tags:
            lines.append(f"- Tags: {', '.join(tags)}")
        lines.append("")
        lines.append(note.get("content", ""))
        lines.append("")
    return "\n".join(lines)


def build_note_title_from_response(response_text):
    one_line = response_text.strip().split("\n")[0][:60]
    if one_line:
        return f"AI Reply: {one_line}"
    return "AI Reply"


def filter_notes(notes, keyword="", tag=""):
    keyword_lower = keyword.strip().lower()
    tag_lower = tag.strip().lower()
    filtered = []

    for note in notes:
        title = note.get("title", "")
        content = note.get("content", "")
        tags = note.get("tags", [])

        keyword_match = True
        if keyword_lower:
            keyword_match = keyword_lower in title.lower() or keyword_lower in content.lower()

        tag_match = True
        if tag_lower:
            tag_match = any(tag_lower in existing_tag.lower() for existing_tag in tags)

        if keyword_match and tag_match:
            filtered.append(note)

    return filtered


def get_unique_tags(notes):
    unique = set()
    for note in notes:
        for tag in note.get("tags", []):
            cleaned = tag.strip()
            if cleaned:
                unique.add(cleaned)
    return sorted(unique, key=lambda x: x.lower())


def clear_note_filters():
    st.session_state["notes_search_keyword"] = ""
    st.session_state["notes_tag_dropdown"] = "All Tags"
    st.session_state["notes_sort_order"] = "Newest"


def sort_notes(notes, sort_order):
    if sort_order == "Oldest":
        return sorted(notes, key=lambda note: note.get("created_at", ""))
    if sort_order == "Title A-Z":
        return sorted(notes, key=lambda note: note.get("title", "").lower())
    return sorted(notes, key=lambda note: note.get("created_at", ""), reverse=True)

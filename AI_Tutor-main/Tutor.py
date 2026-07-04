import os
import tempfile
from datetime import datetime

import streamlit as st

from audio_handler import synthesize_speech_bytes, transcribe_audio_payload
from chat_engine import user_input
from config import DB_FAISS_PATH, GOOGLE_API_KEY, Presentation, gTTS, mic_recorder
from document_loaders import get_text_chunks, get_training_items, train_and_save_model
from notes_manager import (
    add_note,
    build_note_title_from_response,
    clear_note_filters,
    delete_note,
    filter_notes,
    get_unique_tags,
    load_notes,
    notes_to_markdown,
    sort_notes,
    update_note,
)
from quiz_engine import append_quiz_history, evaluate_quiz_attempt, generate_quiz
from sections_manager import (
    create_section,
    export_section_to_zip,
    get_effective_difficulty,
    get_section_index_path,
    get_section_meta,
    get_section_progress_summary,
    import_section_from_zip,
    load_quiz_history,
    list_sections,
    update_section_profile,
    update_topic_score,
)


def _section_labels(section_items):
    return {item["id"]: item.get("name", item["id"]) for item in section_items}


def _init_defaults():
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "last_voice_audio_id" not in st.session_state:
        st.session_state.last_voice_audio_id = None
    if "talk_mode_enabled" not in st.session_state:
        st.session_state.talk_mode_enabled = True
    if "auto_speak_replies" not in st.session_state:
        st.session_state.auto_speak_replies = True


def _messages_key(section_id):
    return f"messages_{section_id}"


def _quiz_key(section_id):
    return f"quiz_payload_{section_id}"


def _quiz_answers_key(section_id):
    return f"quiz_answers_{section_id}"


def _safe_option_index(options, value, fallback=0):
    try:
        return options.index(value)
    except ValueError:
        return fallback


def main():
    st.set_page_config(page_title="Turbo AI Tutor", page_icon="⚡", layout="wide")
    st.header("⚡ Turbo AI Tutor")
    st.caption("Section-based learning: upload, chat, quiz, and notes per section.")

    _init_defaults()

    section_items = list_sections()
    labels = _section_labels(section_items)

    with st.sidebar:
        st.title("📁 Sections")
        section_ids = [item["id"] for item in section_items]
        default_idx = 0
        selected_section_id = st.selectbox(
            "Active section",
            options=section_ids,
            format_func=lambda sid: labels.get(sid, sid),
            index=default_idx,
            key="active_section_id",
        )

        with st.expander("Create New Section", expanded=False):
            new_section_name = st.text_input("Section name", key="new_section_name")
            if st.button("Create Section"):
                if new_section_name.strip():
                    created = create_section(new_section_name.strip())
                    st.success(f"Section created: {created.get('name')}")
                    st.rerun()
                else:
                    st.warning("Please enter a section name.")

        section_meta = get_section_meta(selected_section_id)
        recommended_diff = (section_meta.get("progress", {}) or {}).get("recommended_difficulty", "medium")
        profile = (section_meta.get("profile", {}) or {}).copy()

        st.divider()
        st.subheader("👤 Personalization")
        difficulty = st.selectbox(
            "Difficulty",
            options=["easy", "medium", "hard", "adaptive"],
            index=_safe_option_index(["easy", "medium", "hard", "adaptive"], profile.get("difficulty", "medium"), 1),
            key="profile_difficulty",
        )
        level = st.selectbox(
            "Level",
            options=["beginner", "intermediate", "advanced"],
            index=_safe_option_index(["beginner", "intermediate", "advanced"], profile.get("level", "intermediate"), 1),
            key="profile_level",
        )
        style = st.selectbox(
            "Explanation style",
            options=["simple", "balanced", "deep"],
            index=_safe_option_index(["simple", "balanced", "deep"], profile.get("style", "balanced"), 1),
            key="profile_style",
        )
        goal = st.selectbox(
            "Learning goal",
            options=["exam-prep", "conceptual", "problem-solving", "revision"],
            index=_safe_option_index(["exam-prep", "conceptual", "problem-solving", "revision"], profile.get("goal", "exam-prep"), 0),
            key="profile_goal",
        )
        st.caption(f"Recommended (from quiz performance): {recommended_diff}")
        if st.button("Save Profile"):
            update_section_profile(selected_section_id, difficulty, level, style, goal)
            st.success("Profile saved for this section.")

        st.divider()
        st.title("📚 Material")
        uploaded_docs = st.file_uploader(
            "Upload PDF/PPT/Images",
            accept_multiple_files=True,
            type=["pdf", "ppt", "pptx", "png", "jpg", "jpeg", "webp"],
        )
        if Presentation is None:
            st.caption("Install PPT support: pip install python-pptx")
        if not GOOGLE_API_KEY:
            st.caption("Add GOOGLE_API_KEY to .env for image/handwritten understanding.")

        section_index_path = get_section_index_path(selected_section_id)
        legacy_available = selected_section_id == "general" and os.path.exists(DB_FAISS_PATH)
        if os.path.exists(section_index_path) or legacy_available:
            st.success("Section brain loaded.")
        else:
            st.info("Upload and train this section to start grounded chat.")

        if st.button("Read & Train This Section"):
            if uploaded_docs:
                with st.spinner("Processing section material..."):
                    training_items = get_training_items(uploaded_docs)
                    text_chunks = get_text_chunks(training_items)
                    for chunk in text_chunks:
                        chunk.setdefault("metadata", {})["section_id"] = selected_section_id
                    if not text_chunks:
                        st.warning("No readable content found. Try clearer files.")
                        st.stop()
                    train_and_save_model(text_chunks, index_path=section_index_path)
                    st.success("Section training complete.")
                    st.rerun()
            else:
                st.warning("Please select files first.")

        with st.expander("Share / Import", expanded=False):
            export_state_key = f"export_zip_bytes_{selected_section_id}"

            if st.button("Prepare Section ZIP"):
                with tempfile.TemporaryDirectory() as tmp_dir:
                    zip_path = os.path.join(tmp_dir, f"{selected_section_id}.zip")
                    ok, result = export_section_to_zip(selected_section_id, zip_path)
                    if ok:
                        with open(result, "rb") as file:
                            st.session_state[export_state_key] = file.read()
                        st.success("ZIP prepared.")
                    else:
                        st.error(str(result))

            if st.session_state.get(export_state_key):
                st.download_button(
                    label="Download Section ZIP",
                    data=st.session_state[export_state_key],
                    file_name=f"{selected_section_id}_section.zip",
                    mime="application/zip",
                    key=f"download_zip_{selected_section_id}",
                )

            import_zip = st.file_uploader("Import section ZIP", type=["zip"], key="import_section_zip")
            if st.button("Import ZIP as New Section"):
                if import_zip is None:
                    st.warning("Choose a zip file first.")
                else:
                    with tempfile.TemporaryDirectory() as tmp_dir:
                        temp_zip_path = os.path.join(tmp_dir, import_zip.name)
                        with open(temp_zip_path, "wb") as file:
                            file.write(import_zip.getbuffer())
                        ok, message, _ = import_section_from_zip(temp_zip_path)
                        if ok:
                            st.success(message)
                            st.rerun()
                        else:
                            st.error(message)

    section_meta = get_section_meta(selected_section_id)
    section_profile = section_meta.get("profile", {})
    effective_difficulty = get_effective_difficulty(selected_section_id)
    section_index_path = get_section_index_path(selected_section_id)
    if selected_section_id == "general" and not os.path.exists(section_index_path) and os.path.exists(DB_FAISS_PATH):
        section_index_path = DB_FAISS_PATH

    messages_key = _messages_key(selected_section_id)
    if messages_key not in st.session_state:
        st.session_state[messages_key] = []
    messages = st.session_state[messages_key]

    def handle_prompt(prompt_text):
        st.chat_message("user").markdown(prompt_text)
        messages.append({"role": "user", "content": prompt_text})

        with st.spinner("Thinking..."):
            response_payload = user_input(
                prompt_text,
                section_index_path=section_index_path,
                user_profile=section_profile,
                effective_difficulty=effective_difficulty,
                strict_section_only=False,
            )

        response = response_payload.get("answer", "")
        citations = response_payload.get("citations", [])
        source_mode = response_payload.get("source_mode", "unknown")
        confidence = response_payload.get("confidence", "low")

        with st.chat_message("assistant"):
            st.markdown(response)
            if citations:
                with st.expander("Sources used", expanded=False):
                    for item in citations:
                        st.markdown(f"- {item}")
            st.caption(f"Answer mode: {source_mode} | Confidence: {confidence}")
            if st.session_state.get("talk_mode_enabled") and st.session_state.get("auto_speak_replies"):
                spoken_audio = synthesize_speech_bytes(response)
                if spoken_audio:
                    st.audio(spoken_audio, format="audio/mp3", autoplay=True)
                elif gTTS is None:
                    st.caption("Install gTTS for voice replies: pip install gTTS")

        messages.append(
            {
                "role": "assistant",
                "content": response,
                "citations": citations,
                "source_mode": source_mode,
                "confidence": confidence,
            }
        )

    chat_tab, quiz_tab, notes_tab, dashboard_tab = st.tabs(["Chat", "Quiz", "Notes", "Dashboard"])

    with chat_tab:
        st.subheader(f"Section Chat: {labels.get(selected_section_id, selected_section_id)}")
        st.caption(f"Difficulty in use: {effective_difficulty}")

        with st.expander("Voice Controls", expanded=False):
            st.toggle("Enable voice mode", key="talk_mode_enabled")
            st.checkbox("Auto-play tutor voice", key="auto_speak_replies")

            if st.session_state.talk_mode_enabled:
                missing_dependencies = []
                if mic_recorder is None:
                    missing_dependencies.append("streamlit-mic-recorder")

                if missing_dependencies:
                    st.warning("Voice input needs: pip install " + " ".join(missing_dependencies))
                elif not GOOGLE_API_KEY:
                    st.warning("Voice input needs GOOGLE_API_KEY in .env")
                else:
                    voice_payload = mic_recorder(
                        start_prompt="Start recording",
                        stop_prompt="Stop recording",
                        just_once=True,
                        use_container_width=True,
                        key="tutor_voice_recorder",
                    )

                    if voice_payload:
                        voice_id = voice_payload.get("id")
                        if voice_id != st.session_state.last_voice_audio_id:
                            st.session_state.last_voice_audio_id = voice_id
                            transcript = transcribe_audio_payload(voice_payload)

                            if transcript.startswith("⚠️"):
                                st.warning(transcript)
                            elif transcript:
                                st.success(f"Heard: {transcript}")
                                edited_transcript = st.text_input("Edit before send", value=transcript, key="edited_transcript")
                                if st.button("Send Voice Prompt"):
                                    st.session_state.pending_prompt = edited_transcript
                                    st.rerun()
                            else:
                                st.info("I could not understand that recording. Please try again.")

                if gTTS is None:
                    st.caption("Install gTTS for voice replies: pip install gTTS")

        for idx, message in enumerate(messages):
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message["role"] == "assistant":
                    message_citations = message.get("citations", [])
                    if message_citations:
                        with st.expander("Sources used", expanded=False):
                            for item in message_citations:
                                st.markdown(f"- {item}")
                    if message.get("source_mode"):
                        st.caption(
                            f"Answer mode: {message.get('source_mode')} | Confidence: {message.get('confidence', 'low')}"
                        )
                    if st.button("Save This Reply to Section Notes", key=f"save_reply_{selected_section_id}_{idx}"):
                        add_note(
                            build_note_title_from_response(message["content"]),
                            message["content"],
                            ["ai-reply"],
                            section_id=selected_section_id,
                        )
                        st.success("Assistant reply saved.")
                    if st.session_state.get("talk_mode_enabled"):
                        if st.button("Speak This Reply", key=f"speak_reply_{selected_section_id}_{idx}"):
                            spoken_audio = synthesize_speech_bytes(message["content"])
                            if spoken_audio:
                                st.audio(spoken_audio, format="audio/mp3", autoplay=True)
                            elif gTTS is None:
                                st.warning("Install gTTS for voice replies: pip install gTTS")

        pending_prompt = st.session_state.get("pending_prompt")
        if pending_prompt:
            st.session_state.pending_prompt = None
            handle_prompt(pending_prompt)

        if prompt := st.chat_input("Ask a question from this section..."):
            handle_prompt(prompt)

    with quiz_tab:
        st.subheader("Personalized Quiz (Section Only)")
        st.caption("Quiz questions are generated from this section material only.")

        quiz_topic = st.text_input("Topic", placeholder="e.g., Ohm's law", key=f"quiz_topic_{selected_section_id}")
        quiz_difficulty = st.selectbox(
            "Quiz Difficulty",
            options=["easy", "medium", "hard"],
            index=["easy", "medium", "hard"].index(
                effective_difficulty if effective_difficulty in {"easy", "medium", "hard"} else "medium"
            ),
            key=f"quiz_diff_{selected_section_id}",
        )
        quiz_count = st.slider("Question count", min_value=3, max_value=10, value=5, key=f"quiz_count_{selected_section_id}")
        quiz_format = st.selectbox(
            "Question format",
            options=["mixed", "mcq", "short", "numerical"],
            key=f"quiz_format_{selected_section_id}",
        )

        if st.button("Generate Quiz", key=f"gen_quiz_{selected_section_id}"):
            payload = generate_quiz(
                section_id=selected_section_id,
                section_name=labels.get(selected_section_id, selected_section_id),
                section_index_path=section_index_path,
                topic=quiz_topic,
                difficulty=quiz_difficulty,
                question_count=quiz_count,
                question_format=quiz_format,
                user_profile=section_profile,
            )
            st.session_state[_quiz_key(selected_section_id)] = payload
            st.session_state[_quiz_answers_key(selected_section_id)] = {}

        quiz_payload = st.session_state.get(_quiz_key(selected_section_id), {})
        if quiz_payload:
            if quiz_payload.get("error"):
                st.error(quiz_payload["error"])
            else:
                st.success("Quiz ready. Submit your answers to get score and feedback.")
                answers_map = st.session_state.get(_quiz_answers_key(selected_section_id), {})

                for item in quiz_payload.get("questions", []):
                    qid = str(item.get("id"))
                    st.markdown(f"**Q{qid}. {item.get('question', '')}**")
                    if item.get("type") == "mcq" and item.get("options"):
                        option_value = st.radio(
                            f"Answer for Q{qid}",
                            options=item.get("options", []),
                            key=f"ans_{selected_section_id}_{qid}",
                        )
                        answers_map[qid] = option_value
                    else:
                        text_value = st.text_input(
                            f"Answer for Q{qid}",
                            key=f"ans_{selected_section_id}_{qid}",
                        )
                        answers_map[qid] = text_value

                st.session_state[_quiz_answers_key(selected_section_id)] = answers_map

                if st.button("Submit Quiz", key=f"submit_quiz_{selected_section_id}"):
                    result = evaluate_quiz_attempt(quiz_payload, answers_map)
                    append_quiz_history(selected_section_id, quiz_topic or "general", quiz_difficulty, result)
                    recommended = update_topic_score(selected_section_id, quiz_topic or "general", result.get("score", 0.0))

                    st.info(
                        f"Score: {result.get('correct', 0)}/{result.get('total', 0)} "
                        f"({result.get('score', 0.0) * 100:.1f}%). Recommended difficulty now: {recommended}"
                    )

                    for row in result.get("results", []):
                        status = "✅" if row.get("correct") else "❌"
                        st.markdown(
                            f"{status} Q{row.get('id')}: Your answer: {row.get('submitted')} | "
                            f"Expected: {row.get('expected')}"
                        )
                        if row.get("evaluation_note"):
                            st.caption(f"Check: {row.get('evaluation_note')}")
                        if row.get("explanation"):
                            st.caption(f"Explanation: {row.get('explanation')}")
                        if row.get("source"):
                            st.caption(f"Source: {row.get('source')}")

    with notes_tab:
        st.subheader(f"Section Notes: {labels.get(selected_section_id, selected_section_id)}")

        note_title = st.text_input("Title", placeholder="e.g., Unit 2 Summary")
        note_content = st.text_area("Your Notes", placeholder="Write your notes here...", height=140)
        note_tags_input = st.text_input("Tags (comma-separated)", placeholder="formula, revision")

        if st.button("Save Note"):
            if note_content.strip():
                parsed_tags = [part.strip() for part in note_tags_input.split(",") if part.strip()]
                add_note(note_title, note_content, parsed_tags, section_id=selected_section_id)
                st.success("Note saved in this section.")
                st.rerun()
            else:
                st.warning("Please write something before saving.")

        saved_notes = load_notes(section_id=selected_section_id)
        st.caption(f"Saved Notes: {len(saved_notes)}")

        filter_col, clear_col = st.columns([3, 1])
        with filter_col:
            notes_keyword = st.text_input("Search Notes", placeholder="Search title/content", key="notes_search_keyword")
        with clear_col:
            st.write("")
            st.button("Clear", on_click=clear_note_filters, key="clear_filters_btn")

        tag_options = ["All Tags"] + get_unique_tags(saved_notes)
        selected_tag = st.selectbox("Tag", options=tag_options, key="notes_tag_dropdown")
        sort_order = st.selectbox("Sort", options=["Newest", "Oldest", "Title A-Z"], key="notes_sort_order")
        effective_tag = "" if selected_tag == "All Tags" else selected_tag
        filtered_notes = filter_notes(saved_notes, notes_keyword, effective_tag)
        sorted_filtered_notes = sort_notes(filtered_notes, sort_order)

        if sorted_filtered_notes:
            note_options = {
                f"{note.get('title', 'Untitled')} ({note.get('created_at', '')[:19]})": note
                for note in sorted_filtered_notes
            }
            selected_label = st.selectbox("Select note", list(note_options.keys()), key="selected_note_label")
            selected_note = note_options[selected_label]

            edit_title = st.text_input("Edit Title", value=selected_note.get("title", ""), key="edit_note_title")
            edit_content = st.text_area("Edit Content", value=selected_note.get("content", ""), key="edit_note_content")
            edit_tags_input = st.text_input(
                "Edit Tags",
                value=", ".join(selected_note.get("tags", [])),
                key="edit_note_tags",
            )

            edit_col1, edit_col2 = st.columns(2)
            with edit_col1:
                if st.button("Update Selected Note"):
                    parsed_edit_tags = [part.strip() for part in edit_tags_input.split(",") if part.strip()]
                    changed = update_note(
                        selected_note.get("id"),
                        edit_title,
                        edit_content,
                        parsed_edit_tags,
                        section_id=selected_section_id,
                    )
                    if changed:
                        st.success("Note updated.")
                        st.rerun()
                    else:
                        st.warning("Could not update note.")
            with edit_col2:
                if st.button("Delete Selected Note"):
                    deleted = delete_note(selected_note.get("id"), section_id=selected_section_id)
                    if deleted:
                        st.success("Note deleted.")
                        st.rerun()
                    else:
                        st.warning("Could not delete note.")

            markdown_notes = notes_to_markdown(sorted_filtered_notes)
            st.download_button(
                label="Export Notes as Markdown",
                data=markdown_notes,
                file_name=f"notes_{selected_section_id}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.md",
                mime="text/markdown",
            )
        elif saved_notes:
            st.info("No notes matched your current filters.")
        else:
            st.info("No notes saved in this section yet.")

    with dashboard_tab:
        st.subheader(f"Section Dashboard: {labels.get(selected_section_id, selected_section_id)}")
        summary = get_section_progress_summary(selected_section_id)
        history = load_quiz_history(selected_section_id)

        metric_col1, metric_col2, metric_col3 = st.columns(3)
        metric_col1.metric("Quiz Attempts", summary.get("attempt_count", 0))
        metric_col2.metric("Average Score", f"{summary.get('average_score', 0.0) * 100:.1f}%")
        metric_col3.metric("Difficulty In Use", effective_difficulty)

        latest = summary.get("latest", {})
        if latest:
            st.caption(
                f"Latest quiz: topic={latest.get('topic', 'general')} | "
                f"difficulty={latest.get('difficulty', 'medium')} | "
                f"score={latest.get('score', 0.0) * 100:.1f}%"
            )

        topic_scores = (section_meta.get("progress", {}) or {}).get("topic_scores", {})
        if topic_scores:
            st.markdown("### Topic Mastery")
            for topic_name, scores in sorted(topic_scores.items(), key=lambda item: item[0]):
                avg_topic_score = (sum(scores) / len(scores)) if scores else 0.0
                st.progress(max(0.0, min(1.0, avg_topic_score)), text=f"{topic_name}: {avg_topic_score * 100:.1f}%")
        else:
            st.info("No topic mastery data yet. Submit at least one quiz.")

        if history:
            st.markdown("### Recent Quiz Attempts")
            rows = []
            for item in history[-10:]:
                rows.append(
                    {
                        "Time": item.get("timestamp", ""),
                        "Topic": item.get("topic", "general"),
                        "Difficulty": item.get("difficulty", "medium"),
                        "Score %": round(float(item.get("score", 0.0)) * 100, 2),
                        "Correct": item.get("correct", 0),
                        "Total": item.get("total", 0),
                    }
                )
            st.dataframe(rows, use_container_width=True)
        else:
            st.info("No quiz history yet for this section.")


if __name__ == "__main__":
    main()

import json
import os
import re
from datetime import datetime
from difflib import SequenceMatcher

from langchain_google_genai import ChatGoogleGenerativeAI

from document_loaders import load_vector_store_cached
from sections_manager import get_section_quiz_history_path


def _normalize_text(text):
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def _extract_number(text):
    match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(text or ""))
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def _fuzzy_match_score(a, b):
    return SequenceMatcher(None, _normalize_text(a), _normalize_text(b)).ratio()


def _is_correct_answer(question_type, expected, user_answer):
    expected_norm = _normalize_text(expected)
    user_norm = _normalize_text(user_answer)

    if not expected_norm:
        return False, "No expected answer available."
    if not user_norm:
        return False, "No answer submitted."

    if question_type == "mcq":
        is_match = user_norm == expected_norm
        return is_match, "Exact option match." if is_match else "Option mismatch."

    if question_type == "numerical":
        expected_num = _extract_number(expected_norm)
        user_num = _extract_number(user_norm)
        if expected_num is None or user_num is None:
            ratio = _fuzzy_match_score(expected_norm, user_norm)
            return ratio >= 0.88, f"Text similarity: {ratio:.2f}"

        baseline = abs(expected_num) if abs(expected_num) > 1e-9 else 1.0
        rel_err = abs(user_num - expected_num) / baseline
        return rel_err <= 0.03, f"Relative error: {rel_err:.3f}"

    ratio = _fuzzy_match_score(expected_norm, user_norm)
    return ratio >= 0.86, f"Text similarity: {ratio:.2f}"


def _extract_json(text):
    cleaned = (text or "").strip()
    fenced_match = re.search(r"```json\s*(\{.*?\}|\[.*?\])\s*```", cleaned, flags=re.DOTALL)
    if fenced_match:
        cleaned = fenced_match.group(1).strip()

    if not cleaned.startswith("{") and not cleaned.startswith("["):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]

    return json.loads(cleaned)


def _build_quiz_prompt(section_name, topic, difficulty, question_count, question_format, user_profile, context_text):
    profile = user_profile or {}
    level = profile.get("level", "intermediate")
    style = profile.get("style", "balanced")
    goal = profile.get("goal", "exam-prep")

    return f"""
You are creating a personalized quiz for one study section only.

Constraints:
- Use only the supplied context from section: {section_name}
- Topic focus: {topic}
- Difficulty: {difficulty}
- Learner level: {level}
- Explanation style: {style}
- Learning goal: {goal}
- Number of questions: {question_count}
- Question format: {question_format}

Return strict JSON in this schema:
{{
  "topic": "...",
  "difficulty": "...",
  "questions": [
    {{
      "id": 1,
      "type": "mcq|short|numerical",
      "question": "...",
      "options": ["A...", "B...", "C...", "D..."],
      "answer": "...",
      "explanation": "...",
      "source": "source citation text"
    }}
  ]
}}

Rules:
- For short/numerical, keep options as []
- Keep explanations concise and educational
- Ensure each question has source citation

Context:
{context_text}
""".strip()


def generate_quiz(
    section_id,
    section_name,
    section_index_path,
    topic,
    difficulty,
    question_count,
    question_format,
    user_profile=None,
):
    if not os.path.exists(section_index_path):
        return {"error": "This section is not trained yet."}

    vector_store = load_vector_store_cached(section_index_path)
    query = topic.strip() if topic and topic.strip() else "important concepts and formulas"
    docs = vector_store.max_marginal_relevance_search(query, k=min(max(question_count * 2, 6), 16), fetch_k=20)

    if not docs:
        return {"error": "No section documents found for quiz generation."}

    context_parts = []
    for doc in docs:
        metadata = getattr(doc, "metadata", {}) or {}
        source = metadata.get("source", "unknown source")
        location = metadata.get("location", "unknown location")
        chunk = metadata.get("chunk", "")
        context_parts.append(f"[{source} - {location} - chunk {chunk}]\n{doc.page_content}")
    context_text = "\n\n".join(context_parts)

    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)
    prompt = _build_quiz_prompt(
        section_name,
        topic or "general",
        difficulty,
        int(question_count),
        question_format,
        user_profile,
        context_text,
    )
    response = model.invoke(prompt)

    try:
        payload = _extract_json(str(response.content))
    except Exception as e:
        return {"error": f"Could not parse quiz JSON: {e}"}

    if not isinstance(payload, dict) or "questions" not in payload:
        return {"error": "Model returned invalid quiz payload."}

    payload.setdefault("topic", topic or "general")
    payload.setdefault("difficulty", difficulty)
    return payload


def evaluate_quiz_attempt(quiz_payload, answers_map):
    questions = quiz_payload.get("questions", [])
    if not questions:
        return {"score": 0.0, "correct": 0, "total": 0, "results": []}

    correct_count = 0
    results = []

    for question in questions:
        qid = str(question.get("id"))
        expected = str(question.get("answer", "")).strip()
        user_answer = str(answers_map.get(qid, "")).strip()
        qtype = str(question.get("type", "short")).strip().lower()

        is_correct, check_note = _is_correct_answer(qtype, expected, user_answer)
        if is_correct:
            correct_count += 1

        results.append(
            {
                "id": question.get("id"),
                "question": question.get("question", ""),
                "expected": expected,
                "submitted": answers_map.get(qid, ""),
                "correct": is_correct,
                "explanation": question.get("explanation", ""),
                "source": question.get("source", ""),
                "evaluation_note": check_note,
            }
        )

    total = len(questions)
    score = correct_count / total if total else 0.0
    return {"score": score, "correct": correct_count, "total": total, "results": results}


def append_quiz_history(section_id, topic, difficulty, eval_result):
    history_path = get_section_quiz_history_path(section_id)
    os.makedirs(os.path.dirname(history_path), exist_ok=True)

    if os.path.exists(history_path):
        try:
            with open(history_path, "r", encoding="utf-8") as file:
                history = json.load(file)
                if not isinstance(history, list):
                    history = []
        except Exception:
            history = []
    else:
        history = []

    history.append(
        {
            "timestamp": datetime.utcnow().isoformat(),
            "topic": topic or "general",
            "difficulty": difficulty,
            "score": float(eval_result.get("score", 0.0)),
            "correct": int(eval_result.get("correct", 0)),
            "total": int(eval_result.get("total", 0)),
        }
    )

    with open(history_path, "w", encoding="utf-8") as file:
        json.dump(history[-50:], file, indent=2, ensure_ascii=False)

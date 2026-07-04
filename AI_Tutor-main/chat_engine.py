import json
import os
import re
import urllib.parse
import urllib.request

from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from document_loaders import load_vector_store_cached
from solvers import (
    is_numerical_question,
    run_numeric_tool,
    solve_from_retrieved_equations,
)


def build_personalization_block(user_profile, effective_difficulty):
    profile = user_profile or {}
    level = profile.get("level", "intermediate")
    style = profile.get("style", "balanced")
    goal = profile.get("goal", "exam-prep")

    return (
        "Personalization:\n"
        f"- Learner level: {level}\n"
        f"- Explanation style: {style}\n"
        f"- Current difficulty: {effective_difficulty}\n"
        f"- Learning goal: {goal}\n"
        "Adjust tone, pacing, and depth accordingly."
    )


def build_mode_instructions(question, user_profile=None, effective_difficulty="medium"):
    personalization = build_personalization_block(user_profile, effective_difficulty)
    if is_numerical_question(question):
        return (
            "Treat this as a numerical/problem-solving question. Provide: Given, Required, "
            "Concept/Formula, Step-by-step Solution, and Final Answer with units. "
            "If retrieved context includes equations/formulas, prioritize those source equations first. "
            "If context is missing, state exactly what is missing.\n\n"
            f"{personalization}"
        )

    return (
        "Answer conceptually using the retrieved material first. Do not copy word-for-word unless asked. "
        "Synthesize in your own words and keep it educational. "
        "If context is insufficient, explicitly state that it is outside the provided notes but provide the answer using your own general knowledge.\n\n"
        f"{personalization}"
    )


def build_citations(docs):
    seen = set()
    citations = []
    for doc in docs:
        metadata = getattr(doc, "metadata", {}) or {}
        source = metadata.get("source", "unknown source")
        location = metadata.get("location", "unknown location")
        source_type = metadata.get("source_type", "unknown type")
        key = (source, location, source_type)
        if key in seen:
            continue
        seen.add(key)
        citations.append(f"{source} ({location}, {source_type})")
    return citations


def select_relevant_docs(vector_store, user_question):
    scored = vector_store.similarity_search_with_score(user_question, k=8)
    mmr_docs = vector_store.max_marginal_relevance_search(user_question, k=4, fetch_k=16)

    selected = []
    seen_content = set()

    if scored:
        best_score = scored[0][1]
        threshold = max(0.55, float(best_score) * 1.4)
        for doc, score in scored:
            if score <= threshold:
                signature = doc.page_content[:200]
                if signature not in seen_content:
                    seen_content.add(signature)
                    selected.append(doc)

    for doc in mmr_docs:
        signature = doc.page_content[:200]
        if signature not in seen_content:
            seen_content.add(signature)
            selected.append(doc)

    return selected[:8]


def generate_general_answer(user_question, mode_instructions):
    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)
    prompt = (
        "The user asked a question. No retrieved study material is available for this request. "
        "Answer clearly and accurately using general knowledge, and explicitly state this is outside notes.\n\n"
        f"Mode instructions: {mode_instructions}\n\n"
        f"Question: {user_question}"
    )
    response = model.invoke(prompt)
    return str(response.content)


def fetch_json_url(url, timeout=8):
    req = urllib.request.Request(url, headers={"User-Agent": "AI-Tutor/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def get_external_context_and_citations(user_question, max_items=2):
    citations = []
    snippets = []
    encoded_query = urllib.parse.quote(user_question)
    search_url = (
        "https://en.wikipedia.org/w/api.php?action=query&list=search"
        f"&srsearch={encoded_query}&format=json&srlimit={max_items}"
    )

    try:
        search_data = fetch_json_url(search_url)
        results = search_data.get("query", {}).get("search", [])
    except Exception:
        return "", []

    for result in results:
        title = result.get("title", "").strip()
        if not title:
            continue

        title_encoded = urllib.parse.quote(title)
        summary_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{title_encoded}"
        page_url = f"https://en.wikipedia.org/wiki/{title_encoded}"

        try:
            summary_data = fetch_json_url(summary_url)
            extract = (summary_data.get("extract") or "").strip()
            if extract:
                snippets.append(f"Title: {title}\nSummary: {extract}")
                citations.append(page_url)
        except Exception:
            continue

    return "\n\n".join(snippets), citations


def generate_external_fallback_answer(user_question, mode_instructions, external_context):
    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)
    prompt = (
        "You are answering from external trusted references because local notes were insufficient. "
        "Use only the provided external context. If context is still incomplete, state assumptions clearly.\n\n"
        f"Mode instructions: {mode_instructions}\n\n"
        f"External context:\n{external_context}\n\n"
        f"Question: {user_question}"
    )
    response = model.invoke(prompt)
    return str(response.content)


def build_tool_verification_block(tool_result, llm_answer):
    if not tool_result:
        return "", None

    llm_value = extract_first_number(llm_answer)
    tool_value = tool_result.get("value")
    mismatch_line = None

    if llm_value is not None and tool_value is not None:
        baseline = abs(tool_value) if abs(tool_value) > 1e-9 else 1.0
        relative_error = abs(llm_value - tool_value) / baseline
        if relative_error > 0.05:
            mismatch_line = (
                "Tool warning: LLM numeric result may differ from deterministic calculation. "
                "Please trust the verified value below."
            )

    unit_text = f" {tool_result['unit']}" if tool_result.get("unit") else ""
    verified_line = f"Verified value: {tool_result['value']:.10g}{unit_text}"
    details = tool_result.get("detail", "")
    block = "\n\nTool Verification:\n" + verified_line
    if tool_result.get("source"):
        block += f"\nEquation source: {tool_result['source']}"
    if details:
        block += f"\n{details}"
    if mismatch_line:
        block += f"\n{mismatch_line}"
    return block, mismatch_line


def extract_first_number(text):
    match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)
    if not match:
        return None
    try:
        return float(match.group(0))
    except ValueError:
        return None


def has_unit_token(text):
    unit_pattern = r"\b(v|volt|volts|a|amp|amps|ohm|ohms|w|watt|watts|hz|khz|mhz|ghz|m|cm|mm|km|s|sec|ms|kg|g|n|j|pa|bar|kwh|%)\b"
    return bool(re.search(unit_pattern, text, flags=re.IGNORECASE))


def validate_and_improve_answer(user_question, answer_text):
    if not is_numerical_question(user_question):
        return answer_text

    quality_notes = []
    lowered = answer_text.lower()

    if "final answer" not in lowered:
        quality_notes.append("Missing explicit 'Final Answer' section.")
    if "given" not in lowered:
        quality_notes.append("Missing 'Given' section.")
    if "required" not in lowered:
        quality_notes.append("Missing 'Required' section.")
    if not has_unit_token(answer_text):
        quality_notes.append("No clear units detected in result.")

    if not quality_notes:
        return answer_text

    notes_block = "\n".join(f"- {item}" for item in quality_notes)
    return (
        f"{answer_text}\n\n"
        "Quality Check (auto):\n"
        f"{notes_block}\n"
        "Please verify values/units from your class material if this is exam-critical."
    )


def get_conversational_chain():
    prompt_template = """
    You are an expert Professor/Tutor.

    Instructions:
    1. Use the context as your primary source.
    2. Explain concepts in your own words; avoid verbatim copying unless explicitly requested.
    3. Keep the answer educational and well-structured.
    4. If context is insufficient to answer the question, state that it is outside provided material but THEN proceed to answer using your general knowledge.
    5. Follow the mode instructions below.

    Mode Instructions:
    {mode_instructions}

    Context:
    {context}

    Question:
    {question}

    Answer:
    """
    model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question", "mode_instructions"])
    chain = load_qa_chain(model, chain_type="stuff", prompt=prompt)
    return chain


def build_confidence_label(source_mode, docs_count, mismatch_found):
    if source_mode == "notes-grounded" and docs_count >= 4 and not mismatch_found:
        return "high"
    if source_mode == "notes-grounded" and docs_count >= 1:
        return "medium"
    if source_mode in {"external-fallback", "general-fallback"}:
        return "low"
    return "low"


def user_input(
    user_question,
    section_index_path,
    user_profile=None,
    effective_difficulty="medium",
    strict_section_only=True,
):
    try:
        docs = []
        if os.path.exists(section_index_path):
            new_db = load_vector_store_cached(section_index_path)
            docs = select_relevant_docs(new_db, user_question)
            
        mode_instructions = build_mode_instructions(user_question, user_profile, effective_difficulty)
        numeric_tool_result = run_numeric_tool(user_question)

        if docs and is_numerical_question(user_question):
            source_equation_result = solve_from_retrieved_equations(user_question, docs)
            if source_equation_result:
                numeric_tool_result = source_equation_result

        if not docs and strict_section_only:
            if not os.path.exists(section_index_path):
                return {
                    "answer": "No trained material found for this section yet. Upload and train this section first.",
                    "citations": [],
                    "source_mode": "none",
                    "confidence": "low",
                }
            return {
                "answer": (
                    "I could not find enough evidence in this section's material. "
                    "Please upload more content for this section or ask a question tied to this section only."
                ),
                "citations": [],
                "source_mode": "section-insufficient",
                "confidence": "low",
            }

        if not docs:
            general_answer = generate_general_answer(user_question, mode_instructions)
            general_answer = validate_and_improve_answer(user_question, general_answer)
            verification_block, mismatch = build_tool_verification_block(numeric_tool_result, general_answer)
            return {
                "answer": f"This is outside the provided notes, but...\n\n{general_answer}{verification_block}",
                "citations": [],
                "source_mode": "general-fallback",
                "confidence": build_confidence_label("general-fallback", 0, bool(mismatch)),
            }

        chain = get_conversational_chain()
        response = chain(
            {
                "input_documents": docs,
                "question": user_question,
                "mode_instructions": mode_instructions,
            },
            return_only_outputs=True,
        )
        improved_answer = validate_and_improve_answer(user_question, response["output_text"])
        verification_block, mismatch = build_tool_verification_block(numeric_tool_result, improved_answer)
        return {
            "answer": improved_answer + verification_block,
            "citations": build_citations(docs),
            "source_mode": "notes-grounded",
            "confidence": build_confidence_label("notes-grounded", len(docs), bool(mismatch)),
        }
    except Exception as e:
        return {
            "answer": f"Error: {e}",
            "citations": [],
            "source_mode": "error",
            "confidence": "low",
        }

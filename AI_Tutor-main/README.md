# AI Tutor

An intelligent tutoring application built with Streamlit and Google's Gemini AI that provides personalized learning experiences through conversational Q&A, adaptive quizzes, and multimodal content processing.

## Overview

AI Tutor is an interactive educational platform that leverages large language models to deliver personalized tutoring across multiple learning sections. It combines document ingestion, semantic search, voice interaction, and quiz-based learning to create a comprehensive tutoring experience.

## Key Features

### 📚 Multimodal Content Ingestion
- **PDF Support**: Extract and process text from PDF documents
- **PowerPoint Support**: Parse PPTX presentations with text extraction
- **Image Recognition**: Process images and handwritten notes using Gemini vision capabilities
- **Text Embedding**: Convert all content into semantic embeddings using HuggingFace models

### 🎓 Section-Based Learning
- Organize learning into isolated sections (e.g., "Arduino", "General Physics")
- Each section maintains its own:
  - Vector knowledge base (FAISS indexes)
  - Notes repository
  - Quiz history and learner profiles
  - Personalized difficulty settings

### 🗣️ Voice Interaction
- **Speech-to-Text**: Transcribe microphone input using Google's audio processing
- **Text-to-Speech**: Convert AI responses to audio using gTTS
- Seamless voice conversation mode for hands-free learning

### 🧠 Personalized Learning
- Learner profiles with customizable:
  - Difficulty levels (easy, medium, hard)
  - Learning style (visual, analytical, balanced)
  - Learning goals (exam-prep, exploration, mastery)
  - Knowledge levels (beginner, intermediate, advanced)
- Adaptive difficulty based on quiz performance

### ✅ Intelligent Quiz System
- Automatic quiz generation from learned content
- Multiple question types support (MCQ, short-answer, numerical)
- Fuzzy matching for flexible answer evaluation
- Numerical verification using SymPy and Pint
- Quiz history and performance tracking
- Adaptive difficulty adjustment based on scores

### 🔢 Advanced Problem Solving
- **Deterministic Verification**: Validates numerical answers using symbolic math (SymPy)
- **Unit Handling**: Manages physical quantities and unit conversions (Pint)
- **Equation Extraction**: Identifies and solves equations from retrieved content
- **Unknown Variable Resolution**: Solves for unknown variables from given values

### 📖 Smart Content Retrieval
- Hybrid retrieval combining semantic search with Maximum Marginal Relevance (MMR)
- Source citations showing where answers originated
- Fallback to external sources (Wikipedia) when internal knowledge is insufficient
- Multiple answer modes:
  - **Notes-Grounded**: Answers based on uploaded materials
  - **General Fallback**: Using general LLM knowledge
  - **External Fallback**: From external web sources

## Project Architecture

### Core Modules

| Module | Purpose |
|--------|---------|
| **Tutor.py** | Main Streamlit entrypoint and UI orchestration |
| **config.py** | Configuration, API keys, paths, and default settings |
| **document_loaders.py** | Content ingestion (PDF, PPTX, images) and embedding generation |
| **chat_engine.py** | Conversational Q&A engine with personalization and retrieval |
| **quiz_engine.py** | Quiz generation, evaluation, and scoring logic |
| **audio_handler.py** | Speech transcription and synthesis |
| **notes_manager.py** | Note storage, filtering, tagging, and retrieval |
| **sections_manager.py** | Section lifecycle, metadata, and learner profiles |
| **solvers.py** | Numerical problem solving and verification |

### Data Structures

```
sections_data/
├── <section_id>/
│   ├── faiss_index/          # Vector database for semantic search
│   ├── notes_store.json       # Stored notes and annotations
│   ├── quiz_history.json      # Quiz attempts and scores
│   └── meta.json              # Section metadata and learner profile

faiss_index_turbo/            # Legacy global vector index
notes_store.json              # Global notes (legacy)
```

## Setup & Installation

### Prerequisites
- Python 3.8+
- Windows/Mac/Linux

### Installation Steps

1. **Clone or navigate to the project directory**
   ```bash
   cd "AI Tutor"
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure API Keys**
   Create a `.env` file in the project root with:
   ```
   GOOGLE_API_KEY=your_google_api_key_here
   ```
   
   Get your Google API key from [Google AI Studio](https://aistudio.google.com/app/apikey)

4. **Run the application**
   ```bash
   python -m streamlit run Tutor.py
   ```
   
   > Note: Use `python -m streamlit` instead of just `streamlit` for better Windows compatibility

### Dependencies

Core packages (see `requirements.txt`):
- **streamlit**: Web UI framework
- **langchain**: LLM orchestration
- **langchain-google-genai**: Gemini integration
- **google-generativeai**: Google AI models
- **faiss-cpu**: Vector similarity search
- **sentence-transformers**: Text embeddings
- **PyPDF2**: PDF processing
- **python-pptx**: PowerPoint processing
- **sympy**: Symbolic math and equation solving
- **pint**: Unit handling and conversions
- **gTTS**: Text-to-speech
- **streamlit-mic-recorder**: Microphone input

## Usage Guide

### Starting a Learning Session

1. **Select or Create a Section**: Choose an existing learning section or create a new one
2. **Upload Content**: Add PDFs, PowerPoints, or images to build the knowledge base
3. **Customize Profile**: Set your learning style, difficulty level, and goals
4. **Start Chatting**: Ask questions about your uploaded materials
5. **Take Quizzes**: Generate and attempt quizzes to test knowledge

### Features in Practice

**Conversational Q&A**
- Ask natural language questions about your uploaded content
- Get personalized explanations based on your learner profile
- Receive source citations for transparency

**Numerical Problems**
- Pose physics/math problems with given values
- Get step-by-step solutions with verification
- Automatic unit conversion and handling

**Voice Learning**
- Click the microphone to speak your question
- Hear AI responses in audio format
- Enable "Auto-speak replies" for continuous voice feedback

**Adaptive Learning**
- Take section-specific quizzes
- System adjusts difficulty based on performance
- Review quiz history and learner analytics

## Interaction Flow

```
User Input (Text/Voice)
    ↓
Query Processor (Detect question type)
    ↓
Vector Search (Retrieve relevant content)
    ├→ Notes-Grounded Mode (Answer from sources)
    ├→ Numerical Problem Mode (Solve with verification)
    ├→ General Q&A Mode (LLM fallback)
    └→ External Mode (Wikipedia fallback)
    ↓
Personalization Engine (Adjust based on learner profile)
    ↓
Response Generation (Gemini 2.5 Flash)
    ↓
Output (Text/Voice + Citations)
```

## Configuration

Key settings in `config.py`:

- **DB_FAISS_PATH**: Location of vector databases
- **SECTIONS_ROOT_PATH**: Directory for section data
- **DEFAULT_USER_PROFILE**: Initial learner settings
- **DEFAULT_SECTION_ID**: Primary section identifier

## Example Workflows

### Scenario 1: Physics Student
1. Upload physics textbook PDFs and lecture notes
2. Set difficulty to "intermediate" and goal to "exam-prep"
3. Ask numerical questions like "A 10Ω resistor with 12V supply, find current"
4. Take auto-generated quizzes on circuits
5. System increases difficulty as scores improve

### Scenario 2: Programming Learner
1. Upload Arduino documentation and tutorials
2. Ask conceptual questions: "Explain how interrupts work"
3. Get code examples from uploaded sources
4. Voice mode enabled for hands-free learning while coding

## Limitations & Notes

- Requires Google API key with Gemini access
- Voice features require microphone permissions
- PowerPoint support requires `python-pptx` package
- FAISS uses CPU-based indexes (GPU support available with `faiss-gpu`)
- Image processing limited to PNG, JPG, JPEG, WebP formats

## Troubleshooting

**"streamlit command not found"**
- Use `python -m streamlit run Tutor.py` instead

**Voice features not working**
- Ensure `streamlit-mic-recorder` is installed
- Check microphone permissions in OS settings

**Slow response times**
- Large documents take time to embed; consider splitting content
- Vector search performance depends on index size

**API Key errors**
- Verify `.env` file exists in project root
- Check GOOGLE_API_KEY is set correctly
- Ensure API key has Gemini/Generative AI access

## Future Enhancements

- Graph-based knowledge representation
- Real-time collaboration features
- Advanced spaced repetition scheduling
- Integration with learning management systems (LMS)
- Multilingual support

## License

This project is for educational purposes.

---

**Last Updated**: May 2026

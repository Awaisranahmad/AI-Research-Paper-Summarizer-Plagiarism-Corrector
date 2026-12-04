🚀 AI Research Paper Assistant — Expert Edition v2.0
An advanced, high-performance academic research tool built with Streamlit, LangChain, and Groq (GPT-OSS). This assistant is designed for students and researchers to perform deep analysis, summarization, and plagiarism-free rewriting of complex research papers in seconds.

🌟 Key Features
📊 1. Intelligent Overview & Metadata
Auto-Extraction: Instantly identifies Title, Authors, Year, DOI, and Keywords.

Document Stats: Real-time metrics on page count, word count, and character density.

Smart Chunking: Uses RecursiveCharacterTextSplitter to maintain context across large PDFs.

📝 2. Multi-Style Summaries
Choose from 5 different summary styles:

Concise (300 words)

Detailed Academic

Executive Summary

One-Page Abstract

Layman Explanation

🔬 3. Deep Academic Analysis
Key Findings: Automatically extracts the 8 most critical results.

Methodology: Detailed breakdown of research tools and data.

Limitations & Gaps: Identifies research weaknesses and future directions.

Academic Critique: Provides professional feedback on novelty and impact.

💬 4. RAG-Powered Expert Chat
An interactive chatbot that answers questions strictly based on the paper's context.

Maintains chat history for a seamless research experience.

✍️ 5. AI Rewriter (Plagiarism-Free)
Transform text into 5 different formats:

Journal-Ready (Nature/Science style)

Student/Blog version

Twitter Thread (10 tweets)

Conference Presentation

📤 6. Professional Export
Generate a Complete Research Report covering all sections.

Download summaries and rewritten versions as .txt or .md files.

🛠️ Technical Stack
UI Framework: Streamlit (Custom Premium CSS)

LLM Engine: Groq (GPT-OSS 120B / GPT-OSS 20B, with automatic fallback)

Orchestration: LangChain

PDF Engine: PyPDF2

Text Processing: Regex + Recursive Chunking

⚙️ Installation & Setup
Clone the Repository:

Bash
git clone https://github.com/Awaisranahmad/AI-Research-Paper-Summarizer-Plagiarism-Corrector.git
cd AI-Research-Paper-Summarizer-Plagiarism-Corrector
Install Dependencies:

Bash
pip install -r requirements.txt
Configure Secrets:

Create a `.streamlit/secrets.toml` file (copy `.streamlit/secrets.toml.example`):

Ini, TOML
GROQ_API_KEY = "your_groq_api_key_here"
Or set the `GROQ_API_KEY` environment variable — the app also accepts that, so it runs locally without a secrets file.

Run the App:

Bash
streamlit run app.py

📂 Project Structure
app.py: The core application logic and UI.

ai_engine.py: Prompt builders for summary / rewrite modes.

requirements.txt: List of necessary Python libraries.

.streamlit/secrets.toml: Secure storage for API keys (gitignored — never commit the real file).

.streamlit/secrets.toml.example: Placeholder secrets file to copy from.

tests/test_app.py: Unit tests (stdlib unittest, no key or network needed).

🛡️ Security & Privacy
Secure Secrets: API keys are never hardcoded. The key comes from Streamlit secrets or the `GROQ_API_KEY` env var, and `.streamlit/secrets.toml` is gitignored.

Context Safety: Uses regular expressions to clean non-UTF characters before processing.

Memory Management: Uses @st.cache_resource for efficient LLM loading.

Upload limit: PDFs over 10 MB are rejected before processing, so a huge file cannot exhaust memory while PyPDF2 extracts its text.

Model fallback: if Groq reports the selected model retired, the app retries once with the fallback model instead of failing.

🧪 Tests
Bash
python3 -m unittest discover -s tests -v
23 checks, stdlib only — model selection (no retired model ids), API-key loading (secrets → env → none, missing secrets file), model fallback on `model_not_found`, metadata / analysis helpers, PDF size limit, prompt builder, and repo hygiene. No Groq key or network needed.

📋 Changelog
2026-12-04 — Models fixed: all four old Groq models the sidebar offered (Llama 3.3, Llama 3, Mixtral, Gemma 2) were retired by Groq, so every call failed. The sidebar now offers GPT-OSS 120B (default) and GPT-OSS 20B, and `_invoke_llm()` retries once with the fallback model if Groq ever reports the selected one retired. Also: API key now loads from env var when no secrets file exists (the old code crashed on startup without one); PDFs over 10 MB are rejected; the "Auto-run metadata" toggle is now honoured (it was defined but ignored); `generate_prompts()` raises ValueError on an unknown mode instead of returning None; `.gitignore` + secrets example + MIT LICENSE added; README clone URL fixed.

🤝 Contributing
Contributions are welcome! If you have suggestions for new analysis types or UI improvements, feel free to open an issue or submit a pull request.

Developed with ❤️ for the Research Community.
Powered by Groq + GPT-OSS.

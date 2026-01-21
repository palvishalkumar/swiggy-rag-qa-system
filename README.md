# 🍔 Swiggy Annual Report RAG Q&A System

A production-ready Retrieval-Augmented Generation (RAG) application for answering questions about Swiggy's Annual Report 2023-2024.

## ✨ Features

- 📄 **Document Processing**: PDF parsing, chunking, and preprocessing
- 🔍 **Semantic Search**: FAISS vector database for fast similarity search
- 🤖 **LLM Integration**: HuggingFace Transformers (free) or OpenAI support
- 🎨 **Beautiful UI**: Modern Streamlit web interface
- 💻 **CLI Support**: Command-line interface for power users
- 🎯 **No Hallucinations**: Answers strictly from document context

## 🏗️ Architecture
```
User Query → Embedding → FAISS Search → Context Retrieval → LLM → Answer
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- 4GB RAM minimum
- Internet connection (first run only)

### Installation

1. Clone the repository:
```bash
git clone https://github.com/palvishalkumar/swiggy-rag-qa-system.git
cd swiggy-rag-qa-system
```

2. Create virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Add your PDF:
```bash
# Place Swiggy Annual Report in data/ folder
cp /path/to/swiggy_annual_report.pdf data/
```

5. Configure (optional):
```bash
# Copy and edit config
cp config.yaml.example config.yaml
# Edit config.yaml for your preferences
```

### Run the App

**Web UI (Recommended):**
```bash
streamlit run app/streamlit_app.py
```

**CLI:**
```bash
python app/cli_app.py
```

## 📋 Configuration

Edit `config.yaml` to customize:
```yaml
llm:
  provider: "huggingface"  # or "openai"
  model: "google/flan-t5-large"
  temperature: 0.7

embeddings:
  model_name: "sentence-transformers/all-MiniLM-L6-v2"

vector_store:
  similarity_top_k: 5
```

## 🎯 Example Questions

- What is Swiggy's mission?
- What were Swiggy's total revenues for FY 2023-24?
- How many cities does Swiggy operate in?
- Who is the CEO of Swiggy?
- What is Instamart?

## 🛠️ Tech Stack

- **Embeddings**: Sentence Transformers
- **Vector DB**: FAISS
- **LLM**: HuggingFace Transformers / OpenAI
- **Framework**: LangChain
- **UI**: Streamlit
- **Language**: Python 3.10

## 📁 Project Structure
```
swiggy-rag-app/
├── data/                          # PDF documents
├── src/                           # Core modules
│   ├── document_processor.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── llm_client.py
│   └── rag_pipeline.py
├── app/                           # User interfaces
│   ├── streamlit_app.py
│   └── cli_app.py
├── vectordb/                      # FAISS index (generated)
├── config.yaml                    # Configuration
└── requirements.txt               # Dependencies
```

## 🤝 Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push and create a Pull Request

## 📄 License

MIT License - see LICENSE file

## 🙏 Acknowledgments

- Swiggy Limited for the Annual Report
- HuggingFace for free LLM models
- LangChain community
- Streamlit team

## 📞 Contact

Created by [@palvishalkumar](https://github.com/palvishalkumar)

---

**⭐ If this helped you, please star the repo!**
```

---

## ⚠️ Important Notes:

1. **Don't commit the PDF** - It's in `.gitignore` (too large for GitHub)
2. **Don't commit .env** - Contains API keys (security risk)
3. **Don't commit vectordb/** - Generated files (large)
4. **Don't commit venv/** - Virtual environment (unnecessary)

---

## 🎯 After Pushing:

Your repo will be at:
```
https://github.com/palvishalkumar/swiggy-rag-qa-system

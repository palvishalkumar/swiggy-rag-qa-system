"""
Streamlit Web UI for Swiggy Annual Report RAG Application
Interactive question-answering interface - FIXED VERSION
"""

import streamlit as st
import sys
import os
from pathlib import Path

# Fix imports - multiple methods to ensure it works
try:
    # Method 1: Add parent/src to path
    current_file = Path(__file__).resolve()
    app_dir = current_file.parent
    root_dir = app_dir.parent
    src_dir = root_dir / "src"
    
    # Add to path if not already there
    for path in [str(root_dir), str(src_dir)]:
        if path not in sys.path:
            sys.path.insert(0, path)
    
    # Now try importing
    from rag_pipeline import RAGPipeline
    
except Exception as e:
    st.error(f"❌ Import Error: {e}")
    st.error(f"Current directory: {os.getcwd()}")
    st.error(f"Python path: {sys.path}")
    st.info("💡 Make sure you're running from the root directory: `streamlit run app/streamlit_app.py`")
    st.stop()


# Page configuration
st.set_page_config(
    page_title="Swiggy Annual Report Q&A",
    page_icon="🍔",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #FC8019;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .question-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 12px;
        margin: 1.5rem 0;
        color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .question-box h3 {
        color: white !important;
        margin: 0;
        font-size: 1.1rem;
    }
    .answer-box {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        padding: 1.5rem;
        border-radius: 12px;
        margin: 1.5rem 0;
        color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .answer-box h3 {
        color: white !important;
        margin: 0 0 1rem 0;
        font-size: 1.1rem;
    }
    .answer-text {
        background-color: rgba(255,255,255,0.95);
        padding: 1.2rem;
        border-radius: 8px;
        color: #1f2937;
        line-height: 1.6;
        font-size: 1rem;
    }
    .context-box {
        background-color: #f1f5f9;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        font-size: 0.9rem;
        color: #1f2937;
    }
    .stExpander {
        background-color: #f8f9fa;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def initialize_pipeline():
    """Initialize RAG pipeline (cached)"""
    try:
        config_path = "config.yaml"
        if not os.path.exists(config_path):
            return None, "config.yaml not found in root directory"
        
        pipeline = RAGPipeline(config_path=config_path)
        pipeline.initialize()
        return pipeline, None
    except Exception as e:
        return None, str(e)


@st.cache_resource
def load_or_build_index(_pipeline, pdf_path, force_rebuild=False):
    """Load or build vector index (cached)"""
    try:
        _pipeline.build_index(pdf_path, force_rebuild=force_rebuild)
        return True, None
    except Exception as e:
        return False, str(e)


def main():
    """Main application"""
    
    # Header
    st.markdown('<div class="main-header">🍔 Swiggy Annual Report Q&A</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Ask questions about Swiggy\'s 2023-2024 Annual Report</div>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown("## 📊 Settings")
        top_k = st.slider("Number of chunks to retrieve", 1, 10, 5)
        show_context = st.checkbox("Show retrieved context", value=False)
        
        st.markdown("## ℹ️ About")
        st.info(
            "This RAG-powered application answers questions based on "
            "Swiggy's Annual Report 2023-2024. It uses semantic search "
            "to find relevant information and generates accurate answers."
        )
        
        st.markdown("## 📍 Status")
    
    # Initialize pipeline
    with st.spinner("🚀 Initializing RAG pipeline..."):
        pipeline, error = initialize_pipeline()
    
    if error:
        st.error(f"❌ Failed to initialize pipeline: {error}")
        st.info("💡 Troubleshooting:")
        st.code(f"Current directory: {os.getcwd()}")
        st.code(f"Expected config location: {os.path.abspath('config.yaml')}")
        st.stop()
    
    # Load or build index
    pdf_path = "data/swiggy_annual_report.pdf"
    
    if not os.path.exists(pdf_path):
        st.error(f"❌ PDF file not found: {pdf_path}")
        st.info("📁 Please place the Swiggy Annual Report PDF in the data/ folder")
        st.code(f"Expected location: {os.path.abspath(pdf_path)}")
        st.stop()
    
    with st.spinner("📚 Loading vector database..."):
        success, error = load_or_build_index(pipeline, pdf_path)
    
    if not success:
        st.error(f"❌ Failed to build index: {error}")
        st.stop()
    
    # Show stats in sidebar
    with st.sidebar:
        stats = pipeline.get_stats()
        st.success("✅ Pipeline Ready")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Chunks", stats['vector_store_stats'].get('total_chunks', 0))
        with col2:
            st.metric("Vectors", stats['vector_store_stats'].get('total_vectors', 0))
        
        with st.expander("🔧 Model Details"):
            st.markdown("""
            <div style="
                background: linear-gradient(135deg, #e0f2fe 0%, #ddd6fe 100%);
                padding: 1.5rem; 
                border-radius: 12px;
                box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            ">
                <p style="color: #1e293b; margin: 0.8rem 0;">
                    <strong style="color: #6366f1; font-size: 1rem;">📊 Embedding Model:</strong><br/>
                    <code style="
                        background-color: rgba(255,255,255,0.7); 
                        padding: 0.5rem 0.8rem; 
                        border-radius: 6px; 
                        color: #1e293b;
                        display: inline-block;
                        margin-top: 0.3rem;
                        font-size: 0.9rem;
                    ">
                        {}
                    </code>
                </p>
                <p style="color: #1e293b; margin: 0.8rem 0;">
                    <strong style="color: #6366f1; font-size: 1rem;">🤖 LLM Provider:</strong><br/>
                    <span style="
                        color: #1e293b;
                        font-size: 0.95rem;
                        margin-top: 0.3rem;
                        display: block;
                        padding-left: 0.5rem;
                    ">{}</span>
                </p>
                <p style="color: #1e293b; margin: 0.8rem 0;">
                    <strong style="color: #6366f1; font-size: 1rem;">💡 LLM Model:</strong><br/>
                    <code style="
                        background-color: rgba(255,255,255,0.7); 
                        padding: 0.5rem 0.8rem; 
                        border-radius: 6px; 
                        color: #1e293b;
                        display: inline-block;
                        margin-top: 0.3rem;
                        font-size: 0.9rem;
                    ">
                        {}
                    </code>
                </p>
                <hr style="border: none; border-top: 2px solid rgba(255,255,255,0.5); margin: 1.2rem 0;"/>
                <div style="
                    background-color: rgba(255,255,255,0.5);
                    padding: 1rem;
                    border-radius: 8px;
                    border-left: 4px solid #6366f1;
                ">
                    <p style="color: #475569; font-size: 0.9rem; margin: 0; line-height: 1.6;">
                        <strong style="color: #1e293b;">💭 What this means:</strong><br/>
                        • Embedding model converts text to vectors for search<br/>
                        • LLM model generates the final answers
                    </p>
                </div>
            </div>
            """.format(stats['embedding_model'], stats['llm_provider'], stats['llm_model']), unsafe_allow_html=True)
    
    # Main content
    tab1, tab2 = st.tabs(["💬 Ask Questions", "📋 Example Questions"])
    
    with tab1:
        # Question input
        question = st.text_input(
            "Enter your question:",
            placeholder="e.g., What is Swiggy's mission?",
            key="question_input"
        )
        
        col1, col2, col3 = st.columns([1, 1, 3])
        with col1:
            ask_button = st.button("🔍 Ask", type="primary", use_container_width=True)
        with col2:
            clear_button = st.button("🗑️ Clear", use_container_width=True)
        
        if clear_button:
            st.rerun()
        
        # Process question
        if ask_button and question:
            with st.spinner("🤔 Thinking..."):
                try:
                    result = pipeline.query(
                        question, 
                        top_k=top_k,
                        return_context=show_context
                    )
                    
                    # Display question
                    st.markdown("""
                    <div class="question-box">
                        <h3>❓ Question</h3>
                        <p style="margin:0; font-size:1.05rem;">{}</p>
                    </div>
                    """.format(result['question']), unsafe_allow_html=True)
                    
                    # Display answer
                    st.markdown("""
                    <div class="answer-box">
                        <h3>💡 Answer</h3>
                        <div class="answer-text">
                            {}
                        </div>
                        <p style="margin-top:1rem; font-size:0.9rem; opacity:0.9;">
                            ℹ️ Based on {} relevant chunks from the report
                        </p>
                    </div>
                    """.format(result['answer'], result['num_chunks_used']), unsafe_allow_html=True)
                    
                    # Display context if requested
                    if show_context and 'context' in result:
                        st.markdown("---")
                        st.markdown("### 📄 Retrieved Context")
                        
                        for i, chunk in enumerate(result['context'], 1):
                            page = chunk['metadata'].get('page_number', 'N/A')
                            score = chunk['similarity_score']
                            text = chunk['metadata']['text']
                            
                            # Create a nice card for each chunk
                            st.markdown(f"""
                            <div style="
                                background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
                                padding: 1rem;
                                border-radius: 10px;
                                margin: 1rem 0;
                                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                            ">
                                <div style="color: white; font-weight: bold; margin-bottom: 0.5rem;">
                                    📄 Chunk {i} | Page {page} | Relevance Score: {score:.3f}
                                </div>
                                <div style="
                                    background-color: white;
                                    padding: 1rem;
                                    border-radius: 6px;
                                    color: #1f2937;
                                    line-height: 1.6;
                                    font-size: 0.95rem;
                                ">
                                    {text}
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                
                except Exception as e:
                    st.error(f"❌ Error processing question: {str(e)}")
                    import traceback
                    with st.expander("🐛 Debug Info"):
                        st.code(traceback.format_exc())
        
        elif ask_button and not question:
            st.warning("⚠️ Please enter a question")
    
    with tab2:
        st.markdown("### Click on any question to try it:")
        
        example_questions = [
            "What is Swiggy's mission?",
            "What were Swiggy's total revenues for FY 2023-24?",
            "How many cities does Swiggy operate in?",
            "What is Instamart and when was it launched?",
            "Who is the CEO of Swiggy?",
            "What is Dineout and when was it acquired?",
            "How many delivery partners does Swiggy have?",
            "What was Swiggy's net profit/loss in FY 2023-24?",
            "How many restaurant partners does Swiggy have?",
            "What are the key subsidiaries of Swiggy?",
        ]
        
        # Display and handle example questions
        for i, q in enumerate(example_questions):
            if st.button(f"💡 {q}", key=f"example_{i}", use_container_width=True):
                # Process the question immediately
                with st.spinner("🤔 Thinking..."):
                    try:
                        result = pipeline.query(
                            q, 
                            top_k=top_k,
                            return_context=show_context
                        )
                        
                        # Display question
                        st.markdown("""
                        <div class="question-box">
                            <h3>❓ Question</h3>
                            <p style="margin:0; font-size:1.05rem;">{}</p>
                        </div>
                        """.format(result['question']), unsafe_allow_html=True)
                        
                        # Display answer
                        st.markdown("""
                        <div class="answer-box">
                            <h3>💡 Answer</h3>
                            <div class="answer-text">
                                {}
                            </div>
                            <p style="margin-top:1rem; font-size:0.9rem; opacity:0.9;">
                                ℹ️ Based on {} relevant chunks from the report
                            </p>
                        </div>
                        """.format(result['answer'], result['num_chunks_used']), unsafe_allow_html=True)
                        
                        # Display context if requested
                        if show_context and 'context' in result:
                            st.markdown("---")
                            st.markdown("### 📄 Retrieved Context")
                            
                            for j, chunk in enumerate(result['context'], 1):
                                page = chunk['metadata'].get('page_number', 'N/A')
                                score = chunk['similarity_score']
                                text = chunk['metadata']['text']
                                
                                st.markdown(f"""
                                <div style="
                                    background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
                                    padding: 1rem;
                                    border-radius: 10px;
                                    margin: 1rem 0;
                                    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                                ">
                                    <div style="color: white; font-weight: bold; margin-bottom: 0.5rem;">
                                        📄 Chunk {j} | Page {page} | Relevance Score: {score:.3f}
                                    </div>
                                    <div style="
                                        background-color: white;
                                        padding: 1rem;
                                        border-radius: 6px;
                                        color: #1f2937;
                                        line-height: 1.6;
                                        font-size: 0.95rem;
                                    ">
                                        {text}
                                    </div>
                                </div>
                                """, unsafe_allow_html=True)
                    
                    except Exception as e:
                        st.error(f"❌ Error processing question: {str(e)}")
                        import traceback
                        with st.expander("🐛 Debug Info"):
                            st.code(traceback.format_exc())
                
                # Stop after processing one question
                break
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #666;'>"
        "Built with ❤️ using RAG Architecture | "
        "Powered by LangChain, FAISS, and Streamlit"
        "</div>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        st.error(f"❌ Application Error: {e}")
        import traceback
        st.code(traceback.format_exc())
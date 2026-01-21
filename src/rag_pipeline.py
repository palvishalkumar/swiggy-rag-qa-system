"""
RAG Pipeline for Swiggy Annual Report Q&A System
Main orchestration of document processing, embedding, vector search, and LLM response
"""

import os
import yaml
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dotenv import load_dotenv

from document_processor import DocumentProcessor
from embeddings import get_embedding_generator
from vector_store import FAISSVectorStore
from llm_client import get_llm_client



class RAGPipeline:
    """Complete RAG pipeline for question answering"""
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize RAG pipeline
        
        Args:
            config_path: Path to configuration file
        """
        # Load environment variables
        load_dotenv()
        
        # Load configuration
        self.config = self._load_config(config_path)
        
        # Initialize components
        self.document_processor = None
        self.embedding_generator = None
        self.vector_store = None
        self.llm_client = None
        
        # State
        self.is_initialized = False
        
        print("RAG Pipeline created. Call initialize() to set up components.")
    
    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file"""
        if not os.path.exists(config_path):
            print(f"Config file not found: {config_path}")
            print("Using default configuration")
            return self._get_default_config()
        
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        print(f"Configuration loaded from {config_path}")
        return config
    
    def _get_default_config(self) -> Dict:
        """Get default configuration"""
        return {
            'embeddings': {
                'model_name': 'sentence-transformers/all-MiniLM-L6-v2'
            },
            'llm': {
                'provider': 'openai',
                'model': 'gpt-3.5-turbo',
                'temperature': 0.1,
                'max_tokens': 500
            },
            'document_processing': {
                'chunk_size': 1000,
                'chunk_overlap': 200
            },
            'vector_store': {
                'index_path': './vectordb/faiss_index',
                'similarity_top_k': 5
            }
        }
    
    def initialize(self):
        """Initialize all pipeline components"""
        print("\n" + "="*60)
        print("Initializing RAG Pipeline Components")
        print("="*60)
        
        # Initialize document processor
        doc_config = self.config['document_processing']
        self.document_processor = DocumentProcessor(
            chunk_size=doc_config['chunk_size'],
            chunk_overlap=doc_config['chunk_overlap']
        )
        print("✓ Document processor initialized")
        
        # Initialize embedding generator
        emb_config = self.config['embeddings']
        self.embedding_generator = get_embedding_generator(
            provider="sentence-transformers",
            model_name=emb_config['model_name']
        )
        print("✓ Embedding generator initialized")
        
        # Initialize vector store
        vs_config = self.config['vector_store']
        embedding_dim = self.embedding_generator.get_embedding_dim()
        self.vector_store = FAISSVectorStore(
            embedding_dim=embedding_dim,
            index_path=vs_config['index_path']
        )
        print("✓ Vector store initialized")
        
        # Initialize LLM client
        llm_config = self.config['llm']
        self.llm_client = get_llm_client(
            provider=llm_config['provider'],
            model=llm_config['model']
        )
        print("✓ LLM client initialized")
        
        self.is_initialized = True
        print("\n" + "="*60)
        print("All components initialized successfully!")
        print("="*60 + "\n")
    
    def build_index(self, pdf_path: str, force_rebuild: bool = False):
        """
        Build vector index from PDF document
        
        Args:
            pdf_path: Path to PDF file
            force_rebuild: Force rebuild even if index exists
        """
        if not self.is_initialized:
            raise RuntimeError("Pipeline not initialized. Call initialize() first.")
        
        index_name = Path(pdf_path).stem
        
        # Check if index already exists
        if not force_rebuild and self.vector_store.load(index_name):
            print(f"Loaded existing index for {pdf_path}")
            return
        
        print("\n" + "="*60)
        print(f"Building Vector Index for: {pdf_path}")
        print("="*60)
        
        # Step 1: Process document
        print("\n[1/3] Processing document...")
        chunks = self.document_processor.process_document(pdf_path)
        
        # Step 2: Generate embeddings
        print("\n[2/3] Generating embeddings...")
        texts = [chunk['text'] for chunk in chunks]
        embeddings = self.embedding_generator.generate_embeddings(texts)
        
        # Step 3: Add to vector store
        print("\n[3/3] Building vector index...")
        self.vector_store.add_embeddings(embeddings, chunks)
        
        # Save index
        self.vector_store.save(index_name)
        
        print("\n" + "="*60)
        print("Vector index built successfully!")
        print(f"  - Total chunks: {len(chunks)}")
        print(f"  - Embedding dimension: {embeddings.shape[1]}")
        print("="*60 + "\n")
    
    def query(
        self, 
        question: str, 
        top_k: Optional[int] = None,
        return_context: bool = False
    ) -> Dict:
        """
        Query the RAG system
        
        Args:
            question: User question
            top_k: Number of chunks to retrieve (uses config default if None)
            return_context: Whether to return retrieved context
            
        Returns:
            Dictionary with answer and optionally context
        """
        if not self.is_initialized:
            raise RuntimeError("Pipeline not initialized. Call initialize() first.")
        
        if self.vector_store.index.ntotal == 0:
            raise RuntimeError("Vector store is empty. Call build_index() first.")
        
        # Use config default if top_k not provided
        if top_k is None:
            top_k = self.config['vector_store']['similarity_top_k']
        
        # Step 1: Generate query embedding
        query_embedding = self.embedding_generator.generate_query_embedding(question)
        
        # Step 2: Retrieve relevant chunks
        results = self.vector_store.search(query_embedding, top_k=top_k)
        
        # Step 3: Prepare context
        context_parts = []
        for i, result in enumerate(results, 1):
            chunk_text = result['metadata']['text']
            page_num = result['metadata'].get('page_number', 'N/A')
            score = result['similarity_score']
            
            context_parts.append(
                f"[Chunk {i} | Page {page_num} | Relevance: {score:.3f}]\n{chunk_text}"
            )
        
        context = "\n\n".join(context_parts)
        
        # Step 4: Generate response using LLM
        llm_config = self.config['llm']
        answer = self.llm_client.generate_response(
            query=question,
            context=context,
            max_tokens=llm_config['max_tokens'],
            temperature=llm_config['temperature']
        )
        
        # Prepare response
        response = {
            'question': question,
            'answer': answer,
            'num_chunks_used': len(results)
        }
        
        if return_context:
            response['context'] = results
        
        return response
    
    def get_stats(self) -> Dict:
        """Get pipeline statistics"""
        if not self.is_initialized:
            return {"status": "not_initialized"}
        
        stats = {
            "status": "initialized",
            "embedding_model": self.config['embeddings']['model_name'],
            "llm_provider": self.config['llm']['provider'],
            "llm_model": self.config['llm']['model'],
            "vector_store_stats": self.vector_store.get_stats() if self.vector_store else {}
        }
        
        return stats


# Example usage and testing
if __name__ == "__main__":
    import sys
    
    print("\n" + "="*60)
    print("Swiggy Annual Report RAG Pipeline - Demo")
    print("="*60)
    
    # Initialize pipeline
    pipeline = RAGPipeline(config_path=str(Path(__file__).parent.parent / "config.yaml"))
    pipeline.initialize()
    
    # Build index from PDF
    pdf_path = "data/swiggy_annual_report.pdf"
    
    if not os.path.exists(pdf_path):
        print(f"\nError: PDF file not found at {pdf_path}")
        print("Please place the Swiggy Annual Report PDF in the data/ folder")
        sys.exit(1)
    
    pipeline.build_index(pdf_path, force_rebuild=False)
    
    # Example queries
    example_queries = [
        "What is Swiggy's mission?",
        "What were Swiggy's total revenues for FY 2023-24?",
        "How many cities does Swiggy operate in?",
        "What is Instamart?",
        "Who is the CEO of Swiggy?"
    ]
    
    print("\n" + "="*60)
    print("Testing with Example Queries")
    print("="*60)
    
    for query in example_queries:
        print(f"\nQ: {query}")
        result = pipeline.query(query, return_context=False)
        print(f"A: {result['answer']}")
        print(f"   (Used {result['num_chunks_used']} chunks)")
        print("-" * 60)
    
    # Show stats
    print("\nPipeline Stats:")
    stats = pipeline.get_stats()
    for key, value in stats.items():
        print(f"  {key}: {value}")
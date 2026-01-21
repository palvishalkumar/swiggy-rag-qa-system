"""
Embeddings Module for Swiggy Annual Report RAG Application
Handles text embedding generation using various models
"""

import os
from typing import List, Union
import numpy as np
from sentence_transformers import SentenceTransformer
import torch
from tqdm import tqdm


class EmbeddingGenerator:
    """Generates embeddings for text chunks"""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Initialize embedding generator
        
        Args:
            model_name: Name of the embedding model
                       Options:
                       - "sentence-transformers/all-MiniLM-L6-v2" (Fast, 384 dims)
                       - "BAAI/bge-large-en-v1.5" (Better quality, 1024 dims)
                       - "sentence-transformers/all-mpnet-base-v2" (Good balance)
        """
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        print(f"Loading embedding model: {model_name}")
        print(f"Using device: {self.device}")
        
        self.model = SentenceTransformer(model_name, device=self.device)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        
        print(f"Model loaded. Embedding dimension: {self.embedding_dim}")
    
    def generate_embeddings(
        self, 
        texts: Union[str, List[str]], 
        batch_size: int = 32,
        show_progress: bool = True
    ) -> np.ndarray:
        """
        Generate embeddings for text(s)
        
        Args:
            texts: Single text or list of texts
            batch_size: Batch size for processing
            show_progress: Show progress bar
            
        Returns:
            Numpy array of embeddings
        """
        # Handle single text
        if isinstance(texts, str):
            texts = [texts]
        
        print(f"Generating embeddings for {len(texts)} texts...")
        
        # Generate embeddings in batches
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True  # Normalize for cosine similarity
        )
        
        return embeddings
    
    def generate_query_embedding(self, query: str) -> np.ndarray:
        """
        Generate embedding for a single query
        
        Args:
            query: Query text
            
        Returns:
            Query embedding
        """
        return self.generate_embeddings(query, show_progress=False)[0]
    
    def get_embedding_dim(self) -> int:
        """Get embedding dimension"""
        return self.embedding_dim


class OpenAIEmbeddings:
    """OpenAI embeddings (alternative option)"""
    
    def __init__(self, model: str = "text-embedding-ada-002"):
        """
        Initialize OpenAI embeddings
        
        Args:
            model: OpenAI embedding model name
        """
        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            self.model = model
            self.embedding_dim = 1536  # Ada-002 dimension
            print(f"OpenAI embeddings initialized: {model}")
        except ImportError:
            raise ImportError("Please install openai: pip install openai")
        except Exception as e:
            raise Exception(f"Failed to initialize OpenAI client: {e}")
    
    def generate_embeddings(
        self, 
        texts: Union[str, List[str]], 
        batch_size: int = 100,
        show_progress: bool = True
    ) -> np.ndarray:
        """Generate OpenAI embeddings"""
        if isinstance(texts, str):
            texts = [texts]
        
        embeddings = []
        iterator = tqdm(range(0, len(texts), batch_size), desc="Generating embeddings") if show_progress else range(0, len(texts), batch_size)
        
        for i in iterator:
            batch = texts[i:i + batch_size]
            response = self.client.embeddings.create(
                model=self.model,
                input=batch
            )
            batch_embeddings = [item.embedding for item in response.data]
            embeddings.extend(batch_embeddings)
        
        return np.array(embeddings)
    
    def generate_query_embedding(self, query: str) -> np.ndarray:
        """Generate embedding for query"""
        return self.generate_embeddings(query, show_progress=False)[0]
    
    def get_embedding_dim(self) -> int:
        """Get embedding dimension"""
        return self.embedding_dim


def get_embedding_generator(provider: str = "sentence-transformers", **kwargs) -> Union[EmbeddingGenerator, OpenAIEmbeddings]:
    """
    Factory function to get embedding generator
    
    Args:
        provider: "sentence-transformers" or "openai"
        **kwargs: Additional arguments for the generator
        
    Returns:
        Embedding generator instance
    """
    if provider == "sentence-transformers":
        model_name = kwargs.get("model_name", "sentence-transformers/all-MiniLM-L6-v2")
        return EmbeddingGenerator(model_name=model_name)
    elif provider == "openai":
        model = kwargs.get("model", "text-embedding-ada-002")
        return OpenAIEmbeddings(model=model)
    else:
        raise ValueError(f"Unknown provider: {provider}")


# Example usage
if __name__ == "__main__":
    # Test with sentence transformers (free)
    print("\n" + "="*50)
    print("Testing Sentence Transformers")
    print("="*50)
    
    embedder = EmbeddingGenerator()
    
    # Test texts
    texts = [
        "Swiggy is a food delivery platform in India",
        "The company achieved EBITDA profitability in 2024",
        "Instamart is Swiggy's quick commerce service"
    ]
    
    # Generate embeddings
    embeddings = embedder.generate_embeddings(texts)
    print(f"\nEmbeddings shape: {embeddings.shape}")
    print(f"First embedding (first 10 dims): {embeddings[0][:10]}")
    
    # Test query embedding
    query = "What is Swiggy's food delivery service?"
    query_emb = embedder.generate_query_embedding(query)
    print(f"\nQuery embedding shape: {query_emb.shape}")
    
    # Calculate similarity
    similarities = np.dot(embeddings, query_emb)
    print(f"\nSimilarities with query:")
    for i, (text, sim) in enumerate(zip(texts, similarities)):
        print(f"{i+1}. [{sim:.3f}] {text}")
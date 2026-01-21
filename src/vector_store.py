"""
Vector Store Module for Swiggy Annual Report RAG Application
Handles FAISS vector database operations
"""

import os
import json
import pickle
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np
import faiss
from tqdm import tqdm


class FAISSVectorStore:
    """FAISS-based vector store for efficient similarity search"""
    
    def __init__(self, embedding_dim: int, index_path: str = "./vectordb"):
        """
        Initialize FAISS vector store
        
        Args:
            embedding_dim: Dimension of embeddings
            index_path: Path to save/load FAISS index
        """
        self.embedding_dim = embedding_dim
        self.index_path = Path(index_path)
        self.index_path.mkdir(parents=True, exist_ok=True)
        
        # Initialize FAISS index (using IndexFlatIP for cosine similarity with normalized vectors)
        self.index = faiss.IndexFlatIP(embedding_dim)
        
        # Store metadata for chunks
        self.chunk_metadata = []
        
        print(f"Initialized FAISS vector store (dim={embedding_dim})")
    
    def add_embeddings(self, embeddings: np.ndarray, metadata: List[Dict]):
        """
        Add embeddings and metadata to vector store
        
        Args:
            embeddings: Numpy array of embeddings (n_chunks, embedding_dim)
            metadata: List of metadata dictionaries for each chunk
        """
        if len(embeddings) != len(metadata):
            raise ValueError("Number of embeddings must match number of metadata entries")
        
        # Ensure embeddings are normalized (for cosine similarity)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings_normalized = embeddings / norms
        
        # Add to FAISS index
        self.index.add(embeddings_normalized.astype('float32'))
        
        # Store metadata
        self.chunk_metadata.extend(metadata)
        
        print(f"Added {len(embeddings)} embeddings to vector store")
        print(f"Total vectors in store: {self.index.ntotal}")
    
    def search(
        self, 
        query_embedding: np.ndarray, 
        top_k: int = 5
    ) -> List[Dict]:
        """
        Search for most similar chunks
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of top results to return
            
        Returns:
            List of dictionaries with chunk info and similarity scores
        """
        # Normalize query embedding
        query_embedding = query_embedding / np.linalg.norm(query_embedding)
        query_embedding = query_embedding.reshape(1, -1).astype('float32')
        
        # Search
        scores, indices = self.index.search(query_embedding, top_k)
        
        # Prepare results
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.chunk_metadata):  # Valid index
                result = {
                    "chunk_id": idx,
                    "similarity_score": float(score),
                    "metadata": self.chunk_metadata[idx]
                }
                results.append(result)
        
        return results
    
    def save(self, name: str = "faiss_index"):
        """
        Save FAISS index and metadata to disk
        
        Args:
            name: Name for the saved files
        """
        # Save FAISS index
        index_file = self.index_path / f"{name}.faiss"
        faiss.write_index(self.index, str(index_file))
        
        # Save metadata
        metadata_file = self.index_path / f"{name}_metadata.pkl"
        with open(metadata_file, 'wb') as f:
            pickle.dump(self.chunk_metadata, f)
        
        # Save config
        config_file = self.index_path / f"{name}_config.json"
        config = {
            "embedding_dim": self.embedding_dim,
            "num_vectors": self.index.ntotal,
            "num_chunks": len(self.chunk_metadata)
        }
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2)
        
        print(f"Vector store saved to {self.index_path}")
        print(f"  - Index: {index_file.name}")
        print(f"  - Metadata: {metadata_file.name}")
        print(f"  - Config: {config_file.name}")
    
    def load(self, name: str = "faiss_index"):
        """
        Load FAISS index and metadata from disk
        
        Args:
            name: Name of the saved files
            
        Returns:
            True if loaded successfully, False otherwise
        """
        index_file = self.index_path / f"{name}.faiss"
        metadata_file = self.index_path / f"{name}_metadata.pkl"
        config_file = self.index_path / f"{name}_config.json"
        
        if not index_file.exists() or not metadata_file.exists():
            print(f"Index files not found in {self.index_path}")
            return False
        
        try:
            # Load FAISS index
            self.index = faiss.read_index(str(index_file))
            
            # Load metadata
            with open(metadata_file, 'rb') as f:
                self.chunk_metadata = pickle.load(f)
            
            # Load config
            if config_file.exists():
                with open(config_file, 'r') as f:
                    config = json.load(f)
                print(f"Loaded vector store from {self.index_path}")
                print(f"  - Vectors: {config['num_vectors']}")
                print(f"  - Chunks: {config['num_chunks']}")
            else:
                print(f"Loaded vector store (config file not found)")
            
            return True
            
        except Exception as e:
            print(f"Error loading vector store: {e}")
            return False
    
    def get_stats(self) -> Dict:
        """Get statistics about the vector store"""
        return {
            "total_vectors": self.index.ntotal,
            "embedding_dim": self.embedding_dim,
            "total_chunks": len(self.chunk_metadata),
            "index_path": str(self.index_path)
        }
    
    def clear(self):
        """Clear the vector store"""
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        self.chunk_metadata = []
        print("Vector store cleared")


# Example usage
if __name__ == "__main__":
    print("\n" + "="*50)
    print("Testing FAISS Vector Store")
    print("="*50)
    
    # Create dummy embeddings
    embedding_dim = 384
    num_chunks = 100
    
    embeddings = np.random.randn(num_chunks, embedding_dim).astype('float32')
    
    # Create dummy metadata
    metadata = [
        {
            "text": f"This is chunk {i}",
            "chunk_id": i,
            "page_number": i // 10 + 1,
            "char_count": 500,
            "word_count": 100
        }
        for i in range(num_chunks)
    ]
    
    # Initialize vector store
    vector_store = FAISSVectorStore(embedding_dim=embedding_dim)
    
    # Add embeddings
    vector_store.add_embeddings(embeddings, metadata)
    
    # Test search
    query_embedding = np.random.randn(embedding_dim).astype('float32')
    results = vector_store.search(query_embedding, top_k=5)
    
    print("\nSearch Results:")
    for i, result in enumerate(results, 1):
        print(f"{i}. Score: {result['similarity_score']:.4f}")
        print(f"   Chunk ID: {result['chunk_id']}")
        print(f"   Page: {result['metadata']['page_number']}")
        print(f"   Text: {result['metadata']['text']}")
        print()
    
    # Test save/load
    vector_store.save("test_index")
    
    # Create new instance and load
    new_store = FAISSVectorStore(embedding_dim=embedding_dim)
    if new_store.load("test_index"):
        print("\nSuccessfully loaded vector store")
        print(f"Stats: {new_store.get_stats()}")
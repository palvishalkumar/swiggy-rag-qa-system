"""
Document Processor for Swiggy Annual Report RAG Application
Handles PDF loading, text extraction, cleaning, and chunking
"""

import re
from typing import List, Dict
from pathlib import Path
import PyPDF2
import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tqdm import tqdm


class DocumentProcessor:
    """Processes PDF documents for RAG pipeline"""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize document processor
        
        Args:
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks for context continuity
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
    
    def load_pdf(self, pdf_path: str) -> str:
        """
        Load and extract text from PDF
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            Extracted text from PDF
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        print(f"Loading PDF: {pdf_path.name}")
        
        # Try pdfplumber first (better text extraction)
        try:
            text = self._extract_with_pdfplumber(pdf_path)
            if text and len(text.strip()) > 100:
                return text
        except Exception as e:
            print(f"pdfplumber failed: {e}. Trying PyPDF2...")
        
        # Fallback to PyPDF2
        try:
            text = self._extract_with_pypdf2(pdf_path)
            return text
        except Exception as e:
            raise Exception(f"Failed to extract text from PDF: {e}")
    
    def _extract_with_pdfplumber(self, pdf_path: Path) -> str:
        """Extract text using pdfplumber"""
        text_parts = []
        
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(tqdm(pdf.pages, desc="Extracting pages"), 1):
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(f"--- Page {page_num} ---\n{page_text}")
        
        return "\n\n".join(text_parts)
    
    def _extract_with_pypdf2(self, pdf_path: Path) -> str:
        """Extract text using PyPDF2"""
        text_parts = []
        
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            total_pages = len(pdf_reader.pages)
            
            for page_num in tqdm(range(total_pages), desc="Extracting pages"):
                page = pdf_reader.pages[page_num]
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(f"--- Page {page_num + 1} ---\n{page_text}")
        
        return "\n\n".join(text_parts)
    
    def clean_text(self, text: str) -> str:
        """
        Clean extracted text
        
        Args:
            text: Raw text from PDF
            
        Returns:
            Cleaned text
        """
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove page numbers (common pattern: "Page 1", "1 of 100", etc.)
        text = re.sub(r'\b\d+\s+of\s+\d+\b', '', text)
        
        # Remove extra newlines
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # Remove special characters but keep important punctuation
        text = re.sub(r'[^\w\s.,;:!?()\[\]{}\-\'\"₹$%@/\\]', '', text)
        
        # Fix common OCR errors
        text = text.replace('|', 'I')
        text = text.replace('~', '-')
        
        return text.strip()
    
    def create_chunks(self, text: str) -> List[Dict[str, any]]:
        """
        Split text into chunks with metadata
        
        Args:
            text: Cleaned text
            
        Returns:
            List of chunks with metadata
        """
        print("Creating text chunks...")
        
        # Split text
        chunks = self.text_splitter.split_text(text)
        
        # Add metadata to chunks
        chunk_docs = []
        for i, chunk in enumerate(tqdm(chunks, desc="Processing chunks")):
            # Extract page number if available
            page_match = re.search(r'--- Page (\d+) ---', chunk)
            page_num = int(page_match.group(1)) if page_match else None
            
            # Remove page markers from chunk text
            clean_chunk = re.sub(r'--- Page \d+ ---\s*', '', chunk)
            
            chunk_doc = {
                "text": clean_chunk.strip(),
                "chunk_id": i,
                "page_number": page_num,
                "char_count": len(clean_chunk),
                "word_count": len(clean_chunk.split())
            }
            chunk_docs.append(chunk_doc)
        
        print(f"Created {len(chunk_docs)} chunks")
        return chunk_docs
    
    def process_document(self, pdf_path: str) -> List[Dict[str, any]]:
        """
        Complete document processing pipeline
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            List of processed chunks with metadata
        """
        # Load PDF
        raw_text = self.load_pdf(pdf_path)
        print(f"Extracted {len(raw_text)} characters")
        
        # Clean text
        cleaned_text = self.clean_text(raw_text)
        print(f"Cleaned text: {len(cleaned_text)} characters")
        
        # Create chunks
        chunks = self.create_chunks(cleaned_text)
        
        return chunks


# Example usage
if __name__ == "__main__":
    # Initialize processor
    processor = DocumentProcessor(chunk_size=1000, chunk_overlap=200)
    
    # Process document
    pdf_path = "../data/swiggy_annual_report.pdf"
    chunks = processor.process_document(pdf_path)
    
    # Display sample chunks
    print("\n" + "="*50)
    print("Sample Chunks:")
    print("="*50)
    for i, chunk in enumerate(chunks[:3]):
        print(f"\nChunk {i + 1}:")
        print(f"Page: {chunk['page_number']}")
        print(f"Words: {chunk['word_count']}")
        print(f"Text: {chunk['text'][:200]}...")
"""
LLM Client Module - SIMPLIFIED VERSION FOR HUGGINGFACE
"""

import os
from typing import Optional
from abc import ABC, abstractmethod


class BaseLLMClient(ABC):
    """Base class for LLM clients"""
    
    @abstractmethod
    def generate_response(
        self, 
        query: str, 
        context: str,
        max_tokens: int = 500,
        temperature: float = 0.1
    ) -> str:
        """Generate response from LLM"""
        pass


class HuggingFaceClient(BaseLLMClient):
    """HuggingFace LLM Client - SIMPLIFIED"""
    
    def __init__(self, model: str = "google/flan-t5-large"):
        """Initialize HuggingFace client"""
        try:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            import torch
            
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"Loading HuggingFace model: {model} on {self.device}")
            
            self.tokenizer = AutoTokenizer.from_pretrained(model)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model).to(self.device)
            self.model_name = model
            
            print(f"HuggingFace client initialized: {model}")
        except Exception as e:
            raise Exception(f"Failed to initialize HuggingFace client: {e}")
    
    def generate_response(
        self, 
        query: str, 
        context: str,
        max_tokens: int = 500,
        temperature: float = 0.1
    ) -> str:
        """Generate response using HuggingFace model"""
        
        # Simple, direct prompt
        prompt = f"""Use only the information below to answer the question with specific details and numbers.

Information:
{context[:2000]}

Question: {query}

Detailed answer:"""

        try:
            # Tokenize
            inputs = self.tokenizer(
                prompt, 
                return_tensors="pt", 
                truncation=True, 
                max_length=512
            ).to(self.device)
            
            # Generate
            outputs = self.model.generate(
                **inputs,
                max_length=200,
                min_length=30,
                temperature=0.7,
                do_sample=True,
                top_p=0.9,
                top_k=50,
                num_beams=4,
                early_stopping=True,
                no_repeat_ngram_size=3
            )
            
            # Decode
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # If response is too short or generic, try to extract from context
            if len(response) < 20 or response.lower() in ['yes', 'no', 'business', 'the company']:
                response = self._extract_answer(query, context)
            
            return response.strip()
            
        except Exception as e:
            return f"Error generating response: {str(e)}"
    
    def _extract_answer(self, query: str, context: str) -> str:
        """Extract answer from context when model fails"""
        import re
        
        # For financial questions
        if "revenue" in query.lower() or "income" in query.lower():
            match = re.search(r'(?:Net Sales|Total Income).*?(\d{1,3},?\d{3})', context, re.IGNORECASE)
            if match:
                return f"The total revenues/income were ₹{match.group(1)} million."
        
        # For profit/loss
        if "profit" in query.lower() or "loss" in query.lower():
            match = re.search(r'(?:Net Profit|Loss after Tax).*?\((\d{1,3},?\d{3})\)', context, re.IGNORECASE)
            if match:
                return f"The company reported a net loss of ₹{match.group(1)} million."
        
        # For cities
        if "cities" in query.lower():
            match = re.search(r'(\d{3})\s*cities', context, re.IGNORECASE)
            if match:
                return f"Swiggy operates in {match.group(1)} cities."
        
        # For partners
        if "delivery partner" in query.lower():
            match = re.search(r'(\d{3}k)\s*delivery partners', context, re.IGNORECASE)
            if match:
                return f"Swiggy has {match.group(1)} delivery partners."
        
        if "restaurant partner" in query.lower():
            match = re.search(r'(\d{3}k)\s*restaurant partners', context, re.IGNORECASE)
            if match:
                return f"Swiggy has {match.group(1)} restaurant partners."
        
        # For CEO
        if "ceo" in query.lower():
            match = re.search(r'CEO.*?([A-Z][a-z]+\s+[A-Z][a-z]+)', context)
            if match:
                return f"The CEO is {match.group(1)}."
        
        # For mission
        if "mission" in query.lower():
            match = re.search(r'mission is to (.{50,150}?)\.', context, re.IGNORECASE)
            if match:
                return f"Swiggy's mission is to {match.group(1)}."
        
        # Default: return first relevant sentence
        sentences = context.split('.')
        if sentences:
            return sentences[0].strip() + "."
        
        return "I found relevant information but couldn't generate a specific answer. Please rephrase your question."


class OpenAIClient(BaseLLMClient):
    """OpenAI LLM Client"""
    
    def __init__(self, model: str = "gpt-3.5-turbo"):
        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            self.model = model
            print(f"OpenAI client initialized: {model}")
        except Exception as e:
            raise Exception(f"Failed to initialize OpenAI: {e}")
    
    def generate_response(self, query: str, context: str, max_tokens: int = 500, temperature: float = 0.1) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "Answer based ONLY on the provided context."},
                    {"role": "user", "content": f"Context: {context}\n\nQuestion: {query}\n\nAnswer:"}
                ],
                max_tokens=max_tokens,
                temperature=temperature
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            return f"Error: {str(e)}"


def get_llm_client(provider: str = "huggingface", **kwargs) -> BaseLLMClient:
    """Get LLM client"""
    if provider == "huggingface":
        model = kwargs.get("model", "google/flan-t5-large")
        return HuggingFaceClient(model=model)
    elif provider == "openai":
        model = kwargs.get("model", "gpt-3.5-turbo")
        return OpenAIClient(model=model)
    else:
        raise ValueError(f"Unknown provider: {provider}")


# Test
if __name__ == "__main__":
    print("Testing HuggingFace Client...")
    
    context = """
    Net Sales/Income from Business Operations: 112,474 million
    Swiggy operates in 653 cities across India.
    The CEO is Sriharsha Majety.
    """
    
    query = "What were Swiggy's revenues?"
    
    try:
        client = HuggingFaceClient(model="google/flan-t5-base")
        response = client.generate_response(query, context)
        print(f"\nQ: {query}")
        print(f"A: {response}")
    except Exception as e:
        print(f"Error: {e}")
"""
CLI Application for Swiggy Annual Report RAG System
Command-line interface for question answering
"""

import sys
import os
from pathlib import Path
import argparse
from colorama import init, Fore, Style

# Initialize colorama for colored terminal output
init(autoreset=True)

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from rag_pipeline import RAGPipeline


def print_banner():
    """Print application banner"""
    banner = f"""
{Fore.CYAN}╔══════════════════════════════════════════════════════════════╗
║           🍔 Swiggy Annual Report Q&A System 🍔             ║
║              RAG-Powered Question Answering                  ║
╚══════════════════════════════════════════════════════════════╝{Style.RESET_ALL}
"""
    print(banner)


def print_colored(text, color=Fore.WHITE, style=Style.NORMAL):
    """Print colored text"""
    print(f"{style}{color}{text}{Style.RESET_ALL}")


def display_answer(result, show_context=False):
    """Display formatted answer"""
    print(f"\n{Fore.YELLOW}{'='*70}{Style.RESET_ALL}")
    print_colored(f"Q: {result['question']}", Fore.CYAN, Style.BRIGHT)
    print(f"{Fore.YELLOW}{'-'*70}{Style.RESET_ALL}")
    print_colored(f"A: {result['answer']}", Fore.GREEN, Style.BRIGHT)
    print(f"{Fore.YELLOW}{'-'*70}{Style.RESET_ALL}")
    print_colored(f"ℹ️  Based on {result['num_chunks_used']} relevant chunks", Fore.MAGENTA)
    print(f"{Fore.YELLOW}{'='*70}{Style.RESET_ALL}\n")
    
    if show_context and 'context' in result:
        print_colored("\n📄 Retrieved Context:", Fore.BLUE, Style.BRIGHT)
        print(f"{Fore.BLUE}{'-'*70}{Style.RESET_ALL}")
        
        for i, chunk in enumerate(result['context'], 1):
            page = chunk['metadata'].get('page_number', 'N/A')
            score = chunk['similarity_score']
            text = chunk['metadata']['text'][:300] + "..."
            
            print(f"\n{Fore.CYAN}[Chunk {i} | Page {page} | Relevance: {score:.3f}]{Style.RESET_ALL}")
            print(text)
            print(f"{Fore.BLUE}{'-'*70}{Style.RESET_ALL}")


def interactive_mode(pipeline, show_context=False, top_k=5):
    """Run interactive Q&A session"""
    print_colored("\n💬 Interactive Mode", Fore.GREEN, Style.BRIGHT)
    print_colored("Type your questions (or 'quit', 'exit', 'q' to exit)", Fore.YELLOW)
    print_colored("Commands: 'help', 'stats', 'context on/off'\n", Fore.YELLOW)
    
    while True:
        try:
            # Get user input
            question = input(f"{Fore.CYAN}You: {Style.RESET_ALL}").strip()
            
            if not question:
                continue
            
            # Handle commands
            if question.lower() in ['quit', 'exit', 'q']:
                print_colored("\n👋 Goodbye!", Fore.GREEN, Style.BRIGHT)
                break
            
            elif question.lower() == 'help':
                print(f"""
{Fore.GREEN}Available Commands:{Style.RESET_ALL}
  - Ask any question about Swiggy Annual Report
  - {Fore.CYAN}stats{Style.RESET_ALL}: Show pipeline statistics
  - {Fore.CYAN}context on{Style.RESET_ALL}: Enable context display
  - {Fore.CYAN}context off{Style.RESET_ALL}: Disable context display
  - {Fore.CYAN}help{Style.RESET_ALL}: Show this help message
  - {Fore.CYAN}quit/exit/q{Style.RESET_ALL}: Exit the application
""")
                continue
            
            elif question.lower() == 'stats':
                stats = pipeline.get_stats()
                print(f"""
{Fore.GREEN}Pipeline Statistics:{Style.RESET_ALL}
  Status: {Fore.CYAN}{stats['status']}{Style.RESET_ALL}
  Embedding Model: {Fore.CYAN}{stats['embedding_model']}{Style.RESET_ALL}
  LLM Provider: {Fore.CYAN}{stats['llm_provider']}{Style.RESET_ALL}
  LLM Model: {Fore.CYAN}{stats['llm_model']}{Style.RESET_ALL}
  Total Vectors: {Fore.CYAN}{stats['vector_store_stats'].get('total_vectors', 0)}{Style.RESET_ALL}
  Total Chunks: {Fore.CYAN}{stats['vector_store_stats'].get('total_chunks', 0)}{Style.RESET_ALL}
""")
                continue
            
            elif question.lower() == 'context on':
                show_context = True
                print_colored("✓ Context display enabled", Fore.GREEN)
                continue
            
            elif question.lower() == 'context off':
                show_context = False
                print_colored("✓ Context display disabled", Fore.GREEN)
                continue
            
            # Process question
            print_colored("🤔 Thinking...", Fore.YELLOW)
            result = pipeline.query(question, top_k=top_k, return_context=show_context)
            display_answer(result, show_context)
        
        except KeyboardInterrupt:
            print_colored("\n\n👋 Goodbye!", Fore.GREEN, Style.BRIGHT)
            break
        except Exception as e:
            print_colored(f"❌ Error: {str(e)}", Fore.RED, Style.BRIGHT)


def single_query_mode(pipeline, question, show_context=False, top_k=5):
    """Process a single query and exit"""
    try:
        result = pipeline.query(question, top_k=top_k, return_context=show_context)
        display_answer(result, show_context)
    except Exception as e:
        print_colored(f"❌ Error: {str(e)}", Fore.RED, Style.BRIGHT)
        sys.exit(1)


def main():
    """Main CLI application"""
    parser = argparse.ArgumentParser(
        description="Swiggy Annual Report Q&A System - RAG Application",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Interactive mode
  python cli_app.py
  
  # Single question
  python cli_app.py -q "What is Swiggy's mission?"
  
  # With context display
  python cli_app.py -q "Who is the CEO?" --show-context
  
  # Custom number of chunks
  python cli_app.py -q "What is Instamart?" -k 10
"""
    )
    
    parser.add_argument(
        '-q', '--question',
        type=str,
        help='Ask a single question and exit'
    )
    parser.add_argument(
        '-c', '--show-context',
        action='store_true',
        help='Show retrieved context chunks'
    )
    parser.add_argument(
        '-k', '--top-k',
        type=int,
        default=5,
        help='Number of chunks to retrieve (default: 5)'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--pdf',
        type=str,
        default='data/swiggy_annual_report.pdf',
        help='Path to PDF file'
    )
    parser.add_argument(
        '--rebuild',
        action='store_true',
        help='Force rebuild vector index'
    )
    
    args = parser.parse_args()
    
    # Print banner
    print_banner()
    
    # Check if PDF exists
    if not os.path.exists(args.pdf):
        print_colored(f"❌ Error: PDF file not found: {args.pdf}", Fore.RED, Style.BRIGHT)
        print_colored("Please place the Swiggy Annual Report PDF in the data/ folder", Fore.YELLOW)
        sys.exit(1)
    
    # Initialize pipeline
    print_colored("🚀 Initializing RAG Pipeline...", Fore.CYAN, Style.BRIGHT)
    try:
        pipeline = RAGPipeline(config_path=args.config)
        pipeline.initialize()
        print_colored("✓ Pipeline initialized", Fore.GREEN)
    except Exception as e:
        print_colored(f"❌ Failed to initialize pipeline: {e}", Fore.RED, Style.BRIGHT)
        sys.exit(1)
    
    # Build or load index
    print_colored("📚 Loading vector database...", Fore.CYAN, Style.BRIGHT)
    try:
        pipeline.build_index(args.pdf, force_rebuild=args.rebuild)
        print_colored("✓ Vector database ready", Fore.GREEN)
    except Exception as e:
        print_colored(f"❌ Failed to build index: {e}", Fore.RED, Style.BRIGHT)
        sys.exit(1)
    
    # Run in appropriate mode
    if args.question:
        # Single query mode
        single_query_mode(pipeline, args.question, args.show_context, args.top_k)
    else:
        # Interactive mode
        interactive_mode(pipeline, args.show_context, args.top_k)


if __name__ == "__main__":
    main()
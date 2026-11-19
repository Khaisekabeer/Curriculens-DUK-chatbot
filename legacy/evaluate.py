import ollama
from rich.console import Console
from rich.table import Table
from rich.progress import track
import json
import re

# Import functions from our existing chatbot
from chatbot import (
    load_knowledge_base,
    retrieve_context,
    generate_answer,
    OLLAMA_MODEL,
    get_ollama_client,
)

console = Console()

# ============================================================
# EVALUATION METRICS PROMPT
# ============================================================

EVALUATOR_PROMPT = """\
You are an impartial AI judge evaluating the quality of an AI Assistant's answer based on a given context.
You will evaluate the answer on two metrics:

1. Faithfulness (Score 1-5): 
   - 5: The answer is entirely grounded in the provided context. No hallucinations.
   - 1: The answer completely ignores the context and makes up information.

2. Answer Relevance (Score 1-5):
   - 5: The answer directly and concisely addresses the user's question.
   - 1: The answer is completely unrelated to the user's question.

Provide your evaluation in the exact JSON format below:
{
    "faithfulness": <int>,
    "relevance": <int>,
    "reasoning": "<short explanation>"
}
"""

def evaluate_response(query: str, context: str, answer: str) -> dict:
    """Uses LLM-as-a-judge to score the chatbot's answer."""
    
    user_prompt = (
        f"Question: {query}\n"
        f"Retrieved Context:\n{context}\n\n"
        f"Assistant's Answer:\n{answer}\n\n"
        f"Evaluate the Assistant's Answer based on the Question and Context."
    )
    
    try:
        client = get_ollama_client()
        response = client.chat(
            model=OLLAMA_MODEL,
            messages=[
                {"role": "system", "content": EVALUATOR_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            options={"temperature": 0.0} # We want deterministic scoring
        )
        
        content = response["message"]["content"]
        # Extract JSON using regex in case the LLM wraps it in markdown blocks
        json_match = re.search(r'\{.*\}', content, re.DOTALL)
        if json_match:
            result = json.loads(json_match.group(0))
            return result
        else:
            return {"faithfulness": 0, "relevance": 0, "reasoning": "Failed to parse JSON."}
            
    except Exception as e:
        return {"faithfulness": 0, "relevance": 0, "reasoning": f"Error: {e}"}

# ============================================================
# MAIN EVALUATION LOOP
# ============================================================

def run_evaluation():
    console.print("\n[bold cyan]Loading Knowledge Base for Evaluation...[/bold cyan]")
    collection, bm25_data, cross_encoder = load_knowledge_base()
    
    # Define a test suite of queries based on what we know the chatbot should handle
    test_queries = [
        "What are the outcomes of the Web Engineering course?",
        "Explain the feature engineering module in Data Science.",
        "How many credits is the Web Engineering course?",
        "What is quantum mechanics?", # Tricky question - it might answer generally but shouldn't hallucinate syllabus data
        "List the text books for Data Warehousing."
    ]
    
    table = Table(title="RAG Evaluation Results")
    table.add_column("Query", style="cyan", max_width=40)
    table.add_column("Faithfulness", justify="center")
    table.add_column("Relevance", justify="center")
    table.add_column("Reasoning", style="dim", max_width=50)

    total_faithfulness = 0
    total_relevance = 0

    console.print(f"\n[bold yellow]Running Evaluation on {len(test_queries)} queries...[/bold yellow]")

    for query in track(test_queries, description="Evaluating..."):
        # 1. Retrieve
        context, sources = retrieve_context(collection, bm25_data, cross_encoder, query, top_k=3)
        
        # 2. Generate
        answer = generate_answer(query, context, chat_history=[])
        
        # 3. Evaluate
        eval_result = evaluate_response(query, context, answer)
        
        f_score = eval_result.get("faithfulness", 0)
        r_score = eval_result.get("relevance", 0)
        
        total_faithfulness += f_score
        total_relevance += r_score
        
        # Format scores with colors
        f_color = "green" if f_score >= 4 else ("yellow" if f_score >= 3 else "red")
        r_color = "green" if r_score >= 4 else ("yellow" if r_score >= 3 else "red")
        
        table.add_row(
            query,
            f"[{f_color}]{f_score}/5[/{f_color}]",
            f"[{r_color}]{r_score}/5[/{r_color}]",
            eval_result.get("reasoning", "")
        )

    # Print Results
    console.print("\n")
    console.print(table)
    
    avg_f = total_faithfulness / len(test_queries)
    avg_r = total_relevance / len(test_queries)
    
    console.print(f"\n[bold green]Average Faithfulness:[/bold green] {avg_f:.2f}/5.0")
    console.print(f"[bold green]Average Answer Relevance:[/bold green] {avg_r:.2f}/5.0\n")

if __name__ == "__main__":
    run_evaluation()

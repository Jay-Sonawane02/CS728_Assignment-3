import json
import argparse
import random
import numpy as np
from tqdm import tqdm

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=64)
parser.add_argument("--method", type=str, default="all",
                    choices=["bm25", "minilm", "uae", "all"],
                    help="Which retrieval method to run")
parser.add_argument("--debug", action="store_true",
                    help="Run on a small subset for quick testing")
args = parser.parse_args()

random.seed(args.seed)
np.random.seed(args.seed)

def get_queries_and_items():
    with open("data/test_queries.json", "r") as f:
        test_queries = json.load(f)
    with open("data/train_queries.json", "r") as f:
        train_queries = json.load(f)
    with open("data/tools.json", "r") as f:
        tools = json.load(f)
    return train_queries, test_queries, tools


def recall_at_k(ranked_ids, gold_id, k):
    return int(gold_id in ranked_ids[:k])


def evaluate(method_name, queries, tools, score_fn):
    tool_names = list(tools.keys())
    tool_descriptions = [tools[k] for k in tool_names]
    tool_name_to_idx = {name: idx for idx, name in enumerate(tool_names)}

    r1_total, r5_total, n = 0, 0, 0

    for sample in tqdm(queries, desc=f"[{method_name}]"):
        question = sample["text"]
        gold_tool_name = sample["gold_tool_name"]
        gold_idx = tool_name_to_idx[gold_tool_name]

        scores = score_fn(question, tool_names, tool_descriptions)   # shape [num_tools]
        ranked = np.argsort(-scores)                                  # descending

        r1_total += recall_at_k(ranked, gold_idx, 1)
        r5_total += recall_at_k(ranked, gold_idx, 5)
        n += 1

    recall1 = r1_total / n
    recall5 = r5_total / n
    print(f"\n{'='*50}")
    print(f"  Method : {method_name}")
    print(f"  Recall@1 : {recall1:.4f}")
    print(f"  Recall@5 : {recall5:.4f}")
    print(f"{'='*50}\n")
    return recall1, recall5

def run_bm25(queries, tools):
    try:
        from rank_bm25 import BM25Okapi
    except ImportError:
        raise ImportError("Install rank-bm25: pip install rank-bm25")

    tool_names = list(tools.keys())
    tool_descriptions = [tools[k] for k in tool_names]

    # Tokenise corpus (tool name + description)
    def tokenise(text):
        return text.lower().split()

    corpus = [tokenise(name + " " + desc)
              for name, desc in zip(tool_names, tool_descriptions)]
    bm25 = BM25Okapi(corpus)

    def score_fn(query, t_names, t_descs):
        scores = bm25.get_scores(tokenise(query))   # shape [num_tools]
        return scores

    return evaluate("BM25", queries, tools, score_fn)


def run_minilm(queries, tools):
    try:
        from sentence_transformers import SentenceTransformer
        import torch
    except ImportError:
        raise ImportError(
            "Install sentence-transformers: pip install sentence-transformers")

    model_name = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # NOTE: for bi-encoder dense retrieval we use the bi-encoder variant:
    model_name_bi = "sentence-transformers/msmarco-MiniLM-L-6-v3"
    print(f"  Loading model: {model_name_bi}")
    model = SentenceTransformer(model_name_bi)

    tool_names = list(tools.keys())
    tool_descriptions = [tools[k] for k in tool_names]
    corpus_texts = [name + ". " + desc
                    for name, desc in zip(tool_names, tool_descriptions)]

    print("  Pre-encoding tool corpus …")
    tool_embeddings = model.encode(corpus_texts,
                                   batch_size=64,
                                   show_progress_bar=True,
                                   convert_to_numpy=True,
                                   normalize_embeddings=True)

    def score_fn(query, t_names, t_descs):
        q_emb = model.encode([query],
                             convert_to_numpy=True,
                             normalize_embeddings=True)  # [1, D]
        scores = (q_emb @ tool_embeddings.T).squeeze(0)  # [num_tools]
        return scores

    return evaluate("msmarco-MiniLM", queries, tools, score_fn)

def run_uae(queries, tools):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise ImportError(
            "Install sentence-transformers: pip install sentence-transformers")

    model_name = "WhereIsAI/UAE-Large-V1"
    print(f"  Loading model: {model_name}")
    model = SentenceTransformer(model_name)

    tool_names = list(tools.keys())
    tool_descriptions = [tools[k] for k in tool_names]
    corpus_texts = [name + ". " + desc
                    for name, desc in zip(tool_names, tool_descriptions)]

    print("  Pre-encoding tool corpus …")
    tool_embeddings = model.encode(corpus_texts,
                                   batch_size=32,
                                   show_progress_bar=True,
                                   convert_to_numpy=True,
                                   normalize_embeddings=True)

    def score_fn(query, t_names, t_descs):
        q_emb = model.encode([query],
                             convert_to_numpy=True,
                             normalize_embeddings=True)  # [1, D]
        scores = (q_emb @ tool_embeddings.T).squeeze(0)  # [num_tools]
        return scores

    return evaluate("UAE-Large-V1", queries, tools, score_fn)

if __name__ == "__main__":
    train_queries, test_queries, tools = get_queries_and_items()

    # Use a small subset in debug mode for quick iteration
    eval_queries = test_queries[:50] if args.debug else test_queries
    print(f"Evaluating on {len(eval_queries)} queries, {len(tools)} tools.\n")

    results = {}

    if args.method in ("bm25", "all"):
        r1, r5 = run_bm25(eval_queries, tools)
        results["BM25"] = {"Recall@1": r1, "Recall@5": r5}

    if args.method in ("minilm", "all"):
        r1, r5 = run_minilm(eval_queries, tools)
        results["msmarco-MiniLM"] = {"Recall@1": r1, "Recall@5": r5}

    if args.method in ("uae", "all"):
        r1, r5 = run_uae(eval_queries, tools)
        results["UAE-Large-V1"] = {"Recall@1": r1, "Recall@5": r5}

    print("\n" + "="*55)
    print(f"  {'Method':<22}  {'Recall@1':>10}  {'Recall@5':>10}")
    print("="*55)
    for method, vals in results.items():
        print(f"  {method:<22}  {vals['Recall@1']:>10.4f}  {vals['Recall@5']:>10.4f}")
    print("="*55)
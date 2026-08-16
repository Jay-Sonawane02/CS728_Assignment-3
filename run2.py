import gc
import os
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
import argparse
import json
import time
import pandas as pd
from tqdm import tqdm
import torch
import random
import numpy as np
import matplotlib.pyplot as plt
from utils import load_model_tokenizer, PromptUtils, get_queries_and_items

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_query_span(putils, seq_len):
    last_doc_end = putils.doc_spans[-1][1]
    query_start  = last_doc_end + 1 + putils.add_text1_length + 1
    query_end    = seq_len - putils.prompt_suffix_length
    return (query_start, query_end)


def query_to_docs_attention(attentions, query_span, doc_spans):
    q_start, q_end = query_span
    num_docs   = len(doc_spans)
    num_layers = len(attentions)
    device     = attentions[0].device

    # Use only the top half of layers (richer semantic content)
    start_layer = num_layers // 2
    use_layers  = list(range(start_layer, num_layers))

    # Exponential weights: last layer gets highest weight
    raw_weights = torch.tensor(
        [2.0 ** (i / len(use_layers)) for i in range(len(use_layers))],
        dtype=torch.float32
    )
    weights = raw_weights / raw_weights.sum()   # normalize to sum=1

    doc_scores = torch.zeros(num_docs, device=device)

    for wi, l in enumerate(use_layers):
        w = weights[wi].item()

        # [H, N, N]
        attn_l = attentions[l][0].float()

        # Query rows: [H, q_len, N]
        q_attn = attn_l[:, q_start:q_end, :]

        # MAX over query positions: [H, N]
        # Captures the strongest attention any query token pays to each position
        q_attn_max = q_attn.max(dim=1).values   # [H, N]

        # Mean over heads: [N]
        q_attn_mean = q_attn_max.mean(dim=0)    # [N]

        # Accumulate weighted doc scores with length normalization
        for d_idx, (d_start, d_end) in enumerate(doc_spans):
            doc_len = d_end - d_start
            raw_score = q_attn_mean[d_start:d_end].sum()
            # length normalize by sqrt to balance short vs long descriptions
            doc_scores[d_idx] += w * raw_score / (doc_len ** 0.5 + 1e-8)

        del attn_l, q_attn, q_attn_max, q_attn_mean

    return doc_scores


def analyze_gold_attention(results, save_path="plot2/gold_attention_plot.png"):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    df = pd.DataFrame(results)
    df = df.dropna(subset=["gold_score", "gold_rank", "gold_position"])
    df["gold_score"]    = df["gold_score"].astype(float)
    df["gold_rank"]     = df["gold_rank"].astype(float)
    df["gold_position"] = df["gold_position"].astype(int)

    grouped = df.groupby("gold_position").agg(
        mean_score=("gold_score", "mean"),
        std_score =("gold_score", "std"),
        mean_rank =("gold_rank",  "mean"),
        count     =("gold_score", "count"),
    ).reset_index()

    positions  = grouped["gold_position"].values
    mean_score = grouped["mean_score"].values
    std_score  = grouped["std_score"].fillna(0).values
    mean_rank  = grouped["mean_rank"].values

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    fig.suptitle(
        "Lost-in-the-Middle: Attention to Gold Tool vs. Its Position in Prompt",
        fontsize=13, fontweight="bold"
    )

    ax1 = axes[0]
    ax1.plot(positions, mean_score, color="steelblue", linewidth=1.5,
             label="Mean attention score")
    ax1.fill_between(positions,
                     mean_score - std_score,
                     mean_score + std_score,
                     alpha=0.2, color="steelblue", label="±1 std")
    ax1.set_ylabel("Mean Attention Score", fontsize=11)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    ax2 = axes[1]
    ax2.plot(positions, mean_rank, color="coral", linewidth=1.5,
             label="Mean rank of gold tool (1 = best)")
    ax2.set_ylabel("Mean Rank", fontsize=11)
    ax2.set_xlabel("Position of Gold Tool in Prompt  (0 = first, 99 = last)", fontsize=11)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.invert_yaxis()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[analyze_gold_attention] Plot saved -> {save_path}")


parser = argparse.ArgumentParser()
parser.add_argument('--seed',      type=int,  default=64)
parser.add_argument('--model',     type=str,  default="meta-llama/Llama-3.2-1B-Instruct")
parser.add_argument('--top_heads', type=int,  default=20)
parser.add_argument("--debug",     action="store_true")
args = parser.parse_args()


if __name__ == '__main__':
    seed_all(seed=args.seed)
    model_name = args.model
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype  = torch.float16 if torch.cuda.is_available() else torch.float32

    tokenizer, model = load_model_tokenizer(
        model_name=model_name, device=device, dtype=dtype
    )
    num_layers = model.config.num_hidden_layers
    train_queries, test_queries, tools = get_queries_and_items()

    print("---- debug print start ----")
    print(f"seed: {args.seed}, model: {model_name}")
    print(f"device: {device}, dtype: {dtype}")
    print(f"num_layers: {num_layers}, using layers {num_layers//2} to {num_layers-1}")
    print("model.config._attn_implementation:", model.config._attn_implementation)

    results     = []
    recall_at_1 = 0
    recall_at_5 = 0
    total       = 0

    for qix in tqdm(range(len(test_queries))):
        sample         = test_queries[qix]
        qid            = sample["qid"]
        question       = sample["text"]
        gold_tool_name = sample["gold_tool_name"]

        # --------------------
        # Do Not change the shuffling here
        # --------------------
        shuffled_keys = list(tools.keys())
        random.shuffle(shuffled_keys)

        putils = PromptUtils(
            tokenizer=tokenizer,
            doc_ids=shuffled_keys,
            dict_all_docs=tools,
        )
        item_spans     = putils.doc_spans
        doc_lengths    = putils.doc_lengths
        map_docname_id = putils.dict_doc_name_id
        map_id_docname = {v: k for k, v in map_docname_id.items()}

        gold_tool_id = map_docname_id[gold_tool_name]

        prompt  = putils.create_prompt(query=question)
        inputs  = tokenizer(prompt, return_tensors="pt",
                            add_special_tokens=False).to(device)
        seq_len = inputs.input_ids.shape[1]

        if args.debug and qix < 3:
            ip_ids = inputs.input_ids[0].cpu()
            print(f"\n[Q{qix}] query_span test:")
            qs, qe = get_query_span(putils, seq_len)
            print(f"  query_span = ({qs}, {qe})")
            print(f"  query text = {tokenizer.decode(ip_ids[qs:qe])!r}")

        with torch.no_grad():
            attentions = model(**inputs).attentions

        query_span = get_query_span(putils, seq_len)
        doc_scores = query_to_docs_attention(attentions, query_span, item_spans)

        sorted_indices    = torch.argsort(doc_scores, descending=True).cpu().tolist()
        ranked_tool_names = [map_id_docname[i] for i in sorted_indices]

        gold_score = doc_scores[gold_tool_id].item()
        gold_rank  = ranked_tool_names.index(gold_tool_name) + 1

        total += 1
        if ranked_tool_names[0] == gold_tool_name:
            recall_at_1 += 1
        if gold_tool_name in ranked_tool_names[:5]:
            recall_at_5 += 1

        results.append({
            "qid":           qid,
            "gold_position": gold_tool_id,
            "gold_score":    gold_score,
            "gold_rank":     gold_rank,
        })

        del attentions, inputs, doc_scores
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n" + "=" * 55)
    print("Part 2 — Attention-based Retrieval Results (Improved)")
    print("=" * 55)
    print(f"  Recall@1 : {recall_at_1 / total:.4f}  ({recall_at_1}/{total})")
    print(f"  Recall@5 : {recall_at_5 / total:.4f}  ({recall_at_5}/{total})")
    print("=" * 55)

    analyze_gold_attention(results, save_path="plot2/gold_attention_plot.png")
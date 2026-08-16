import gc
import os
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
import argparse
import random
import numpy as np
import torch
from tqdm import tqdm
from collections import defaultdict
from code3 import select_retrieval_heads, select_retrieval_heads_recall1, select_retrieval_heads_attn_sum
from utils import load_model_tokenizer, PromptUtils, get_queries_and_items

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_query_span(putils, seq_len):
    """
    Identify the token span [start, end) for the query in the prompt.

    Prompt layout:
        [prefix] [tool_0...tool_99] [sep] [add_text1] [sep] [query] [suffix]
    """
    last_doc_end = putils.doc_spans[-1][1]
    query_start  = last_doc_end + 1 + putils.add_text1_length + 1
    query_end    = seq_len - putils.prompt_suffix_length
    return (query_start, query_end)


def query_to_docs_attention_heads(attentions, query_span, doc_spans, selected_heads):

    q_start, q_end = query_span
    num_docs = len(doc_spans)
    device   = attentions[0].device

    doc_scores = torch.zeros(num_docs, device=device)

    # Group by layer to load each layer tensor only once
    heads_by_layer = defaultdict(list)
    for (l, h) in selected_heads:
        heads_by_layer[l].append(h)

    for l, head_list in heads_by_layer.items():
        attn_l = attentions[l][0].float()      # [H, N, N]

        for h in head_list:
            # Query rows for this head: [q_len, N]
            q_attn_h = attn_l[h, q_start:q_end, :]

            # MAX over query positions: [N]
            q_attn_max = q_attn_h.max(dim=0).values   # [N]

            # Length-normalized doc scores
            for d_idx, (d_start, d_end) in enumerate(doc_spans):
                doc_len = d_end - d_start
                raw     = q_attn_max[d_start:d_end].sum()
                doc_scores[d_idx] += raw / (doc_len ** 0.5 + 1e-8)

        del attn_l

    # Average over all selected heads
    doc_scores /= len(selected_heads)
    return doc_scores


parser = argparse.ArgumentParser()
parser.add_argument('--seed',          type=int,  default=64)
parser.add_argument('--model',         type=str,  default="meta-llama/Llama-3.2-1B-Instruct")
parser.add_argument('--max_heads',     type=int,  default=20)
parser.add_argument('--train_samples', type=int,  default=200)
parser.add_argument("--debug",         action="store_true")
args = parser.parse_args()


if __name__ == '__main__':
    seed_all(args.seed)
    model_name = args.model
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype  = torch.float16 if torch.cuda.is_available() else torch.float32

    tokenizer, model = load_model_tokenizer(
        model_name=model_name, device=device, dtype=dtype
    )

    num_layers = model.config.num_hidden_layers
    num_heads  = model.config.num_attention_heads

    print("---- setup info ----")
    print(f"seed: {args.seed}, model: {model_name}")
    print(f"device: {device}, dtype: {dtype}")
    print(f"num_layers: {num_layers}, num_heads: {num_heads}")
    print(f"max_heads: {args.max_heads}, train_samples: {args.train_samples}")

    train_queries, test_queries, tools = get_queries_and_items()

    # ── Phase 1: Head Selection ───────────────────────────────────────────────
    print("\n[Phase 1] Selecting retrieval heads using training data...")

    selected_heads = select_retrieval_heads(
        train_queries=train_queries[:args.train_samples],
        model=model,
        tokenizer=tokenizer,
        tools=tools,
        device=device,
        max_heads=args.max_heads
    )

    print(f"\nSelected {len(selected_heads)} retrieval heads:")
    print(selected_heads)


    print("\n[Phase 2] Evaluating on test set with selected heads...")

    correct_at_1 = 0
    correct_at_5 = 0
    total        = 0

    for qix in tqdm(range(len(test_queries))):
        sample         = test_queries[qix]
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
        map_docname_id = putils.dict_doc_name_id
        map_id_docname = {v: k for k, v in map_docname_id.items()}

        gold_tool_id = map_docname_id[gold_tool_name]

        prompt  = putils.create_prompt(query=question)
        inputs  = tokenizer(prompt, return_tensors="pt",
                            add_special_tokens=False).to(device)
        seq_len = inputs.input_ids.shape[1]

        with torch.no_grad():
            attentions = model(**inputs).attentions

        query_span = get_query_span(putils, seq_len)

        doc_scores = query_to_docs_attention_heads(
            attentions,
            query_span,
            item_spans,
            selected_heads
        )

        # Ranking
        sorted_indices    = torch.argsort(doc_scores, descending=True).cpu().tolist()
        ranked_tool_names = [map_id_docname[i] for i in sorted_indices]

        # Recall
        total += 1
        if ranked_tool_names[0] == gold_tool_name:
            correct_at_1 += 1
        if gold_tool_name in ranked_tool_names[:5]:
            correct_at_5 += 1

        del attentions, inputs, doc_scores
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n" + "=" * 55)
    print("Part 3 — Retrieval Heads Results")
    print("=" * 55)
    print(f"  Max heads used   : {args.max_heads}")
    print(f"  Train samples    : {args.train_samples}")
    print(f"  Recall@1         : {correct_at_1 / total:.4f}  ({correct_at_1}/{total})")
    print(f"  Recall@5         : {correct_at_5 / total:.4f}  ({correct_at_5}/{total})")
    print("=" * 55)
    print("\nSelected heads (layer, head):")
    for i, (l, h) in enumerate(selected_heads):
        print(f"  [{i+1:2d}] layer={l:2d}, head={h:2d}")


    print("\n[Bonus 2] Evaluating alternative head selection strategies...")

    for strategy_name, strategy_fn in [
        ("Recall@1-based", select_retrieval_heads_recall1),
        ("AttnSum-based",  select_retrieval_heads_attn_sum),
    ]:
        print(f"\n--- Strategy: {strategy_name} ---")

        alt_heads = strategy_fn(
            train_queries=train_queries[:args.train_samples],
            model=model,
            tokenizer=tokenizer,
            tools=tools,
            device=device,
            max_heads=args.max_heads
        )

        c1, c5, tot = 0, 0, 0

        for qix in tqdm(range(len(test_queries)), desc=f"[{strategy_name}]"):
            sample         = test_queries[qix]
            question       = sample["text"]
            gold_tool_name = sample["gold_tool_name"]

            shuffled_keys = list(tools.keys())
            random.shuffle(shuffled_keys)

            putils = PromptUtils(
                tokenizer=tokenizer,
                doc_ids=shuffled_keys,
                dict_all_docs=tools,
            )
            item_spans     = putils.doc_spans
            map_docname_id = putils.dict_doc_name_id
            map_id_docname = {v: k for k, v in map_docname_id.items()}

            prompt  = putils.create_prompt(query=question)
            inputs  = tokenizer(prompt, return_tensors="pt",
                                add_special_tokens=False).to(device)
            seq_len = inputs.input_ids.shape[1]

            with torch.no_grad():
                attentions = model(**inputs).attentions

            query_span = get_query_span(putils, seq_len)
            doc_scores = query_to_docs_attention_heads(
                attentions, query_span, item_spans, alt_heads
            )

            ranked = [map_id_docname[i] for i in
                      torch.argsort(doc_scores, descending=True).cpu().tolist()]
            tot += 1
            if ranked[0] == gold_tool_name:
                c1 += 1
            if gold_tool_name in ranked[:5]:
                c5 += 1

            del attentions, inputs, doc_scores
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        print(f"\n  Strategy : {strategy_name}")
        print(f"  Recall@1 : {c1 / tot:.4f}  ({c1}/{tot})")
        print(f"  Recall@5 : {c5 / tot:.4f}  ({c5}/{tot})")

    print("\n" + "=" * 55)
    print("Bonus 2 — Alternative Head Selection Summary")
    print("=" * 55)
    print(f"  {'Strategy':<22}  {'Recall@1':>10}  {'Recall@5':>10}")
    print("-" * 55)
    print(f"  {'MRR (original)':<22}  {correct_at_1/total:>10.4f}  {correct_at_5/total:>10.4f}")
    print("  (Recall@1 and AttnSum results printed above)")
    print("=" * 55)
import gc
import torch
from tqdm import tqdm
from utils import PromptUtils
import random


def select_retrieval_heads(train_queries, model, tokenizer, tools, device, max_heads=20):
    num_layers = model.config.num_hidden_layers
    num_heads  = model.config.num_attention_heads

    # CPU tensor to accumulate scores (saves GPU VRAM)
    head_scores = torch.zeros(num_layers, num_heads)

    for qix in tqdm(range(len(train_queries)), desc="[Phase 1] Head selection"):
        sample         = train_queries[qix]
        question       = sample["text"]
        gold_tool_name = sample["gold_tool_name"]

        tool_ids = list(tools.keys())
        random.shuffle(tool_ids)

        putils = PromptUtils(
            tokenizer=tokenizer,
            doc_ids=tool_ids,
            dict_all_docs=tools,
        )
        item_spans     = putils.doc_spans
        doc_lengths    = putils.doc_lengths
        map_docname_id = putils.dict_doc_name_id

        gold_tool_id = map_docname_id[gold_tool_name]
        num_docs     = len(item_spans)

        prompt  = putils.create_prompt(query=question)
        inputs  = tokenizer(prompt, return_tensors="pt",
                            add_special_tokens=False).to(device)
        seq_len = inputs.input_ids.shape[1]

        # Query span — same logic as run2.py
        last_doc_end = putils.doc_spans[-1][1]
        q_start = last_doc_end + 1 + putils.add_text1_length + 1
        q_end   = seq_len - putils.prompt_suffix_length

        with torch.no_grad():
            attentions = model(**inputs).attentions
            # tuple[num_layers] of [1, H, N, N]

        for l in range(num_layers):
            # Move to CPU immediately to free GPU memory
            attn_l = attentions[l][0].float().cpu()   # [H, N, N]

            # Query rows: [H, q_len, N]
            q_attn = attn_l[:, q_start:q_end, :]

            # MAX over query positions: [H, N]
            # Captures the peak attention any query token pays to each position
            q_attn_max = q_attn.max(dim=1).values     # [H, N]

            for h in range(num_heads):
                tok_scores = q_attn_max[h]             # [N]

                # Length-normalized doc scores
                doc_scores_h = torch.zeros(num_docs)
                for d_idx, (d_start, d_end) in enumerate(item_spans):
                    doc_len = d_end - d_start
                    raw     = tok_scores[d_start:d_end].sum()
                    doc_scores_h[d_idx] = raw / (doc_len ** 0.5 + 1e-8)

                # Rank and get gold rank (1-indexed)
                order     = torch.argsort(doc_scores_h, descending=True)
                gold_rank = (order == gold_tool_id).nonzero(as_tuple=True)[0].item() + 1

                # Reciprocal rank contribution
                head_scores[l, h] += 1.0 / gold_rank

            del attn_l, q_attn, q_attn_max

        del attentions, inputs
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Normalize by number of training queries -> MRR per head
    head_scores /= len(train_queries)

    # Select top max_heads
    flat_scores = head_scores.view(-1)
    top_indices = torch.argsort(flat_scores, descending=True)[:max_heads]

    selected_heads = []
    for idx in top_indices:
        layer = idx.item() // num_heads
        head  = idx.item() % num_heads
        selected_heads.append((layer, head))

    print("\nTop selected heads (layer, head) with MRR scores:")
    for i, (l, h) in enumerate(selected_heads):
        print(f"  [{i+1:2d}] layer={l:2d}  head={h:2d}  MRR={head_scores[l, h]:.4f}")

    assert len(selected_heads) == max_heads
    return selected_heads

def select_retrieval_heads_recall1(train_queries, model, tokenizer, tools, device, max_heads=20):

    num_layers = model.config.num_hidden_layers
    num_heads  = model.config.num_attention_heads
    head_scores = torch.zeros(num_layers, num_heads)

    for qix in tqdm(range(len(train_queries)), desc="[Head Sel - Recall@1]"):
        sample         = train_queries[qix]
        question       = sample["text"]
        gold_tool_name = sample["gold_tool_name"]

        tool_ids = list(tools.keys())
        random.shuffle(tool_ids)

        putils       = PromptUtils(tokenizer=tokenizer, doc_ids=tool_ids, dict_all_docs=tools)
        item_spans   = putils.doc_spans
        map_docname_id = putils.dict_doc_name_id
        gold_tool_id = map_docname_id[gold_tool_name]
        num_docs     = len(item_spans)

        prompt  = putils.create_prompt(query=question)
        inputs  = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        seq_len = inputs.input_ids.shape[1]

        last_doc_end = putils.doc_spans[-1][1]
        q_start = last_doc_end + 1 + putils.add_text1_length + 1
        q_end   = seq_len - putils.prompt_suffix_length

        with torch.no_grad():
            attentions = model(**inputs).attentions

        for l in range(num_layers):
            attn_l     = attentions[l][0].float().cpu()
            q_attn     = attn_l[:, q_start:q_end, :]
            q_attn_max = q_attn.max(dim=1).values  # [H, N]

            for h in range(num_heads):
                tok_scores   = q_attn_max[h]
                doc_scores_h = torch.zeros(num_docs)
                for d_idx, (d_start, d_end) in enumerate(item_spans):
                    doc_len = d_end - d_start
                    doc_scores_h[d_idx] = tok_scores[d_start:d_end].sum() / (doc_len ** 0.5 + 1e-8)

                top1 = torch.argmax(doc_scores_h).item()
                if top1 == gold_tool_id:
                    head_scores[l, h] += 1.0

            del attn_l, q_attn, q_attn_max

        del attentions, inputs
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    head_scores /= len(train_queries)

    flat_scores = head_scores.view(-1)
    top_indices = torch.argsort(flat_scores, descending=True)[:max_heads]
    selected_heads = [(idx.item() // num_heads, idx.item() % num_heads) for idx in top_indices]

    print("\n[Recall@1 selection] Top heads:")
    for i, (l, h) in enumerate(selected_heads):
        print(f"  [{i+1:2d}] layer={l:2d}  head={h:2d}  R@1={head_scores[l,h]:.4f}")

    assert len(selected_heads) == max_heads
    return selected_heads


def select_retrieval_heads_attn_sum(train_queries, model, tokenizer, tools, device, max_heads=20):
    num_layers = model.config.num_hidden_layers
    num_heads  = model.config.num_attention_heads
    head_scores = torch.zeros(num_layers, num_heads)

    for qix in tqdm(range(len(train_queries)), desc="[Head Sel - AttnSum]"):
        sample         = train_queries[qix]
        question       = sample["text"]
        gold_tool_name = sample["gold_tool_name"]

        tool_ids = list(tools.keys())
        random.shuffle(tool_ids)

        putils         = PromptUtils(tokenizer=tokenizer, doc_ids=tool_ids, dict_all_docs=tools)
        item_spans     = putils.doc_spans
        map_docname_id = putils.dict_doc_name_id
        gold_tool_id   = map_docname_id[gold_tool_name]
        d_start, d_end = item_spans[gold_tool_id]
        doc_len        = d_end - d_start

        prompt  = putils.create_prompt(query=question)
        inputs  = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        seq_len = inputs.input_ids.shape[1]

        last_doc_end = putils.doc_spans[-1][1]
        q_start = last_doc_end + 1 + putils.add_text1_length + 1
        q_end   = seq_len - putils.prompt_suffix_length

        with torch.no_grad():
            attentions = model(**inputs).attentions

        for l in range(num_layers):
            attn_l     = attentions[l][0].float().cpu()
            q_attn     = attn_l[:, q_start:q_end, :]
            q_attn_max = q_attn.max(dim=1).values  # [H, N]

            gold_attn = q_attn_max[:, d_start:d_end].sum(dim=1) / (doc_len ** 0.5 + 1e-8)  # [H]
            head_scores[l] += gold_attn

            del attn_l, q_attn, q_attn_max

        del attentions, inputs
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    head_scores /= len(train_queries)

    flat_scores = head_scores.view(-1)
    top_indices = torch.argsort(flat_scores, descending=True)[:max_heads]
    selected_heads = [(idx.item() // num_heads, idx.item() % num_heads) for idx in top_indices]

    print("\n[AttnSum selection] Top heads:")
    for i, (l, h) in enumerate(selected_heads):
        print(f"  [{i+1:2d}] layer={l:2d}  head={h:2d}  AvgScore={head_scores[l,h]:.4f}")

    assert len(selected_heads) == max_heads
    return selected_heads

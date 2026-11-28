"""Sentence embeddings for scoring.semantic_similarity.

The model is intfloat/multilingual-e5-large (Microsoft, MIT licence, ~560M parameters, ~2.2 GB
download): multilingual, Traditional Chinese included, and not gated on Hugging Face. Following
its model card, symmetric-similarity inputs get the "query: " prefix and the embedding is the
attention-masked mean of the last hidden states.

E5 cosines are compressed into roughly 0.7-1.0, so read semantic_similarity as a comparison
between runs, not as a probability that an answer is right.

torch and transformers are imported only when an embedder is loaded, so scoring stays usable
(and testable) without them.
"""

DEFAULT_MODEL = "intfloat/multilingual-e5-large"
PREFIX = "query: "
MAX_LENGTH = 512
BATCH_SIZE = 64


def load_embedder(model_name: str = DEFAULT_MODEL, device: str | None = None):
    """Return a function mapping a list of texts to unit-length embedding vectors (lists)."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()

    @torch.inference_mode()
    def embed(texts):
        vectors = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = tokenizer(
                [PREFIX + t for t in texts[start:start + BATCH_SIZE]],
                max_length=MAX_LENGTH, padding=True, truncation=True, return_tensors="pt",
            ).to(device)
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            vectors.extend(torch.nn.functional.normalize(pooled, dim=-1).float().cpu().tolist())
        return vectors

    return embed

"""Semantic embedding generation for SpikeLog-v2 (TKDE 2024 pipeline): pretrained
FastText 300d vectors with token-level TF-IDF and camel-case sub-token lookup,
averaged per template into event_vectors.npy.
"""

import os
import re
import json
import math
import logging
from collections import Counter

import numpy as np

log = logging.getLogger(__name__)

_DEFAULT_PRETRAINED = "fasttext-wiki-news-subwords-300"


def generate_event_vectors(config: dict, project_root: str):
    """Generate 300-dim vectors per event template; returns the event_vectors.npy path."""
    ds_cfg = config["dataset"]
    data_cfg = config["data"]
    dataset = ds_cfg["name"]
    embedding_dim = data_cfg.get("embedding_dim", 300)

    output_dir = os.path.join(project_root, data_cfg["output_dir"], dataset)
    template_text_file = os.path.join(output_dir, "templates_text.json")
    vectors_file = os.path.join(output_dir, "event_vectors.npy")

    if os.path.exists(vectors_file):
        print(f"[Embed] Event vectors already exist at {vectors_file}")
        return vectors_file

    if not os.path.exists(template_text_file):
        raise FileNotFoundError(
            f"templates_text.json not found at {template_text_file}. "
            "Run preprocessing first."
        )

    with open(template_text_file, "r") as f:
        idx_to_template = json.load(f)

    idx_to_template = {int(k): v for k, v in idx_to_template.items()}

    print(f"[Embed] Generating embeddings for {len(idx_to_template)} templates "
          f"(dim={embedding_dim})...")

    # Pre-camel-case tokens so TF-IDF is computed at token level (matching SpikeLog).
    idx_to_tokens = {idx: _tokenize_template(tmpl)
                     for idx, tmpl in idx_to_template.items()}

    word_vectors = _load_pretrained_vectors(data_cfg, project_root)

    idf = _compute_idf(idx_to_tokens)

    max_idx = max(idx_to_tokens.keys())
    # Row 0 = padding (zeros); rows 1..max_idx = event vectors.
    vectors = np.zeros((max_idx + 1, embedding_dim), dtype=np.float32)

    n_oov_total = 0
    n_subtoken_total = 0

    for idx, tokens in idx_to_tokens.items():
        vec, n_oov, n_sub = _tfidf_weighted_average(
            tokens, word_vectors, idf, embedding_dim
        )
        vectors[idx] = vec
        n_oov_total += n_oov
        n_subtoken_total += n_sub

    np.save(vectors_file, vectors)
    coverage = 100 * (1 - n_oov_total / max(n_subtoken_total, 1))
    print(f"[Embed] Saved event_vectors.npy: shape={vectors.shape}")
    print(f"[Embed] Sub-token coverage: "
          f"{n_subtoken_total - n_oov_total}/{n_subtoken_total} ({coverage:.1f}%)")

    return vectors_file


def load_event_vectors(config: dict, project_root: str) -> np.ndarray:
    """Load pre-generated event vectors. Returns shape (n_events+1, embedding_dim)."""
    ds_cfg = config["dataset"]
    data_cfg = config["data"]
    dataset = ds_cfg["name"]
    output_dir = os.path.join(project_root, data_cfg["output_dir"], dataset)
    vectors_file = os.path.join(output_dir, "event_vectors.npy")
    if not os.path.exists(vectors_file):
        raise FileNotFoundError(
            f"event_vectors.npy not found. Run embedding generation first."
        )
    return np.load(vectors_file)


def _load_pretrained_vectors(data_cfg, project_root):
    """Load pretrained vectors: local .vec (data.pretrained_vectors) else gensim download."""
    pretrained_path = data_cfg.get("pretrained_vectors")

    if pretrained_path:
        full_path = os.path.join(project_root, pretrained_path)
        if os.path.exists(full_path):
            from gensim.models import KeyedVectors
            print(f"[Embed] Loading pretrained vectors from {full_path}...")
            return KeyedVectors.load_word2vec_format(full_path, binary=False)
        else:
            print(f"[Embed] Warning: pretrained_vectors path not found: {full_path}")

    print(f"[Embed] Loading pretrained FastText vectors ({_DEFAULT_PRETRAINED})...")
    print(f"[Embed] First run will download ~1GB. Cached in GENSIM_DATA_DIR (default ~/gensim-data/)")
    import gensim.downloader as api
    return api.load(_DEFAULT_PRETRAINED)


def _tokenize_template(template: str) -> list[str]:
    """Split a template on delimiters (SpikeLog/PLELog regex), original case; standalone
    ``-``/``_`` dropped. Camel-case splitting happens later at lookup time only.
    """
    template = template.replace("<*>", " ")  # Drain wildcard

    raw_tokens = re.split(r'[,\!:=\[\]\(\)\$\s\.\/\#\|\\]', template.strip())

    cleaned = []
    for tok in raw_tokens:
        if re.match(r'^[-_]+$', tok):
            continue
        if tok.strip():
            cleaned.append(tok)

    return cleaned


def _camel_to_tokens(token: str) -> list[str]:
    """Split CamelCase/snake_case/digit boundaries into lowercase sub-tokens (PLELog like_camel_to_tokens)."""
    simple_format = []
    temp = ''
    flag = False  # previous char was uppercase

    for i, ch in enumerate(token):
        if ch in ('-', '_'):
            simple_format.append(temp)
            temp = ''
            flag = False
        elif ch.isdigit():
            simple_format.append(temp)
            simple_format.append(ch)
            temp = ''
            flag = False
        elif ch.islower():
            if flag and len(temp) > 1:
                # e.g. "ABc" → ["A", "Bc"] — last uppercase was start of new word
                w = temp[-1]
                temp = temp[:-1]
                simple_format.append(temp)
                temp = w + ch
            else:
                temp += ch
            flag = False
        else:  # uppercase
            if not flag:
                simple_format.append(temp)
                temp = ''
            temp += ch.lower()
            flag = True

    simple_format.append(temp)
    return [t for t in simple_format if t.strip()]


def _token_to_embedding(token: str, word_vectors, embedding_dim: int):
    """Average pretrained lookups of a token's camel-case sub-tokens; OOV -> zero (SpikeLog).

    Returns (embedding, n_oov, n_subtokens).
    """
    sub_tokens = _camel_to_tokens(token)
    if not sub_tokens:
        return np.zeros(embedding_dim, dtype=np.float64), 0, 0

    emb = np.zeros(embedding_dim, dtype=np.float64)
    n_oov = 0
    for st in sub_tokens:
        if st in word_vectors:
            emb += word_vectors[st]
        else:
            n_oov += 1  # OOV -> zero vector (SpikeLog)

    emb = emb / len(sub_tokens)
    return emb, n_oov, len(sub_tokens)


def _compute_idf(idx_to_tokens: dict) -> dict:
    """Token-level IDF (SpikeLog): IDF(w) = log(N / df), N = #templates, df = #containing w."""
    total = len(idx_to_tokens)
    doc_freq = Counter()
    for tokens in idx_to_tokens.values():
        for word in set(tokens):
            doc_freq[word] += 1

    idf = {}
    for word, df in doc_freq.items():
        idf[word] = math.log(total / df) if df > 0 else 1.0
    return idf


def _tfidf_weighted_average(
    tokens: list[str],
    word_vectors,
    idf: dict,
    embedding_dim: int,
):
    """Template embedding = sum(TF * IDF * token_embedding), TF/IDF at token level (SpikeLog).

    Returns (embedding, n_oov_total, n_subtokens_total).
    """
    if len(tokens) == 0:
        return np.zeros(embedding_dim, dtype=np.float32), 0, 0

    vec = np.zeros(embedding_dim, dtype=np.float64)
    token_counts = Counter(tokens)
    n = len(tokens)
    n_oov_total = 0
    n_sub_total = 0

    for token, count in token_counts.items():
        tf = count / n
        idf_score = idf.get(token, 1.0)

        token_emb, n_oov, n_sub = _token_to_embedding(
            token, word_vectors, embedding_dim
        )
        vec += tf * idf_score * token_emb
        n_oov_total += n_oov
        n_sub_total += n_sub

    return vec.astype(np.float32), n_oov_total, n_sub_total

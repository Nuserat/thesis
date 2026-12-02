"""Isolated retrieval and answer evaluation; does not modify KG/RDF or app RAG."""
from __future__ import annotations
import json, os, re, urllib.request
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.core import load, _tokens

MODEL_CONFIG = {
    "Mistral-7B": os.getenv("MISTRAL_MODEL", "mistral:7b"),
    "Qwen2.5-7B": os.getenv("QWEN_MODEL", "qwen2.5:7b"),
    "LLaMA 2 13B": os.getenv("LLAMA2_MODEL", "llama2:13b"),
    "MedLLaMA 13B": os.getenv("MEDLLAMA_MODEL", "medllama:13b"),
    "LLaMA 3.1 8B": os.getenv("LLAMA31_MODEL", "llama3.1:8b"),
}
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")

def norm(value):
    return re.sub(r"[^a-z0-9]+", " ", str(value).casefold()).strip()

def _docs(records):
    return [" ".join((r.text, r.subject, r.predicate, r.object,
        r.gene, r.chemical, r.pmid, r.source)) for r in records]

def retrieve_rankings(query, records):
    if not records: return {name: [] for name in ("BM25", "TF-IDF", "Entity Matching", "Hybrid")}
    docs = _docs(records)
    bm = np.asarray(BM25Okapi([_tokens(d) or ["empty"] for d in docs]).get_scores(_tokens(query)), dtype=float)
    if bm.max() > 0: bm /= bm.max()
    try:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        matrix = vectorizer.fit_transform(docs)
        tf = cosine_similarity(vectorizer.transform([query]), matrix).ravel()
        if tf.max() > 0: tf /= tf.max()
    except ValueError: tf = np.zeros(len(records))
    q = norm(query)
    ent = np.asarray([sum(bool(norm(e)) and bool(re.search(r"(?<!\w)" + re.escape(norm(e)) + r"(?!\w)", q))
        for e in (r.subject, r.object, r.gene, r.chemical)) for r in records], dtype=float)
    if ent.max() > 0: ent /= ent.max()
    hybrid = .40 * bm + .35 * tf + .25 * ent
    def rank(scores):
        order = np.argsort(-scores, kind="stable")
        return [records[int(i)] for i in order if scores[int(i)] > 0]
    return {"BM25": rank(bm), "TF-IDF": rank(tf), "Entity Matching": rank(ent), "Hybrid": rank(hybrid)}

def retrieval_metrics(retrieved, expected_ids, k=10):
    expected, actual = set(map(str, expected_ids)), {str(r.id) for r in retrieved[:k]}
    tp = len(expected & actual)
    p = tp / len(actual) if actual else 0.0
    r = tp / len(expected) if expected else 0.0
    return {"Retrieval_Precision": p, "Retrieval_Recall": r,
            "Retrieval_F1": 2*p*r/(p+r) if p+r else 0.0}

def answer_metrics(predicted, expected):
    pset, eset = {norm(x) for x in predicted if norm(x)}, {norm(x) for x in expected if norm(x)}
    tp = len(pset & eset)
    p = tp / len(pset) if pset else 0.0
    r = tp / len(eset) if eset else 0.0
    return {"Precision": p, "Recall": r, "F1": 2*p*r/(p+r) if p+r else 0.0,
            "Accuracy": float(pset == eset)}

def extract_answer_entities(answer, records):
    text = norm(answer); vocab = set()
    for rec in records:
        vocab.update(x for x in (rec.subject, rec.object, rec.gene, rec.chemical) if x and norm(x))
    found = set()
    for entity in vocab:
        term = norm(entity)
        if re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text): found.add(entity)
    return found

def baseline_answer(records, k):
    chosen = records[:k]
    answer = "\n".join(f"- {r.text} [Record ID: {r.id}]" for r in chosen)
    entities = {e for r in chosen for e in (r.subject, r.object, r.gene, r.chemical) if e}
    return answer, entities

def generate_ollama(model, question, evidence):
    context = "\n\n".join(f"[{r.id}] {r.text}\nEntities: {r.subject} | {r.predicate} | {r.object}\nSource: {r.source}; PMID: {r.pmid or 'N/A'}" for r in evidence)
    prompt = ("Answer using ONLY the supplied biomedical evidence. Do not invent facts. "
        "Cite record IDs in square brackets. If insufficient, say so.\n\n"
        f"Question: {question}\n\nEvidence:\n{context}\n\nAnswer:")
    payload = json.dumps({"model": model, "prompt": prompt, "stream": False,
                          "options": {"temperature": 0}}).encode()
    req = urllib.request.Request(OLLAMA_URL, data=payload,
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=900) as response:
        result = json.loads(response.read().decode())
    return result.get("response", "").strip()

def load_test_questions(path):
    items = []
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip(): continue
            try: item = json.loads(line)
            except json.JSONDecodeError as exc: raise ValueError(f"Invalid JSONL line {line_no}: {exc}") from exc
            if not isinstance(item, dict) or not item.get("question"):
                raise ValueError(f"Line {line_no} must be an object with question")
            if not isinstance(item.get("expected_entities", []), list) or not isinstance(item.get("expected_evidence_ids", []), list):
                raise ValueError(f"Line {line_no}: expected_entities and expected_evidence_ids must be arrays")
            items.append(item)
    if not items: raise ValueError("Evaluation question file is empty")
    return items

def evaluate_all(test_path, top_k=10, include_llms=True):
    records, questions = load(), load_test_questions(test_path)
    if not records: raise ValueError("No indexed records available")
    answer_rows, retrieval_rows = [], []
    for item in questions:
        query = item["question"]
        expected_entities = item.get("expected_entities", [])
        expected_ids = item.get("expected_evidence_ids", [])
        rankings = retrieve_rankings(query, records)
        for method in ("BM25", "TF-IDF", "Entity Matching"):
            selected = rankings[method][:top_k]
            rm = retrieval_metrics(selected, expected_ids, top_k)
            retrieval_rows.append({"Question": query, "Method": method, **rm})
            answer, predicted = baseline_answer(selected, top_k)
            answer_rows.append({"Question": query, "Method": method, "Answer": answer,
                                **answer_metrics(predicted, expected_entities), **rm, "Error": ""})
        hybrid = rankings["Hybrid"][:top_k]
        rm = retrieval_metrics(hybrid, expected_ids, top_k)
        for label, tag in MODEL_CONFIG.items() if include_llms else []:
            try:
                answer = generate_ollama(tag, query, hybrid)
                predicted = extract_answer_entities(answer, records)
                answer_rows.append({"Question": query, "Method": label, "Model_Tag": tag,
                    "Answer": answer, **answer_metrics(predicted, expected_entities), **rm, "Error": ""})
            except Exception as exc:
                answer_rows.append({"Question": query, "Method": label, "Model_Tag": tag,
                    "Answer": "", "Precision": np.nan, "Recall": np.nan, "F1": np.nan,
                    "Accuracy": np.nan, **rm, "Error": f"{type(exc).__name__}: {exc}"})
    return answer_rows, retrieval_rows

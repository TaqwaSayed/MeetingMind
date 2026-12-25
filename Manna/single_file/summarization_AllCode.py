"""Meeting summarization, everything in one file, kept as short as it can be.

TextRank (extractive) and BART (abstractive) on the same transcript, then ROUGE against the
human summary. Set MEETING below, then run:  python summarization_study.py
"""
import json, re, time
from pathlib import Path

import numpy as np
from rouge_score import rouge_scorer

# ---------------- settings ----------------
MEETING = "ES2004a"          # which meeting to run
MAX_WORDS = 120              # word budget for both methods
CHUNK_TOKENS = 900           # how much text BART reads at once
BART_NAME = "facebook/bart-large-cnn"

HERE = Path(__file__).resolve().parent
ROOT = next((p for p in [HERE] + list(HERE.parents) if (p / "shared").is_dir()), HERE.parent)
TRANSCRIPTS = ROOT / "shared" / "stage2_diarization"
REFERENCES = ROOT / "Manna" / "data" / "ami-summaries"
OUTPUT = ROOT / "shared" / "stage4_summaries"

SENTENCE = re.compile(r"(?<=[.!?])\s+")
NAME = re.compile(r"[A-Z][a-zA-Z]{2,}")
STOP = set("""a an the and or but if of to in on at by for with from as is are was were be been it its
this that these those i we you he she they them our your their not no so do does did have has had can
could would should will just about into over after before than then there here what which who whom how
why when where also very much many more most some any all im gonna got get like okay ok right yeah""".split())

# ---------------- 1. read the transcript ----------------
# One stage-2 JSON -> sentences of at most 40 words, so run-on ASR lines become usable units.
def load_sentences(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    turns = [p["text"] for p in data["paragraphs"]] if data.get("paragraphs") else [data["transcript"]]
    out = []
    for turn in turns:
        for piece in SENTENCE.split(turn):
            words = piece.split()
            for i in range(0, len(words), 40):
                if words[i:i + 40]:
                    out.append(" ".join(words[i:i + 40]))
    return out

# ---------------- 2. TextRank, extractive ----------------
def content_words(text):
    return [w for w in re.findall(r"[a-z0-9']+", text.lower()) if w not in STOP]

# Score each sentence by similarity to the rest, keep the best until the budget is full.
def textrank(sentences, max_words=MAX_WORDS):
    texts = [s for s in sentences if len(s.split()) >= 5]
    vocab = {}
    for text in texts:
        for word in content_words(text):
            vocab.setdefault(word, len(vocab))
    matrix = np.zeros((len(texts), max(len(vocab), 1)))
    for i, text in enumerate(texts):
        for word in content_words(text):
            matrix[i, vocab[word]] += 1
    df = (matrix > 0).sum(axis=0)
    matrix = matrix * (np.log((1 + len(texts)) / (1 + df)) + 1)
    matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-9)

    sim = matrix @ matrix.T                      # cosine similarity between every pair
    np.fill_diagonal(sim, 0)
    sim /= np.maximum(sim.sum(axis=1, keepdims=True), 1e-9)
    score = np.full(len(texts), 1 / len(texts))
    for _ in range(100):                         # PageRank
        score = 0.15 / len(texts) + 0.85 * (sim.T @ score)

    chosen, total = [], 0
    for i in np.argsort(-score):
        n = len(texts[i].split())
        if chosen and total + n > max_words:
            continue
        chosen.append(int(i))
        total += n
    return " ".join(texts[i] for i in sorted(chosen))

# ---------------- 3. BART, abstractive ----------------
TOKENIZER = MODEL = None

def load_bart():
    global TOKENIZER, MODEL
    if MODEL is None:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        TOKENIZER = AutoTokenizer.from_pretrained(BART_NAME)
        MODEL = AutoModelForSeq2SeqLM.from_pretrained(BART_NAME)
        MODEL = MODEL.to("cuda" if torch.cuda.is_available() else "cpu")
        print("BART on", MODEL.device)
    return MODEL

# How many of the summary's content words really appear in the chunk it came from.
def grounding(summary, source):
    words = set(content_words(summary))
    return round(len(words & set(content_words(source))) / len(words), 2) if words else 0.0

# Capitalised words the summary invented, like a place nobody mentioned.
def invented_names(summary, source):
    names = []
    for m in NAME.finditer(summary):
        before = summary[:m.start()].rstrip()
        if before and not before.endswith((".", "!", "?")) and m.group(0).lower() not in source.lower():
            names.append(m.group(0))
    return names

# Summarise every chunk with an equal share of the budget, drop chunks whose summary drifted.
def bart_summary(text, max_words=MAX_WORDS):
    start = time.time()
    load_bart()
    chunks, current, count = [], [], 0
    for piece in SENTENCE.split(text):
        n = len(TOKENIZER.encode(piece, add_special_tokens=False))
        if current and count + n > CHUNK_TOKENS:
            chunks.append(" ".join(current)); current, count = [], 0
        current.append(piece); count += n
    if current:
        chunks.append(" ".join(current))
    print("chunks:", len(chunks))

    share = max(20, max_words // len(chunks))
    max_length, min_length = int(share * 1.3), max(12, int(share * 1.3) // 2)
    parts = []
    for i, chunk in enumerate(chunks, 1):
        inputs = TOKENIZER(chunk, return_tensors="pt", truncation=True, max_length=1024).to(MODEL.device)
        out = MODEL.generate(**inputs, max_length=max_length, min_length=min_length,
                             num_beams=4, length_penalty=2.0, no_repeat_ngram_size=3)
        piece = TOKENIZER.decode(out[0], skip_special_tokens=True).strip()
        score, invented = grounding(piece, chunk), invented_names(piece, chunk)
        keep = score >= 0.35 and not invented
        print("chunk %d/%d: %d words, grounding %s%s%s" % (i, len(chunks), len(piece.split()), score,
              ", invented " + ", ".join(invented) if invented else "", "" if keep else " -> dropped"))
        if keep:
            parts.append(piece)
    summary = " ".join(parts)
    print("final: %d words, %d of %d chunks kept" % (len(summary.split()), len(parts), len(chunks)))
    return summary, round(time.time() - start, 1)

# ---------------- 4. ROUGE ----------------
# ROUGE-1/2/L F1 against the human summary, with its four heading lines removed.
def rouge(candidate, reference_path):
    headings = {"ABSTRACT", "DECISIONS", "PROBLEMS", "PROBLEMS/ISSUES", "ACTIONS"}
    lines = Path(reference_path).read_text(encoding="utf-8").splitlines()
    reference = " ".join(l.strip() for l in lines if l.strip() and l.strip().upper() not in headings)
    scores = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True).score(reference, candidate)
    return {k: round(v.fmeasure, 4) for k, v in scores.items()}

# ---------------- 5. the JSON the frontend reads ----------------
def build_record(meeting_id, path, textrank_text, textrank_rouge, bart_text, bart_rouge):
    chosen = "bart" if bart_rouge.get("rougeL", 0) > textrank_rouge.get("rougeL", 0) else "textrank"
    summary = bart_text if chosen == "bart" else textrank_text
    try:
        source = Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        source = Path(path).as_posix()
    return {
        "meeting_id": meeting_id, "stage": "stage4_summaries", "source": source,
        "methods": {"textrank": {"summary": textrank_text, "rouge": textrank_rouge},
                    "bart": {"summary": bart_text, "rouge": bart_rouge}},
        "chosen_method": chosen, "summary": summary,
        "key_points": [p.strip() for p in SENTENCE.split(summary) if len(p.split()) >= 4][:6],
    }

# ---------------- 6. run one meeting ----------------
if __name__ == "__main__":
    path = TRANSCRIPTS / (MEETING + ".json")
    sentences = load_sentences(path)
    print(MEETING, "-", len(sentences), "sentences")

    t_text = textrank(sentences)
    t_rouge = rouge(t_text, REFERENCES / (MEETING + ".txt"))
    print("\nTextRank: %d words  ROUGE %s" % (len(t_text.split()), t_rouge))
    print(t_text)

    b_text, seconds = bart_summary(" ".join(sentences))
    b_rouge = rouge(b_text, REFERENCES / (MEETING + ".txt"))
    print("\nBART: %d words in %ss  ROUGE %s" % (len(b_text.split()), seconds, b_rouge))
    print(b_text)

    record = build_record(MEETING, path, t_text, t_rouge, b_text, b_rouge)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    out = OUTPUT / (MEETING + ".json")
    out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("\nchosen:", record["chosen_method"], "| key points:", len(record["key_points"]))
    print("written:", out)

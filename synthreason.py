#!/usr/bin/env python3
"""
SynthReason (Python port)
=========================

A Python rewrite of the C++ SynthReason / learn programs. It keeps the same
ideas (word-category files, a "knowledgebase" of [descriptor>word:...]
segments, context matching) but its output is NEW LISTS: for a given context
word it builds one ranked word list per category and writes each to its own
text file (plus a combined JSON file and a few generated sentences).

Usage
-----
  # 1) (optional) learn a knowledgebase from any plain-text document
  python synthreason.py learn humanity.txt -k knowledgebase.txt

  # 2) build new lists for a context word from a knowledgebase
  python synthreason.py lists human -k conscious -o new_lists

  # the knowledgebase may be one in the original C++ format ("conscious"),
  # or one produced by the `learn` command above (same format).

  # 3) just generate sentences
  python synthreason.py say human -k conscious -n 5

  # 4) LIVE mode: a Markov model streams text in the prompt while, every few
  #    words, it rebuilds NEW lists from what it just wrote (and learns from it)
  python synthreason.py live human -k conscious -o live_lists
  python synthreason.py live human -k conscious -w 0      # run until Ctrl+C

  Every round also adds NEW words: real words from the dataset (the
  knowledgebase and the category files) that have not appeared in ANY list so
  far. They go into the round's "newword" list and into the generated text, so
  each round's lists contain words no earlier list had.  --no-new switches
  this off.
"""

import argparse
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from word_reasoning import WordReasoner, update_categories, write_report, UNKNOWN
from dataset_discovery import discover
from bpe_tokenizer import ByteBPE

# category file  ->  descriptor used inside the knowledgebase
CATEGORY_FILES = {
    "verbs.txt": "desverb",
    "adj.txt": "desadj",
    "adjpeople.txt": "desadjp",
    "adv.txt": "desadv",
    "advtime.txt": "desadvtime",
    "prep.txt": "desprep",
    "qualities.txt": "desqualities",
    "names.txt": "who",
    "objects.txt": "what",
    "actions.txt": "how",
    "descriptions.txt": "describe",
    "bridges.txt": "bridge",
    "places.txt": "where",
    "time.txt": "when",
    "reason.txt": "why",
    "emotion.txt": "feel",
    "Numbers.txt": "count",
    "concept.txt": "concept",
    "Command.txt": "command",
}

# sentence templates (the old "SentStruct" series), filled from the lists
SENTENCE_STRUCTURES = [
    ["desadj", "describe", "desverb", "desadv"],
    ["describe", "how", "desprep", "describe"],
    ["desadj", "describe", "bridge", "desadj"],
    ["describe", "desverb", "desprep", "desqualities"],
    ["desadv", "how", "describe"],
]

FALLBACK_DESCRIPTOR = "describe"
STOPWORDS = {"the", "a", "an", "and", "or", "of", "to", "in", "is", "it", "that", "this"}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def read_text(path):
    data = Path(path).read_bytes()
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def load_categories(directory):
    """Return {descriptor: set(words)} read from the category files."""
    cats = defaultdict(set)
    for fname, desc in CATEGORY_FILES.items():
        p = Path(directory) / fname
        if not p.exists():
            continue
        for line in read_text(p).splitlines():
            w = line.strip().lower()
            if w:
                cats[desc].add(w)
    return cats


def tokenize(text):
    return re.findall(r"[a-z0-9][a-z0-9'-]*", text.lower())


# --------------------------------------------------------------------------
# knowledgebase  (list of segments, each a list of (descriptor, word))
# --------------------------------------------------------------------------
def parse_knowledgebase(path):
    text = read_text(path)
    segments = []
    for raw in re.findall(r"\[(.*?)\]", text, re.S):
        seg = []
        for tok in raw.split(":"):
            if ">" in tok:
                desc, word = tok.split(">", 1)
                desc, word = desc.strip(), word.strip().lower()
                if desc and word:
                    seg.append((desc, word))
        if seg:
            segments.append(seg)
    return segments


def save_knowledgebase(segments, path):
    out = []
    for i, seg in enumerate(segments, 1):
        out.append("[count>%d:" % i + ":".join("%s>%s" % t for t in seg) + ":]")
    Path(path).write_text("\n".join(out), encoding="utf-8")


def reason_words(sequences, cat_dir, threshold=5.0):
    cats = load_categories(cat_dir)
    reasoner = WordReasoner(cats, threshold=threshold).fit(sequences)
    return reasoner, reasoner.classify(sequences)


def learn(text_path, cat_dir, sentences_per_segment=2, *, threshold=5.0,
          update_dicts=False, report_path=None):
    """Classify words using lexical evidence and their observed context."""
    text = read_text(text_path)
    sentences = [tokenize(s) for s in re.split(r"(?<=[.!?])\s+|\n{2,}", text) if s.strip()]
    reasoner, report = reason_words(sentences, cat_dir, threshold)
    segments, buf = [], []
    for n, seq in enumerate(sentences, 1):
        for i, w in enumerate(seq):
            labels = (reasoner.labels(w, report) if w in reasoner.index else
                      reasoner.compare_and_reason(seq, i)["categories"])
            for d in labels:
                buf.append((d, w))
        if n % sentences_per_segment == 0 and buf:
            segments.append(buf)
            buf = []
    if buf:
        segments.append(buf)
    if report_path:
        write_report(report, report_path)
    if update_dicts:
        changes = update_categories(report, cat_dir, CATEGORY_FILES)
        print("Dictionary entries added: %d across %d files" % (sum(changes.values()), len(changes)))
    print("Unfamiliar words: %d inferred, %d for review" %
          (sum(v["status"] == "inferred" for v in report.values()),
           sum(v["status"] == "review" for v in report.values())))
    return segments


def document_records(paths):
    records = []
    for path in paths:
        text = read_text(path)
        for n, raw in enumerate(re.split(r"(?<=[.!?])\s+|\n{2,}", text), 1):
            if raw.strip():
                tokens = tokenize(raw)
                if tokens:
                    records.append((str(Path(path)), n, raw.strip(), tokens))
    return records


def kb_sequences(segments):
    """Recover word order, ignoring segment counters and duplicate labels."""
    result = []
    for seg in segments:
        if seg and seg[0][0] == "count" and seg[0][1].isdigit():
            seg = seg[1:]
        seq = []
        for _, w in seg:
            if not seq or seq[-1] != w:
                seq.append(w)
        if seq:
            result.append(seq)
    return result


# --------------------------------------------------------------------------
# querying  (simple Bayesian-style content matching)
# --------------------------------------------------------------------------
def build_lists(segments, context, min_len=2):
    """
    Return {descriptor: [(word, score), ...]} ranked best-first.

    score = P(word | context) / P(word)   (lift), damped by how often the
    word appears near the context so one-off words don't dominate.
    """
    ctx_words = [c.lower() for c in tokenize(context)]
    total_seg = len(segments)
    word_seg = Counter()          # in how many segments does each word occur
    ctx_seg = Counter()           # ... and in how many context segments
    desc_of = defaultdict(Counter)
    n_ctx = 0

    for seg in segments:
        words = {w for _, w in seg}
        hit = any(c in words for c in ctx_words)
        n_ctx += hit
        for w in words:
            word_seg[w] += 1
            if hit:
                ctx_seg[w] += 1
        if hit:
            for d, w in seg:
                desc_of[d][w] += 1

    result = {}
    if n_ctx == 0:
        return result
    for desc, counter in desc_of.items():
        ranked = []
        for w, c in counter.items():
            if w in ctx_words or w in STOPWORDS or len(w) < min_len:
                continue
            p_w_ctx = ctx_seg[w] / n_ctx
            p_w = word_seg[w] / total_seg
            lift = p_w_ctx / p_w
            ranked.append((w, round(lift * math.log1p(c), 4)))
        ranked.sort(key=lambda t: (-t[1], t[0]))
        if ranked:
            result[desc] = ranked
    return result


def generate_sentences(lists, n=5, rng=None):
    rng = rng or random.Random()
    sentences = []
    for _ in range(n):
        structure = rng.choice(SENTENCE_STRUCTURES)
        words = []
        for desc in structure:
            pool = lists.get(desc)
            if not pool:
                continue
            top = pool[:15]
            pick = rng.choices([w for w, _ in top], weights=[s + 0.01 for _, s in top])[0]
            if pick not in words:
                words.append(pick)
        if words:
            sentences.append(" ".join(words).capitalize() + ".")
    return sentences


# --------------------------------------------------------------------------
# output: NEW LISTS
# --------------------------------------------------------------------------
def write_lists(lists, context, out_dir, top=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"\W+", "_", context.strip().lower()) or "context"
    written = []
    for desc, ranked in sorted(lists.items()):
        words = [w for w, _ in ranked[:top]]
        p = out / ("%s_%s.txt" % (safe, desc))
        p.write_text("\n".join(words) + "\n", encoding="utf-8")
        written.append(p)
    combined = {d: [w for w, _ in r[:top]] for d, r in lists.items()}
    jp = out / ("%s_lists.json" % safe)
    jp.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    written.append(jp)
    return written


# --------------------------------------------------------------------------
# Markov model + live generation (text and new lists are made together)
# --------------------------------------------------------------------------
class MarkovModel:
    """BPE order-2 Markov model; displays complete observed candidate words.

    Word lists are symbolic constraints. All transition likelihoods use
    ordered BPE token IDs, including the space ending each candidate.
    """

    def __init__(self):
        self.tokenizer=ByteBPE()
        self.order1=defaultdict(Counter)
        self.order2=defaultdict(Counter)
        self.unigrams=Counter()
        self.words=set()

    def train(self, words):
        seq=[w for i,w in enumerate(words) if i==0 or w!=words[i-1]]
        if not seq: return
        self.words.update(seq)
        ids=[0,0]+self.tokenizer.encode(" ".join(seq)+" ")
        self.unigrams.update(ids[2:])
        for a,b in zip(ids,ids[1:]): self.order1[a][b]+=1
        for a,b,c in zip(ids,ids[1:],ids[2:]): self.order2[a,b][c]+=1

    def train_segments(self,segments):
        rows=kb_sequences(segments)
        self.tokenizer=ByteBPE.fit((" ".join(row) for row in rows))
        for row in rows: self.train(row)

    def next_word(self, history, boost, rng):
        pool=sorted((self.words & set(boost)) - set(history[-3:]))
        if not pool: return None
        # Bound scoring for large dictionaries, prioritising current lists.
        pool=sorted(pool,key=lambda w:(-boost[w],w))[:256]
        context=([0,0]+self.tokenizer.encode(" ".join(history)+" "))[-2:]
        total=sum(self.unigrams.values())
        if not total: return None
        scores=[]
        for word in pool:
            ids=self.tokenizer.encode(word+" ")
            hist=list(context)
            logp=0.
            for token in ids:
                c2=self.order2.get(tuple(hist),{})
                c1=self.order1.get(hist[-1],{})
                p0=(self.unigrams[token]+.01)/(total+.01*self.tokenizer.vocab_size)
                p1=(c1.get(token,0)+2*p0)/(sum(c1.values())+2)
                p2=(c2.get(token,0)+2*p1)/(sum(c2.values())+2)
                logp+=math.log(p2)
                hist=[hist[-1],token]
            scores.append(logp/max(1,len(ids))+math.log1p(boost[word]))
        peak=max(scores)
        return rng.choices(pool,weights=[math.exp(v-peak) for v in scores])[0]


def pick_new_words(n, kb_words, cat_words, listed, rng):
    """
    Pick n words that exist in the dataset but are in none of the lists yet.
    Knowledgebase words come first (the Markov model has transitions for them),
    category-file words are used if the knowledgebase runs out.
    """
    out = []
    for pool in (kb_words, cat_words):
        tries = 0
        while pool and len(out) < n and tries < 5000:
            tries += 1
            w = rng.choice(pool)
            if w not in listed and w not in out:
                out.append(w)
        if len(out) >= n:
            break
    return out


def list_boost(lists):
    """word -> 0..3 weight taken from the ranked lists (best score wins)."""
    best = {}
    for ranked in lists.values():
        for w, sc in ranked:
            best[w] = max(best.get(w, 0.0), sc)
    top = max(best.values()) if best else 1.0
    return {w: 3.0 * sc / top for w, sc in best.items()}


def pick_from_lists(lists, history, rng):
    """Fallback when the Markov chain has no transition: draw from a list."""
    descs = [d for d in lists if lists[d]]
    if not descs:
        return None
    desc = rng.choices(descs, weights=[len(lists[d]) for d in descs])[0]
    top = [t for t in lists[desc][:15] if t[0] not in history[-3:]] or lists[desc][:15]
    return rng.choices([w for w, _ in top], weights=[s + 0.01 for _, s in top])[0]


def run_live(args, segments):
    rng = random.Random(args.seed)
    context = args.context
    if not context:
        try:
            context = input("Context word(s): ").strip()
        except EOFError:
            context = ""
    anchor = tokenize(context)
    if not anchor:
        print("Need a context to start from.", file=sys.stderr)
        return 1
    lists = build_lists(segments, context)
    if not lists:
        print("Nothing in the knowledgebase matches %r" % context, file=sys.stderr)
        return 2

    # Classify old KB vocabulary from observed KB context, never from generated text.
    reasoner, reason_report = reason_words(kb_sequences(segments), args.data_dir, args.threshold)
    # Upgrade legacy fallback labels for previously unseen words.
    # Keep manually annotated categories. Replace only legacy ambiguous fallback
    # or unknown tags, and remove the synthetic segment header.
    explicit = defaultdict(set)
    for seg in segments:
        body = seg[1:] if seg and seg[0][0] == "count" and seg[0][1].isdigit() else seg
        for d, w in body:
            if d in CATEGORY_FILES.values() and d != FALLBACK_DESCRIPTOR:
                explicit[w].add(d)
    for w, labels in explicit.items():
        if w not in reasoner.index:
            reason_report[w]["categories"] = sorted(labels)
            reason_report[w]["status"] = "kb-labelled"
    revised = []
    for seg in segments:
        body = seg[1:] if seg and seg[0][0] == "count" and seg[0][1].isdigit() else seg
        revised.append([(d, w) for w, group in groupby(body, key=lambda pair: pair[1])
                        for d in sorted(set(reasoner.labels(w, reason_report)) |
                                        {d for d, _ in group
                                         if d in CATEGORY_FILES.values() and d != FALLBACK_DESCRIPTOR})])
    segments = revised
    cats = load_categories(args.data_dir)
    model = MarkovModel()
    model.train_segments(segments)
    out_dir = Path(args.out)
    if not args.no_write:
        write_report(reason_report, out_dir / "word_reasoning.json")

    # the dataset = knowledgebase words + category-file words
    kb_words = sorted({w for seg in segments for _, w in seg if w.isalpha() and len(w) >= 4})
    cat_words = sorted({w for ws in cats.values() for w in ws if w.isalpha() and len(w) >= 4})
    listed = set(anchor)        # every word that has appeared in any list so far
    new_all = []                # every new word picked, in order

    history, focus = list(anchor), list(anchor)
    total, rnd, col, sent_len = 0, 0, 0, 0
    sent_target = rng.randint(7, 13)
    start_of_sentence = True
    width = 78
    print("Live mode - Ctrl+C to stop. Lists are rebuilt every %d words.\n" % args.round_size)

    def emit(chunk):
        nonlocal col
        if col and col + len(chunk) + 1 > width:
            sys.stdout.write("\n")
            col = 0
        sys.stdout.write(("" if col == 0 else " ") + chunk)
        col += len(chunk) + (0 if col == 0 else 1)
        sys.stdout.flush()

    try:
        while args.words == 0 or total < args.words:
            rnd += 1
            # ---- make NEW lists from the latest focus words -----------------
            ctx = " ".join(dict.fromkeys(anchor + focus))
            lists = build_lists(segments, ctx) or lists
            fresh = []
            for ranked in lists.values():
                listed.update(w for w, _ in ranked)
            listed.update(focus)
            if not args.no_new:
                fresh = pick_new_words(args.new_per_round, kb_words, cat_words, listed, rng)
                listed.update(fresh)
                new_all.extend(fresh)
                lists = dict(lists)
                if fresh:
                    lists["newword"] = [(w, 1.0) for w in fresh]
                    for w in fresh:
                        for d in reasoner.labels(w, reason_report):
                            ranked = lists.setdefault(d, [])
                            if not any(old == w for old, _ in ranked):
                                # Place fresh words near the top so they survive top-50 output.
                                ranked.insert(0, (w, 1.0))
            boost = list_boost(lists)
            where = "(not written)"
            if not args.no_write:
                rdir = out_dir / ("round_%03d" % rnd)
                write_lists(lists, "round_%03d" % rnd, rdir, top=50)
                where = str(rdir)
                if new_all:
                    (out_dir / "all_new_words.txt").write_text(
                        "\n".join(new_all) + "\n", encoding="utf-8")
            if col:
                sys.stdout.write("\n")
                col = 0
            sys.stdout.write("\n[round %d] focus: %s | %d lists, %d words -> %s\n"
                             % (rnd, " ".join(focus[-6:]), len(lists),
                                sum(len(v) for v in lists.values()), where))
            if fresh:
                sys.stdout.write("          new words (in the dataset, in no list yet): %s\n"
                                 % ", ".join(fresh))

            # ---- generate text with the Markov model ------------------------
            round_words = []
            slots = sorted(rng.sample(range(args.round_size), min(len(fresh), args.round_size)))
            insert_at = dict(zip(slots, fresh))
            for i in range(args.round_size):
                if args.words and total >= args.words:
                    break
                w = insert_at.get(i) or model.next_word(history, boost, rng) \
                    or pick_from_lists(lists, history, rng)
                if w is None:
                    break
                history.append(w)
                history[:] = history[-6:]
                round_words.append(w)
                total += 1
                sent_len += 1
                chunk = w.capitalize() if start_of_sentence else w
                start_of_sentence = False
                if sent_len >= sent_target:
                    chunk += "."
                    sent_len, start_of_sentence = 0, True
                    sent_target = rng.randint(7, 13)
                emit(chunk)
                if args.delay:
                    time.sleep(args.delay)
            if not round_words:
                break

            # ---- learn from what was just written (so the next lists differ)
            seg = []
            for w in round_words:
                for d in reasoner.labels(w, reason_report):
                    seg.append((d, w))
            segments.append(seg)
            model.train(round_words)
            focus = round_words[-args.window:]
    except KeyboardInterrupt:
        pass

    sys.stdout.write("\n\nStopped after %d words and %d rounds of lists.\n" % (total, rnd))
    if new_all:
        print("Added %d new words that were in no earlier list (e.g. %s)"
              % (len(new_all), ", ".join(new_all[:6])))
    if not args.no_write:
        print("Lists are in %s/round_001 ... round_%03d" % (out_dir, rnd))
    if args.save_kb:
        save_knowledgebase(segments, args.save_kb)
        print("Grown knowledgebase saved to %s" % args.save_kb)
    return 0


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] in {"neural-predict", "neural-type", "neural-word-predict", "neural-word-type"}:
        try:
            if argv[0].startswith("neural-word-"):
                from typing_predictor import main as typing_main
            else:
                from input_predictor import main as typing_main
        except ModuleNotFoundError as exc:
            if exc.name == "numpy":
                print("Neural commands require NumPy: python -m pip install numpy", file=sys.stderr)
                return 2
            raise
        return typing_main([argv[0].removeprefix("neural-").removeprefix("word-"), *argv[1:]])
    if argv and argv[0] in {"neural-train", "neural-generate"}:
        try:
            from review_neural import main as neural_main
        except ModuleNotFoundError as exc:
            if exc.name == "numpy":
                print("Neural commands require NumPy: python -m pip install numpy", file=sys.stderr)
                return 2
            raise
        return neural_main([argv[0].removeprefix("neural-"), *argv[1:]])
    ap = argparse.ArgumentParser(description="SynthReason in Python: builds new word lists.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("neural-train", help="train a neural BPE trigram model on review JSONL")
    sub.add_parser("neural-generate", help="generate using a trained review BPE trigram model")
    sub.add_parser("neural-predict", help="predict a complete next input from the previous submitted input")
    sub.add_parser("neural-type", help="open the complete-input prediction editor")
    sub.add_parser("neural-word-predict", help="BPE-based whole-word predictor")
    sub.add_parser("neural-word-type", help="BPE-based predictive typing editor")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-d", "--data-dir", default=".", help="folder holding verbs.txt, adj.txt, ... (default: .)")
    common.add_argument("-k", "--kb", default="knowledgebase.txt", help="knowledgebase file")

    pl = sub.add_parser("learn", parents=[common], help="learn a text document into a knowledgebase")
    pl.add_argument("document")
    pl.add_argument("--threshold", type=float, default=5.0, help="minimum heuristic evidence score")
    pl.add_argument("--no-update-dicts", action="store_true", help="classify without changing category files")
    pl.add_argument("--reason-log", help="JSON evidence report (default: KB filename + .reasoning.json)")

    pc = sub.add_parser("classify", parents=[common], help="reason about unfamiliar words in text")
    pc.add_argument("text")
    pc.add_argument("--threshold", type=float, default=5.0)
    pc.add_argument("--update-dicts", action="store_true", help="persist accepted words in category files")
    pc.add_argument("--reason-log", help="optional JSON report file")

    pd = sub.add_parser("discover", parents=[common], help="construct a dataset from compared observed use cases")
    pd.add_argument("documents", nargs="+", help="target plain-text documents")
    pd.add_argument("--reference", action="append", default=[], help="separate reference text; repeat for multiple files")
    pd.add_argument("--word", action="append", default=[], help="specific target word, including known words; repeat as needed")
    pd.add_argument("-o", "--out", default="discovered_dataset")
    pd.add_argument("--threshold", type=float, default=5.0)
    pd.add_argument("--min-support", type=int, default=2, help="minimum distinct non-rival reference words")
    pd.add_argument("--allow-rule-only", action="store_true", help="allow heuristic classifications without sufficient compared cases")
    pd.add_argument("--update-dicts", action="store_true", help="append intersection categories to seed dictionaries")

    pq = sub.add_parser("lists", parents=[common], help="create new lists for a context")
    pq.add_argument("context")
    pq.add_argument("-o", "--out", default="new_lists")
    pq.add_argument("-t", "--top", type=int, default=50, help="max words per list")
    pq.add_argument("-n", "--sentences", type=int, default=5)

    ps = sub.add_parser("say", parents=[common], help="print generated sentences")
    ps.add_argument("context")
    ps.add_argument("-n", "--sentences", type=int, default=5)

    pv = sub.add_parser("live", parents=[common],
                        help="BPE Markov text in the prompt + new lists generated as it goes")
    pv.add_argument("context", nargs="?", help="starting context (asked for if omitted)")
    pv.add_argument("-o", "--out", default="live_lists", help="folder for the round_NNN list folders")
    pv.add_argument("-w", "--words", type=int, default=300, help="total words to write (0 = until Ctrl+C)")
    pv.add_argument("-r", "--round-size", type=int, default=12, help="words per round before lists are rebuilt")
    pv.add_argument("--threshold", type=float, default=5.0, help="minimum evidence score for unfamiliar words")
    pv.add_argument("--window", type=int, default=4, help="how many recent words become the next context")
    pv.add_argument("--delay", type=float, default=0.04, help="seconds between words (0 = instant)")
    pv.add_argument("--no-write", action="store_true", help="do not write list files")
    pv.add_argument("--save-kb", help="save the grown knowledgebase here when done")
    pv.add_argument("--seed", type=int, help="random seed")
    pv.add_argument("--new-per-round", type=int, default=3,
                    help="dataset words per round that are in no list yet")
    pv.add_argument("--no-new", action="store_true", help="do not add new-to-the-lists words")

    args = ap.parse_args(argv)

    if args.cmd in {"learn", "live", "classify", "discover"} and (
            not math.isfinite(args.threshold) or args.threshold <= 0):
        ap.error("--threshold must be finite and positive")
    if args.cmd == "discover":
        if args.min_support < 1:
            ap.error("--min-support must be at least 1")
        targets = document_records(args.documents)
        refs = document_records(args.reference) if args.reference else None
        if not targets or (refs is not None and not refs):
            ap.error("target and reference documents must contain text")
        selected = [w for raw in args.word for w in tokenize(raw)]
        if args.word and not selected:
            ap.error("--word must contain at least one word")
        manifest = discover(targets, refs, load_categories(args.data_dir),
                            CATEGORY_FILES, args.out, words=selected,
                            threshold=args.threshold, min_support=args.min_support,
                            strict=not args.allow_rule_only,
                            update_directory=args.data_dir if args.update_dicts else None)
        print(json.dumps(manifest, indent=2))
        return 0

    if args.cmd == "classify":
        seqs = [tokenize(t) for t in re.split(r"(?<=[.!?])\s+|\n{2,}", args.text) if t.strip()]
        reasoner, report = reason_words(seqs, args.data_dir, args.threshold)
        for w in sorted({w for seq in seqs for w in seq}):
            if w not in report:
                report[w] = {"status": "known", "categories": reasoner.labels(w, report),
                             "candidates": []}
        print(json.dumps(report, indent=2))
        if args.reason_log:
            write_report(report, args.reason_log)
        if args.update_dicts:
            changes = update_categories(report, args.data_dir, CATEGORY_FILES)
            print("Added %d category entries" % sum(changes.values()), file=sys.stderr)
        return 0

    if args.cmd == "learn":
        segs = learn(args.document, args.data_dir, threshold=args.threshold,
                     update_dicts=not args.no_update_dicts,
                     report_path=args.reason_log or str(args.kb) + ".reasoning.json")
        save_knowledgebase(segs, args.kb)
        print("Learned %d segments from %s -> %s" % (len(segs), args.document, args.kb))
        return 0

    segs = parse_knowledgebase(args.kb)
    if not segs:
        print("No segments found in %s" % args.kb, file=sys.stderr)
        return 1
    if args.cmd == "live":
        return run_live(args, segs)

    lists = build_lists(segs, args.context)
    if not lists:
        print("Nothing in the knowledgebase matches %r" % args.context, file=sys.stderr)
        return 2

    if args.cmd == "lists":
        files = write_lists(lists, args.context, args.out, args.top)
        print("Created %d new files in %s/:" % (len(files), args.out))
        for desc, ranked in sorted(lists.items()):
            print("  %-13s %3d words  e.g. %s" % (desc, len(ranked), ", ".join(w for w, _ in ranked[:5])))
        print()

    for s in generate_sentences(lists, args.sentences):
        print(s)
    return 0


if __name__ == "__main__":
    sys.exit(main())

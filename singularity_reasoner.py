#!/usr/bin/env python3
"""
vocabpack_struct_bpe.py  (Structure-Encoded BPE + Populated Markov Paragraph Templates + Validity Gate)

Full standalone pipeline extending vocabpack_instruct.py:
  1. Loads HuggingFace datasets (default: WizardLM/WizardLM_evol_instruct_V2_196k) or local files
  2. Tags paragraph & clause discourse roles (25 roles: LEAD, ELAB, EVIDENCE, CONTRAST, EXAMPLE, CONCLUDE,
     DEFINE, CONTEXT, CAUSE, EFFECT, PROCESS, COMPARE, ANALOGY, ASSUMPTION, CAVEAT, REBUT, QUANTIFY,
     HISTORY, RISK, BENEFIT, RECOMMEND, PREREQ, IMPLICATION, QUESTION, TRANSITION)
  3. Injects structural role tokens (<|p:ROLE|>, <|/p|>) directly into BPE training & encoding
     so subword merges respect structural boundaries and encode discourse structure natively
  4. Fits a higher-order Markov transition model (with backoff) over structural role chains +
     role-conditioned BPE anchors
  5. Synthesizes reusable paragraph templates AND dynamically populates every slot guide using
     role-conditioned n-gram generation and corpus retrieval, exporting both populated templates and
     clean paragraphs for training
  6. Packs everything into a VPK5 binary index with delta+varint position encoding, n-gram retrieval,
     and the statistical Validity Gate

Usage:
  pip install datasets numpy
  python vocabpack_struct_bpe.py --hf WizardLM/WizardLM_evol_instruct_V2_196k --max-examples 20000 \
      --vocab 4096 --order 6 --export-dataset templates_train.jsonl --save wiz_struct.pack
  python vocabpack_struct_bpe.py --load wiz_struct.pack --template "quantum tunneling in semiconductors"
  python vocabpack_struct_bpe.py --load wiz_struct.pack --template "tidal energy" --all-roles
  python vocabpack_struct_bpe.py --load wiz_struct.pack --template "tidal energy" --min-roles 10 --max-roles 18
  python vocabpack_struct_bpe.py --load wiz_struct.pack --chat --max-gate        (chat: /roles 8 16 | /roles all)
"""
import os

os.environ.setdefault("MULTIPROCESSING_START_METHOD", "spawn")

import re
import math
import json
import gzip
import time
import struct
import random
import argparse
from itertools import combinations
from collections import Counter, defaultdict

import numpy as np

U, A, END_TAG = "<|user|>\n", "<|assistant|>\n", "<|end|>"
T0 = time.time()

# ============================================================================
# Structural discourse tokens encoded directly into the BPE vocabulary
# 25 discourse roles. ROLE_SLOT_META is the single source of truth: role names, open tags and
# SPECIAL_TOKENS are all derived from it, so adding a role here is the only edit needed.
#   slot_name   : the slot this role fills
#   guide       : instruction text for the slot (anchor + slot placeholders)
#   seed_prefix : how a sentence in this role begins; the n-gram generator continues from it
#   frame       : the template clause used by MarkovStructureModel.build_template
#                 (placeholders: {prompt_part}, {DETAIL})
# ============================================================================
ROLE_SLOT_META = {
    # ---- original six
    "LEAD": {
        "slot_name": "PRIMARY_CLAIM",
        "guide": "State the core thesis regarding {{{anchor}}} and {{{PRIMARY_CLAIM}}}.",
        "seed_prefix": "Specifically, {anchor}",
        "frame": "State the core thesis for {prompt_part} and frame {DETAIL}.",
    },
    "ELAB": {
        "slot_name": "MECHANISM_OR_DETAIL",
        "guide": "Elaborate on {{{anchor}}} by explaining {{{MECHANISM_OR_DETAIL}}}.",
        "seed_prefix": "In particular, {anchor} works by",
        "frame": "Elaborate on {prompt_part} by detailing {DETAIL}.",
    },
    "EVIDENCE": {
        "slot_name": "SUPPORTING_PROOF",
        "guide": "Provide empirical or logical evidence around {{{anchor}}}: {{{SUPPORTING_PROOF}}}.",
        "seed_prefix": "Because {anchor} demonstrates that",
        "frame": "Provide supporting evidence for {prompt_part}: {DETAIL}.",
    },
    "CONTRAST": {
        "slot_name": "COUNTERPOINT_OR_LIMIT",
        "guide": "Introduce a nuance, boundary condition, or counterpoint to {{{anchor}}}: {{{COUNTERPOINT_OR_LIMIT}}}.",
        "seed_prefix": "However, {anchor} also faces",
        "frame": "Address boundary conditions or contrast {prompt_part} with {DETAIL}.",
    },
    "EXAMPLE": {
        "slot_name": "SPECIFIC_EXAMPLE",
        "guide": "Ground {{{anchor}}} with a concrete instantiation: {{{SPECIFIC_EXAMPLE}}}.",
        "seed_prefix": "For example, {anchor} appears when",
        "frame": "Illustrate {prompt_part} using {DETAIL}.",
    },
    "CONCLUDE": {
        "slot_name": "FINAL_IMPLICATION",
        "guide": "Synthesize the takeaway on {{{anchor}}} into {{{FINAL_IMPLICATION}}}.",
        "seed_prefix": "In summary, {anchor} ensures that",
        "frame": "Synthesize the takeaway on {prompt_part} around {DETAIL}.",
    },
    # ---- nineteen more
    "DEFINE": {
        "slot_name": "PRECISE_DEFINITION",
        "guide": "Define {{{anchor}}} precisely: {{{PRECISE_DEFINITION}}}.",
        "seed_prefix": "By definition, {anchor} refers to",
        "frame": "Define {prompt_part} precisely, stating {DETAIL}.",
    },
    "CONTEXT": {
        "slot_name": "BACKGROUND_CONTEXT",
        "guide": "Situate {{{anchor}}} within its wider field: {{{BACKGROUND_CONTEXT}}}.",
        "seed_prefix": "In context, {anchor} sits within",
        "frame": "Place {prompt_part} in its wider context by noting {DETAIL}.",
    },
    "CAUSE": {
        "slot_name": "ROOT_CAUSE",
        "guide": "Identify what gives rise to {{{anchor}}}: {{{ROOT_CAUSE}}}.",
        "seed_prefix": "At root, {anchor} arises from",
        "frame": "Explain what causes {prompt_part}, namely {DETAIL}.",
    },
    "EFFECT": {
        "slot_name": "DOWNSTREAM_EFFECT",
        "guide": "Describe what follows from {{{anchor}}}: {{{DOWNSTREAM_EFFECT}}}.",
        "seed_prefix": "As a result, {anchor} leads to",
        "frame": "Describe the consequences of {prompt_part}, including {DETAIL}.",
    },
    "PROCESS": {
        "slot_name": "ORDERED_STEPS",
        "guide": "Lay out how {{{anchor}}} unfolds in order: {{{ORDERED_STEPS}}}.",
        "seed_prefix": "Step by step, {anchor} proceeds as",
        "frame": "Walk through how {prompt_part} unfolds, step by step: {DETAIL}.",
    },
    "COMPARE": {
        "slot_name": "COMPARISON_TARGET",
        "guide": "Contrast {{{anchor}}} with a close alternative: {{{COMPARISON_TARGET}}}.",
        "seed_prefix": "Compared with alternatives, {anchor} differs in that",
        "frame": "Compare {prompt_part} with a close alternative, highlighting {DETAIL}.",
    },
    "ANALOGY": {
        "slot_name": "ANALOGY_SOURCE",
        "guide": "Offer an everyday analogy for {{{anchor}}}: {{{ANALOGY_SOURCE}}}.",
        "seed_prefix": "Put another way, {anchor} is like",
        "frame": "Offer an analogy for {prompt_part}, likening it to {DETAIL}.",
    },
    "ASSUMPTION": {
        "slot_name": "KEY_ASSUMPTION",
        "guide": "Surface the assumption that {{{anchor}}} depends on: {{{KEY_ASSUMPTION}}}.",
        "seed_prefix": "Underlying this, {anchor} assumes that",
        "frame": "State the key assumption behind {prompt_part}: {DETAIL}.",
    },
    "CAVEAT": {
        "slot_name": "SCOPE_CONDITION",
        "guide": "State the conditions under which {{{anchor}}} holds: {{{SCOPE_CONDITION}}}.",
        "seed_prefix": "Note that {anchor} holds only when",
        "frame": "Note the scope limit of {prompt_part}; it holds only when {DETAIL}.",
    },
    "REBUT": {
        "slot_name": "COMMON_MISCONCEPTION",
        "guide": "Correct a frequent misunderstanding of {{{anchor}}}: {{{COMMON_MISCONCEPTION}}}.",
        "seed_prefix": "Contrary to a common belief, {anchor} does not",
        "frame": "Correct a common misconception about {prompt_part}: {DETAIL}.",
    },
    "QUANTIFY": {
        "slot_name": "KEY_METRIC",
        "guide": "Attach a concrete measure to {{{anchor}}}: {{{KEY_METRIC}}}.",
        "seed_prefix": "Quantitatively, {anchor} is measured by",
        "frame": "Quantify {prompt_part} with a concrete measure: {DETAIL}.",
    },
    "HISTORY": {
        "slot_name": "HISTORICAL_MILESTONE",
        "guide": "Trace how {{{anchor}}} came about: {{{HISTORICAL_MILESTONE}}}.",
        "seed_prefix": "Historically, {anchor} developed when",
        "frame": "Trace the history of {prompt_part}, including {DETAIL}.",
    },
    "RISK": {
        "slot_name": "FAILURE_MODE",
        "guide": "Flag how {{{anchor}}} can go wrong: {{{FAILURE_MODE}}}.",
        "seed_prefix": "A key risk is that {anchor} fails when",
        "frame": "Flag the main risk or failure mode of {prompt_part}: {DETAIL}.",
    },
    "BENEFIT": {
        "slot_name": "PRIMARY_BENEFIT",
        "guide": "Name the main advantage of {{{anchor}}}: {{{PRIMARY_BENEFIT}}}.",
        "seed_prefix": "The main advantage is that {anchor} allows",
        "frame": "Highlight the main advantage of {prompt_part}: {DETAIL}.",
    },
    "RECOMMEND": {
        "slot_name": "ACTIONABLE_ADVICE",
        "guide": "Give practical guidance on {{{anchor}}}: {{{ACTIONABLE_ADVICE}}}.",
        "seed_prefix": "In practice, {anchor} is best approached by",
        "frame": "Give actionable advice on {prompt_part}: {DETAIL}.",
    },
    "PREREQ": {
        "slot_name": "PREREQUISITE",
        "guide": "State what must be in place before {{{anchor}}}: {{{PREREQUISITE}}}.",
        "seed_prefix": "Before relying on {anchor}, one needs",
        "frame": "List what must be in place before {prompt_part}: {DETAIL}.",
    },
    "IMPLICATION": {
        "slot_name": "BROADER_IMPLICATION",
        "guide": "Draw out the wider consequence of {{{anchor}}}: {{{BROADER_IMPLICATION}}}.",
        "seed_prefix": "More broadly, {anchor} implies that",
        "frame": "Draw out the broader implication of {prompt_part}: {DETAIL}.",
    },
    "QUESTION": {
        "slot_name": "OPEN_QUESTION",
        "guide": "Pose an unresolved question about {{{anchor}}}: {{{OPEN_QUESTION}}}.",
        "seed_prefix": "An open question is how {anchor}",
        "frame": "Pose an open question about {prompt_part}: {DETAIL}.",
    },
    "TRANSITION": {
        "slot_name": "BRIDGE_TO_NEXT",
        "guide": "Bridge from {{{anchor}}} to what comes next: {{{BRIDGE_TO_NEXT}}}.",
        "seed_prefix": "Building on {anchor}, the next consideration is",
        "frame": "Bridge from {prompt_part} to the next consideration: {DETAIL}.",
    },
}

ROLE_NAMES = tuple(ROLE_SLOT_META)
ROLE_OPEN_TAGS = {r: f"<|p:{r}|>" for r in ROLE_NAMES}
ROLE_CLOSE_TAG = "<|/p|>"
ROLE_FRAMES = {r: m["frame"] for r, m in ROLE_SLOT_META.items()}
SPECIAL_TOKENS = [U.strip(), A.strip(), END_TAG] + [ROLE_OPEN_TAGS[r] for r in ROLE_NAMES] + [ROLE_CLOSE_TAG]

assert len(ROLE_NAMES) == 25, f"expected 25 roles, got {len(ROLE_NAMES)}"
assert len({m["slot_name"] for m in ROLE_SLOT_META.values()}) == 25, "slot names must be unique"
assert all(re.fullmatch(r"[A-Z]+", r) for r in ROLE_NAMES), "role names must be A-Z only (the Markov fit regex is <|p:[A-Z]+|>)"
assert len(set(SPECIAL_TOKENS)) == len(SPECIAL_TOKENS), "duplicate special token"

_SPECIAL_RE = re.compile("|".join(re.escape(t) for t in sorted(SPECIAL_TOKENS, key=len, reverse=True)))
PRETOK = re.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d| ?[^\s\w]+|\s+(?!\S)|\s+"""
)

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_CONTRAST_RE = re.compile(r"\b(however|although|though|but|yet|conversely|whereas|despite|instead|nonetheless|nevertheless)\b", re.I)
_EVIDENCE_RE = re.compile(r"\b(because|since|therefore|thus|hence|consequently|data|shows?|proves?|evidence|measure|rate|percent|\d+%)\b", re.I)
_EXAMPLE_RE = re.compile(r"\b(for example|for instance|e\.g\.|such as|suppose|consider|specifically|to illustrate)\b", re.I)
_CONCLUDE_RE = re.compile(r"\b(in summary|overall|ultimately|in conclusion|to sum up|as a result|taken together)\b", re.I)

# cues for the nineteen added roles
_QUESTION_RE = re.compile(r"\?\s*$")
_DEFINE_RE = re.compile(r"\b(is defined as|are defined as|refers? to|is known as|stands for|is a (?:type|kind|form) of)\b", re.I)
_ANALOGY_RE = re.compile(r"\b(is like|are like|analogous|analogy|as if|akin to|similar to|think of)\b", re.I)
_COMPARE_RE = re.compile(r"\b(compared (?:to|with)|in comparison|versus|rather than|better than|worse than|unlike)\b", re.I)
_REBUT_RE = re.compile(r"\b(common misconception|myth|contrary to|not actually|despite popular belief|commonly believed)\b", re.I)
_ASSUME_RE = re.compile(r"\b(assum(?:e|es|ed|ing|ption|ptions)|presuppos\w*|provided that|given that|on the premise)\b", re.I)
_PREREQ_RE = re.compile(r"\b(before you|prerequisites?|you(?:'ll| will)? need|requires? (?:a|an|the)|must first|make sure you have)\b", re.I)
_RECOMMEND_RE = re.compile(r"\b(should|recommend\w*|best practice|it is advisable|make sure|try to|avoid)\b", re.I)
_RISK_RE = re.compile(r"\b(risks?|danger\w*|fail(?:s|ure|ures)?|vulnerab\w+|pitfalls?|hazards?|drawbacks?)\b", re.I)
_BENEFIT_RE = re.compile(r"\b(advantages?|benefits?|allows?|enables?|improves?)\b", re.I)
_QUANT_RE = re.compile(r"(\d+(?:\.\d+)?\s?(?:%|percent\b|x\b|times\b|ms\b|kg\b|km\b|seconds?\b|hours?\b|years?\b)|\bon average\b|\bmeasured (?:by|in)\b)", re.I)
_HISTORY_RE = re.compile(r"\b(in (?:1\d|20)\d\d|\d{1,2}(?:st|nd|rd|th) century|historically|originally|was (?:invented|founded|introduced|developed)|first (?:introduced|developed|proposed))\b", re.I)
_PROCESS_RE = re.compile(r"^(?:first|second|third|then|next|finally|step \d+)\b|\bbegins by\b|\bproceeds (?:by|as)\b", re.I)
_CAUSE_RE = re.compile(r"\b(caused by|due to|arises? from|results? from|stems? from|driven by|owing to)\b", re.I)
_EFFECT_RE = re.compile(r"\b(leads? to|results? in|consequently|so that|gives? rise to|brings? about)\b", re.I)
_TRANSITION_RE = re.compile(r"\b(moving on|building on|turning to|let(?:'s| us) (?:now )?(?:consider|turn)|next,? we|now consider)\b", re.I)
_IMPLICATION_RE = re.compile(r"\b(implies|implications?|more broadly|this means|suggests that|it follows that)\b", re.I)
_CONTEXT_RE = re.compile(r"\b(in the context of|in general|broadly speaking|within the field|background)\b", re.I)
_CAVEAT_RE = re.compile(r"\b(only when|only if|holds only|as long as|unless|except (?:when|if)|note that|keep in mind)\b", re.I)

# first match wins; EXAMPLE and CONTRAST keep their original priority, EVIDENCE stays the broad last cue
_CUE_RULES = (
    ("EXAMPLE", _EXAMPLE_RE),
    ("CONTRAST", _CONTRAST_RE),
    ("QUESTION", _QUESTION_RE),
    ("DEFINE", _DEFINE_RE),
    ("ANALOGY", _ANALOGY_RE),
    ("REBUT", _REBUT_RE),
    ("PREREQ", _PREREQ_RE),
    ("HISTORY", _HISTORY_RE),
    ("PROCESS", _PROCESS_RE),
    ("COMPARE", _COMPARE_RE),
    ("ASSUMPTION", _ASSUME_RE),
    ("CAVEAT", _CAVEAT_RE),
    ("CAUSE", _CAUSE_RE),
    ("EFFECT", _EFFECT_RE),
    ("QUANTIFY", _QUANT_RE),
    ("IMPLICATION", _IMPLICATION_RE),
    ("TRANSITION", _TRANSITION_RE),
    ("RISK", _RISK_RE),
    ("RECOMMEND", _RECOMMEND_RE),
    ("BENEFIT", _BENEFIT_RE),
    ("CONTEXT", _CONTEXT_RE),
    ("EVIDENCE", _EVIDENCE_RE),
)


def log(*msg):
    print(f"[{time.time() - T0:5.1f}s]", *msg, flush=True)


def disable_broken_resource_tracker():
    try:
        import multiprocess.resource_tracker as resource_tracker
        resource_tracker.ResourceTracker.__del__ = lambda self: None
    except Exception:
        pass


# ---- Structural Paragraph & Sentence Tagging ----------------------------------
def classify_sentence_role(sent: str, idx: int, total: int) -> str:
    s = sent.strip()
    if not s:
        return "ELAB"
    if idx == total - 1 and total > 1 and _CONCLUDE_RE.search(s):
        return "CONCLUDE"
    for role, rx in _CUE_RULES:
        if rx.search(s):
            return role
    if idx == 0:
        return "LEAD"
    if idx == total - 1 and total >= 3:
        return "CONCLUDE"
    return "ELAB"


def tag_structured_response(text: str) -> tuple[str, list[list[str]]]:
    """
    Annotates assistant response paragraphs with structural role markers:
      <|p:LEAD|>Sentence 1. <|p:EVIDENCE|>Sentence 2.<|/p|>
    Returns (annotated_text, list_of_paragraph_role_sequences).
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text.strip()) if p.strip()]
    if not paragraphs:
        return text.strip(), []

    annotated_paras = []
    para_roles = []
    for para in paragraphs:
        if para.startswith("```") or re.match(r"^(\d+\.|\*|-)\s+", para):
            roles = ["EXAMPLE"]
            annotated_paras.append(f"{ROLE_OPEN_TAGS['EXAMPLE']}{para}{ROLE_CLOSE_TAG}")
            para_roles.append(roles)
            continue

        sents = [s.strip() for s in _SENT_SPLIT.split(para) if s.strip()]
        if not sents:
            sents = [para]
        roles = [classify_sentence_role(s, i, len(sents)) for i, s in enumerate(sents)]
        tagged_sents = [f"{ROLE_OPEN_TAGS[r]}{s}" for r, s in zip(roles, sents)]
        annotated_paras.append(" ".join(tagged_sents) + ROLE_CLOSE_TAG)
        para_roles.append(roles)

    return "\n\n".join(annotated_paras), para_roles


def strip_structural_tags(text: str) -> str:
    for r in ROLE_NAMES:
        text = text.replace(ROLE_OPEN_TAGS[r], "")
    text = text.replace(ROLE_CLOSE_TAG, "")
    return re.sub(r"[ \t]{2,}", " ", text).strip()


# ---- dataset -> chat-formatted text & (ins, resp) pairs -----------------
def format_example(row, encode_structure: bool = True):
    if "conversations" in row and row["conversations"]:
        parts = []
        for turn in row["conversations"]:
            role = turn.get("from", turn.get("role", ""))
            val = (turn.get("value", turn.get("content", "")) or "").strip()
            if not val:
                continue
            if role in ("human", "user"):
                parts.append(f"{U}{val}\n")
            else:
                body = tag_structured_response(val)[0] if encode_structure else val
                parts.append(f"{A}{body}\n{END_TAG}\n")
        return "".join(parts)

    ins = (row.get("instruction") or row.get("prompt") or "").strip()
    inp = (row.get("input") or "").strip()
    out = (row.get("output") or row.get("response") or "").strip()

    if not ins or not out:
        return ""
    if inp:
        ins = f"{ins}\n\n{inp}"

    body = tag_structured_response(out)[0] if encode_structure else out
    return f"{U}{ins}\n{A}{body}\n{END_TAG}\n"


def extract_pairs_from_text(text):
    pairs = []
    for block in text.split(END_TAG):
        if U not in block or A not in block:
            continue
        _, after_u = block.split(U, 1)
        ins_part, resp_part = after_u.split(A, 1)
        ins = ins_part.strip()
        resp = resp_part.strip()
        if ins and resp:
            pairs.append((ins, resp))
    return pairs


def _iter_json_array(f):
    dec, st = json.JSONDecoder(), {"buf": "", "i": 0, "eof": False}

    def fill():
        more = f.read(1 << 22)
        if not more:
            st["eof"] = True
            return
        st["buf"] = st["buf"][st["i"]:] + more
        st["i"] = 0

    fill()
    k = st["buf"].find("[")
    if k < 0:
        return
    st["i"] = k + 1
    while True:
        while True:
            buf, i = st["buf"], st["i"]
            while i < len(buf) and buf[i] in " \t\r\n,":
                i += 1
            st["i"] = i
            if i < len(buf) or st["eof"]:
                break
            fill()
        buf, i = st["buf"], st["i"]
        if i >= len(buf) or buf[i] == "]":
            return
        try:
            obj, j = dec.raw_decode(buf, i)
        except json.JSONDecodeError:
            if st["eof"]:
                return
            fill()
            continue
        st["i"] = j
        yield obj


def iter_local_pairs(paths, encode_structure: bool = True):
    for p in paths:
        if os.path.isdir(p):
            files = sorted(
                os.path.join(p, n)
                for n in os.listdir(p)
                if n.endswith((".json", ".jsonl", ".json.gz", ".jsonl.gz", ".txt"))
            )
            yield from iter_local_pairs(files, encode_structure=encode_structure)
            continue
        if p.endswith(".txt"):
            with open(p, encoding="utf-8", errors="ignore") as f:
                for ins, out in extract_pairs_from_text(f.read()):
                    yield ins, (tag_structured_response(out)[0] if encode_structure else out)
            continue
        op = gzip.open if p.endswith(".gz") else open
        with op(p, "rt", encoding="utf-8", errors="ignore") as f:
            head = f.read(4096).lstrip()
        kind = "array" if head.startswith("[") else "lines"
        with op(p, "rt", encoding="utf-8", errors="ignore") as f:
            objs = _iter_json_array(f) if kind == "array" else (
                json.loads(line) for line in f if line.strip()
            )
            for d in objs:
                if not isinstance(d, dict):
                    continue
                ins = (d.get("instruction") or d.get("prompt") or d.get("question") or "").strip()
                out = (d.get("output") or d.get("response") or d.get("answer") or "").strip()
                inp = (d.get("input") or d.get("context") or "").strip()
                if ins and out:
                    full_ins = f"{ins}\n\n{inp}" if inp else ins
                    yield full_ins, (tag_structured_response(out)[0] if encode_structure else out)
                    continue
                msgs = d.get("conversations") or d.get("messages") or []
                if isinstance(msgs, list):
                    u = a = None
                    for m in msgs:
                        if not isinstance(m, dict):
                            continue
                        role = str(m.get("from") or m.get("role") or "").lower()
                        val = str(m.get("value") if m.get("value") is not None else m.get("content") or "").strip()
                        if not val:
                            continue
                        if u is None and role in ("human", "user"):
                            u = val
                        elif u is not None and role in ("gpt", "assistant", "bot", "model"):
                            a = val
                            break
                    if u and a:
                        yield u, (tag_structured_response(a)[0] if encode_structure else a)


def load_hf_pairs(name, split="train", max_examples=20000, encode_structure: bool = True):
    from datasets import load_dataset
    disable_broken_resource_tracker()
    ds = load_dataset(name, split=split)
    if max_examples and len(ds) > max_examples:
        ds = ds.shuffle(seed=0).select(range(max_examples))
    texts = [format_example(r, encode_structure=encode_structure) for r in ds]
    pairs = []
    for txt in texts:
        pairs.extend(extract_pairs_from_text(txt))
    return "".join(texts), pairs


# ---- UTF-8-safe Structure-Aware Byte-Level BPE --------------------------------
def merge_word(w, a, b, new):
    out, i, n = [], 0, len(w)
    while i < n:
        if i < n - 1 and w[i] == a and w[i + 1] == b:
            out.append(new)
            i += 2
        else:
            out.append(w[i])
            i += 1
    return out


def is_valid_utf8(data: bytes) -> bool:
    try:
        data.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def utf8_merge_is_safe(left: bytes, right: bytes) -> bool:
    if is_valid_utf8(left) and is_valid_utf8(right):
        return True
    return is_valid_utf8(left + right)


def split_preserving_specials(text: str):
    """Splits text into alternating plain segments and atomic structural/chat tags."""
    pos = 0
    for m in _SPECIAL_RE.finditer(text):
        if m.start() > pos:
            yield False, text[pos:m.start()]
        yield True, m.group(0)
        pos = m.end()
    if pos < len(text):
        yield False, text[pos:]


class StructuredBPE:
    """
    Byte-level BPE with atomic structural & discourse role tokens registered at IDs
    [256 .. 256 + len(special_tokens) - 1]. Merges never cross structural boundaries,
    while n-gram / Markov transitions operate seamlessly across both structural and
    subword token IDs.
    """

    def __init__(self, merges, special_tokens=None):
        self.special_tokens = list(special_tokens) if special_tokens is not None else list(SPECIAL_TOKENS)
        self.special_to_id = {tok: 256 + i for i, tok in enumerate(self.special_tokens)}
        self.id_to_special = {256 + i: tok for i, tok in enumerate(self.special_tokens)}
        self.base_merge_id = 256 + len(self.special_tokens)

        self.merges = [tuple(int(x) for x in m) for m in merges]
        self.rank = {pair: i for i, pair in enumerate(self.merges)}

        self.tok_bytes = [bytes([i]) for i in range(256)]
        for tok in self.special_tokens:
            self.tok_bytes.append(tok.encode("utf-8"))
        for a, b in self.merges:
            self.tok_bytes.append(self.tok_bytes[a] + self.tok_bytes[b])

        self.cache = {}

    @property
    def size(self):
        return len(self.tok_bytes)

    @staticmethod
    def train(text, n_merges, special_tokens=None):
        special_tokens = list(special_tokens) if special_tokens is not None else list(SPECIAL_TOKENS)
        base_merge_id = 256 + len(special_tokens)

        if len(text) > 8_000_000:
            step = len(text) // 8
            text = "".join(text[i * step:i * step + 1_000_000] for i in range(8))

        counts = Counter()
        for is_spec, seg in split_preserving_specials(text):
            if not is_spec:
                counts.update(PRETOK.findall(seg))

        words = [list(w.encode("utf-8")) for w in counts]
        freq = list(counts.values())

        pair_counts = defaultdict(int)
        pair_locations = defaultdict(set)

        for word_index, word in enumerate(words):
            word_frequency = freq[word_index]
            for pair in zip(word, word[1:]):
                pair_counts[pair] += word_frequency
                pair_locations[pair].add(word_index)

        tok_bytes_table = [bytes([i]) for i in range(256)] + [t.encode("utf-8") for t in special_tokens]

        merges = []
        for merge_number in range(n_merges):
            if not pair_counts:
                break

            best = None
            best_count = 0
            for pair, count in pair_counts.items():
                if count <= best_count:
                    continue
                left = tok_bytes_table[pair[0]]
                right = tok_bytes_table[pair[1]]
                if not utf8_merge_is_safe(left, right):
                    continue
                best = pair
                best_count = count

            if best is None or best_count < 2:
                break

            new_token = base_merge_id + merge_number
            merges.append(best)
            tok_bytes_table.append(tok_bytes_table[best[0]] + tok_bytes_table[best[1]])

            touched = set()
            for word_index in list(pair_locations.pop(best, ())):
                word = words[word_index]
                frequency = freq[word_index]

                old_pairs = list(zip(word, word[1:]))
                for pair in old_pairs:
                    pair_counts[pair] -= frequency
                touched.update(old_pairs)

                word = merge_word(word, best[0], best[1], new_token)
                words[word_index] = word

                for pair in zip(word, word[1:]):
                    pair_counts[pair] += frequency
                    pair_locations[pair].add(word_index)
                    touched.add(pair)

            for pair in touched:
                if pair_counts.get(pair, 0) <= 0:
                    pair_counts.pop(pair, None)

        return StructuredBPE(merges, special_tokens=special_tokens)

    def _encode_chunk(self, chunk):
        cached = self.cache.get(chunk)
        if cached is not None:
            return cached

        tokens = list(chunk.encode("utf-8"))
        while len(tokens) > 1:
            best_rank = 1 << 30
            best_pair = None
            for pair in zip(tokens, tokens[1:]):
                rank = self.rank.get(pair, 1 << 30)
                if rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            tokens = merge_word(tokens, best_pair[0], best_pair[1], self.base_merge_id + best_rank)

        result = tuple(tokens)
        if len(self.cache) > 400_000:
            self.cache.clear()
        self.cache[chunk] = result
        return result

    def encode(self, text):
        ids = []
        for is_spec, seg in split_preserving_specials(text):
            if is_spec and seg in self.special_to_id:       # a tag this pack doesn't know is plain text
                ids.append(self.special_to_id[seg])
            else:
                for chunk in PRETOK.findall(seg):
                    ids.extend(self._encode_chunk(chunk))
        return ids

    def decode(self, ids, errors="strict", strip_structure=False):
        data = b"".join(self.tok_bytes[token_id] for token_id in ids)
        try:
            text = data.decode("utf-8", errors=errors)
        except UnicodeDecodeError as exc:
            raise ValueError(
                "BPE decode produced invalid UTF-8. "
                "This indicates a merge crossed a UTF-8 character boundary."
            ) from exc
        return strip_structural_tags(text) if strip_structure else text


# ---- Markov Structural Paragraph Template Engine ----------------------------
# A readable default arc for --all-roles: setup -> mechanism -> support -> limits -> action -> close.
_PREFERRED_ROLE_ORDER = (
    "LEAD", "DEFINE", "CONTEXT", "HISTORY", "CAUSE", "PROCESS", "ELAB", "ANALOGY", "COMPARE",
    "ASSUMPTION", "PREREQ", "QUANTIFY", "EVIDENCE", "EXAMPLE", "EFFECT", "BENEFIT", "CONTRAST",
    "CAVEAT", "RISK", "REBUT", "RECOMMEND", "IMPLICATION", "QUESTION", "TRANSITION", "CONCLUDE",
)
# Built from the roles that actually exist, so it can never disagree with ROLE_NAMES: preferred order first
# (skipping any role not defined), then any other defined role in the order ROLE_SLOT_META lists it.
CANONICAL_ROLE_ORDER = tuple(
    [r for r in _PREFERRED_ROLE_ORDER if r in ROLE_NAMES]
    + [r for r in ROLE_NAMES if r not in _PREFERRED_ROLE_ORDER]
)
if len(ROLE_NAMES) != 25:
    print(f"[warn] ROLE_NAMES has {len(ROLE_NAMES)} roles, not 25 - splice in role_slot_meta_25_block.py "
          f"if you expected all 25 (missing: {sorted(set(_PREFERRED_ROLE_ORDER) - set(ROLE_NAMES))[:6]}...)")


class MarkovStructureModel:
    """
    Learns a Markov chain over structural discourse roles (<|p:LEAD|> -> <|p:EVIDENCE|> -> ...)
    as well as role-conditioned BPE starter/anchor motifs and exemplars, enabling generation
    and slot-population of paragraph templates.

    Transitions are stored for EVERY history length 1..order, so sampling can back off to a shorter
    history when the full one was never seen (instead of ending the chain early).
    """

    def __init__(self, order: int = 2):
        self.order = max(1, order)
        self.start_counts = Counter()
        self.transitions = defaultdict(Counter)
        self.length_counts = Counter()
        self.role_anchors = defaultdict(Counter)
        self.role_exemplars = defaultdict(list)
        self._prior_cache = None

    def fit(self, pairs, bpe: StructuredBPE, lookup: dict, content_mask: np.ndarray):
        self._prior_cache = None
        for _ins, resp in pairs:
            for p_block in resp.split(ROLE_CLOSE_TAG):
                p_block = p_block.strip()
                if not p_block:
                    continue
                roles_in_para = []
                segments = re.split(r"(<\|p:[A-Z]+\|>)", p_block)
                cur_role = None
                for seg in segments:
                    if seg.startswith("<|p:") and seg.endswith("|>"):
                        cur_role = seg[4:-2]
                    elif cur_role and seg.strip():
                        clean_seg = seg.strip()
                        roles_in_para.append(cur_role)
                        if len(self.role_exemplars[cur_role]) < 128:
                            self.role_exemplars[cur_role].append(clean_seg)
                        for tid in bpe.encode(" " + clean_seg):
                            vidx = lookup.get(tid)
                            if vidx is not None and content_mask[vidx]:
                                self.role_anchors[cur_role][tid] += 1

                if not roles_in_para:
                    continue
                self.start_counts[roles_in_para[0]] += 1
                self.length_counts[len(roles_in_para)] += 1
                padded = ["<BOS>"] * self.order + roles_in_para + ["<EOS>"]
                for i in range(self.order, len(padded)):
                    for k in range(1, self.order + 1):          # every history length, for backoff
                        self.transitions[tuple(padded[i - k:i])][padded[i]] += 1

        if not self.start_counts:
            self.start_counts["LEAD"] = 10
            self.transitions[("<BOS>", "LEAD")]["ELAB"] = 5
            self.transitions[("<BOS>", "LEAD")]["EVIDENCE"] = 5
            self.transitions[("LEAD", "ELAB")]["EXAMPLE"] = 4
            self.transitions[("LEAD", "EVIDENCE")]["CONTRAST"] = 3
            self.transitions[("ELAB", "EXAMPLE")]["CONCLUDE"] = 5
            self.transitions[("EVIDENCE", "CONTRAST")]["CONCLUDE"] = 5
            self.transitions[("EXAMPLE", "CONCLUDE")]["<EOS>"] = 10
            self.transitions[("CONTRAST", "CONCLUDE")]["<EOS>"] = 10
        return self

    def _prior(self) -> Counter:
        """How often each role appears anywhere in the data (last-resort distribution)."""
        if self._prior_cache is None:
            c = Counter()
            for dist in self.transitions.values():
                for role, n in dist.items():
                    if role != "<EOS>":
                        c[role] += n
            self._prior_cache = c
        return self._prior_cache

    def sample_role_chain(self, min_len: int = 6, max_len: int = 12, rng=None, all_roles: bool = False) -> list[str]:
        """Sample a role chain of min_len..max_len roles (or every role in canonical order if all_roles)."""
        if all_roles:
            return list(CANONICAL_ROLE_ORDER)
        rng = rng or random.Random()
        min_len = max(1, int(min_len))
        max_len = max(min_len, int(max_len))
        starts = list(self.start_counts.keys())
        chain = [rng.choices(starts, weights=[self.start_counts[s] for s in starts], k=1)[0]]

        while len(chain) < max_len:
            hist = ["<BOS>"] * self.order + chain
            dist = None
            for k in range(self.order, 0, -1):             # back off to shorter histories
                d = self.transitions.get(tuple(hist[-k:]))
                if d:
                    dist = d
                    break
            if not dist:
                dist = self._prior()

            cands = [c for c in dist if c != "<EOS>" or len(chain) >= min_len]
            if not cands:                                   # still too short: pull in roles not used yet
                cands = [r for r in ROLE_NAMES if r not in chain] or list(ROLE_NAMES)
            wts = []
            for c in cands:
                w = float(dist.get(c, 1))
                if c != "<EOS>" and c in chain:             # discourage repeating a role already used
                    w *= 0.35
                wts.append(w)
            nxt = rng.choices(cands, weights=wts, k=1)[0]

            if nxt == "<EOS>":
                break
            chain.append(nxt)
            if nxt == "CONCLUDE" and len(chain) >= min_len:
                break

        if chain[-1] != "CONCLUDE" and len(chain) < max_len:
            chain.append("CONCLUDE")                        # close the arc
        return chain

    def _pick_anchor(self, role: str, topic_tids: set[int], topic: str, bpe: StructuredBPE, rng: random.Random) -> tuple[int | None, str]:
        dist = self.role_anchors.get(role)
        if dist:
            aligned = [tid for tid in dist if tid in topic_tids]
            pool = aligned if aligned else [tid for tid, _ in dist.most_common(50)]
            if pool:
                tid = rng.choice(pool)
                word = bpe.tok_bytes[tid].decode("utf-8", errors="ignore").strip()
                if len(word) >= 3 and word.isalpha():
                    return tid, word
        topic_words = [w.strip(".,!?;:\"'()") for w in topic.split() if len(w.strip(".,!?;:\"'()")) >= 4]
        if topic_words:
            w = rng.choice(topic_words)
            enc = bpe.encode(" " + w)
            return (enc[0] if enc else None), w
        exemplars = self.role_exemplars.get(role)
        if exemplars:
            sent = rng.choice(exemplars)
            words = [w.strip(".,!?;:\"'()") for w in sent.split() if len(w.strip(".,!?;:\"'()")) >= 4 and w.strip(".,!?;:\"'()").isalpha()]
            if words:
                w = rng.choice(words)
                enc = bpe.encode(" " + w)
                return (enc[0] if enc else None), w
        return None, role.lower()

    def _extract_prompt_segments(self, topic: str) -> list[str]:
        """
        Extracts the important parts of the user's prompt in order of salience:
          1. Quoted phrases ("..." or `...`)
          2. Meaningful content phrases/words (length >= 3, non-stopwords)
        """
        stopwords = {
            "the", "and", "for", "with", "that", "this", "from", "into", "about",
            "write", "explain", "describe", "how", "what", "why", "when", "where",
            "make", "create", "generate", "give", "show", "using", "based", "are",
            "can", "could", "would", "should", "please", "tell", "me", "an", "a",
        }
        segments = []
        seen = set()

        for m in _QUOTED.finditer(topic):
            span = next(g for g in m.groups() if g).strip()
            low = span.lower()
            if span and low not in seen:
                seen.add(low)
                segments.append(span)

        candidates = []
        for chunk in PRETOK.findall(topic):
            tok = chunk.strip(" \t\r\n.,!?;:\"'()[]{}")
            low = tok.lower()
            if len(tok) >= 3 and low not in stopwords and low not in seen and re.search(r"[a-zA-Z0-9]", tok):
                seen.add(low)
                candidates.append(tok)

        candidates.sort(key=lambda s: (-len(s), s.lower()))
        segments.extend(candidates)
        return segments

    def build_template(
        self,
        topic: str,
        bpe: StructuredBPE,
        slot_filler=None,
        min_len: int = 6,
        max_len: int = 12,
        seed=None,
        all_roles: bool = False,
    ) -> dict:
        rng = random.Random(seed)
        prompt_segs = self._extract_prompt_segments(topic)
        chain = self.sample_role_chain(min_len=min_len, max_len=max_len, rng=rng, all_roles=all_roles)

        bpe_skeleton_ids = []
        raw_slot_lines = []
        populated_slot_lines = []
        bpe_unfilled_parts = []
        bpe_populated_parts = []
        plain_clauses = []
        slots_detail = []

        role_frames = ROLE_FRAMES                           # one frame per role, defined in ROLE_SLOT_META

        for step_idx, role in enumerate(chain):
            open_tag = ROLE_OPEN_TAGS[role]
            bpe_skeleton_ids.append(bpe.special_to_id[open_tag])

            if prompt_segs:
                raw_part = prompt_segs[step_idx % len(prompt_segs)]
            else:
                raw_part = topic.strip() or role.lower()

            # Encapsulate the important part of the prompt in `{...}`
            wrapped_prompt_part = f"{{{raw_part}}}"

            tids = bpe.encode(" " + raw_part)
            if tids:                                        # (was `tids[0] in bpe.tok_bytes`, always False)
                bpe_skeleton_ids.append(tids[0])

            frame = role_frames[role]
            raw_clause = frame.format(prompt_part=wrapped_prompt_part, DETAIL="{DETAIL}")

            if slot_filler is not None:
                detail_val = slot_filler(
                    topic=topic,
                    role=role,
                    anchor=raw_part,
                    slot_name="DETAIL",
                    seed=(seed + step_idx * 97) if seed is not None else rng.randrange(1_000_000),
                )
            else:
                exemplars = self.role_exemplars.get(role)
                detail_val = rng.choice(exemplars).strip() if exemplars else f"key aspects of {raw_part}"

            detail_val = detail_val.strip().rstrip(".!?").strip()
            filled_clause = frame.format(prompt_part=wrapped_prompt_part, DETAIL=detail_val)
            filled_clause = re.sub(r"\.\.+", ".", filled_clause)

            raw_slot_lines.append(f"[{role}] {raw_clause}")
            populated_slot_lines.append(f"[{role}] {filled_clause}")
            bpe_unfilled_parts.append(f"{open_tag}{raw_clause}")
            bpe_populated_parts.append(f"{open_tag}{filled_clause}")
            plain_clauses.append(filled_clause)
            slots_detail.append({
                "role": role,
                "prompt_part": raw_part,
                "wrapped_prompt_part": wrapped_prompt_part,
                "detail": detail_val,
                "populated_clause": filled_clause,
            })

        bpe_skeleton_ids.append(bpe.special_to_id[ROLE_CLOSE_TAG])
        unfilled_bpe_str = " ".join(bpe_unfilled_parts) + ROLE_CLOSE_TAG
        populated_bpe_str = " ".join(bpe_populated_parts) + ROLE_CLOSE_TAG
        populated_paragraph = " ".join(plain_clauses)

        return {
            "topic": topic,
            "prompt_segments": [f"{{{s}}}" for s in prompt_segs],
            "role_chain": chain,
            "bpe_skeleton_ids": bpe_skeleton_ids,
            "template_slots": "\n".join(raw_slot_lines),
            "populated_slots": "\n".join(populated_slot_lines),
            "structured_bpe_template": unfilled_bpe_str,
            "populated_bpe_template": populated_bpe_str,
            "populated_paragraph": populated_paragraph,
            "slots": slots_detail,
        }

    def to_dict(self):
        return {
            "order": self.order,
            "start_counts": dict(self.start_counts),
            "transitions": {"|||".join(k): dict(v) for k, v in self.transitions.items()},
            "length_counts": {str(k): v for k, v in self.length_counts.items()},
            "role_anchors": {r: {str(k): v for k, v in c.items()} for r, c in self.role_anchors.items()},
            "role_exemplars": dict(self.role_exemplars),
        }

    @classmethod
    def from_dict(cls, data):
        obj = cls(order=data.get("order", 2))
        obj.start_counts = Counter(data.get("start_counts", {}))
        for k_str, v_dict in data.get("transitions", {}).items():
            obj.transitions[tuple(k_str.split("|||"))] = Counter(v_dict)
        obj.length_counts = Counter({int(k): v for k, v in data.get("length_counts", {}).items()})
        for r, c_dict in data.get("role_anchors", {}).items():
            obj.role_anchors[r] = Counter({int(k): v for k, v in c_dict.items()})
        obj.role_exemplars = defaultdict(list, data.get("role_exemplars", {}))
        return obj


# ---- delta gaps + varint -------------------------------------------------------
def encode_positions(positions):
    output = bytearray()
    previous = 0
    for position in positions:
        delta = position - previous
        previous = position
        while delta >= 0x80:
            output.append((delta & 0x7F) | 0x80)
            delta >>= 7
        output.append(delta)
    return bytes(output)


def decode_positions(blob):
    positions = []
    current = 0
    shift = 0
    accumulated = 0
    for byte in blob:
        current |= (byte & 0x7F) << shift
        if byte & 0x80:
            shift += 7
        else:
            accumulated += current
            positions.append(accumulated)
            current = 0
            shift = 0
    return positions


MAGIC = b"VPK5"


class PackedIndex:
    def __init__(self, bpe, vocab, blobs, n_tokens, pairs=None, markov_struct=None):
        self.bpe = bpe
        self.vocab = vocab
        self.blobs = blobs
        self.n_tokens = n_tokens
        self.lookup = {token: index for index, token in enumerate(vocab)}
        self.pairs = pairs or []
        self.markov_struct = markov_struct

    @classmethod
    def build(cls, text, vocab_size=2048, pairs=None, markov_order=2):
        n_merges = max(0, vocab_size - 256 - len(SPECIAL_TOKENS))
        bpe = StructuredBPE.train(text, n_merges, special_tokens=SPECIAL_TOKENS)
        ids = bpe.encode(text)

        positions = {}
        for position, token in enumerate(ids):
            positions.setdefault(token, []).append(position)

        vocab = sorted(positions, key=lambda token: (-len(positions[token]), token))
        blobs = [encode_positions(positions[token]) for token in vocab]
        parsed_pairs = pairs if pairs is not None else extract_pairs_from_text(text)

        idx = cls(bpe, vocab, blobs, len(ids), pairs=parsed_pairs)
        cmask = build_content_mask(bpe, vocab, blobs)
        idx.markov_struct = MarkovStructureModel(order=markov_order).fit(
            parsed_pairs, bpe, idx.lookup, cmask
        )
        return idx

    def reconstruct_ids(self):
        sequence = [-1] * self.n_tokens
        for vocab_index, blob in enumerate(self.blobs):
            for position in decode_positions(blob):
                sequence[position] = vocab_index
        return sequence

    def reconstruct_tokens(self):
        return [self.vocab[index] for index in self.reconstruct_ids()]

    def reconstruct_text(self):
        return self.bpe.decode(self.reconstruct_tokens())

    def save(self, path):
        meta_payload = json.dumps(
            {
                "pairs": self.pairs,
                "special_tokens": self.bpe.special_tokens,
                "markov_struct": self.markov_struct.to_dict() if self.markov_struct else None,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        with open(path, "wb") as file:
            file.write(
                MAGIC
                + struct.pack(
                    ">IIII",
                    self.n_tokens,
                    len(self.bpe.merges),
                    len(self.vocab),
                    len(meta_payload),
                )
            )
            for a, b in self.bpe.merges:
                file.write(struct.pack(">II", a, b))
            for token, blob in zip(self.vocab, self.blobs):
                file.write(struct.pack(">II", token, len(blob)) + blob)
            file.write(meta_payload)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as file:
            if file.read(4) != MAGIC:
                raise ValueError("not a VPK5 structured vocabpack file")
            n_tokens, n_merges, n_vocab, meta_len = struct.unpack(">IIII", file.read(16))
            merges = [struct.unpack(">II", file.read(8)) for _ in range(n_merges)]
            vocab = []
            blobs = []
            for _ in range(n_vocab):
                token, blob_length = struct.unpack(">II", file.read(8))
                vocab.append(token)
                blobs.append(file.read(blob_length))
            meta = json.loads(file.read(meta_len).decode("utf-8")) if meta_len > 0 else {}
        bpe = StructuredBPE(merges, special_tokens=meta.get("special_tokens", SPECIAL_TOKENS))
        mstruct = (
            MarkovStructureModel.from_dict(meta["markov_struct"])
            if meta.get("markov_struct")
            else None
        )
        return cls(bpe, vocab, blobs, n_tokens, pairs=meta.get("pairs", []), markov_struct=mstruct)

    def packed_size(self):
        return sum(len(blob) for blob in self.blobs)


# ---- content mask + retriever + keyword obedience ----------------------------
def build_content_mask(bpe, vocab, blobs, n_common=40):
    freq_order = sorted(range(len(vocab)), key=lambda idx: -len(blobs[idx]))
    common_vidx = set(freq_order[:n_common])
    special_ids = set(bpe.special_to_id.values())
    mask = np.zeros(len(vocab), bool)
    for vidx, tok_id in enumerate(vocab):
        if vidx in common_vidx or tok_id in special_ids:
            continue
        s = bpe.tok_bytes[tok_id].decode("utf-8", "ignore").strip()
        if len(s) >= 3 and s.isalpha():
            mask[vidx] = True
    return mask


class InstructRetriever:
    """Indexes training instruction/response pairs in vocab-index space for grounding & gate checks."""

    def __init__(self, index, content_mask):
        self.index = index
        self.content = content_mask
        self.V = len(index.vocab)
        self.N = len(index.pairs)

        ins_vids, resp_vids = [], []
        for ins_txt, resp_txt in index.pairs:
            iv = [index.lookup[t] for t in index.bpe.encode(" " + ins_txt) if t in index.lookup]
            rv = [index.lookup[t] for t in index.bpe.encode(" " + resp_txt) if t in index.lookup]
            ins_vids.append(np.array(iv, dtype=np.int32))
            resp_vids.append(np.array(rv, dtype=np.int32))

        self.ins_vids = ins_vids
        self.resp_vids = resp_vids
        self.ilen = np.array([len(a) for a in ins_vids], dtype=np.float64)

        if self.N > 0:
            ex_list, tok_list = [], []
            for ex_i, iv in enumerate(ins_vids):
                for tok_v in set(int(x) for x in iv):
                    ex_list.append(ex_i)
                    tok_list.append(tok_v)
            if tok_list:
                order = np.argsort(tok_list)
                w_arr = np.array(tok_list, dtype=np.int64)[order]
                self.ex = np.array(ex_list, dtype=np.int32)[order]
                self.starts = np.searchsorted(w_arr, np.arange(self.V + 1))
            else:
                self.ex = np.zeros(0, dtype=np.int32)
                self.starts = np.zeros(self.V + 1, dtype=np.int64)
            df = np.diff(self.starts).astype(np.float64)
            self.idf = np.log((self.N + 1.0) / (df + 1.0))
        else:
            self.ex = np.zeros(0, dtype=np.int32)
            self.starts = np.zeros(self.V + 1, dtype=np.int64)
            self.idf = np.ones(self.V, dtype=np.float64)

    def top(self, q_vids, k=8):
        if self.N == 0:
            return []
        q = [w for w in set(int(t) for t in q_vids) if self.content[w] and self.idf[w] > 1.1]
        if not q:
            q = [int(t) for t in q_vids if 0 <= int(t) < self.V]
        if not q:
            return []
        sc = np.zeros(self.N, dtype=np.float64)
        for w in q:
            sc[self.ex[self.starts[w]:self.starts[w + 1]]] += self.idf[w] ** 1.2
        sc /= np.sqrt(self.ilen + 4.0)
        k = min(k, self.N)
        idx = np.argpartition(-sc, k - 1)[:k]
        idx = idx[np.argsort(-sc[idx])]
        return [(int(i), float(sc[i])) for i in idx if sc[i] > 0]

    def boost(self, scored_idxs):
        if not scored_idxs or self.N == 0:
            return np.zeros(self.V, dtype=np.float64)
        c = np.zeros(self.V, dtype=np.float64)
        for idx, score in scored_idxs:
            for tok_v in self.resp_vids[idx]:
                c[tok_v] += score
        b = c * np.maximum(self.idf, 0.0)
        b[~self.content] = 0.0
        mx = b.max()
        return b / (mx + 1e-9) if mx > 0 else b


_LEAD = re.compile(r"^(?:the|a|an|some|these|those|following|words?|terms?|keywords?|phrases?)\s+", re.I)
_DIRECTIVE = re.compile(
    r"(?:\binclud(?:e|ing)|\bmention(?:ing)?|\bcontain(?:ing|s)?|\buse the (?:words?|terms?|keywords?|phrases?)"
    r"|\bkeywords?|\bthe words?)\s*:?\s+([^.?!;\n]+)",
    re.I,
)
_QUOTED = re.compile(r'"([^"\n]{1,40})"|\u201c([^\u201d\n]{1,40})\u201d|`([^`\n]{1,40})`')


def extract_keywords(index, content_mask, idf, text, max_soft=5):
    def to_vids(word):
        toks = index.bpe._encode_chunk(" " + word)
        return tuple(index.lookup[t] for t in toks if t in index.lookup)

    kws, seen = [], set()

    def add(word, hard):
        w = word.strip().lower()
        if not w or w in seen:
            return
        vids = to_vids(w)
        if not vids:
            return
        seen.add(w)
        kws.append((vids, w, hard))

    for m in _QUOTED.finditer(text):
        add(next(g for g in m.groups() if g), True)
    for m in _DIRECTIVE.finditer(text):
        for part in re.split(r",|\band\b|\bor\b|/", m.group(1)):
            part = _LEAD.sub("", part.strip().strip("\"'`"))
            part = re.sub(r"\s+(?:in|into|to|for|when|while|that|which|so|because|about)\b.*$", "", part, flags=re.I)
            if 0 < len(part) <= 40 and len(part.split()) <= 3:
                add(part, True)

    soft = []
    for chunk in PRETOK.findall(text):
        w = chunk.strip().lower()
        if len(w) < 4 or not w.isalpha() or w in seen:
            continue
        vids = to_vids(w)
        if not any(content_mask[v] for v in vids):
            continue
        soft.append((sum(float(idf[v]) for v in vids if content_mask[v]), w, vids))
    soft.sort(key=lambda z: -z[0])
    for _, w, vids in soft[:max_soft]:
        if w not in seen:
            seen.add(w)
            kws.append((vids, w, False))
    return kws


def build_window(turns, prompt_len, n_gen, budget):
    if budget <= 0 or not turns:
        return [], 0
    room = max(0, budget - prompt_len - n_gen)
    kept, used = [], 0
    for u_vids, b_vids in reversed(turns):
        t = list(u_vids) + list(b_vids)
        if used + len(t) > room:
            break
        kept.append(t)
        used += len(t)
    kept.reverse()
    return [x for t in kept for x in t], len(kept)


# ---- n-gram generator with structural Markov priming & slot population --------
class InstructGenerator:
    def __init__(self, index, order=6, transpose_loops=2, dropout=0.08):
        self.index = index
        self.order = max(1, order)
        self.transpose_loops = max(0, int(transpose_loops))
        self.dropout = min(0.95, max(0.0, float(dropout)))
        self.sequence = index.reconstruct_ids()
        self.content = build_content_mask(index.bpe, index.vocab, index.blobs)
        self.retr = InstructRetriever(index, self.content)
        self._position_cache = {}
        self.punct_vids = {
            vidx for vidx, tok_id in enumerate(index.vocab)
            if index.bpe.tok_bytes[tok_id].strip(b" ")
            and set(index.bpe.tok_bytes[tok_id].strip(b" ")) <= set(b".,;:!?")
        }
        # only roles this pack actually knows (older packs may have fewer role tags)
        self.role_vids = {
            r: index.lookup[index.bpe.special_to_id[ROLE_OPEN_TAGS[r]]]
            for r in ROLE_NAMES
            if ROLE_OPEN_TAGS[r] in index.bpe.special_to_id
            and index.bpe.special_to_id[ROLE_OPEN_TAGS[r]] in index.lookup
        }

    def _transpose_cluster_dynamics(self, candidates, weights, rng, astrocyte_state):
        """
        Sparse neuron/astrocyte-inspired candidate dynamics.

        Candidate activity is laid out on a square sheet. Each transpose loop
        exchanges row/column neighbourhood activity, while a slow astrocyte
        field integrates repeated activity across steps. Random dropout removes
        a fraction of candidate activity on each loop. This is a sampling
        heuristic, not a biological neuron simulation.
        """
        w = np.asarray(weights, dtype=np.float64)
        if not len(w) or self.transpose_loops <= 0:
            return w.tolist()

        side = int(math.ceil(math.sqrt(len(w))))
        size = side * side
        activity = np.zeros(size, dtype=np.float64)
        activity[:len(w)] = w / (w.max() + 1e-12)
        grid = activity.reshape(side, side)
        astro = np.zeros(size, dtype=np.float64)
        for j, vid in enumerate(candidates):
            astro[j] = astrocyte_state.get(int(vid), 0.0)

        for _ in range(self.transpose_loops):
            transposed = grid.T.copy()
            # Local cluster support from both axes; transpose loops let
            # column structure influence the next row-oriented pass.
            row_support = transposed.mean(axis=1, keepdims=True)
            col_support = transposed.mean(axis=0, keepdims=True)
            feedback = 0.5 * (row_support + col_support)
            grid = 0.72 * grid + 0.18 * feedback + 0.10 * astro.reshape(side, side)

            if self.dropout > 0:
                keep = (np.asarray([rng.random() >= self.dropout for _ in range(size)])
                        .reshape(side, side))
                grid *= keep

            # Prevent a dropout pass from erasing the entire candidate field.
            if not np.any(grid[:].ravel()[:len(w)] > 0):
                grid.flat[int(np.argmax(w))] = max(float(w.max()), 1e-12)

            # Astrocytes provide slow, spatially pooled support rather than
            # being subjected to the fast stochastic dropout mask.
            astro_grid = astro.reshape(side, side)
            astro_grid[:] = 0.90 * astro_grid + 0.10 * grid
            grid = np.maximum(grid, 0.0)

        result = grid.ravel()[:len(w)]
        for j, vid in enumerate(candidates):
            astrocyte_state[int(vid)] = float(
                0.85 * astrocyte_state.get(int(vid), 0.0) + 0.15 * result[j]
            )

        # Preserve the original probability scale and guarantee a usable pool.
        peak = float(result.max()) if len(result) else 0.0
        if peak <= 0:
            return w.tolist()
        result = result / peak * max(float(w.max()), 1e-12)
        return result.tolist()

    def _positions(self, vocab_index):
        if vocab_index not in self._position_cache:
            if len(self._position_cache) > 2000:
                self._position_cache.clear()
            self._position_cache[vocab_index] = decode_positions(
                self.index.blobs[vocab_index]
            )
        return self._position_cache[vocab_index]

    def _next_counts(self, context):
        sequence_length = len(self.sequence)
        for order in range(min(self.order, len(context)), 0, -1):
            tail = context[-order:]
            anchor = min(range(order), key=lambda i: len(self.index.blobs[tail[i]]))
            counts = Counter()
            for position in self._positions(tail[anchor]):
                start = position - anchor
                end = start + order
                if start >= 0 and end < sequence_length:
                    if self.sequence[start:end] == tail:
                        counts[self.sequence[end]] += 1
            if counts:
                return counts
        return Counter()

    def _populate_slot_clause(
        self,
        topic: str,
        role: str,
        anchor: str,
        slot_name: str,
        seed: int = 0,
    ) -> str:
        """
        Generates a concise, corpus-grounded clause for a single structural slot
        by conditioning the BPE n-gram generator on `<|p:ROLE|>` + topic + anchor.
        """
        rng = random.Random(seed)
        role_tag = ROLE_OPEN_TAGS[role]
        seed_prefix = ROLE_SLOT_META[role]["seed_prefix"].format(anchor=anchor)

        # Build a focused retrieval query combining topic, anchor, and role intent
        query_text = f"{topic} {anchor} {slot_name.lower().replace('_', ' ')}"
        q_vids = [
            self.index.lookup[t]
            for t in self.index.bpe.encode(" " + query_text)
            if t in self.index.lookup
        ]
        near = self.retr.top(q_vids, k=6)
        retr_boost = self.retr.boost(near)
        copy_vids = sorted({v for v in q_vids if self.content[v]})

        # Seed context with <|p:ROLE|> followed by seed_prefix tokens so n-grams continue naturally
        seed_str = f"{role_tag}{seed_prefix}"
        context = [
            self.index.lookup[t]
            for t in self.index.bpe.encode(seed_str)
            if t in self.index.lookup
        ]
        if not context and self.sequence:
            context = [rng.choice(self.sequence)]

        generated_vids = []
        seen_bigrams = set()
        used = Counter()
        inv_temp = 1.0 / 0.65

        for _ in range(36):
            counts = self._next_counts(context)
            if not counts:
                break

            candidates = list(counts.keys())
            weights = []
            last_v = generated_vids[-1] if generated_vids else None
            recent = generated_vids[-24:]

            for cand in candidates:
                tok_id = self.index.vocab[cand]
                # Stop/penalize jumping into a different structural tag mid-slot
                if tok_id in self.index.bpe.id_to_special:
                    spec_str = self.index.bpe.id_to_special[tok_id]
                    if spec_str in (END_TAG, ROLE_CLOSE_TAG) or spec_str.startswith("<|p:"):
                        w = 0.05 if len(generated_vids) >= 8 else 0.0
                    else:
                        w = 0.0
                    weights.append(w)
                    continue

                w = float(counts[cand]) ** inv_temp
                if last_v in self.punct_vids and cand in self.punct_vids:
                    w = 0.0
                if retr_boost[cand] > 0:
                    w *= 1.0 + 5.0 * retr_boost[cand]
                if cand in copy_vids:
                    w *= 1.0 + 1.5 / (1.0 + used[cand])
                if self.content[cand] and cand in recent:
                    w /= 1.2 ** recent.count(cand)
                if last_v is not None and (last_v, cand) in seen_bigrams:
                    w /= 1.4
                weights.append(max(0.0, w))

            if sum(weights) <= 0.0:
                break

            nxt = rng.choices(candidates, weights=weights, k=1)[0]
            nxt_tok = self.index.vocab[nxt]
            if nxt_tok in self.index.bpe.id_to_special:
                break

            if generated_vids:
                seen_bigrams.add((generated_vids[-1], nxt))
            used[nxt] += 1
            generated_vids.append(nxt)
            context.append(nxt)

            decoded_so_far = self.index.bpe.decode(
                [self.index.vocab[v] for v in generated_vids],
                errors="ignore",
                strip_structure=True,
            )
            if len(generated_vids) >= 7 and re.search(r"[.!?]\s*$", decoded_so_far):
                break

        continuation = self.index.bpe.decode(
            [self.index.vocab[v] for v in generated_vids],
            errors="ignore",
            strip_structure=True,
        ).strip()

        # Trim trailing dangling conjunctions/prepositions if cut off before sentence end
        continuation = re.sub(
            r"\s+\b(and|or|but|with|to|of|for|in|on|at|by|from|that|which|the|a|an)\s*$",
            "",
            continuation,
            flags=re.I,
        ).strip()

        if len(continuation.split()) >= 3:
            # Strip leading repetition of anchor if present
            cleaned_cont = re.sub(rf"^(?:{re.escape(anchor)}\b[\s,:-]*)", "", continuation, flags=re.I).strip()
            if len(cleaned_cont.split()) >= 3:
                return cleaned_cont
            return continuation

        # Corpus exemplar fallback if n-gram branch terminated early
        if self.index.markov_struct and self.index.markov_struct.role_exemplars.get(role):
            ex = rng.choice(self.index.markov_struct.role_exemplars[role]).strip()
            ex = strip_structural_tags(ex)
            if ex:
                return ex

        return f"how {anchor} shapes {topic.strip() or 'the underlying process'}"

    def generate_paragraph_template(
        self,
        topic: str,
        min_len: int = 6,
        max_len: int = 12,
        seed=None,
        populate_slots: bool = True,
        all_roles: bool = False,
    ) -> dict:
        """
        Uses the embedded MarkovStructureModel + BPE vocabulary to emit a paragraph
        template (min_len..max_len roles, or every role with all_roles=True) and populates its
        slot guides via `_populate_slot_clause`.
        """
        if self.index.markov_struct is None:
            raise RuntimeError("Index does not contain a MarkovStructureModel.")
        filler = self._populate_slot_clause if populate_slots else None
        return self.index.markov_struct.build_template(
            topic=topic,
            bpe=self.index.bpe,
            slot_filler=filler,
            min_len=min_len,
            max_len=max_len,
            seed=seed,
            all_roles=all_roles,
        )

    def export_template_training_dataset(
        self,
        topics: list[str],
        templates_per_topic: int = 3,
        out_path: str = "markov_bpe_templates_train.jsonl",
        include_realized: bool = True,
        min_len: int = 6,
        max_len: int = 12,
        all_roles: bool = False,
    ) -> list[dict]:
        """
        Generates a training dataset of Markov-structured paragraph templates with
        populated slot guides (plus optional full-paragraph realizations) formatted
        for downstream model training or VPK5 packing.
        """
        records = []
        for t_idx, topic in enumerate(topics):
            for r_idx in range(templates_per_topic):
                seed = t_idx * 10_000 + r_idx
                tpl = self.generate_paragraph_template(
                    topic=topic,
                    min_len=min_len,
                    max_len=max_len,
                    seed=seed,
                    populate_slots=True,
                    all_roles=all_roles,
                )
                arc_str = " -> ".join(tpl["role_chain"])

                ins_tpl = (
                    f"Generate a populated paragraph template on '{topic}' adhering to the "
                    f"Markov discourse structure ({arc_str})."
                )
                out_tpl = tpl["populated_bpe_template"]
                records.append({
                    "mode": "populated_template",
                    "topic": topic,
                    "role_chain": tpl["role_chain"],
                    "bpe_skeleton_ids": tpl["bpe_skeleton_ids"],
                    "unfilled_template": tpl["structured_bpe_template"],
                    "populated_slots": tpl["populated_slots"],
                    "populated_paragraph": tpl["populated_paragraph"],
                    "slots": tpl["slots"],
                    "instruction": ins_tpl,
                    "output": out_tpl,
                    "chat_text": f"{U}{ins_tpl}\n{A}{out_tpl}\n{END_TAG}\n",
                })

                if include_realized:
                    realized_raw, _, _, _ = self.respond_with_meta(
                        instruction=f"Write a structured paragraph about {topic}.",
                        n=180,
                        temperature=0.7,
                        seed=seed + 1,
                        bias=4.0,
                        gamma=1.5,
                        role_arc=tpl["role_chain"],
                        keep_structure_tags=True,
                    )
                    ins_real = f"Write a structured paragraph on '{topic}' following [{arc_str}]."
                    records.append({
                        "mode": "realized_paragraph",
                        "topic": topic,
                        "role_chain": tpl["role_chain"],
                        "bpe_skeleton_ids": tpl["bpe_skeleton_ids"],
                        "instruction": ins_real,
                        "output": realized_raw,
                        "chat_text": f"{U}{ins_real}\n{A}{realized_raw}\n{END_TAG}\n",
                    })

        if out_path:
            with open(out_path, "w", encoding="utf-8") as f:
                for rec in records:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return records

    def respond_with_meta(
        self,
        instruction,
        n=300,
        temperature=0.8,
        seed=None,
        bias=2.0,
        gamma=0.0,
        rep=1.15,
        obey=1.0,
        context_vids=None,
        role_arc=None,
        keep_structure_tags=False,
    ):
        n = max(1, int(n))
        rng = random.Random(seed)
        prompt = f"{U}{instruction.strip()}\n{A}"
        prompt_ids = self.index.bpe.encode(prompt)
        prompt_vids = [
            self.index.lookup[t] for t in prompt_ids if t in self.index.lookup
        ]

        topic_vids = list(prompt_vids)
        if context_vids and sum(1 for v in prompt_vids if self.content[v]) < 3:
            topic_vids = list(context_vids[-48:]) + topic_vids

        near = self.retr.top(topic_vids, k=8)
        near_ids = [i for i, _ in near]
        retr_boost = self.retr.boost(near)
        copy_vids = sorted({v for v in topic_vids if self.content[v]})

        context = list(context_vids) if context_vids else []
        context.extend(prompt_vids)
        if not context and self.sequence:
            context = [rng.choice(self.sequence)]

        if role_arc is None and self.index.markov_struct is not None:
            role_arc = self.index.markov_struct.sample_role_chain(min_len=6, max_len=12, rng=rng)
        target_role_vids = [self.role_vids[r] for r in (role_arc or []) if r in self.role_vids]

        kws = extract_keywords(self.index, self.content, self.retr.idf, instruction) if obey > 0 else []
        kw_done = [False] * len(kws)
        used = Counter()
        seen_bigrams = set()
        response_vids = []
        out_bytes = bytearray(b" ")
        queue = []
        astrocyte_state = {}

        if target_role_vids:
            queue.append(target_role_vids[0])
        role_cursor = 1

        def emit(vidx):
            if len(response_vids) > 0:
                seen_bigrams.add((response_vids[-1], vidx))
            used[vidx] += 1
            response_vids.append(vidx)
            context.append(vidx)
            tok_id = self.index.vocab[vidx]
            out_bytes.extend(self.index.bpe.tok_bytes[tok_id].lower())
            if kws:
                tail = bytes(out_bytes[-200:])
                for i, (_k, txt, _h) in enumerate(kws):
                    if not kw_done[i] and (b" " + txt.encode("utf-8")) in tail:
                        kw_done[i] = True

        def pending_hard():
            return [i for i, (_k, _t, h) in enumerate(kws) if h and not kw_done[i]]

        inv_temp = 1.0 / max(temperature, 1e-3)

        for step_i in range(n):
            if queue:
                emit(queue.pop(0))
                continue

            remaining = n - step_i
            ph = pending_hard()
            if ph and remaining <= sum(len(kws[i][0]) for i in ph) + 1:
                for i in ph:
                    queue.extend(kws[i][0])
                emit(queue.pop(0))
                continue

            counts = self._next_counts(context)
            if not counts:
                if response_vids and len(response_vids) >= min(12, n // 2):
                    break
                context.append(rng.choice(self.sequence))
                continue

            candidates = list(counts.keys())
            weights = []
            last_v = response_vids[-1] if response_vids else None
            recent = response_vids[-40:]
            prog = step_i / max(n, 1)
            next_expected_role_vid = (
                target_role_vids[role_cursor] if role_cursor < len(target_role_vids) else None
            )

            for cand in candidates:
                w = float(counts[cand]) ** inv_temp
                if last_v in self.punct_vids and cand in self.punct_vids:
                    w = 0.0
                if next_expected_role_vid is not None and cand == next_expected_role_vid:
                    w *= 3.5
                if bias > 0 and retr_boost[cand] > 0:
                    w *= 1.0 + bias * retr_boost[cand]
                if gamma > 0 and cand in copy_vids:
                    w *= 1.0 + gamma / (1.0 + used[cand])
                if rep > 1.0:
                    if self.content[cand] and cand in recent:
                        w /= rep ** recent.count(cand)
                    if last_v is not None and (last_v, cand) in seen_bigrams:
                        w /= rep ** 1.5
                if kws:
                    for i, (k, _t, hard) in enumerate(kws):
                        if len(k) > 1:
                            for j in range(min(len(k) - 1, len(response_vids)), 0, -1):
                                if response_vids[-j:] == list(k[:j]) and k[j] == cand:
                                    w *= 1.0 + (30.0 if hard else 8.0) * obey
                                    break
                        if not kw_done[i] and k[0] == cand:
                            w *= 1.0 + (6.0 if hard else 1.5) * obey * (0.5 + prog)
                weights.append(max(0.0, w))

            weights = self._transpose_cluster_dynamics(
                candidates, weights, rng, astrocyte_state
            )
            total_w = sum(weights)
            if total_w <= 0.0:
                break

            next_v = rng.choices(candidates, weights=weights, k=1)[0]
            if next_expected_role_vid is not None and next_v == next_expected_role_vid:
                role_cursor += 1
            emit(next_v)

            recent_toks = [self.index.vocab[v] for v in response_vids[-16:]]
            recent_text = self.index.bpe.decode(recent_toks, errors="replace")
            if END_TAG in recent_text:
                ph = pending_hard()
                if ph and remaining > 2:
                    while response_vids and END_TAG in self.index.bpe.decode(
                        [self.index.vocab[v] for v in response_vids[-8:]]
                    ):
                        response_vids.pop()
                    for i in ph:
                        queue.extend(kws[i][0])
                    if queue:
                        emit(queue.pop(0))
                    continue
                break

        raw_text = self.index.bpe.decode(
            [self.index.vocab[v] for v in response_vids],
            strip_structure=not keep_structure_tags,
        )
        clean_text = raw_text.split(END_TAG)[0].strip()
        return clean_text, near_ids, response_vids, prompt_vids

    def respond(self, instruction, n=300, temperature=0.8, seed=None, bias=2.0):
        text, _, _, _ = self.respond_with_meta(
            instruction=instruction, n=n, temperature=temperature, seed=seed, bias=bias
        )
        return text


# ============================================================ VALIDITY GATE
GATE_THR = dict(
    verifiable=0.50, relevant=0.50, sufficient=0.50, consistent=0.15,
    clear=0.50, coverage=0.25, follows=0.50, coherent=0.60,
)
Z_CERT = 1.64
GATE_CELLS = {
    ("valid", "valid"): "REAL",
    ("valid", "invalid"): "NOISE (facts without a valid purpose)",
    ("invalid", "valid"): "HALLUCINATION (well-aimed, no valid evidence)",
    ("invalid", "invalid"): "PURE HALLUCINATION",
}
EVID_CRIT = ("verifiable", "relevant", "sufficient", "consistent")
PROP_CRIT = ("clear", "coverage", "follows", "coherent")
UNFIXABLE = {
    "relevant": "no training example is relevant to this prompt (no valid evidence exists in the data)",
    "clear": "the prompt has no content words, so no clear purpose can be stated: rephrase the question",
}


def phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def certify(margins, z_cert=Z_CERT):
    m = np.asarray(margins, dtype=float)
    mean = float(m.mean())
    se = float(m.std(ddof=1) / math.sqrt(len(m))) if len(m) > 1 else 0.0
    if se < 1e-9:
        z = 0.0 if abs(mean) < 1e-9 else math.copysign(1e9, mean)
    else:
        z = mean / se
    status = "valid" if z > z_cert else "invalid" if z < -z_cert else "ambiguous"
    return status, mean, se, phi(z)


def gate_verdict(es, ps):
    if "ambiguous" in (es, ps):
        return "UNCERTIFIED (inside measurement resolution: not known valid, NOT shown invalid)"
    return GATE_CELLS[(es, ps)]


def gate_evaluate(gen_engine, text, samples, n_src=5):
    retr = gen_engine.retr
    content = gen_engine.content
    q_vids = {
        gen_engine.index.lookup[t]
        for t in gen_engine.index.bpe.encode(" " + text)
        if t in gen_engine.index.lookup and content[gen_engine.index.lookup[t]]
    }
    near = samples[0][1] if samples else []
    sets = [{int(v) for v in g if content[int(v)]} for _, _, g in samples]

    q_wt = sum(float(retr.idf[w]) ** 1.2 for w in q_vids)
    covs = []
    for i in near:
        ins_set = {int(t) for t in retr.ins_vids[i]}
        hit_wt = sum(float(retr.idf[w]) ** 1.2 for w in (q_vids & ins_set))
        covs.append(hit_wt / (q_wt + 1e-9) if q_vids else 0.0)

    relevant = max(covs) if covs else 0.0
    n_good = sum(c >= 0.5 for c in covs)

    src = set()
    for i in near[:n_src]:
        src |= {int(t) for t in retr.resp_vids[i]}

    jac = [len(a & b) / (len(a | b) + 1e-9) for a, b in combinations(sets, 2)] or [0.0]
    consistent = float(np.mean(jac))

    E, P, det = [], [], []
    for (_, _, gen_vids), g in zip(samples, sets):
        n_c = len(g) or 1
        verifiable = len(g & src) / n_c if g else 0.0
        need = 1 + len(gen_vids) // 60
        sufficient = min(1.0, n_good / need)
        follows = 1.0 - len(g - src - q_vids) / n_c
        coverage = len(g & q_vids) / len(q_vids) if q_vids else 0.0
        bg = list(zip(gen_vids, gen_vids[1:]))
        coherent = len(set(bg)) / len(bg) if bg else 0.0
        clear = 1.0 if q_vids else 0.0

        e = dict(verifiable=verifiable, relevant=relevant, sufficient=sufficient, consistent=consistent)
        p = dict(clear=clear, coverage=coverage, follows=follows, coherent=coherent)
        E.append(min(e[k] - GATE_THR[k] for k in e))
        P.append(min(p[k] - GATE_THR[k] for k in p))
        det.append((e, p))

    return E, P, det, near[:n_src], n_good


def _judge(gen_engine, text, runs):
    samples = [(o, nr, g) for o, nr, g, _ in runs]
    E, P, det, src_ids, n_good = gate_evaluate(gen_engine, text, samples)
    es, em, ese, ec = certify(E)
    ps, pm, pse, pc = certify(P)
    crit = {}
    for e, p in det:
        for d in (e, p):
            for k_, v in d.items():
                crit.setdefault(k_, []).append(v - GATE_THR[k_])
    crit = {k_: float(np.mean(v)) for k_, v in crit.items()}
    best = int(np.argmax([min(a, b) for a, b in zip(E, P)]))
    return dict(
        runs=runs, E=E, P=P, det=det, src=[int(i) for i in src_ids], n_good=n_good,
        es=es, em=em, ese=ese, ec=ec, ps=ps, pm=pm, pse=pse, pc=pc,
        verdict=gate_verdict(es, ps), crit=crit, best=best, score=min(em, pm), over={},
    )


def diagnose(J, over, base):
    cur = lambda k: over.get(k, base[k])
    failing = {k_ for k_, v in J["crit"].items() if v <= 0}
    for status, side in ((J["es"], EVID_CRIT), (J["ps"], PROP_CRIT)):
        if status != "valid":
            failing.add(min(side, key=J["crit"].get))
    blocked = [UNFIXABLE[k_] for k_ in failing if k_ in UNFIXABLE]
    if blocked:
        return None, "; ".join(blocked)

    new, acts = dict(over), []
    for k_ in sorted(failing):
        if k_ in ("verifiable", "follows"):
            new["bias"] = min(20.0, cur("bias") + 4.0)
            new["temperature"] = max(0.2, cur("temperature") * 0.8)
            acts.append(f"{k_}: retrieval bias -> {new['bias']:.1f}, temp -> {new['temperature']:.2f}")
        elif k_ == "consistent":
            new["temperature"] = max(0.2, cur("temperature") * 0.7)
            new["bias"] = min(20.0, cur("bias") + 2.0)
            acts.append(f"consistent: temp -> {new['temperature']:.2f}, retrieval bias -> {new['bias']:.1f}")
        elif k_ == "coverage":
            new["gamma"] = min(8.0, cur("gamma") + 2.0)
            new["obey"] = min(3.0, max(cur("obey"), 1.0) + 0.5)
            acts.append(f"coverage: copy gamma -> {new['gamma']:.1f}, obey -> {new['obey']:.1f}")
        elif k_ == "coherent":
            new["rep"] = min(2.0, cur("rep") + 0.25)
            acts.append(f"coherent: rep -> {new['rep']:.2f}")
        elif k_ == "sufficient":
            if J["n_good"] < 1:
                return None, "no relevant example strong enough to support even a short claim"
            new["n"] = max(16, min(cur("n"), 60 * (2 * J["n_good"] - 1) - 1))
            acts.append(f"sufficient: claim length -> {new['n']} tokens (matched to {J['n_good']} example(s))")
    if new == over:
        return None, "repair knobs are exhausted"
    return new, acts


def gated_respond(gen_engine, text, sample_fn, k=5, strict=False, max_gate=False, rounds=2, base=None):
    base = base or dict(n=300, temperature=0.8, bias=2.0, gamma=0.0, rep=1.15, obey=1.0)
    trail, tries, over = [], [], {}
    for rnd in range(rounds + 1 if max_gate else 1):
        J = _judge(gen_engine, text, [sample_fn(**over) for _ in range(k)])
        J["over"] = dict(over)
        tries.append(J)
        trail.append(f"round {rnd}: {J['verdict']}")
        if J["verdict"] == "REAL" or not max_gate:
            break
        new, acts = diagnose(J, over, base)
        if new is None:
            trail.append(f"  stop: {acts}")
            break
        trail.append("  repair: " + "; ".join(acts))
        over = new

    final = next((t for t in tries if t["verdict"] == "REAL"), None)
    if final is None and max_gate:
        last = tries[-1]["runs"][0]
        if last[1]:
            top_idx = last[1][0]
            rv = [int(t) for t in gen_engine.retr.resp_vids[top_idx]][:base["n"]]
            quote_txt = gen_engine.index.bpe.decode(
                [gen_engine.index.vocab[v] for v in rv], strip_structure=True
            ).strip()
            cand = [(quote_txt, last[1], rv, last[3])] * 2
            J = _judge(gen_engine, text, cand)
            J["extractive"], J["extract_id"] = True, int(top_idx)
            tries.append(J)
            trail.append(f"extractive fallback (verbatim quote of example #{J['extract_id']}): {J['verdict']}")
            if J["verdict"] == "REAL":
                final = J

    if final is None:
        final = max(tries, key=lambda t: t["score"])

    out, near, gen_vids, pids = final["runs"][final["best"]]
    v = final["verdict"]
    weakest = lambda side: min(side, key=final["crit"].get)
    rep = dict(
        verdict=v,
        evidence=(final["es"], final["em"], final["ese"], final["ec"]),
        proposition=(final["ps"], final["pm"], final["pse"], final["pc"]),
        sources=final["src"],
        weakest_evidence=weakest(EVID_CRIT),
        weakest_proposition=weakest(PROP_CRIT),
        trail=trail,
        extractive=bool(final.get("extractive")),
    )

    return out, near, gen_vids, pids, rep


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="*", help="optional local .json/.jsonl/.txt/.gz files or folders")
    parser.add_argument("--hf", default="WizardLM/WizardLM_evol_instruct_V2_196k")
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-examples", type=int, default=40000)
    parser.add_argument("--save")
    parser.add_argument("--load")
    parser.add_argument("--ask", default="")
    parser.add_argument("--template", default="", help="generate & populate a Markov-BPE paragraph template for a topic")
    parser.add_argument("--min-roles", type=int, default=6, help="fewest roles in a generated template")
    parser.add_argument("--max-roles", type=int, default=12, help="most roles in a generated template")
    parser.add_argument("--all-roles", action="store_true", help="use every role, in canonical order")
    parser.add_argument("--export-dataset", default="", help="export populated paragraph template dataset (.jsonl)")
    parser.add_argument("--templates-per-topic", type=int, default=8)
    parser.add_argument("--max-topics", type=int, default=150)
    parser.add_argument("--markov-order", type=int, default=4)
    parser.add_argument("--chat", action="store_true")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--vocab", type=int, default=8192)
    parser.add_argument("--order", type=int, default=12)
    parser.add_argument("--transpose-loops", type=int, default=2,
                        help="row/column transpose-feedback passes per generated token (0 disables)")
    parser.add_argument("--dropout", type=float, default=0.08,
                        help="random candidate dropout probability per transpose pass (0..0.95)")
    parser.add_argument("--rep", type=float, default=1.15)
    parser.add_argument("--obey", type=float, default=1.0)
    parser.add_argument("--ctx", type=int, default=512)
    parser.add_argument("--n", type=int, default=1200)
    parser.add_argument("--temp", type=float, default=0.8)
    parser.add_argument("--bias", type=float, default=6.0)
    parser.add_argument("--gamma", type=float, default=1.5)
    parser.add_argument("--gate", default=True, action="store_true")
    parser.add_argument("--strict-gate", default=False, action="store_true")
    parser.add_argument("--max-gate", default=True, action="store_true")
    parser.add_argument("--gate-k", type=int, default=5)
    parser.add_argument("--gate-rounds", type=int, default=3)

    args = parser.parse_args()
    gate_on = args.gate or args.strict_gate or args.max_gate

    if args.load:
        index = PackedIndex.load(args.load)
    else:
        if args.dataset:
            pairs = list(iter_local_pairs(args.dataset, encode_structure=True))
            if args.max_examples and len(pairs) > args.max_examples:
                random.Random(0).shuffle(pairs)
                pairs = pairs[:args.max_examples]
            text = "".join(f"{U}{i}\n{A}{o}\n{END_TAG}\n" for i, o in pairs)
        else:
            text, pairs = load_hf_pairs(args.hf, args.split, args.max_examples, encode_structure=True)

        index = PackedIndex.build(text, args.vocab, pairs=pairs, markov_order=args.markov_order)
        roundtrip_ok = index.reconstruct_text() == text
        if args.save:
            index.save(args.save)

        log(
            f"{len(text):,} chars -> {index.n_tokens:,} structured BPE tokens "
            f"({len(text) / max(index.n_tokens, 1):.2f} chars/token), "
            f"{len(index.vocab)} used of {index.bpe.size}, {len(index.pairs):,} pairs"
        )
        log(
            f"packed positions = {index.packed_size():,} bytes "
            f"(vs {index.n_tokens * 4:,} as int32) | roundtrip={roundtrip_ok}"
        )

    generator = InstructGenerator(index, args.order, args.transpose_loops, args.dropout)
    base_cfg = dict(
        n=args.n,
        temperature=args.temp,
        bias=args.bias,
        gamma=args.gamma,
        rep=args.rep,
        obey=args.obey,
    )

    # how many roles a generated template uses (change live in chat with /roles)
    roles_cfg = dict(min=args.min_roles, max=args.max_roles, all=args.all_roles)

    def tpl_for(topic, seed):
        return generator.generate_paragraph_template(
            topic,
            min_len=roles_cfg["min"],
            max_len=roles_cfg["max"],
            seed=seed,
            populate_slots=True,
            all_roles=roles_cfg["all"],
        )

    if args.template:
        tpl = tpl_for(args.template, args.seed)
        print(f"\n=== POPULATED MARKOV-BPE PARAGRAPH TEMPLATE ({len(tpl['role_chain'])} roles) ===")
        print("Role Chain :", " -> ".join(tpl["role_chain"]))
        print("BPE IDs    :", tpl["bpe_skeleton_ids"])
        print("Blueprint  :\n" + tpl["template_slots"])
        print("\nPopulated Slots:\n" + tpl["populated_slots"])
        print("\nEncoded BPE:\n" + tpl["populated_bpe_template"])
        print("\nParagraph  :\n" + tpl["populated_paragraph"])

    if args.export_dataset:
        topics = []
        seen_t = set()
        for ins, _ in index.pairs:
            first_line = ins.splitlines()[0].strip()[:80]
            if first_line and first_line not in seen_t:
                seen_t.add(first_line)
                topics.append(first_line)
            if len(topics) >= args.max_topics:
                break
        if not topics:
            topics = ["Algorithmic reasoning", "Structured sequence modeling"]

        rows = generator.export_template_training_dataset(
            topics=topics,
            templates_per_topic=args.templates_per_topic,
            out_path=args.export_dataset,
            include_realized=True,
            min_len=roles_cfg["min"],
            max_len=roles_cfg["max"],
            all_roles=roles_cfg["all"],
        )
        log(f"Exported {len(rows):,} populated template training rows -> {args.export_dataset}")

    if args.ask:
        def ask_sampler(**over):
            s_idx = args.seed if args.seed is not None else random.randrange(1_000_000)
            return generator.respond_with_meta(
                args.ask,
                n=over.get("n", base_cfg["n"]),
                temperature=over.get("temperature", base_cfg["temperature"]),
                seed=s_idx,
                bias=over.get("bias", base_cfg["bias"]),
                gamma=over.get("gamma", base_cfg["gamma"]),
                rep=over.get("rep", base_cfg["rep"]),
                obey=over.get("obey", base_cfg["obey"]),
            )

        if gate_on:
            out, _, _, _, _ = gated_respond(
                generator,
                args.ask,
                ask_sampler,
                k=max(2, args.gate_k),
                strict=args.strict_gate,
                max_gate=args.max_gate,
                rounds=max(1, args.gate_rounds),
                base=base_cfg,
            )
            print(out)
        else:
            print(
                generator.respond(
                    args.ask, args.n, args.temp, args.seed, args.bias
                )
            )

    if args.chat:
        st = dict(
            base_cfg,
            ctx=max(0, args.ctx),
            gate=gate_on,
            template_mode=True,
        )
        turns = []
        print(
            f"\nChat started (template_mode={st['template_mode']}, roles={roles_cfg}). "
            "Commands: /mode /template <topic> /roles <min> <max>|all /gate /maxgate /temp /bias /copy /rep /obey /len /ctx /clear /quit"
        )
        while True:
            try:
                question = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not question:
                continue
            if question.startswith("/"):
                cmd, _, arg = question[1:].partition(" ")
                if cmd in ("quit", "exit", "q"):
                    break
                if cmd == "mode":
                    st["template_mode"] = not st["template_mode"]
                    print(f"template_mode={st['template_mode']}")
                    continue
                if cmd == "roles":                      # /roles 8 16   or   /roles all   or   /roles 10
                    a = arg.strip()
                    try:
                        if a == "all":
                            roles_cfg["all"] = True
                        else:
                            lo, _, hi = a.partition(" ")
                            roles_cfg.update(all=False, min=int(lo), max=int(hi or lo))
                    except ValueError:
                        print("usage: /roles <min> <max>   |   /roles all")
                        continue
                    print(f"roles: {roles_cfg}")
                    continue
                if cmd == "template":
                    tpl = tpl_for(arg or "general topic", args.seed)
                    print(f"roles ({len(tpl['role_chain'])}) >", " -> ".join(tpl["role_chain"]))
                    print("populated>\n" + tpl["populated_slots"])
                    print("paragraph>", tpl["populated_paragraph"])
                    continue
                if cmd == "gate":
                    st["gate"] = not st["gate"]
                    print(f"gate={st['gate']}")
                elif cmd == "maxgate":
                    args.max_gate = not args.max_gate
                    st["gate"] = st["gate"] or args.max_gate
                    print(f"max_gate={args.max_gate}")
                elif cmd == "clear":
                    turns.clear()
                    print("cleared turns")
                elif cmd in ("temp", "bias", "rep", "obey"):
                    st[{"temp": "temperature"}.get(cmd, cmd)] = float(arg)
                elif cmd == "copy":
                    st["gamma"] = float(arg)
                elif cmd == "len":
                    st["n"] = max(1, int(arg))
                elif cmd == "ctx":
                    st["ctx"] = max(0, int(arg))
                else:
                    print("unknown command")
                continue

            if st["template_mode"]:
                tpl = tpl_for(question, random.randrange(1_000_000))
                print(f"roles ({len(tpl['role_chain'])}) >", " -> ".join(tpl["role_chain"]))
                print("populated>\n" + tpl["populated_slots"])
                
                if st["ctx"] > 0:
                    p_ids = index.bpe.encode(f"{U}{question}\n{A}")
                    r_ids = index.bpe.encode(tpl["populated_bpe_template"])
                    pids = [index.lookup[t] for t in p_ids if t in index.lookup]
                    gen_vids = [index.lookup[t] for t in r_ids if t in index.lookup]
                    turns.append((pids, gen_vids))
                    del turns[:-200]
                continue

            p_toks = [index.lookup[t] for t in index.bpe.encode(" " + question) if t in index.lookup]
            ctx_vids, _ = build_window(turns, len(p_toks), st["n"], st["ctx"])

            def chat_sampler(**over):
                return generator.respond_with_meta(
                    question,
                    n=over.get("n", st["n"]),
                    temperature=over.get("temperature", st["temperature"]),
                    seed=random.randrange(1_000_000),
                    bias=over.get("bias", st["bias"]),
                    gamma=over.get("gamma", st["gamma"]),
                    rep=over.get("rep", st["rep"]),
                    obey=over.get("obey", st["obey"]),
                    context_vids=ctx_vids,
                )

            if st["gate"]:
                reply, _, gen_vids, pids, _ = gated_respond(
                    generator,
                    question,
                    chat_sampler,
                    k=max(2, args.gate_k),
                    strict=args.strict_gate,
                    max_gate=args.max_gate,
                    rounds=max(1, args.gate_rounds),
                    base=st,
                )
            else:
                reply, _, gen_vids, pids = chat_sampler()

            if st["ctx"] > 0:
                turns.append((pids, gen_vids))
                del turns[:-200]
            print("bot>", reply)


if __name__ == "__main__":
    main()

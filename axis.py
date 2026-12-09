import csv
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union


TrigramWord = Tuple[str, str, str]

DEFAULT_MIXED_DATASET: str = (
    "Compare beam search and nucleus sampling for long-form code generation. "
    "Beam search keeps top-k candidate sequences at each step, whereas nucleus sampling samples from the smallest top-p mass. "
    "Explain how repetition penalty interacts with beam search and sampling. "
    "Repetition penalty scales previously seen token scores prior to beam search pruning or nucleus sampling truncation. "
    "How does cosine granularity sharpen or soften similarity margins? "
    "Higher cosine granularity sharpens angular margins near prototypes, whereas lower granularity smooths broader clusters."
)


def load_mixed_dataset(
    source: Optional[Union[str, Path]] = None,
    text_columns: Sequence[str] = ("text", "instruction", "response", "prompt", "completion", "sentence"),
    fallback_text: str = DEFAULT_MIXED_DATASET,
) -> str:
    """
    Load a text dataset from a local path (.txt, .jsonl, .csv) or raw text string.
    If `source` is None or does not exist as a file, treats `source` as raw text
    (if non-empty string) or falls back to `fallback_text`.
    """
    if source is None:
        return fallback_text

    path = Path(source)
    if not path.exists() or not path.is_file():
        if isinstance(source, str) and source.strip():
            return source
        return fallback_text

    suffix = path.suffix.lower()
    chunks: List[str] = []

    if suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj, dict):
                    for col in text_columns:
                        val = obj.get(col)
                        if isinstance(val, str) and val.strip():
                            chunks.append(val.strip())
                elif isinstance(obj, str) and obj.strip():
                    chunks.append(obj.strip())

    elif suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                for col in text_columns:
                    val = row.get(col)
                    if isinstance(val, str) and val.strip():
                        chunks.append(val.strip())

    else:
        # Plain text or other line/paragraph-based formats
        raw = path.read_text(encoding="utf-8").strip()
        if raw:
            chunks.append(raw)

    return " ".join(chunks) if chunks else fallback_text


def split_sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def tokenize_words(text: str) -> List[str]:
    cleaned = "".join(ch.lower() if (ch.isalnum() or ch.isspace()) else " " for ch in text)
    return [tok for tok in cleaned.split() if tok]


def extract_trigram_words(words: Sequence[str]) -> List[TrigramWord]:
    if not words:
        return []
    if len(words) < 3:
        return [(words[i],) for i in range(len(words))]
    return [(words[i], words[i + 1], words[i + 2]) for i in range(len(words) - 2)]


def build_sentence_xy_features(
    sentence: str,
    idx_eps: float = 1.0,
    freq_scale: float = 0.6,
    max_exp_arg: float = 6.0,
) -> List[Dict[str, object]]:
    words = tokenize_words(sentence)
    tris = extract_trigram_words(words)
    if not tris:
        return []

    freq_map: Dict[TrigramWord, int] = {}
    first_pos_map: Dict[TrigramWord, int] = {}
    for pos, item in enumerate(tris):
        freq_map[item] = freq_map.get(item, 0) + 1
        if item not in first_pos_map:
            first_pos_map[item] = pos

    unique_sorted = sorted(
        freq_map.keys(),
        key=lambda it: (-freq_map[it], first_pos_map[it], it),
    )

    sorted_x = sorted(math.log(i + idx_eps) for i in range(len(unique_sorted)))

    rows: List[Dict[str, object]] = []
    for rank_idx, item in enumerate(unique_sorted):
        freq = freq_map[item]
        x_val = sorted_x[rank_idx]
        exp_arg = max(-max_exp_arg, min(max_exp_arg, freq_scale * freq))
        y_val = math.exp(exp_arg)

        rows.append(
            {
                "item": item,
                "rank_idx": rank_idx,
                "freq": freq,
                "x_log_idx": x_val,
                "y_exp_freq": y_val,
            }
        )

    return rows


def summarize_xy(rows: List[Dict[str, object]]) -> Tuple[float, float, List[Tuple[float, float]]]:
    if not rows:
        return 0.0, 1.0, []
    coords = [(float(r["x_log_idx"]), float(r["y_exp_freq"])) for r in rows]
    mean_x = sum(c[0] for c in coords) / len(coords)
    mean_y = sum(c[1] for c in coords) / len(coords)
    return mean_x, mean_y, coords


def is_instruction_sentence(sentence: str) -> bool:
    s = sentence.strip().lower()
    if s.endswith("?"):
        return True
    starters = (
        "compare ",
        "explain ",
        "describe ",
        "list ",
        "write ",
        "show ",
        "how ",
        "what ",
        "why ",
        "when ",
        "which ",
    )
    return s.startswith(starters)


def pattern_match_sentence_response(
    inst_sentence: str,
    inst_rows: List[Dict[str, object]],
    response_sentences: Sequence[str],
    response_row_sets: Sequence[List[Dict[str, object]]],
) -> Tuple[str, float]:
    inst_words = set(tokenize_words(inst_sentence))
    inst_tris = {r["item"] for r in inst_rows}
    inst_mx, inst_my, inst_coords = summarize_xy(inst_rows)

    best_resp = response_sentences[0] if response_sentences else ""
    best_score = float("-inf")

    for resp_sent, resp_rows in zip(response_sentences, response_row_sets):
        resp_words = set(tokenize_words(resp_sent))
        resp_tris = {r["item"] for r in resp_rows}
        resp_mx, resp_my, resp_coords = summarize_xy(resp_rows)

        tri_overlap = len(inst_tris & resp_tris)
        word_overlap = len(inst_words & resp_words)

        mean_xy_dist = math.hypot(inst_mx - resp_mx, inst_my - resp_my)
        pair_len = min(len(inst_coords), len(resp_coords))
        if pair_len > 0:
            grid_dist = sum(
                math.hypot(inst_coords[k][0] - resp_coords[k][0], inst_coords[k][1] - resp_coords[k][1])
                for k in range(pair_len)
            ) / pair_len
        else:
            grid_dist = mean_xy_dist

        score = (3.0 * tri_overlap) + (1.0 * word_overlap) - (0.3 * mean_xy_dist) - (0.2 * grid_dist)
        if score > best_score:
            best_score = score
            best_resp = resp_sent

    return best_resp, best_score


def run_dataset_pipeline(source: Optional[Union[str, Path]] = None) -> None:
    dataset_text = load_mixed_dataset(source=source)
    sentences = split_sentences(dataset_text)

    records: List[Dict[str, object]] = []
    for idx, sent in enumerate(sentences):
        rows = build_sentence_xy_features(sent)
        mx, my, _ = summarize_xy(rows)
        role = "instruction" if is_instruction_sentence(sent) else "response"
        records.append(
            {
                "idx": idx,
                "role": role,
                "text": sent,
                "rows": rows,
                "mean_x": mx,
                "mean_y": my,
            }
        )

    print(f"Loaded {len(records)} sentences from source={source!r}")
    for rec in records:
        print(
            f"[{rec['idx']:02d}] ({rec['role']:11s}) "
            f"mean_X={rec['mean_x']:.4f} | mean_Y={rec['mean_y']:.4f} | {rec['text']}"
        )

    resp_recs = [r for r in records if r["role"] == "response"]
    resp_texts = [str(r["text"]) for r in resp_recs]
    resp_row_sets = [list(r["rows"]) for r in resp_recs]  # type: ignore[arg-type]

    print("\n=== Responses Matched to Instructions ===")
    for rec in records:
        if rec["role"] == "instruction":
            matched, score = pattern_match_sentence_response(
                str(rec["text"]),
                list(rec["rows"]),  # type: ignore[arg-type]
                resp_texts,
                resp_row_sets,
            )
            print(f"\nInstruction [{rec['idx']:02d}]: {rec['text']}")
            print(f"  -> Response (score={score:.3f}): {matched}")


if __name__ == "__main__":
    # Pass a file path like "dataset.txt", "dataset.jsonl", or "dataset.csv"
    run_dataset_pipeline(source="xaa")

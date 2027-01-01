# SynthReason BPE — novel input prediction with explicit reinforcement

Updated Python modules for SynthReason. Keep your original dictionaries,
knowledgebase files and real datasets; the supplied Python files did not contain
those files. The novel-output policy applies to the main `neural-type` and
`neural-predict` modes.

## Start on Windows / Python 3.12

Extract this ZIP into your project folder, then run:

```bat
python -m pip install -r requirements.txt
python synthreason.py discover xaa
python synthreason.py neural-type (or Start_BPE_Editor.bat)
```

Or double-click `Start_BPE_Editor.bat`.

1. Click **Learn dataset** and choose an ordered JSONL or TXT dataset.
2. Submit your actual previous input.
3. Novel complete-input suggestions appear in one ranked line, visually wrapped in a vertically scrollable panel. The previous input and draft have their own vertical scrollbars.
4. Click a suggestion, then **Approve & use (+1)** to reward its BPE trigrams
   and copy it to the draft, or **Reject & retry (-1)** to penalize those
   trigrams, exclude that suggestion for this context, and search again.
5. Submit only your actual next input to train the contextual classifier.
   Grading a suggestion does not add it to your training transitions.

The included `demo_inputs.jsonl` is synthetic practice data with several
distinct target messages for the same context. It is not your real dataset.

## Terminal

```bat
python synthreason.py neural-predict "explain copper oxide crossbar" --dataset demo_inputs.jsonl --dataset-epochs 8
```

The terminal prints a single line of ranked novel inputs. The search progress
goes to stderr. To limit the displayed suggestions or get structured output:

```bat
python synthreason.py neural-predict "explain copper oxide crossbar" --top 5 --json
```

Give feedback by copying the exact generated text (without its rank/score):

```bat
python synthreason.py neural-predict "explain copper oxide crossbar" --reject "PUT THE REJECTED PREDICTION HERE"
python synthreason.py neural-predict "explain copper oxide crossbar" --approve "PUT THE APPROVED PREDICTION HERE"
```

The feedback is persisted in `personal_inputs_bpe.npz` with the existing BPE
merges, weights and observed-transition counts.

## Curved search and reinforcement

Every search begins with 64 attempts. A failed novelty stage or human rejection
raises the stage according to:

`attempts(stage) = min(4096, 64 + 16 * stage^2)`

Stage budgets: 64, 80, 128, 208, 320, 464, 640, 848, 1088, ….
The default total search ceiling is 4,096 attempts per call. Change it with
`--max-attempts N` (1 to 4096). Successful originality checks stop automatic
escalation; you then decide whether the suggestions meet your standards.
Rejection increases the next search's starting stage; approval resets it.

This is online contextual-bandit reinforcement: approval and rejection
produce +1/-1 rewards on the generated BPE trigrams. Smoothed context-local
and global rewards bias subsequent trigram transition probabilities. No
synthetic guess is silently fed back as an observed user input. The rejected
message is excluded from later predictions for that context.

By default `--top 0` displays all accepted candidates from the successful
search stage (up to 24). A finite search can find no acceptable output,
especially when only one distinct target or little varied evidence exists.

## Output originality

The original exact/positional BPE trigram contextual ranking is used
internally. It conditions a weighted BPE trigram generator; it no longer
returns the full training targets as public predictions.

Generation requires evidence from multiple distinct ranked target texts and
a path not wholly supported by any one of them. The lexical adjacency graph
constrains spelling; observed lexical triples provide a soft fluency penalty.
The guard rejects exact normalized matches, matching four-word outputs,
any copied five-word span, and highly similar messages (normalized word
sequence or word-set similarity >= .75) against observed predecessors and
targets. It also excludes the current input and rejected candidates.
The public result contains only synthesized suggestions and scores, not
matched source text, source labels or per-source explanations.

These are heuristic originality and anti-memorization checks, not proof of
untraceability, differential privacy, or semantic originality. The checkpoint
still stores the original observed texts internally. It should be kept private
if the data is sensitive. Novel candidates can still be awkward or incorrect;
use explicit feedback to guide the system.

## BPE and training compatibility

- The shared tokenizer has all 256 UTF-8 bytes, three special symbols, and
  frequency-ranked adjacent pair merges; 2,048 vocabulary entries by default.
- The first explicit dataset trains BPE on predecessor text. Subsequent
  datasets retain its stable token IDs.
- The original ordered/positional trigram ranker is retained, with original
  retrieval threshold (.15) and source-weight formulas (70% personal / 20%
  dataset / 10% neural for mixed evidence, or 85% evidence / 15% neural).
- Ranking conditions the synthesis using up to 256 ranked distinct responses.
  The confidence scores are relative probabilities among displayed
  candidates, not calibrated predictions of real user intention.
- Old BPE v3 checkpoints work directly and start with empty reinforcement
  history. Older BPE v2 checkpoints rebuild the internal neural classifier
  from saved observations. Use `--upgrade-model` to persist that upgrade.
  Pre-BPE word-level model files require retraining.
- Increase output classes via `--max-outputs 100000` or BPE vocabulary
  via `--bpe-vocab 16384` (for a newly trained tokenizer).
- NumPy CPU model, with no external language model.

The separate `neural-word-type`, `neural-train`, `neural-generate`, and
`live` modes remain available. They are legacy workflows and do not enforce
the novel-output policy or the feedback loop in the main input predictor.

## Tests

```bat
python -m unittest discover -v
```

Tests verify BPE frequency merges, Unicode round trip, original internal
trigram ranking, copy rejection, no source fields in public output,
abstention with insufficient evidence, curved search, rejection exclusions,
reinforcement reward signs, checkpoint persistence and the original
reasoning modules. The dictionary-based CLI integration test requires the
original dictionary TXT files.

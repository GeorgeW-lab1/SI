Extract all files into one folder. Run from that folder.

python synthreason.py learn your_document.txt -k knowledgebase.txt
python synthreason.py live human -k knowledgebase.txt --delay 0

Use a context present in your document. Category lists are derived from the TextBlob English POS lexicon and manually curated semantic seed lists. POS labels are approximate; categories overlap intentionally. No training document or knowledgebase was supplied.

verbs.txt: 11467 entries
adj.txt: 16041 entries
adjpeople.txt: 37 entries
adv.txt: 2016 entries
advtime.txt: 33 entries
prep.txt: 136 entries
qualities.txt: 33 entries
names.txt: 26190 entries
objects.txt: 26430 entries
actions.txt: 11467 entries
descriptions.txt: 16041 entries
bridges.txt: 60 entries
places.txt: 57 entries
time.txt: 50 entries
reason.txt: 34 entries
emotion.txt: 44 entries
Numbers.txt: 10044 entries
concept.txt: 60 entries
Command.txt: 77 entries

## Contextual word reasoning

The original exact dictionary matching remains in place for known words.
Unfamiliar words are assessed with:
- morphological endings and digit patterns;
- nearby sentence grammar (e.g. a modal verb or an adjective slot);
- explicit category statements (e.g. "the city called Zorvella");
- directional context patterns learned from dictionary-labelled words in the input.

Spatial comparisons now take priority; in sparse contexts the original
rule evidence is summed with repeated evidence deduplicated. By default a
leading category must score at least 5 points and beat its closest competitor
in the same category family by at least 1.5 points. These scores are heuristics, not
calibrated probabilities. Grammatical and semantic categories are separate;
a word may receive both. Verb/action and adjective/description labels are
paired as in the original dictionaries.

### Inspect classifications without editing the dictionaries

    python synthreason.py classify "We can quartzify the surface. The city called Zorvella is beautiful. She moved glimmerly."

Add --update-dicts to save accepted classifications, or
--reason-log reasoning.json to save the JSON evidence report.

### Learn and expand dictionaries

    python synthreason.py learn humanity.txt -k knowledgebase.txt

Now learn automatically appends accepted unfamiliar words to the matching
category TXT files, without deleting existing entries or duplicating words.
It also writes knowledgebase.txt.reasoning.json with evidence, candidates,
scores, contexts, decisions and unresolved words. Unknown words remain in
the KB with the descriptor unknown; they are not written to category files.
Use --no-update-dicts for a dry run, or --threshold 7 for stricter inference.

### Live generation

    python synthreason.py live human -k knowledgebase.txt --delay 0

Each newly selected word appears in the newword list and its inferred or
existing category list (or unknown). Previously unfamiliar KB words are
assessed using original KB evidence. Live output writes word_reasoning.json.
Generated text does not supply new classification evidence or modify the
dictionary files; learn from observed text to expand them.

### Run the tests

    python -m unittest -v test_word_reasoning

No external Python packages or internet connection required. This is an
English lexical heuristic, not a semantic language model; rare terms,
polysemous words and sparse contexts can still be misclassified. Review the
JSON evidence before relying on automatic assignments. Dictionaries supplied
in this ZIP remain the original seeded dictionaries; test mutations are
performed only in temporary copies.

## Spatial set-theoretic discovery and property deduction

Use the discover command for a domain-specific dataset:

    python synthreason.py discover domain.txt --reference known_use_cases.txt -o domain_dataset

Multiple target documents and multiple --reference options are supported.
An explicit reference corpus supplies all comparison cases and learned
patterns. Otherwise dictionary-labelled words in the input supply references.
Discovery is local/offline; it does not retrieve or fabricate outside text.

To investigate specific words, including existing dictionary words, use
--word repeatedly. Selected words are held out of the entire seed lexicon
during the run, preventing their prior label from validating itself.

    python synthreason.py discover example_input.txt --reference example_reference.txt --word quartzify --word xqz -o example_dataset

The example files are synthetic test fixtures, not an external corpus.

### Spatial structure

Each observed occurrence is a target-centred coordinate system:
the masked target is x=0 and neighbouring tokens occupy signed positions
x=-4 ... -1 and +1 ... +4. A feature-channel incidence matrix records
dictionary categories and functional roles at each position. Coordinates
express token sequence, not physical space or a learned semantic embedding.
An ordered graph connects observed neighbouring positions; pairwise signed
displacement relations encode the geometry.

Actual reference occurrences are aligned by dynamic programming. The
alignment is one-to-one, non-crossing and cannot cross the target. Identical
tokens match, as do different tokens with overlapping category/functional
roles. Distorted distances and missing nodes reduce similarity.

For matched nodes (a,b), let their positions be x_a and x_b. Let q be 1 for
identical tokens, or 0.70 + 0.20 times role-set Jaccard for compatible roles.
Unrelated nodes do not match. A node weight is 1/sqrt(abs(x)).

    alignment weight = min(weight_a, weight_b) * q / (1 + 0.45*abs(x_a-x_b))
    C = best ordered alignment weight / max(total node weight of either structure)
    R = mean(1/(1+abs(relative displacement difference))) over aligned node pairs, including anchor
    spatial similarity = C * (0.75 + 0.25*R)

Ordered geometry therefore distinguishes the same words in different
positions, but can match analogous structures with different vocabulary.

### Property deduction

The engine retrieves observed reference use cases by lexical and structural
cues; comparisons must have at least two aligned nodes and spatial similarity
>= 0.45. Candidate retrieval is bounded (roughly 800 candidates, top 12
distinct reference words), and is approximate, not exhaustive.

Reference labels are first disambiguated with local rules. Strong contextual
rules may revise noisy original dictionary labels; both the original labels
and the contextual reasoning are retained. These labels are weak supervision,
not independently verified ground truth.

For each candidate category, form a set of distinct supporting reference
words, subtract its competing categories' support sets within the same
family, and discount ambiguous references' votes. The spatial score is
min(8, 4 * summed ambiguity-discounted spatial similarities) when exclusive
support exists. Strict discovery accepts a category only when the leading
spatial score >= 5, beats its closest rival by >= 1.5, and has >= 2 exclusive
supporting reference words. It does not require target spelling, suffix,
or a hand-written target rule. --min-support and --threshold adjust these
conditions (thresholds above 8 reject all strict spatial classifications).

For accepted spatial categories, each supporting actual use case transfers
aligned relational properties into the target coordinate system. These
include preserved offsets, shared role/token channels and retained edge
distances. Their intersection denotes properties shared by every supporting
witness; union and difference identify other observed properties. The
result is a deduction of linguistic relational properties, not proof of a
word's real-world physical or ontological properties.

Feature-set Jaccard comparisons (intersection, union, directional difference)
remain in the audit report, but strict discovery ranks by spatial alignment,
not simple feature-set similarity. Hand rules are retained for reference
labelling, auditing, and optional fallback. --allow-rule-only explicitly
enables rule fallback; existing learn/classify commands use spatial-first
reasoning with compatible rule fallback in sparse contexts.

### Dataset output

    domain_dataset/
      dataset.jsonl       accepted use cases, one row per distinct token context
      review.jsonl        rejected or unresolved use cases
      word_sets.json      per-word category and spatial-property set operations
      manifest.json       counts, thresholds, sources and dictionary changes
      categories/         all 19 category TXT files for this specific dataset

Every JSONL occurrence includes its original source sentence, token position,
spatial structure with incidence matrix, matched reference structures and
alignments, displacement errors, geometric scores, shared/different feature
sets, supporting/competing examples and deduced property intersections.
Exact duplicate token-context rows are deduplicated.

The category union identifies all accepted contextual senses of a word.
The intersection identifies labels supported in every observed use case;
the difference indicates context-specific or unconfirmed labels. Only
intersection labels enter the dataset-level TXT dictionaries. Spatial
properties are likewise intersected across use cases, preserving only
consistently supported relational properties. Ambiguous words may have
useful labelled contextual rows without entering a global dictionary.

By default discover never modifies the original dictionaries; use
--update-dicts to append stable intersection categories. For evaluation,
use a reference corpus separate from the input and review weak labels before
downstream training. Spatial scores are heuristics, not calibrated probabilities.

Run all tests:

    python -m unittest -v test_word_reasoning test_set_discovery test_spatial_reasoning

## Neural generation from the review dataset

The spatial discovery pipeline can still be used without extra dependencies.
For the new neural trainer only, install NumPy:

    python -m pip install -r requirements-neural.txt

Train on the unresolved use-case sentences produced by discovery:

    python synthreason.py neural-train spatial_dataset/review.jsonl --model review_trigram.npz --epochs 30 --prompt "the spatial structure"

Or use the standalone command:

    python review_neural.py train spatial_dataset/review.jsonl --model review_trigram.npz --epochs 30

Only the string in each JSONL row's sentence field is used. Other fields
(e.g. category, source, spatial score, evidence) are not input features or
supervised targets. Identical tokenised sentences are deduplicated by default
because multiple rejected words may share one sentence. --keep-duplicates
retains that repetition. Tokenisation case-folds words, preserves punctuation
as tokens, and handles Unicode word characters.

### Neural feature construction

Every overlapping ordered three-token window becomes a vector of integer
word IDs and an exact triple ID learned from the review sentences. For example:

    [i(the), i(spatial), i(structure)] -> trigram ID 17 -> predict i(reveals)

(The actual numerical IDs depend on your training corpus.) Each window's
supervised target is the following token, not the word already in the window.
Sentence-start markers supply context for early tokens. An end-of-sentence
marker is a prediction target; windows never cross sentence boundaries.

The features are three position-specific word embeddings, concatenated with
an embedding for the exact trigram ID. These feed a tanh hidden layer and
a vocabulary-sized output layer with softmax cross-entropy. Mini-batch SGD
updates the actual embedding and dense-layer weights by backpropagation,
with gradient clipping. Random trigram-ID dropout trains the ordered word
embedding fallback for unseen triples (ID 0). No external neural model or
Markov lookup is used. This neural network is implemented with NumPy on CPU.

Controls: --epochs, --batch-size, --dim, --hidden, --lr, --max-vocab,
--max-trigrams, --trigram-dropout, --seed. Vocabulary and trigram counts
are bounded by these controls; rare/out-of-vocabulary words map to UNK.
The saved compressed NPZ includes weights, ordered word and trigram indexes,
and the training-loss history. Loading uses allow_pickle=False.

### Generate

    python synthreason.py neural-generate "the spatial structure" --model review_trigram.npz --tokens 80 --temperature 0.8 --top-k 20

Or directly:

    python review_neural.py generate "the spatial structure" --model review_trigram.npz --temperature 0

Each sampled token shifts the next three-index input window. The function
stops on EOS or the new-token limit. Temperature 0 selects the greedy
highest-scoring token; top-k 0 allows the full vocabulary.

### Demonstration and tests

The included example_review.jsonl is a synthetic fixture, NOT your actual
review data. example_review_trigram.npz is trained only on that fixture:

    python synthreason.py neural-generate "the spatial structure" --model example_review_trigram.npz --temperature 0 --tokens 8

The observed demo output was "the spatial structure reveals the property".
The demo is tiny and shows memorisation of its observed sentence patterns;
it is not a validation of generalisation or useful language quality. The
trainer reports running training loss and training perplexity, not held-out
validation metrics. Your own model must be trained on your review.jsonl.

Run all tests (NumPy required for neural tests):

    python -m unittest -v test_word_reasoning test_set_discovery test_spatial_reasoning test_review_neural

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

Each sampled token shifts the next three-index input window. By default EOS
ends the current sentence, adds a display period if needed, resets the trigram
window to sentence-start context, and continues until the total new-token
budget is consumed. It does not terminate generation after the first sentence.
Temperature 0 selects the greedy highest-scoring token; top-k 0 allows the
full vocabulary. Use --sentences 5 to limit generation to at most five
completed sentences (subject to --tokens), or --single-sentence to restore
the previous single-sentence behaviour. The token budget counts model-emitted
tokens, not inserted display punctuation or EOS. Existing NPZ files work
unchanged; no retraining is required. A sentence reset does not carry
long-range semantic context across boundaries, so repetition is possible.

### Demonstration and tests

The included example_review.jsonl is a synthetic fixture, NOT your actual
review data. example_review_trigram.npz is trained only on that fixture:

    python synthreason.py neural-generate "the spatial structure" --model example_review_trigram.npz --temperature 0 --tokens 8 --single-sentence

The observed demo output was "the spatial structure reveals the property".
The demo is tiny and shows memorisation of its observed sentence patterns;
it is not a validation of generalisation or useful language quality. The
trainer reports running training loss and training perplexity, not held-out
validation metrics. Your own model must be trained on your review.jsonl.

Run all tests (NumPy required for neural tests):

    python -m unittest -v test_word_reasoning test_set_discovery test_spatial_reasoning test_review_neural

For multi-sentence output from the existing example model:

    python synthreason.py neural-generate "the spatial structure" --model example_review_trigram.npz --tokens 50 --sentences 5 --temperature 0.8

The demo generated five completed sentences; the small example corpus naturally
produces repeated or similar sentences. The actual output from your own
checkpoint will depend on its training corpus and decoding parameters.

## Personal predictive typing (rather than generating dataset text)

To predict what **you** will type next, open the local typing editor:

    python synthreason.py neural-word-type

This uses a separate personal model, personal_typing.npz. It starts with no
personal examples and does NOT train on review.jsonl automatically. Click
Learn dataset to select review.jsonl or another JSONL sentence dataset (or TXT)
and train on it explicitly. Enter text in the editor; click Learn & clear (Ctrl+Enter) to train on that confirmed
submission. On later drafts, suggestions are updated as you type. Press Tab
to accept the best suggestion or click a suggestion button. You can also
ignore suggestions and type your own continuation; only your explicitly
submitted text updates the weights and personal counts. The editor suggests
at the end of the draft to avoid replacing text beyond the cursor.

Each prediction uses the last three completed tokens, their exact trigram
index, and an unfinished-word prefix filter. A small neural network learns
your observed continuation targets through online backpropagation. New user
words and trigram IDs are appended without changing previous IDs. Exact
personal trigram support and shorter-context backoff are combined with the
neural scores. Suggestions are limited to words observed in your personal
submissions or explicitly imported datasets. Prediction never trains on unaccepted
suggestions or feeds predicted words back as if they were user input.

Optional: initialise the neural weights from a previous review checkpoint:

    python synthreason.py neural-word-type --base-model review_trigram.npz --model personal_typing.npz

The review checkpoint is not overwritten; the personal model still requires
explicit dataset training or personal examples before suggesting words. Omit --base-model on later launches
after the personal checkpoint exists.

### Terminal prediction (no GUI)

    python synthreason.py neural-word-predict "I will type " --learn "I will type tomorrow." --learn "I will type later."

    python synthreason.py neural-word-predict "I will type to"

    python synthreason.py neural-word-predict "I will type" --next-word

A trailing space means the final word is complete. If the last word is
unfinished, candidate suggestions must start with that prefix. --next-word
treats the final token as complete without requiring a trailing space.

Scores are ranking weights, not calibrated forecasts. At cold start there is
no personal or imported dataset evidence, so suggestions will be empty. Predictions can only
estimate likely next words from previously confirmed text; the model cannot
know future typing.

The GUI uses Tkinter and needs a desktop display (available in typical
Windows Python installations). No global keylogger, clipboard monitoring,
network service, or automatic capture of other applications is used.
Personal checkpoints are saved locally on explicit submissions or completed dataset imports and encode
learned vocabulary and contextual counts, which may contain sensitive
patterns. Do not submit secrets or passwords. Delete personal_typing.npz
to reset the personal model. The original neural-train/neural-generate
commands remain available for review-corpus text generation.

Run all tests:

    python -m unittest -v test_typing_predictor test_review_neural test_word_reasoning test_set_discovery test_spatial_reasoning

### Train a dataset using the editor

    python synthreason.py neural-word-type

1. Select the number of **Epochs** (default 4).
2. Click **Learn dataset…** and select review.jsonl, dataset.jsonl, or a TXT document.
3. A background training job reports progress, epoch, number of examples and
   cross-entropy loss. Use Cancel training to abandon the import.
4. Start typing; dataset-backed suggestions appear from your actual typed context.
5. Use Learn & clear to learn your own confirmed text, as before.

JSONL imports read the sentence field only and skip duplicate tokenised
sentences within each import. TXT files are split into sentence contexts.
Training expands the existing word and trigram indexes, performs neural
backpropagation, and records separate dataset continuation counts. The
same personal checkpoint persists both sources. Personal evidence takes
priority when it matches the typed context at least as specifically as
dataset evidence; otherwise the more specific dataset context can lead.
Training a dataset again deliberately adds more training and evidence.
The file-picker button trains a private copy of the current model and
only replaces the active model and checkpoint on success. A failed/cancelled
import leaves the previous model unchanged. The editor is disabled during
training, while the progress and cancellation controls remain responsive.

Optionally preselect a dataset path and epochs for the editor's file picker:

    python synthreason.py neural-word-type --dataset spatial_dataset/review.jsonl --dataset-epochs 20

Or train and predict from a terminal without opening the editor:

    python synthreason.py neural-word-predict "the spatial structure " --dataset spatial_dataset/review.jsonl --dataset-epochs 20

Only the terminal neural-word-predict command imports the specified dataset
immediately; neural-word-type requires clicking Learn dataset and choosing the file.

## Whole-input prediction — current default

The new neural-type and neural-predict commands predict the **next complete
user input from the previous submitted input**, not future tokens from a
partially typed sentence. They do not run an autoregressive generation loop.

    python synthreason.py neural-type

1. Click Learn dataset to select review.jsonl or another ordered input dataset.
2. Type a complete input and click Submit actual input (Ctrl+Enter).
3. The top candidate next complete inputs are displayed separately, before
   you begin the next draft.
4. Type your actual next input, or select Use selected prediction to copy a
   candidate into the draft. It is not learned until you explicitly submit.
5. Submit again to learn the observed previous-input -> actual-input pair.
6. New session clears the previous-input context without deleting training.

The dataset button has epoch controls, background progress and cancellation.
The model saves locally to personal_inputs.npz. The previous word-level
personal_typing.npz and review_trigram.npz checkpoints have different output
dimensions and cannot initialise this whole-input classifier: import the
dataset again. Legacy word prediction remains available as neural-word-type
and neural-word-predict.

### Training data

Recommended JSONL format records the actual ordered input pairs:

    {"previous_input":"explain spatial reasoning","next_input":"Show me the full mathematical model."}
    {"previous_input":"train a neural network","next_input":"Generate a complete dataset."}

Alternatively, ordered JSONL rows containing input or sentence fields, or a
TXT with one complete input per line, create transitions between consecutively
observed rows within each source/session. Repeated review rows for the same
sentence are collapsed, and source/session boundaries are not crossed.
Review sentence adjacency is only a proxy for user input transitions;
sentence-index gaps are counted in the report, not manufactured as missing
messages. Explicit prior/next user input pairs are better training evidence.

### Neural architecture

The entire previously submitted input is tokenized and bounded with START
and END markers. All ordered word trigrams and their relative positional
bins are hashed into 8192 stable feature-index buckets. Hash collisions are
possible. Trainable trigram embeddings are mean pooled, passed through a tanh
hidden representation with width 48 and a softmax over complete input IDs.
Mini-batch cross-entropy backpropagation learns input-to-input transitions;
no part of the target input enters the features.

At inference, exact previously observed input contexts take precedence.
If no exact context matches, similar whole-input contexts are retrieved by
exact trigram-set Jaccard similarity (minimum 0.15, up to 24 matches; bounded
retrieval is approximate). Only output IDs observed after those matched
contexts are eligible. Separate personal and dataset transition support is
combined with the neural output ranking; personal support takes priority
when available. Scores are ranking weights, not probabilities of a user's
future behaviour. The system abstains when no comparable context exists.

Outputs are complete messages previously observed in training, not newly
invented text. The model cannot know what someone will type with certainty,
or predict an exact novel full message absent from the candidate set.
Default output class capacity is 10000; set --max-outputs to increase it.
Memory and compute grow with the number of distinct full inputs.

### Terminal usage

    python synthreason.py neural-predict "explain spatial reasoning" --dataset example_input_pairs.jsonl --dataset-epochs 20

The example dataset is synthetic, for testing only. Or learn from your own
chronologically submitted inputs:

    python synthreason.py neural-predict --learn "explain spatial reasoning" --learn "Show me the full code."

    python synthreason.py neural-predict "explain spatial reasoning"

The above prediction does not learn or change the previous submitted input.
To submit a further actual input, use --learn. To clear a new session's
context, use --reset-context. The initial submission alone cannot form a
personal transition. No global keyboard monitoring is used; the model stores
complete observed messages locally, so do not train on secrets or passwords.

Run all tests:

    python -m unittest -v test_input_predictor test_typing_predictor test_review_neural test_word_reasoning test_set_discovery test_spatial_reasoning

### Dataset insights in whole-input prediction

The current whole-input model additionally learns dataset-specific insights,
rather than relying on exact trigram transitions alone. Use the same
Learn dataset button and select your review.jsonl, dataset.jsonl or ordered
input-pair file.

The feature vector contains original whole-input trigram and positional IDs
plus additional hashed channels for observed content concepts, repeated
context associations, spatial category positions, relative role offsets,
accepted deduced properties and structural analog witnesses. These features
are used in neural training and prediction.

Associations are counted across distinct observed predecessor inputs within
four-token neighbourhoods and require at least two distinct contexts.
Review annotations supply observed spatial structure; accepted
spatial-deduction properties and their witness words are imported only from
inferred rows. Witness words represent structural analogies, not established
synonyms. Unresolved review candidate categories remain labelled hypotheses
and do not become accepted property features. Target-only messages are
excluded from the insight feature corpus.

For a different previous input, the retrieval layer combines concept-set
Jaccard overlap, expanded association overlap, category/relative-position
geometry, corroborated deduced properties and structural witness matches.
The insight score is capped at one:

    I = min(1, .50*concept + .25*association + .15*geometry
                 + .10*property_support + .10*structural_witness_match)

A match requires a shared concept, association bridge or structural witness
plus minimum insight score 0.10, or an original trigram match >= 0.15.
The resulting context score blends the stronger and weaker of the trigram
and insight similarities. Exact input transitions still take priority, as
does personal feedback among matched transitions. Candidate output remains
one complete observed next input, not a generated sequence of future tokens.

The editor displays the dataset insights for its selected predicted input.
Terminal JSON exposes matched context scores, shared concepts, association
bridges, shared spatial relations, supported deduced properties,
structural analog matches and separate review hypotheses. These are
heuristic, corpus-dependent findings, not proof of facts or intentions.

Existing whole-input personal_inputs.npz checkpoints are readable; their
prior-context concept associations can be reconstructed, but imported
structured insight annotations are only available after re-importing the
original dataset. Re-import trains the new insight feature channels and
adds further transition evidence; to avoid increasing prior counts, train
a separate new model with --model insights_inputs.npz.

Test all:

    python -m unittest -v test_input_insights test_input_predictor test_typing_predictor test_review_neural test_word_reasoning test_set_discovery test_spatial_reasoning

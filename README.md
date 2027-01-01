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

## Spatial set-theoretic discovery and property deduction

Use the discover command for a domain-specific dataset:

    python synthreason.py discover xaa 

Multiple target documents and multiple --reference options are supported.
An explicit reference corpus supplies all comparison cases and learned
patterns. Otherwise dictionary-labelled words in the input supply references.
Discovery is local/offline; it does not retrieve or fabricate outside text.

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

Test all:

    python -m unittest -v test_input_insights test_input_predictor test_typing_predictor test_review_neural test_word_reasoning test_set_discovery test_spatial_reasoning

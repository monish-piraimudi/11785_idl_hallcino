# Dual encoder: J-Space + frozen ModernBERT

Use all fitted blocks and concatenate their J-Space features with frozen ModernBERT question/answer-prefix embeddings.

Run `jupyter lab train.ipynb` from this directory. Inspect and update `config.yaml` first. Only `correct` and `hallucinated` judge labels are used; token labels repeat the example label as weak supervision. See the experiment root README for the shared methodology, caveats, references, and output schema.

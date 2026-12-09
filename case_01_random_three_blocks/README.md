# Random 3 fitted blocks

On each optimizer batch, draw three distinct fitted layers with a seeded RNG; layer groups remain separate.

Run `jupyter lab train.ipynb` from this directory. Inspect and update `config.yaml` first. Only `correct` and `hallucinated` judge labels are used; token labels repeat the example label as weak supervision. See the experiment root README for the shared methodology, caveats, references, and output schema.

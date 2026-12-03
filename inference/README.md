# Inference

`load_pointer.py` loads a base model and a pointing adapter. The coordinate-token decoding rule lives in `src/two_token_pointing/decoding.py`; `serve.sh` uses it when serving a trained model. Trained adapters are not part of this release.

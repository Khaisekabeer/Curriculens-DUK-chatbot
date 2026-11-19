"""DUK AI Tutor — a hybrid-RAG tutor over Digital University Kerala syllabi."""

import os

# `transformers` imports TensorFlow too if it is installed, costing hundreds of
# MB of RAM for nothing — we only use PyTorch. Must be set before the import.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

__version__ = "2.0.0"

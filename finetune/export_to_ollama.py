"""
Step 3: package the LoRA adapter as an Ollama model.

Ollama can apply a safetensors LoRA adapter on top of a base model it already
has, via a Modelfile:

    FROM llama3.2:1b          ← the SAME base the adapter was trained on
    ADAPTER .                 ← folder with adapter_model.safetensors

IMPORTANT: the adapter only makes sense on the exact base it was trained on.
Train on Llama-3.2-1B-Instruct → FROM llama3.2:1b. Train on 3B → llama3.2:3b.

Usage
    python -m finetune.export_to_ollama --adapter models/duk-llama-lora --base llama3.2:1b
    set DUK_LLM_MODEL=duk-tutor
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

MODELFILE = """\
FROM {base}
ADAPTER .
PARAMETER temperature 0.3
PARAMETER num_ctx 4096
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="models/duk-llama-lora")
    ap.add_argument("--base", default="llama3.2:1b", help="Ollama tag of the base model")
    ap.add_argument("--name", default="duk-tutor", help="name of the new Ollama model")
    args = ap.parse_args()

    adapter = Path(args.adapter)
    if not (adapter / "adapter_model.safetensors").exists():
        raise SystemExit(f"No adapter_model.safetensors in {adapter}. Train first.")

    (adapter / "Modelfile").write_text(MODELFILE.format(base=args.base), encoding="utf-8")
    print(f"Wrote {adapter / 'Modelfile'}")

    subprocess.run(["ollama", "pull", args.base], check=True)
    # ollama create resolves "ADAPTER ." relative to the Modelfile's folder
    subprocess.run(["ollama", "create", args.name, "-f", "Modelfile"], check=True, cwd=adapter)
    print(f"\n✓ Created Ollama model '{args.name}'. Use it with:  DUK_LLM_MODEL={args.name}")
    print(f"  Compare against the base with:  python -m evals.evaluate --generate")


if __name__ == "__main__":
    main()

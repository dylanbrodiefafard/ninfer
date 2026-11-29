"""Write the DeepSeek-V4.1-Flash frontend vocabulary resource from the GGUF tokenizer metadata.

The resource is the artifact's `frontend/vocabulary.json` that the C++ tokenizer binds: the GGUF
`tokenizer.ggml.*` values verbatim, as one JSON object

    {"model": "gpt2", "pre": "joyai-llm", "bos_token_id": 0, "eos_token_id": 1,
     "tokens": [...], "token_types": [...], "merges": ["left right", ...]}

with normal tokens and merges in the GPT-2 byte-level spelling and control and user-defined
tokens as their literal UTF-8 text. The converter writes the same resource into the artifact; this
tool writes it standalone for the frontend tests and the HF corpus comparison, which read it
through `NINFER_DEEPSEEK_FRONTEND_DIR`:

    python3 -m tools.reference.deepseek_v4_1_flash.export_vocabulary \
        --gguf-dir GGUF_DIR --out DIR
"""

import argparse
import json
from pathlib import Path

from .gguf_read import GGUFModel, coder_shards


def vocabulary_resource(metadata: dict) -> dict:
    """The resource object of the tokenizer metadata of one GGUF model."""
    if metadata["tokenizer.ggml.model"] != "gpt2" or metadata["tokenizer.ggml.pre"] != "joyai-llm":
        raise ValueError("not the DeepSeek-V4.1 byte-level BPE tokenizer")
    return {
        "model": metadata["tokenizer.ggml.model"],
        "pre": metadata["tokenizer.ggml.pre"],
        "bos_token_id": int(metadata["tokenizer.ggml.bos_token_id"]),
        "eos_token_id": int(metadata["tokenizer.ggml.eos_token_id"]),
        "tokens": list(metadata["tokenizer.ggml.tokens"]),
        "token_types": [int(t) for t in metadata["tokenizer.ggml.token_type"]],
        "merges": list(metadata["tokenizer.ggml.merges"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gguf-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    resource = vocabulary_resource(GGUFModel(coder_shards(args.gguf_dir)).metadata)
    args.out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(resource, ensure_ascii=False, separators=(",", ":"))
    (args.out / "vocabulary.json").write_text(text + "\n", encoding="utf-8")
    print(f"{len(resource['tokens'])} tokens, {len(resource['merges'])} merges")


if __name__ == "__main__":
    main()

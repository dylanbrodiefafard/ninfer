"""Encodes one user message as a Mistral 5 Nano chat prompt (Tekken v15, mistral_common) and
writes its token IDs as native int32, the prompt format of llama_greedy and acceptance.py."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from mistral_common.protocol.instruct.messages import UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="directory holding tekken.json"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("message")
    args = parser.parse_args()
    tokenizer = MistralTokenizer.from_file(str(args.checkpoint / "tekken.json"))
    request = ChatCompletionRequest(messages=[UserMessage(content=args.message)])
    tokens = tokenizer.encode_chat_completion(request).tokens
    np.asarray(tokens, dtype=np.int32).tofile(args.out)
    print(f"{len(tokens)} tokens")


if __name__ == "__main__":
    main()

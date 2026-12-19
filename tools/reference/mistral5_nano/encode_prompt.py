"""Encodes Mistral 5 Nano model input with mistral_common (Tekken v15) and writes the token IDs as
native int32, the token-file format of llama_greedy, acceptance.py and format_study.py: either one
user message as a chat prompt, or a document as plain text after BOS."""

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
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--message", help="user message, encoded as a chat prompt")
    source.add_argument(
        "--document", type=Path, nargs="+", help="text files, concatenated as plain text"
    )
    parser.add_argument("--max-tokens", type=int, help="truncate the encoding to this many tokens")
    args = parser.parse_args()
    tokenizer = MistralTokenizer.from_file(str(args.checkpoint / "tekken.json"))
    if args.message is not None:
        request = ChatCompletionRequest(messages=[UserMessage(content=args.message)])
        tokens = tokenizer.encode_chat_completion(request).tokens
    else:
        text = "\n\n".join(path.read_text() for path in args.document)
        tokens = tokenizer.instruct_tokenizer.tokenizer.encode(text, bos=True, eos=False)
    if args.max_tokens is not None:
        tokens = tokens[: args.max_tokens]
    np.asarray(tokens, dtype=np.int32).tofile(args.out)
    print(f"{len(tokens)} tokens")


if __name__ == "__main__":
    main()

"""Write the expert list that two packs have in common, to encode it before either pack.

A record is common when both lists keep it with the same two codecs. Encode the common list first, then
each pack with --share. The common list is no pack: encode it with --pins none --allow-weak-protected.

usage: early_lists.py A.json B.json COMMON.json
"""

import json
import sys
from pathlib import Path


def main():
    lists = [json.loads(Path(path).read_text()) for path in sys.argv[1:3]]
    codecs = {
        record: pair
        for record, pair in lists[0]["codecs"].items()
        if lists[1]["codecs"].get(record) == pair
    }
    exact = sorted(set(lists[0]["mxfp4"]) & set(lists[1]["mxfp4"]))
    Path(sys.argv[3]).write_text(json.dumps({"mxfp4": exact, "codecs": codecs}))
    print(f"{len(codecs) + len(exact)} common records")


if __name__ == "__main__":
    main()

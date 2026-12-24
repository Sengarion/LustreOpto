#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Holtackers
# SPDX-License-Identifier: AGPL-3.0-only
"""Inspect a pickle file WITHOUT executing it (docs/RESEARCH_AND_PLAN.md §7.3).

It walks the opcode stream and never calls pickle.load. Large byte payloads are skipped with seek(), so multi-GB files stream
through in constant memory. It reports:
  - every global the pickle would import (module.name), with ones outside the allowlist flagged,
  - opcode counts, the protocol, the biggest binary payloads (the audio arrays), and the short strings (likely dict keys).

Verdict: "LOOKS SAFE" only when every import is on the allowlist and every STACK_GLOBAL could be resolved; otherwise "REVIEW".
This is a screen, not a proof. Load the data afterwards only with the restricted loader, never with pickle.load.

Usage (run from outside the data folder):  python3 -I tools/dataset/inspect_pickle.py data/raw/CL1B_analog_test.pickle
"""

import collections
import json
import pickletools
import struct
import sys

# What a NumPy array / plain-container pickle legitimately needs.
ALLOWED_GLOBALS = {
    "numpy.core.multiarray._reconstruct",
    "numpy._core.multiarray._reconstruct",
    "numpy.core.multiarray.scalar",
    "numpy._core.multiarray.scalar",
    "numpy.core.numeric._frombuffer",
    "numpy._core.numeric._frombuffer",
    "numpy.ndarray",
    "numpy.dtype",
    "collections.OrderedDict",
    "builtins.bytearray",
    "builtins.complex",
    "builtins.set",
    "builtins.frozenset",
    "builtins.slice",
    "_codecs.encode",  # NumPy uses this for byte payloads pickled at protocol 2
}

SMALL = 256  # strings/bytes up to this size are read; larger payloads are skipped
OPS = {op.code.encode("latin-1"): op for op in pickletools.opcodes}
STRING_OPS = {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "SHORT_BINSTRING", "BINSTRING", "STRING"}
PAYLOAD_OPS = {"BINBYTES", "SHORT_BINBYTES", "BINBYTES8", "BYTEARRAY8"}
LEN_FORMATS = {
    pickletools.TAKEN_FROM_ARGUMENT1: ("<B", 1),
    pickletools.TAKEN_FROM_ARGUMENT4: ("<i", 4),
    pickletools.TAKEN_FROM_ARGUMENT4U: ("<I", 4),
    pickletools.TAKEN_FROM_ARGUMENT8U: ("<Q", 8),
}


def walk(path):
    counts = collections.Counter()
    globals_seen = collections.Counter()
    unresolved = 0
    payloads = []  # (size, offset, opcode)
    short_strings = collections.Counter()
    memo = {}  # memo index -> string (only strings are tracked)
    last = []  # recent pushed values (strings or None), for STACK_GLOBAL
    protocol = None

    def push(value):
        last.append(value)
        del last[:-2]

    with open(path, "rb") as f:
        while True:
            offset = f.tell()
            code = f.read(1)
            if not code:
                break
            op = OPS.get(code)
            if op is None:
                raise ValueError(f"unknown opcode {code!r} at byte {offset}: not a pickle, or corrupt")
            counts[op.name] += 1
            arg = op.arg
            value = None

            if arg is None:
                pass
            elif op.name in ("GLOBAL", "INST"):
                module = f.readline().decode("utf-8", "replace").strip()
                name = f.readline().decode("utf-8", "replace").strip()
                globals_seen[f"{module}.{name}"] += 1
            elif arg.n == pickletools.UP_TO_NEWLINE:
                value = f.readline().decode("utf-8", "replace").rstrip("\n")
            elif arg.n >= 0:
                raw = f.read(arg.n)
                if op.name == "PROTO":
                    protocol = raw[0]
                elif op.name in ("BINPUT", "LONG_BINPUT", "BINGET", "LONG_BINGET"):
                    value = int.from_bytes(raw, "little")
            else:
                fmt, size = LEN_FORMATS[arg.n]
                (length,) = struct.unpack(fmt, f.read(size))
                if length > SMALL:
                    payloads.append((length, offset, op.name))
                    f.seek(length, 1)
                else:
                    raw = f.read(length)
                    if op.name in STRING_OPS:
                        value = raw.decode("utf-8", "replace")

            # Track strings for STACK_GLOBAL and the memo.
            if op.name in STRING_OPS:
                if isinstance(value, str) and len(value) <= 64 and value.isprintable():
                    short_strings[value] += 1
                push(value)
            elif op.name == "MEMOIZE":
                memo[len(memo)] = last[-1] if last else None
            elif op.name in ("PUT", "BINPUT", "LONG_BINPUT"):
                memo[int(value)] = last[-1] if last else None
            elif op.name in ("GET", "BINGET", "LONG_BINGET"):
                push(memo.get(int(value)))
            elif op.name == "STACK_GLOBAL":
                if len(last) == 2 and all(isinstance(s, str) for s in last):
                    globals_seen[f"{last[0]}.{last[1]}"] += 1
                else:
                    unresolved += 1
                push(None)
            elif op.name in PAYLOAD_OPS or op.name not in ("FRAME", "PROTO", "STOP"):
                push(None)

            if op.name == "STOP":
                # A file can hold several pickles back to back; keep going.
                memo.clear()
                last.clear()

    return protocol, counts, globals_seen, unresolved, payloads, short_strings


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    protocol, counts, globals_seen, unresolved, payloads, short_strings = walk(sys.argv[1])
    flagged = sorted(g for g in globals_seen if g not in ALLOWED_GLOBALS)
    payloads.sort(reverse=True)
    report = {
        "verdict": "LOOKS SAFE" if not flagged and unresolved == 0 else "REVIEW",
        "protocol": protocol,
        "globals": dict(globals_seen),
        "flagged_globals": flagged,
        "unresolved_stack_globals": unresolved,
        "pickles_in_file": counts["STOP"],
        "payload_count": len(payloads),
        "payload_bytes_total": sum(p[0] for p in payloads),
        "largest_payloads": [{"bytes": s, "offset": o, "opcode": n} for s, o, n in payloads[:10]],
        "short_strings": [s for s, _ in short_strings.most_common(200)],
        "opcode_counts": dict(counts.most_common()),
    }
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["verdict"] == "LOOKS SAFE" else 2)


if __name__ == "__main__":
    main()

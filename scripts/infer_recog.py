"""Independent single-character inference entry over a JSONL crop manifest."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import setup

setup()

from heraldpica_ocr.recog.dataset import InputContractError, load_records
from heraldpica_ocr.recog.inference import infer_records
from heraldpica_ocr.recog.model import CheckpointError, load_verified_checkpoint


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--verification", required=True, help="Manifest entry matching checkpoint SHA-256/size")
    parser.add_argument("--charset", help="Optional versioned Charset JSON; otherwise checkpoint order is 'unknown' identity")
    parser.add_argument("--input", required=True, help="JSONL items: id plus image[+box] or npy")
    parser.add_argument("--output", required=True, help="Prediction JSONL")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--reject-threshold", type=float, default=None)
    parser.add_argument("--margin", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "gpu", "auto"), default="cpu")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.batch_size < 1:
        print("--batch-size must be positive", file=sys.stderr)
        return 2
    try:
        records = load_records(args.input)
        recognizer = load_verified_checkpoint(
            args.checkpoint,
            args.verification,
            charset_path=args.charset,
            device=args.device,
        )
        outcomes, summary = infer_records(
            recognizer,
            records,
            top_k=args.top_k,
            reject_threshold=args.reject_threshold,
            margin=args.margin,
            batch_size=args.batch_size,
        )
    except (InputContractError, CheckpointError, ValueError) as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False), file=sys.stderr)
        return 3
    except ImportError as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False), file=sys.stderr)
        return 4
    except OSError as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False), file=sys.stderr)
        return 3

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for outcome in outcomes:
            handle.write(json.dumps(outcome, ensure_ascii=False, separators=(",", ":")) + "\n")
    metadata = {
        "interface": "ocr.rec.predictions",
        "interface_version": 1,
        "checkpoint": recognizer.receipt,
        "charset": recognizer.charset.identity(),
        "top_k": args.top_k,
        "reject_threshold": args.reject_threshold,
        "margin": args.margin,
        "summary": summary,
    }
    output.with_suffix(".meta.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        json.dumps(
            {
                **summary,
                "output": str(output),
                "meta": str(output.with_suffix(".meta.json")),
                "identity_status": recognizer.charset.identity_status,
            },
            ensure_ascii=False,
        )
    )
    return 0 if summary["errors"] == 0 else 6


if __name__ == "__main__":
    raise SystemExit(main())

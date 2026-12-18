"""Internal single-character evaluation entry with explicit denominator policy."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import setup

setup()

from heraldpica_ocr.recog.dataset import InputContractError, load_records
from heraldpica_ocr.recog.evaluation import DEFAULT_THRESHOLDS, evaluate_records
from heraldpica_ocr.recog.model import CheckpointError, load_verified_checkpoint


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--verification", required=True)
    parser.add_argument("--charset")
    parser.add_argument("--input", required=True, help="Labelled JSONL: id, label, image[+box] or npy")
    parser.add_argument("--output", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--thresholds", default=",".join(str(value) for value in DEFAULT_THRESHOLDS))
    parser.add_argument("--margin", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "gpu", "auto"), default="cpu")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        thresholds = [float(part) for part in args.thresholds.split(",") if part.strip()]
        records = load_records(args.input)
        recognizer = load_verified_checkpoint(
            args.checkpoint, args.verification, charset_path=args.charset, device=args.device
        )
        report = evaluate_records(
            recognizer,
            records,
            top_k=args.top_k,
            thresholds=thresholds,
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
    payload = {
        "interface": "ocr.rec.internal-evaluation",
        "interface_version": 1,
        "scope": "internal-training-validation; not a formal held-out-book claim",
        **report,
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(
        json.dumps(
            {
                key: payload[key]
                for key in (
                    "denominator",
                    "top1_accuracy",
                    "topk_recall",
                    "outside_charset_count",
                    "preparation_failed_count",
                )
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

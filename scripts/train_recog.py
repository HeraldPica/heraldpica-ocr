"""Local small-batch single-character training entry; no scheduler dependency."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _bootstrap import setup

setup()

from heraldpica_ocr.recog.dataset import InputContractError, load_records
from heraldpica_ocr.recog.train import train_model


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, help="Labelled JSONL")
    parser.add_argument("--val", required=True, help="Labelled JSONL")
    parser.add_argument("--charset", required=True, help="Versioned or legacy ordered charset JSON")
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", choices=("cpu", "gpu", "auto"), default="cpu")
    parser.add_argument("--max-steps", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        summary = train_model(
            load_records(args.train),
            load_records(args.val),
            charset_path=args.charset,
            output_dir=args.output,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            label_smoothing=args.label_smoothing,
            seed=args.seed,
            device=args.device,
            max_steps=args.max_steps,
        )
    except (InputContractError, ValueError) as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False), file=sys.stderr)
        return 3
    except ImportError as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False), file=sys.stderr)
        return 4
    except OSError as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False), file=sys.stderr)
        return 3
    print(
        json.dumps(
            {
                "run_id": summary["run_id"],
                "classes": summary["classes"],
                "epochs_completed": summary["epochs_completed"],
                "steps_done": summary["steps_done"],
                "best_val_top1": summary["best_val_top1"],
                "train_encoded": summary["train"]["encoded"],
                "val_denominator": summary["validation"]["denominator"],
                "output": args.output,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

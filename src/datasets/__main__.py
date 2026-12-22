"""Run from the repository root: python -m src.datasets --help."""

import argparse
import json

from .inspection import inspect_datasets
from .pipeline import prepare, validate_outputs


def main():
    parser = argparse.ArgumentParser(description="Inspect, prepare, or validate local research datasets")
    parser.add_argument("command", choices=["inspect", "prepare", "validate"])
    parser.add_argument("--storage-root", required=True, help="Local or mounted cloud research directory")
    parser.add_argument("--config", help="Experiment JSON configuration (required for inspect/prepare)")
    parser.add_argument("--output", required=True, help="Path relative to storage root; existing data is not overwritten")
    parser.add_argument("--sample-records", type=int, default=200, help="Inspection records per file")
    parser.add_argument("--xml-files-per-directory", type=int, default=3)
    args = parser.parse_args()
    if args.command != "validate" and not args.config:
        parser.error("--config is required for inspect/prepare")
    try:
        if args.command == "validate":
            result = validate_outputs(args.storage_root, args.output)
            print(json.dumps(result, indent=2))
            return 0 if result["valid"] else 1
        with open(args.config, encoding="utf-8-sig") as handle:
            config = json.load(handle)
        if args.command == "inspect":
            result = inspect_datasets(args.storage_root, config, args.output,
                                      args.sample_records, args.xml_files_per_directory)
            print(json.dumps({"datasets": [{k: d[k] for k in ("path", "files", "bytes", "formats")}
                                            for d in result["datasets"]], "missing": result["missing"]}, indent=2))
        else:
            result = prepare(args.storage_root, config, args.output)
            print(json.dumps({"validation": result["validation"], "target_shortages": result["target_shortages"],
                              "missing_data": result["missing_data"]}, indent=2))
        return 0
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f"Dataset operation failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())

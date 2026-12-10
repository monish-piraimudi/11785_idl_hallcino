#!/usr/bin/env python3
"""Cross-platform entry point for the complete HalluciNOT research pipeline.

Only the Python standard library is imported here, so a fresh Python 3.12
installation can create the environment before any research package is loaded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import venv
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent
VENV = Path(os.environ.get("HALLCINO_VENV", ROOT / ".venv")).expanduser().resolve()
ENV_FILE = ROOT / ".env"
QUANT_MARKER = VENV / ".hallcino-quant-installed"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def python_in_venv() -> Path:
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def using_project_venv() -> bool:
    try:
        return Path(sys.executable).resolve() == python_in_venv().resolve()
    except OSError:
        return False


def load_env() -> None:
    if not ENV_FILE.is_file():
        return
    for raw_line in ENV_FILE.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


def run(command: list[str], *, env: dict[str, str] | None = None) -> None:
    printable = " ".join(f'"{part}"' if " " in part else part for part in command)
    print(f"\n==> {printable}", flush=True)
    child_env = os.environ.copy()
    child_env["PYTHONUNBUFFERED"] = "1"
    import_paths = [ROOT / "hallucinot", ROOT / "src", ROOT]
    if child_env.get("PYTHONPATH"):
        import_paths.append(Path(child_env["PYTHONPATH"]))
    child_env["PYTHONPATH"] = os.pathsep.join(str(path) for path in import_paths)
    if env:
        child_env.update(env)
    subprocess.run(command, cwd=ROOT, env=child_env, check=True)


def research_python(*arguments: str, env: dict[str, str] | None = None) -> None:
    run([sys.executable, *arguments], env=env)


def validate_python() -> None:
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError(
            f"Python 3.12 is required; found {sys.version.split()[0]}. "
            "Install Python 3.12 and invoke main.py with it."
        )


def install_project(*, quant: bool = False) -> None:
    validate_python()
    if not python_in_venv().is_file():
        print(f"Creating virtual environment at {VENV}")
        venv.EnvBuilder(with_pip=True, clear=False, symlinks=False).create(VENV)
    if not ENV_FILE.exists():
        shutil.copyfile(ROOT / ".env.example", ENV_FILE)
        print("Created .env from .env.example. Add credentials before running hosted models or judges.")
    python = str(python_in_venv())
    run([python, "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"])
    run([python, "-m", "pip", "install", "-e", str(ROOT / "hallucinot"), "-e", f"{ROOT}[dev]"])
    if quant:
        install_quant_dependencies()


def install_quant_dependencies() -> None:
    if QUANT_MARKER.is_file():
        return
    python = str(python_in_venv()) if not using_project_venv() else sys.executable
    run([python, "-m", "pip", "install", "-e", f"{ROOT}[quant]"])
    QUANT_MARKER.write_text(utc_now() + "\n", encoding="utf-8")


def bootstrap(args: argparse.Namespace) -> int | None:
    if args.command == "setup":
        return None
    quant = args.command == "quantize" or bool(getattr(args, "include_quantization", False))
    if not using_project_venv():
        if not python_in_venv().is_file():
            if args.skip_install:
                raise RuntimeError("The project virtual environment is missing. Run 'python main.py setup' first.")
            install_project(quant=quant)
        env = os.environ.copy()
        env["HALLCINO_BOOTSTRAPPED"] = "1"
        completed = subprocess.run(
            [str(python_in_venv()), str(ROOT / "main.py"), *sys.argv[1:]], cwd=ROOT, env=env
        )
        return completed.returncode
    if quant and not args.skip_install:
        install_quant_dependencies()
    return None


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def materialize_run(run_input: str | Path) -> Path:
    source = Path(run_input).expanduser().resolve()
    if source.is_dir():
        if not (source / "index.json").is_file():
            raise ValueError(f"{source} does not contain index.json")
        return source
    if not source.is_file() or source.suffix.casefold() != ".zip":
        raise ValueError(f"Expected a run directory or ZIP export, found {source}")

    with zipfile.ZipFile(source) as archive:
        indices = [
            info.filename for info in archive.infolist()
            if info.filename == "index.json" or info.filename.endswith("/index.json")
        ]
        if len(indices) != 1:
            raise ValueError(f"{source} must contain exactly one run index.json; found {len(indices)}")
        prefix = indices[0][:-len("index.json")]
        destination = ROOT / "dataset" / source.stem
        if (destination / "index.json").is_file():
            return destination
        destination.mkdir(parents=True, exist_ok=True)
        for info in archive.infolist():
            if not info.filename.startswith(prefix) or info.filename == prefix:
                continue
            relative = PurePosixPath(info.filename[len(prefix):])
            if not relative.parts or relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unsafe archive member: {info.filename}")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError(f"Symbolic links are not allowed in run exports: {info.filename}")
            if info.flag_bits & 0x1:
                raise ValueError("Encrypted run exports are not supported")
            target = destination.joinpath(*relative.parts)
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as reader, target.open("wb") as writer:
                shutil.copyfileobj(reader, writer)
    if not (destination / "index.json").is_file():
        raise ValueError(f"Extraction did not produce {destination / 'index.json'}")
    return destination


def run_layer_count(run_dir: Path) -> int:
    index = json.loads((run_dir / "index.json").read_text(encoding="utf-8"))
    return int(index["layers"]["final_output_baseline"]) + 1


def train_models(args: argparse.Namespace, run_input: str | Path | None = None) -> Path:
    run_dir = materialize_run(run_input or args.run_dir)
    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    n_layers = run_layer_count(run_dir)
    mlp_epochs = args.epochs_mlp or (2 if args.smoke else 500)
    dual_epochs = args.epochs_dual or (2 if args.smoke else 200)
    label_source = "claude_onset" if args.paper_mlp_labels else args.mlp_label_source
    label_mode = "prefix" if args.paper_mlp_labels else args.mlp_label_mode

    research_python(
        "-m", "probe.train_real", "--run-dir", str(run_dir), "--strategy", args.strategy,
        "--n-layers", str(n_layers), "--fusion", args.fusion, "--epochs", str(mlp_epochs),
        "--label-source", label_source, "--label-mode", label_mode,
        "--seed", str(args.seed), "--output", str(output / "mlp"),
    )

    cache_key = hashlib.sha256(f"{run_dir}|{args.text_model}".encode("utf-8")).hexdigest()[:16]
    text_cache = output / "_cache" / f"text_embeddings_{cache_key}.pt"
    if not text_cache.is_file():
        research_python(
            "-m", "probe.text_embeddings", "--run-dir", str(run_dir), "--model", args.text_model,
            "--batch-size", str(args.text_batch_size), "--out", str(text_cache),
        )
    research_python(
        "-m", "probe.train_dual_encoder", "--run-dir", str(run_dir), "--text-cache", str(text_cache),
        "--epochs", str(dual_epochs), "--seed", str(args.seed), "--output", str(output / "dual_encoder"),
    )

    gru_parent = output / "gru_runs"
    research_python(
        str(ROOT / "mlp" / "train_jspace_gru.py"), "--root", str(run_dir),
        "--out", str(gru_parent), "--mode", "smoke" if args.smoke else "full",
        "--epochs", str(args.epochs_gru or (2 if args.smoke else 500)),
        "--device", args.device, "--source-filter", args.source_filter,
        "--target", "all_tokens", "--seed", str(args.seed),
    )
    gru_runs = [path for path in gru_parent.iterdir() if path.is_dir()]
    if not gru_runs:
        raise RuntimeError("The GRU trainer finished without creating a result directory")
    latest_gru = max(gru_runs, key=lambda path: path.name)
    (output / "gru_latest.txt").write_text(str(latest_gru.relative_to(output)) + "\n", encoding="utf-8")
    write_json(output / "pipeline_manifest.json", {
        "created_at_utc": utc_now(), "run_dir": str(run_dir), "n_layers": n_layers,
        "mlp": "mlp", "dual_encoder": "dual_encoder", "gru": str(latest_gru.relative_to(output)),
        "mlp_label_source": label_source, "mlp_label_mode": label_mode,
        "text_model": args.text_model, "seed": args.seed,
    })
    print(f"\nTraining complete. Results: {output}")
    return run_dir


def fit_lens(args: argparse.Namespace) -> None:
    research_python(
        "-m", "hallucinot", "fit-lens", "--model", args.model, "--layers", args.layers,
        "--calibration-text", args.calibration_text, "--output", args.lens,
        "--device-map", args.device_map,
    )


def collect(args: argparse.Namespace) -> Path:
    configured_output = getattr(args, "collection_dir", None) or args.output
    output = Path(configured_output).expanduser().resolve()
    command = [
        "-m", "hallucinot", "collect", "--model", args.model, "--lens", args.lens,
        "--input", args.input, "--format", args.input_format, "--layers", args.layers,
        "--output", str(output), "--device-map", args.device_map,
        "--max-new-tokens", str(args.max_new_tokens), "--top-k", "20", "--seed", str(args.seed),
    ]
    if args.max_examples is not None:
        command.extend(["--max-examples", str(args.max_examples)])
    research_python(*command)
    return output


def judge_collection(run_dir: Path, model: str) -> None:
    if not os.environ.get("OPENROUTER_API_KEY", "").strip():
        raise RuntimeError("OPENROUTER_API_KEY is required for answer judging. Set it in .env.")
    research_python("-m", "hallucinot", "judge", "--run-dir", str(run_dir), "--model", model)


def export_collection(run_dir: Path, output: Path, seed: int) -> Path:
    research_python("-m", "hallucinot", "export", "--run-dir", str(run_dir), "--output", str(output), "--seed", str(seed))
    return output


def run_baseline(args: argparse.Namespace, *, include_mock: bool | None = None) -> None:
    mock = args.mock if include_mock is None else include_mock
    command = ["-m", "hallcino.run_baseline", "--n", str(args.n), "--seed", str(args.seed), "--out", args.out]
    if mock:
        command.append("--mock")
    research_python(*command)


def run_quantization(args: argparse.Namespace) -> None:
    preflight = bool(getattr(args, "preflight", False))
    if not preflight and not os.environ.get("OPENROUTER_API_KEY", "").strip():
        raise RuntimeError("OPENROUTER_API_KEY is required for quantization judging. Set it in .env or use --preflight.")
    full = bool(getattr(args, "full", False))
    maximum = "full" if full else str(args.max_questions)
    research_python(str(ROOT / "simpleqa_gemma4_quant.py"), env={
        "SIMPLEQA_OUTPUT_DIR": str(Path(args.output).expanduser().resolve()),
        "SIMPLEQA_MAX_QUESTIONS": maximum,
        "SIMPLEQA_N_BOOT": str(args.n_boot),
        "SIMPLEQA_PREFLIGHT_ONLY": "1" if preflight else "0",
    })


def run_matched(args: argparse.Namespace, run_input: str | Path | None = None) -> None:
    run_dir = materialize_run(run_input or args.run_dir)
    output = Path(args.output).expanduser().resolve()
    command = [
        str(ROOT / "dataset" / "filter_matched_dataset.py"), "all", "--run-dir", str(run_dir),
        "--model-dir", args.model_dir, "--output-dir", str(output), "--judge-model", args.judge_model,
        "--seed", str(args.seed),
    ]
    if args.execute_judge:
        if not os.environ.get("OPENROUTER_API_KEY", "").strip():
            raise RuntimeError("OPENROUTER_API_KEY is required for --execute-judge")
        command.append("--execute-judge")
    research_python(*command)
    run_question_only(output, output / "question_only", args.seed)


def run_question_only(input_dir: Path, output_dir: Path, seed: int) -> None:
    research_python(
        str(ROOT / "dataset" / "cosine_text_mlp.py"), "--input-dir", str(input_dir),
        "--output-dir", str(output_dir), "--seed", str(seed),
    )
    research_python(
        str(ROOT / "dataset" / "plot_question_only.py"), "--input-dir", str(output_dir),
        "--output-dir", str(output_dir),
    )


def add_train_arguments(parser: argparse.ArgumentParser, *, require_run: bool = True) -> None:
    parser.add_argument("--run-dir", required=require_run, help="remote-jspace-1 directory or ZIP export")
    parser.add_argument("--output", default="results/full_pipeline")
    parser.add_argument("--strategy", default="intermediate_late")
    parser.add_argument("--fusion", choices=("scalar_mix", "concat"), default="concat")
    parser.add_argument("--mlp-label-source", choices=("judge", "binary_clean", "claude_onset"), default="binary_clean")
    parser.add_argument("--mlp-label-mode", choices=("prefix", "position_invariant"), default="position_invariant")
    parser.add_argument("--paper-mlp-labels", action="store_true", help="Use claude_onset/prefix for the published MLP comparison")
    parser.add_argument("--epochs-mlp", type=int)
    parser.add_argument("--epochs-dual", type=int)
    parser.add_argument("--epochs-gru", type=int)
    parser.add_argument("--smoke", action="store_true", help="Two epochs per model for a pipeline check, not research metrics")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--source-filter", choices=("simpleqa", "all"), default="all")
    parser.add_argument("--text-model", default=os.environ.get("MODERNBERT_MODEL", "answerdotai/ModernBERT-base"))
    parser.add_argument("--text-batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026)


def add_collection_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", help="Local Hugging Face generator checkpoint")
    parser.add_argument("--lens", help="Existing fitted lens artifact; omit to fit with --calibration-text")
    parser.add_argument("--calibration-text", help="Separate calibration corpus used when fitting a lens")
    parser.add_argument("--input", help="Question JSONL or official SimpleQA CSV")
    parser.add_argument("--input-format", choices=("auto", "jsonl", "simpleqa-csv"), default="auto")
    parser.add_argument("--layers", help="Comma-separated zero-based source block indices")
    parser.add_argument("--collection-dir", default="runs/collection")
    parser.add_argument("--export-dir", default="dataset/fresh_export")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--max-examples", type=int)
    parser.add_argument("--judge-model", default=os.environ.get("OPENROUTER_JUDGE_MODEL", "nvidia/nemotron-3-ultra-550b-a55b"))


def add_quant_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--quant-output", default="results/simpleqa_gemma4_quant")
    parser.add_argument("--quant-max-questions", type=int, default=256)
    parser.add_argument("--quant-full", action="store_true")
    parser.add_argument("--quant-n-boot", type=int, default=2000)
    parser.add_argument("--quant-preflight", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-install", action="store_true", help="Use the existing environment without installing missing dependencies")
    sub = parser.add_subparsers(dest="command", required=True)

    setup = sub.add_parser("setup", help="Create .venv and .env, then install all core dependencies")
    setup.add_argument("--quant", action="store_true", help="Also install quantization-only dependencies")
    sub.add_parser("test", help="Run the complete unit test suite")
    smoke = sub.add_parser("smoke", help="Run the deterministic CPU model/collection fixture")
    smoke.add_argument("--output", default="runs/smoke")

    baseline = sub.add_parser("baseline", help="Run the TruthfulQA baseline")
    baseline.add_argument("--mock", action="store_true")
    baseline.add_argument("--n", type=int, default=50)
    baseline.add_argument("--seed", type=int, default=0)
    baseline.add_argument("--out", default="results/baseline.jsonl")

    prepare = sub.add_parser("prepare-simpleqa", help="Download and sample SimpleQA into collection JSONL")
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--count", type=int, default=500)
    prepare.add_argument("--seed", type=int, default=0)

    fit = sub.add_parser("fit-lens", help="Fit a model-specific Jacobian lens")
    fit.add_argument("--model", required=True)
    fit.add_argument("--lens", required=True)
    fit.add_argument("--calibration-text", required=True)
    fit.add_argument("--layers", required=True)
    fit.add_argument("--device-map", default="auto")

    collection = sub.add_parser("collect", help="Collect resumable J-Space trajectories")
    add_collection_arguments(collection)
    collection.set_defaults(collection_dir=None)
    for name in ("model", "lens", "input", "layers"):
        action = next(action for action in collection._actions if action.dest == name)
        action.required = True
    collection.add_argument("--output", default="runs/collection")
    collection.add_argument("--seed", type=int, default=2026)

    judge = sub.add_parser("judge", help="Judge a collection through OpenRouter")
    judge.add_argument("--run-dir", required=True)
    judge.add_argument("--judge-model", default=os.environ.get("OPENROUTER_JUDGE_MODEL", "nvidia/nemotron-3-ultra-550b-a55b"))

    export = sub.add_parser("export", help="Convert a judged collection to the trainer schema")
    export.add_argument("--run-dir", required=True)
    export.add_argument("--output", required=True)
    export.add_argument("--seed", type=int, default=2026)

    train = sub.add_parser("train", help="Train and evaluate MLP, dual encoder, and GRU")
    add_train_arguments(train)

    quant = sub.add_parser("quantize", help="Run the six-condition SimpleQA quantization study")
    quant.add_argument("--output", default="results/simpleqa_gemma4_quant")
    quant.add_argument("--max-questions", type=int, default=256)
    quant.add_argument("--full", action="store_true")
    quant.add_argument("--n-boot", type=int, default=2000)
    quant.add_argument("--preflight", action="store_true", help="Load/validate models without paid judging")

    matched = sub.add_parser("matched", help="Build matched pairs and evaluate question-only probes")
    matched.add_argument("--run-dir", required=True)
    matched.add_argument("--model-dir", required=True, help="Local ModernBERT checkpoint directory")
    matched.add_argument("--output", default="results/difficulty_matched")
    matched.add_argument("--judge-model", default="openai/gpt-5-nano")
    matched.add_argument("--execute-judge", action="store_true", help="Send paid pair-judging requests")
    matched.add_argument("--seed", type=int, default=2026)

    question = sub.add_parser("question-only", help="Evaluate existing cosine-matching artifacts")
    question.add_argument("--input-dir", required=True)
    question.add_argument("--output", required=True)
    question.add_argument("--seed", type=int, default=2026)

    all_study = sub.add_parser("all", help="Run collection (if needed), export, and all three core trainers")
    add_train_arguments(all_study, require_run=False)
    add_collection_arguments(all_study)
    all_study.add_argument("--include-baseline", action="store_true")
    all_study.add_argument("--mock-baseline", action="store_true")
    all_study.add_argument("--baseline-n", type=int, default=50)
    all_study.add_argument("--include-quantization", action="store_true")
    add_quant_arguments(all_study)
    all_study.add_argument("--include-matched", action="store_true")
    all_study.add_argument("--matching-model-dir", help="Local ModernBERT checkpoint for the matched-pair arm")
    all_study.add_argument("--execute-matching-judge", action="store_true")
    return parser


def dispatch(args: argparse.Namespace) -> None:
    if args.command == "setup":
        install_project(quant=args.quant)
        print(f"\nSetup complete. Next: {python_in_venv()} main.py test")
    elif args.command == "test":
        research_python("-m", "pytest")
    elif args.command == "smoke":
        research_python("-m", "hallucinot", "debug", "--fixture", "--output", args.output)
    elif args.command == "baseline":
        run_baseline(args)
    elif args.command == "prepare-simpleqa":
        research_python(
            "-m", "hallucinot", "prepare-simpleqa", "--output", args.output,
            "--count", str(args.count), "--seed", str(args.seed),
        )
    elif args.command == "fit-lens":
        fit_lens(args)
    elif args.command == "collect":
        collect(args)
    elif args.command == "judge":
        judge_collection(Path(args.run_dir).expanduser().resolve(), args.judge_model)
    elif args.command == "export":
        export_collection(Path(args.run_dir).expanduser().resolve(), Path(args.output).expanduser().resolve(), args.seed)
    elif args.command == "train":
        train_models(args)
    elif args.command == "quantize":
        run_quantization(args)
    elif args.command == "matched":
        run_matched(args)
    elif args.command == "question-only":
        run_question_only(Path(args.input_dir), Path(args.output), args.seed)
    elif args.command == "all":
        run_input = args.run_dir
        if run_input is None:
            missing = [name for name in ("model", "input", "layers") if not getattr(args, name)]
            if missing:
                raise ValueError(f"Fresh 'all' runs need --run-dir or collection options; missing {missing}")
            if args.lens is None:
                if not args.calibration_text:
                    raise ValueError("Provide --lens or --calibration-text so the fresh run can fit one")
                args.lens = str(Path(args.collection_dir).expanduser().resolve() / "lens.safetensors")
                if not Path(args.lens).is_file():
                    fit_lens(args)
            collection_dir = collect(args)
            judge_collection(collection_dir, args.judge_model)
            run_input = export_collection(
                collection_dir, Path(args.export_dir).expanduser().resolve(), args.seed
            )
        run_dir = train_models(args, run_input)
        if args.include_baseline:
            baseline_args = argparse.Namespace(
                n=args.baseline_n, seed=args.seed,
                out=str(Path(args.output).expanduser().resolve() / "baseline.jsonl"),
            )
            run_baseline(baseline_args, include_mock=args.mock_baseline)
        if args.include_matched:
            if not args.matching_model_dir:
                raise ValueError("--include-matched requires --matching-model-dir")
            matched_args = argparse.Namespace(
                model_dir=args.matching_model_dir, output=str(Path(args.output) / "difficulty_matched"),
                judge_model=args.judge_model, execute_judge=args.execute_matching_judge, seed=args.seed,
            )
            run_matched(matched_args, run_dir)
        if args.include_quantization:
            quant_args = argparse.Namespace(
                output=args.quant_output, max_questions=args.quant_max_questions, full=args.quant_full,
                n_boot=args.quant_n_boot, preflight=args.quant_preflight,
            )
            run_quantization(quant_args)


def main() -> int:
    load_env()
    parser = build_parser()
    args = parser.parse_args()
    try:
        bootstrap_status = bootstrap(args)
        if bootstrap_status is not None:
            return bootstrap_status
        dispatch(args)
        return 0
    except subprocess.CalledProcessError as exc:
        print(f"error: command failed with exit code {exc.returncode}", file=sys.stderr)
        return exc.returncode or 1
    except (OSError, RuntimeError, ValueError, zipfile.BadZipFile) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Upload selected local model checkpoints into a private Modal Volume."""
import argparse
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.engine import REGISTRY


def sha256_short(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()[:12]


def resolve_local_checkpoint(model_id: str, final_path: str | None) -> Path:
    if model_id == "final" and final_path:
        raw = Path(final_path).expanduser()
        return raw if raw.is_absolute() else (ROOT / raw)
    default_rel = REGISTRY[model_id][1]
    raw = Path(default_rel)
    return raw if raw.is_absolute() else (ROOT / raw)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=tuple(REGISTRY.keys()),
        default=["final", "midtrain_conv", "frozen_base"],
        help="Checkpoint IDs from backend.engine.REGISTRY to upload.",
    )
    parser.add_argument(
        "--volume",
        default="reply-transformer-checkpoints",
        help="Target Modal Volume name.",
    )
    parser.add_argument(
        "--final-path",
        default=None,
        help="Override local checkpoint path when uploading model ID 'final'.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect local checkpoint files, sizes, and SHA-256 digests without uploading.",
    )
    args = parser.parse_args()

    # Preserve order while removing duplicates.
    model_ids = list(dict.fromkeys(args.models))
    plan: list[tuple[str, Path, str, float, str]] = []
    touches_private = False

    for model_id in model_ids:
        local_path = resolve_local_checkpoint(model_id, args.final_path)
        if not local_path.is_file():
            print(
                f"ERROR: checkpoint for '{model_id}' not found at: {local_path}",
                file=sys.stderr,
            )
            return 1
        size_mib = local_path.stat().st_size / (1024 * 1024)
        digest = sha256_short(local_path)
        remote_path = f"/{model_id}/model.pt"
        try:
            display_path = str(local_path.resolve().relative_to(ROOT.resolve()))
        except ValueError:
            display_path = str(local_path)
        if "private/" in display_path or display_path.startswith("private"):
            touches_private = True
        plan.append((model_id, local_path, remote_path, size_mib, digest))

    print(f"Modal Volume: {args.volume} ({len(plan)} checkpoint(s))")
    print(f"{'MODEL_ID':<16} {'SIZE_MIB':>10} {'SHA256':<14} {'REMOTE_PATH':<28} LOCAL_PATH")
    for model_id, local_path, remote_path, size_mib, digest in plan:
        print(f"{model_id:<16} {size_mib:10.2f} {digest:<14} {remote_path:<28} {local_path}")

    if touches_private:
        print(
            "\nPRIVACY NOTICE: One or more selected checkpoints were trained locally under private/.\n"
            "Only the selected .pt weights are uploaded to your private Modal Volume (no raw chats or notes).\n"
            "Delete the Modal Volume right after grading:\n"
            f"  uv run --with modal modal app stop reply-transformer-api\n"
            f"  uv run --with modal modal volume delete {args.volume}"
        )

    if args.dry_run:
        print("\nDry run complete; nothing uploaded.")
        return 0

    import modal

    vol = modal.Volume.from_name(args.volume, create_if_missing=True)
    with vol.batch_upload(force=True) as batch:
        for _, local_path, remote_path, _, _ in plan:
            print(f"Uploading {local_path} -> {args.volume}:{remote_path} ...")
            batch.put_file(str(local_path), remote_path)
    print("Upload complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

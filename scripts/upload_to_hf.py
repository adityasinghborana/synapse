#!/usr/bin/env python3
"""
Upload hybrid model to Hugging Face.

Usage:
    python scripts/upload_to_hf.py [--repo-name REPO_NAME] [--private]

Environment:
    HF_TOKEN: Hugging Face API token (or use `huggingface-cli login`)
"""

import argparse
import sys
from pathlib import Path

# Add venv to path
venv_path = Path(__file__).parent.parent / ".venv"
sys.path.insert(0, str(venv_path / "lib" / "python3.13" / "site-packages"))

from huggingface_hub import HfApi, create_repo, upload_file


def main():
    parser = argparse.ArgumentParser(description="Upload hybrid model to Hugging Face")
    parser.add_argument(
        "--repo-name",
        default="Qwen4-35B-A3B-Hybrid-IQ2NonExpQ4Early4",
        help="Repository name (default: Qwen4-35B-A3B-Hybrid-IQ2NonExpQ4Early4)",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Make repository private",
    )
    parser.add_argument(
        "--model-dir",
        default="../hybrid-models/iq2nonexp-q4early4",
        help="Path to model directory",
    )
    args = parser.parse_args()

    # Initialize API
    api = HfApi()

    # Get user info
    user = api.whoami()
    username = user["name"]
    print(f"Authenticated as: {username}")

    # Create repo
    repo_id = f"{username}/{args.repo_name}"
    print(f"\nCreating repository: {repo_id}")
    
    try:
        create_repo(
            repo_id=repo_id,
            repo_type="model",
            private=args.private,
            exist_ok=True,
        )
        print(f"Repository created/verified: {repo_id}")
    except Exception as e:
        print(f"Error creating repo: {e}")
        sys.exit(1)

    # Upload model files
    model_dir = Path(args.model_dir).resolve()
    if not model_dir.exists():
        print(f"Error: Model directory not found: {model_dir}")
        sys.exit(1)

    gguf_files = list(model_dir.glob("*.gguf"))
    if not gguf_files:
        print(f"Error: No .gguf files found in {model_dir}")
        sys.exit(1)

    print(f"\nUploading {len(gguf_files)} GGUF files...")
    
    for gguf_file in sorted(gguf_files):
        filename = gguf_file.name
        size_gb = gguf_file.stat().st_size / (1024**3)
        print(f"\n  Uploading {filename} ({size_gb:.2f} GB)...")
        
        try:
            upload_file(
                path_or_fileobj=str(gguf_file),
                path_in_repo=filename,
                repo_id=repo_id,
                repo_type="model",
            )
            print(f"  ✓ Uploaded {filename}")
        except Exception as e:
            print(f"  ✗ Error uploading {filename}: {e}")
            sys.exit(1)

    print(f"\n✓ Upload complete!")
    print(f"  Repository: https://huggingface.co/{repo_id}")
    print(f"\nNote: The DFlash2 draft model is separate and must be downloaded independently:")
    print(f"  incoai/Qwen4-35B-A3B-DFlash2 (387 MiB)")


if __name__ == "__main__":
    main()
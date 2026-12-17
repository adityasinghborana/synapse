#!/usr/bin/env python3
"""Upload the hybrid Qwen4-35B-A3B model to Hugging Face."""

import os
import sys
from pathlib import Path
from huggingface_hub import HfApi, create_repo, upload_file, whoami

# Configuration
MODEL_DIR = Path("/Users/aditya/Library/Application Support/Axon/LooseWorkspaces/axon-chat-96a93ccbc989498990b24e8874608b42/hybrid-models/iq2nonexp-q4early4")
REPO_NAME = "Qwen4-35B-A3B-Hybrid"
REPO_TYPE = "model"

def main():
    print("=== Hugging Face Hybrid Model Upload ===\n")
    
    # Check files exist
    files_to_upload = [
        "Qwen4-35B-A3B-Hybrid-00001-of-00002.gguf",
        "Qwen4-35B-A3B-Hybrid-00002-of-00002.gguf",
        "README.md"
    ]
    
    for fname in files_to_upload:
        fpath = MODEL_DIR / fname
        if not fpath.exists():
            print(f"ERROR: Missing {fname}")
            sys.exit(1)
        size_gb = fpath.stat().st_size / (1024**3)
        print(f"Found: {fname} ({size_gb:.2f} GB)")
    
    # Get username
    user = whoami()
    username = user["name"]
    full_repo_id = f"{username}/{REPO_NAME}"
    
    print(f"\n=== Creating repository ===")
    api = HfApi()
    
    try:
        repo_url = create_repo(
            repo_id=REPO_NAME,
            repo_type=REPO_TYPE,
            private=False,
            exist_ok=True
        )
        print(f"Repository: {repo_url}")
    except Exception as e:
        print(f"Error creating repo: {e}")
        sys.exit(1)
    
    print(f"\n=== Uploading to {full_repo_id} ===")
    
    # Upload README first
    print("Uploading README.md...")
    upload_file(
        path_or_fileobj=str(MODEL_DIR / "README.md"),
        path_in_repo="README.md",
        repo_id=full_repo_id,
        repo_type=REPO_TYPE
    )
    print("✓ README.md uploaded")
    
    # Upload GGUF files
    for fname in files_to_upload[:2]:
        fpath = MODEL_DIR / fname
        size_gb = fpath.stat().st_size / (1024**3)
        print(f"\nUploading {fname} ({size_gb:.2f} GB)...")
        
        try:
            upload_file(
                path_or_fileobj=str(fpath),
                path_in_repo=fname,
                repo_id=full_repo_id,
                repo_type=REPO_TYPE
            )
            print(f"✓ {fname} uploaded")
        except Exception as e:
            print(f"✗ Failed to upload {fname}: {e}")
            sys.exit(1)
    
    print("\n=== Upload complete ===")
    print(f"Model available at: https://huggingface.co/{full_repo_id}")

if __name__ == "__main__":
    main()

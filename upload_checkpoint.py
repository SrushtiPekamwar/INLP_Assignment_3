"""
For manual uploading model to hugging face
"""

import os
import argparse
from dotenv import load_dotenv
from src.utils.hf_wandb import push_to_hub

# Load your HF_TOKEN from .env
load_dotenv()

def manual_upload(local_file, repo_id):
    if not os.path.exists(local_file):
        print(f"Error: Could not find {local_file}")
        return

    print(f"Starting upload of {local_file} to {repo_id}...")
    try:
        url = push_to_hub(
            path=local_file,
            repo_id=repo_id,
            token=os.getenv("HF_TOKEN")
        )
        print(f"Upload successful!")
        print(f"URL: {url}")
    except Exception as e:
        print(f"Upload failed: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Manually upload a model checkpoint to Hugging Face Hub.")
    parser.add_argument("--file", type=str, required=True, help="Path to the local checkpoint file (e.g., outputs/task2_ssm/best_checkpoint.pt)")
    parser.add_argument("--repo", type=str, required=True, help="Hugging Face repository ID (e.g., Rimuru2303/task2-ssm-nwp)")
    
    args = parser.parse_args()
    manual_upload(args.file, args.repo)

import argparse
import os

from wallet_rag.config import Settings
from wallet_rag.semantic import E5, RERANKER


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch pinned models for the optional CPU retrieval modes.")
    parser.add_argument("--reranker", action="store_true", help="also fetch the optional cross-encoder")
    args = parser.parse_args()
    settings = Settings.from_env()
    os.environ.setdefault("HF_HOME", str((settings.model_dir / "hf-cache").resolve()))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import hf_hub_download

    for model in ((E5, RERANKER) if args.reranker else (E5,)):
        for filename in ("tokenizer.json", model.model_file):
            path = hf_hub_download(repo_id=model.repo, filename=filename, revision=model.revision,
                                   local_dir=settings.model_dir / model.folder)
            print(path, flush=True)


if __name__ == "__main__":
    main()

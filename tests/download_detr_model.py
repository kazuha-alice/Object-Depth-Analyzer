"""Download the configured DETR checkpoint into the project's local model dir."""

from pathlib import Path

from huggingface_hub import snapshot_download


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    target = project_root / "models" / "facebook" / "detr-resnet-50-panoptic"
    resolved = snapshot_download(
        repo_id="facebook/detr-resnet-50-panoptic",
        local_dir=target,
    )
    print(f"DETR checkpoint ready at {resolved}")


if __name__ == "__main__":
    main()

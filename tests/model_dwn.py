import warnings
import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
warnings.filterwarnings("ignore")

from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Intel/zoedepth-nyu-kitti",
    local_dir="./models/zoedepth-nyu-kitti",
    local_dir_use_symlinks=False,   # Important for real copy
    resume_download=True
) # pyright: ignore[reportCallIssue]
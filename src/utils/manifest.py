"""Record effective configuration and content identities for a new run."""

import hashlib
import importlib.metadata
import json
import platform
import subprocess
from pathlib import Path

import torch
import yaml
from src.data.logadempirical import digest
from src.data.prepare import PROCESSED_FILES


def save_manifest(config, project_root, model_dir):
    root, dest = Path(project_root), Path(model_dir)
    data = root / config["data"]["output_dir"] / config["dataset"]["name"]
    files = (*PROCESSED_FILES, "event_vectors.npy")
    identities = {name: {"sha256": digest(data / name), "bytes": (data / name).stat().st_size}
                  for name in files}
    source_hash = hashlib.sha256()
    for path in sorted([*root.glob("src/**/*.py"), *root.glob("scripts/*.py"),
                        *root.glob("configs/**/*.yaml"), root / "uv.lock"]):
        source_hash.update(str(path.relative_to(root)).encode())
        source_hash.update(path.read_bytes())
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True)
    manifest = {"config": config, "data_files": identities,
                "source_sha256": source_hash.hexdigest(), "git_head": git.stdout.strip(),
                "python": platform.python_version(), "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                "packages": {name: importlib.metadata.version(name) for name in
                             ("numpy", "pandas", "scikit-learn", "gensim", "spikingjelly")},
                "limitations": ["Legacy test-label threshold optimization retained",
                                "No held-out validation or new energy measurement",
                                "Smoke metrics are not research results"]}
    (dest / "effective_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2))

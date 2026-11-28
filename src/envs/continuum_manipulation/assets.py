"""Explicit asset preparation; environment reset never downloads assets."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import urljoin, urlparse
from urllib.request import urlopen

from pxr import Sdf

FRANKA_URL = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/IsaacLab/Robots/FrankaEmika/franka_panda.usda"


def prepare_franka(directory):
    """Cache the published USD dependency tree and record immutable content hashes."""
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    pending, seen, records = [FRANKA_URL], set(), {}
    while pending:
        url = pending.pop()
        if url in seen:
            continue
        seen.add(url)
        parsed = urlparse(url)
        if parsed.scheme != "https" or parsed.netloc != urlparse(FRANKA_URL).netloc:
            raise ValueError(f"unexpected asset host: {url}")
        relative = parsed.path.lstrip("/")
        path = directory / relative
        if not path.resolve().is_relative_to(directory):
            raise ValueError("asset path escapes cache")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with urlopen(url, timeout=60) as response:
                path.write_bytes(response.read())
        records[relative] = {
            "url": url,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        if path.suffix in (".usd", ".usda", ".usdc"):
            layer = Sdf.Layer.FindOrOpen(str(path))
            if layer is None:
                raise ValueError(f"invalid USD layer: {path}")
            for reference in re.findall(r"@([^@]+)@", layer.ExportToString()):
                pending.append(urljoin(url, reference))
    manifest = {
        "model": "Franka Emika Robot (FER)",
        "source": FRANKA_URL,
        "entry": urlparse(FRANKA_URL).path.lstrip("/"),
        "files": records,
        "variants": {"Physics": "mujoco", "Colliders": "primitives"},
        "license": "NVIDIA asset terms apply; downloaded assets are not redistributed by Co-Design Gym.",
    }
    (directory / "franka-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def franka_asset(directory):
    if directory is None:
        raise FileNotFoundError(
            "Mounted mode requires RobotSetupConfig(asset_directory=...). Prepare it with python -m envs.continuum_manipulation.assets --directory PATH"
        )
    root = Path(directory).resolve()
    manifest_path = root / "franka-manifest.json"
    if not manifest_path.exists():
        # Read caches prepared before the public Franka naming was introduced.
        manifest_path = root / "panda-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["model"] = "Franka Emika Robot (FER)"
    for name, record in manifest["files"].items():
        path = (root / name).resolve()
        if (
            not path.is_relative_to(root)
            or hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]
        ):
            raise ValueError(f"asset hash mismatch: {name}")
    return root / manifest["entry"], manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True)
    args = parser.parse_args()
    result = prepare_franka(args.directory)
    print(f"Prepared {len(result['files'])} asset files in {args.directory}")

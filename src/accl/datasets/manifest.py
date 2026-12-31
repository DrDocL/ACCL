import json
from pathlib import Path

from accl.datasets.roots import ExternalRoots


def build_manifest(roots: ExternalRoots) -> list[dict]:
    entries: list[dict] = []
    for root_name, root_path in roots.as_dict().items():
        for path in sorted(root_path.rglob("*")):
            if path.is_file():
                entries.append(
                    {
                        "root_name": root_name,
                        "source_path": str(path),
                        "relative_path": path.relative_to(root_path).as_posix(),
                        "suffix": path.suffix,
                        "size_bytes": path.stat().st_size,
                    }
                )
    return entries


def write_manifest(path: Path, manifest: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path

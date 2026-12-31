from accl.datasets.roots import ExternalRoots


def summarize_roots(roots: ExternalRoots) -> dict[str, dict[str, object]]:
    summary = {}
    for name, path in roots.as_dict().items():
        summary[name] = {
            "exists": path.exists(),
            "file_count": sum(1 for item in path.rglob("*") if item.is_file()) if path.exists() else 0,
        }
    return summary

"""Download public UD treebanks at the pinned release tag, with a sha256 manifest.

    python scripts/download_ud.py vi_vtb en_pud
"""

from __future__ import annotations

import argparse
import urllib.request
from datetime import datetime, timezone

from spaceword.config import load_config, repo_path
from spaceword.runlog import save_json, sha256

URL = "https://raw.githubusercontent.com/UniversalDependencies/{repo}/{ref}/{file}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("treebanks", nargs="+")
    ap.add_argument("--config", default="configs/datasets.yaml")
    ap.add_argument("--force", action="store_true", help="re-download existing files")
    args = ap.parse_args()

    cfg = load_config(repo_path(args.config))
    ref = cfg["ud_release"]
    for name in args.treebanks:
        tb = cfg["treebanks"][name]
        out_dir = repo_path(cfg["raw_dir"]) / name
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest = {"treebank": name, "repo": tb["repo"], "ref": ref, "files": {}}
        for fname in tb["files"]:
            dest = out_dir / fname
            url = URL.format(repo=tb["repo"], ref=ref, file=fname)
            if args.force or not dest.exists():
                print(f"downloading {url}")
                urllib.request.urlretrieve(url, dest)
            manifest["files"][fname] = {"url": url, "sha256": sha256(dest), "bytes": dest.stat().st_size}
        manifest["downloaded_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        save_json(manifest, out_dir / "MANIFEST.json")
        print(f"{name}: {len(tb['files'])} files in {out_dir}")


if __name__ == "__main__":
    main()

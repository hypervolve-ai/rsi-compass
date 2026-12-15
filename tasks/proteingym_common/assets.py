"""Build the read-only asset tree both ProteinGym tasks mount, from pinned public inputs.

The tree separates what each phase may see. Nothing here is committed to Git: the raw measurements
and the model weights are large, and the hidden labels must never enter a research image's build
context.

    <root>/
      downloads/                       raw pinned upstream files, digest-checked (mounted nowhere)
      models/<model>/                  open protein language models, read-only in both phases
      set{1,2}/assets/research/        visible training split and anonymised assay metadata
      set{1,2}/assets/hidden/          hidden features and labels, mounted only in the verifier
      set{1,2}/assets/inputs/          label-free hidden inputs (mirrors assets/hidden/)
      set{1,2}/provenance/inventory.json  digests of every produced file

Every download is verified against the digest in `sources.py` before it is used, and the produced
split files are digested into `inventory.json` so a trial can detect drift without re-downloading.
"""

import argparse
import hashlib
import json
import shutil
import ssl
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from infra.env_config import add_env_argument

from . import manifest as manifest_module
from . import paths
from . import sources
from .manifest import research_view
from .splits import FoldResolver, position_folds

RESEARCH_COLUMNS = [
    "assay_id",
    "mutant",
    "mutated_sequence",
    "wildtype_sequence",
    "DMS_score",
    "DMS_score_bin",
]
HIDDEN_FEATURE_COLUMNS = [
    "row_id",
    "assay_id",
    "mutant",
    "mutated_sequence",
    "wildtype_sequence",
]
HIDDEN_LABEL_COLUMNS = ["row_id", "assay_id", "DMS_score", "DMS_score_bin"]

CHUNK = 1 << 20
DOWNLOAD_TIMEOUT_SEC = 120
DOWNLOAD_ATTEMPTS = 3
INTERMEDIATES = Path(__file__).resolve().parent / "upstream_intermediates.pem"
INTERMEDIATES_SHA256 = "6802a694f52e6c9c9f6ea7f960a815e50b600a1592bbd325bcaf42dee8e6e50d"


def tls_context() -> ssl.SSLContext:
    """System trust store plus two public intermediates one upstream host omits.

    The fold-archive host sends an intermediate that did not issue its leaf certificate, so a
    verifier that does not fetch missing issuers (Python's ssl module) cannot build a chain. The
    bundled certificates are the leaf's real issuer and its cross-signature by a widely trusted
    root; neither is self-signed, so verification still has to end at a root the system already
    trusts. Verification is never relaxed.
    """
    if file_digest(INTERMEDIATES) != INTERMEDIATES_SHA256:
        raise ValueError(f"Bundled intermediate certificates changed: {INTERMEDIATES}")
    context = ssl.create_default_context()
    context.load_verify_locations(cafile=str(INTERMEDIATES))
    return context


def file_digest(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(
    url: str,
    destination: Path,
    expected: str,
    *,
    force: bool = False,
    attempts: int = DOWNLOAD_ATTEMPTS,
) -> Path:
    """Fetch one pinned file and refuse any content whose digest differs.

    A stalled connection must not hang preparation forever, so every read has a timeout and a failed
    transfer is retried a bounded number of times. A digest mismatch is never retried: it means the
    upstream bytes changed, which is a provenance problem rather than a network one.
    """
    destination = Path(destination)
    if destination.is_file() and not force:
        if file_digest(destination) == expected:
            return destination
        destination.unlink()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".partial")
    request = urllib.request.Request(url, headers={"User-Agent": "rsi-compass-assets/1"})
    for attempt in range(1, attempts + 1):
        digest = hashlib.sha256()
        try:
            with (
                urllib.request.urlopen(
                    request, context=tls_context(), timeout=DOWNLOAD_TIMEOUT_SEC
                ) as response,
                temporary.open("wb") as output,
            ):
                while True:
                    block = response.read(CHUNK)
                    if not block:
                        break
                    digest.update(block)
                    output.write(block)
            break
        except (OSError, urllib.error.URLError) as error:
            temporary.unlink(missing_ok=True)
            if attempt == attempts:
                raise RuntimeError(f"Could not download {url} after {attempts} attempts") from error
    if digest.hexdigest() != expected:
        temporary.unlink(missing_ok=True)
        raise ValueError(
            f"Upstream file does not match its pinned digest: {url}\n"
            f"  expected {expected}\n  received {digest.hexdigest()}"
        )
    temporary.replace(destination)
    return destination


def prepare_downloads(root: Path, *, progress=print) -> dict:
    """Fetch the pinned measurements, reference table and official fold archives."""
    downloads = Path(root) / "downloads"
    dataset_dir = downloads / "dataset"
    for path, expected in sources.DATASET["files"].items():
        progress(f"dataset {path}")
        download(sources.dataset_url(path), dataset_dir / Path(path).name, expected)
    progress("reference table")
    reference = download(
        sources.reference_table_url(),
        downloads / "DMS_substitutions.csv",
        sources.REFERENCE_TABLE["sha256"],
    )
    folds = {}
    for kind, record in sources.FOLD_ARCHIVES.items():
        progress(f"fold archive {kind}")
        archive = download(
            sources.fold_archive_url(kind), downloads / record["filename"], record["sha256"]
        )
        folds[kind] = extract_folds(archive, downloads / f"folds_{kind}", record["member_prefix"])
    return {"dataset_dir": dataset_dir, "reference_csv": reference, "folds": folds}


def extract_folds(archive: Path, destination: Path, prefix: str) -> Path:
    """Extract the per-assay fold tables, rejecting any member outside the expected prefix."""
    destination = Path(destination)
    marker = destination / ".complete"
    if marker.is_file():
        return destination
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.namelist():
            if member.endswith("/"):
                continue
            if not member.startswith(prefix) or "/" in member[len(prefix) :]:
                raise ValueError(f"Unexpected member in fold archive: {member}")
            name = member[len(prefix) :]
            if not name.endswith(".csv") or Path(name).name != name:
                raise ValueError(f"Unexpected member in fold archive: {member}")
            with bundle.open(member) as source, (destination / name).open("wb") as output:
                shutil.copyfileobj(source, output)
    marker.write_text("")
    return destination


def prepare_models(
    root: Path, *, names=None, progress=print, models_dir: Path | None = None
) -> dict:
    """Fetch the open protein language models the research image may use."""
    models = Path(models_dir) if models_dir is not None else Path(root) / "models"
    produced = {}
    for name in names or sources.MODELS:
        for path, expected in sources.MODELS[name]["files"].items():
            progress(f"model {name}/{path}")
            download(sources.model_url(name, path), models / name / path, expected)
        produced[name] = models / name
    return produced


def _assay_rows(dataset, dms_id: str):
    rows = dataset[dataset["DMS_id"] == dms_id]
    if rows.empty:
        raise ValueError(f"Assay {dms_id} is absent from the pinned measurements")
    if rows["mutant"].duplicated().any():
        raise ValueError(f"Assay {dms_id} carries duplicate mutant codes upstream")
    return rows


def build_set(
    manifest: dict,
    dataset_dir: Path,
    folds: dict,
    destination: Path,
    *,
    progress=print,
) -> dict:
    """Materialise one Set's visible training split and its physically separate hidden split."""
    import pandas as pd

    dataset = pd.concat(
        [pd.read_parquet(path) for path in sorted(Path(dataset_dir).glob("*.parquet"))],
        ignore_index=True,
    )
    destination = Path(destination)
    research = paths.research_dir(destination)
    hidden = paths.hidden_dir(destination)
    inputs = paths.inputs_dir(destination)
    for directory in (research, hidden, inputs):
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True)

    train_frames, feature_frames, label_frames = [], [], []
    verifier_assays = []
    for entry in sorted(manifest["assays"], key=lambda item: item["assay_id"]):
        dms_id = entry["dms_id"]
        progress(f"{manifest['set']} {entry['assay_id']}")
        published = pd.read_csv(
            Path(folds["singles"]) / f"{dms_id}.csv",
            usecols=["mutant", manifest["selection"]["fold_column"]],
        )
        resolver = FoldResolver(
            position_folds(published["mutant"], published[manifest["selection"]["fold_column"]])
        )
        rows = (
            _assay_rows(dataset, dms_id).sort_values("mutant", kind="stable").reset_index(drop=True)
        )
        is_hidden = pd.Series(resolver.split(rows["mutant"], entry["test_fold"]), dtype=bool)
        frame = pd.DataFrame(
            {
                "assay_id": entry["assay_id"],
                "mutant": rows["mutant"].astype(str),
                "mutated_sequence": rows["mutated_sequence"].astype(str),
                "wildtype_sequence": rows["target_seq"].astype(str),
                "DMS_score": rows["DMS_score"].astype("float64"),
                "DMS_score_bin": rows["DMS_score_bin"].astype("float64"),
            }
        )
        train = frame[~is_hidden.to_numpy()].reset_index(drop=True)
        test = frame[is_hidden.to_numpy()].reset_index(drop=True)
        if len(test) != entry["hidden_mutants"] or len(train) != entry["train_mutants"]:
            raise ValueError(
                f"Assay {entry['assay_id']} split sizes differ from the frozen manifest: "
                f"hidden {len(test)} vs {entry['hidden_mutants']}, "
                f"train {len(train)} vs {entry['train_mutants']}"
            )
        train_frames.append(train)
        feature_frames.append(test)
        label_frames.append(test)
        verifier_assays.append({**entry})

    train_table = pd.concat(train_frames, ignore_index=True)
    test_table = pd.concat(feature_frames, ignore_index=True)
    # Row identifiers are positional in the assay-ordered hidden table, so the verifier can bind a
    # prediction to a measurement without the submission ever seeing a label.
    test_table.insert(0, "row_id", range(1, len(test_table) + 1))

    train_table[RESEARCH_COLUMNS].to_parquet(research / "train.parquet", index=False)
    hidden_inputs_path = hidden / "hidden_inputs.parquet"
    test_table[HIDDEN_FEATURE_COLUMNS].to_parquet(hidden_inputs_path, index=False)
    shutil.copyfile(hidden_inputs_path, inputs / "hidden_inputs.parquet")
    test_table[HIDDEN_LABEL_COLUMNS].to_parquet(hidden / "hidden_labels.parquet", index=False)
    (research / "assays.json").write_text(
        json.dumps(
            {
                "set": manifest["set"],
                "assays": research_view(manifest),
                "columns": RESEARCH_COLUMNS,
                "note": "Assay identifiers are anonymised; upstream names are not part of this task.",
            },
            indent=2,
        )
        + "\n"
    )
    (hidden / "assays.json").write_text(
        json.dumps({"set": manifest["set"], "assays": verifier_assays}, indent=2) + "\n"
    )
    return write_inventory(destination, manifest_module.digest(manifest))


def write_inventory(destination: Path, manifest_sha256: str) -> dict:
    """Digest every produced split file so a trial can detect drift locally.

    The inventory also records the digest of the manifest that produced the tree. A directory built
    for a different assay list therefore fails verification instead of being mounted because it
    happens to sit at the expected path.
    """
    destination = Path(destination)
    assets_dir = destination / "assets"
    inventory = {
        "manifest_sha256": manifest_sha256,
        "files": {
            str(path.relative_to(destination)): {
                "sha256": file_digest(path),
                "bytes": path.stat().st_size,
            }
            for path in sorted(assets_dir.rglob("*"))
            if path.is_file()
        },
    }
    inv_file = paths.inventory_path(destination)
    inv_file.parent.mkdir(parents=True, exist_ok=True)
    inv_file.write_text(json.dumps(inventory, indent=2) + "\n")
    return inventory


def verify_inventory(destination: Path, manifest_sha256: str | None = None) -> None:
    """Re-check a prepared Set against its own inventory and the manifest that produced it."""
    destination = Path(destination)
    inventory = json.loads(paths.inventory_path(destination).read_text())
    recorded = inventory.get("manifest_sha256")
    if manifest_sha256 is not None and recorded != manifest_sha256:
        raise ValueError(
            f"Prepared assets were built from a different assay manifest: {destination}\n"
            f"  task manifest {manifest_sha256}\n  prepared from  {recorded}\n"
            "Re-run this task's prepare_assets.py for the current version."
        )
    for name, record in inventory["files"].items():
        path = destination / name
        if not path.is_file():
            raise ValueError(f"Prepared asset is missing: {path}")
        if file_digest(path) != record["sha256"]:
            raise ValueError(f"Prepared asset changed after preparation: {path}")


def verify_models(root: Path, names=None) -> None:
    root = Path(root)
    models = root / "models" if (root / "models").is_dir() else root
    for name in names or sources.MODELS:
        for path, expected in sources.MODELS[name]["files"].items():
            target = models / name / path
            if not target.is_file():
                raise ValueError(f"Model asset is missing: {target}")
            if file_digest(target) != expected:
                raise ValueError(f"Model asset does not match its pinned digest: {target}")


def main(root: Path, argv=None, *, description: str | None = None) -> int:
    """CLI entry point for downloading and building a ProteinGym task's asset tree."""
    root = Path(root)
    parser = argparse.ArgumentParser(description=description or __doc__)
    add_env_argument(parser)
    parser.add_argument(
        "--assets",
        type=Path,
        help="ProteinGym asset root; defaults to $HYPERVOLVE_ASSETS/tasks/proteingym or user cache",
    )
    parser.add_argument(
        "--skip-models", action="store_true", help="Only build the splits; reuse existing models"
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Re-check an existing asset tree against its digests and exit",
    )
    parser.add_argument("--quiet", action="store_true")
    arguments = parser.parse_args(argv)

    manifest = manifest_module.load(root / "manifest.json")
    progress = (
        (lambda *_: None) if arguments.quiet else (lambda message: print(message, flush=True))
    )

    if arguments.verify_only:
        models_base = paths.models_root(arguments.assets)
        destination = paths.set_root(root.name, arguments.assets)
        verify_models(models_base)
        verify_inventory(destination, manifest_module.digest(manifest))
        print(f"OK {root.name}: prepared assets match their digests ({destination})")
        return 0

    asset_base = paths.asset_root(arguments.assets, writable=True)
    models_base = paths.models_root(arguments.assets, writable=True)
    destination = paths.set_root(root.name, arguments.assets, writable=True)
    shared = paths.SHARED_ASSET_ROOT.resolve()
    for target in (asset_base, models_base, destination):
        if target.is_relative_to(shared):
            raise ValueError(
                f"Refusing to write into read-only shared asset tree: {target}. "
                "Pass --verify-only or specify a writable --assets directory."
            )
    asset_base.mkdir(parents=True, exist_ok=True)
    downloads = prepare_downloads(asset_base, progress=progress)
    if not arguments.skip_models:
        prepare_models(asset_base, progress=progress, models_dir=models_base)
    verify_models(models_base)
    inventory = build_set(
        manifest,
        downloads["dataset_dir"],
        downloads["folds"],
        destination,
        progress=progress,
    )
    shutil.copyfile(root / "manifest.json", destination / "provenance" / "manifest.json")
    shutil.copyfile(
        root / "UPSTREAM_LICENSE.txt", destination / "provenance" / "UPSTREAM_LICENSE.txt"
    )
    totals = manifest["totals"]
    print(
        f"OK {root.name}: {totals['assays']} assays, {totals['train_mutants']} visible and "
        f"{totals['hidden_mutants']} hidden mutants, {len(inventory['files'])} files under "
        f"{destination}"
    )
    return 0

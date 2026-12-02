"""JSON and numeric archive integrity for benchmark datasets and predictions."""

from contextlib import contextmanager
import gzip
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import tarfile
import tempfile
from zipfile import BadZipFile

import numpy as np


def json_bytes(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True,
    ).encode("ascii")


def digest_json(value):
    return hashlib.sha256(json_bytes(value)).hexdigest()


def digest_arrays(arrays):
    digest = hashlib.sha256()
    for name, array in sorted(arrays.items()):
        digest.update(json_bytes((name, array.dtype.str, array.shape)))
        digest.update(memoryview(np.ascontiguousarray(array)).cast("B"))
    return digest.hexdigest()


def is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )


def _unique_keys(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"Duplicate JSON key {key!r}")
        data[key] = value
    return data


def _reject_constant(value):
    raise ValueError(f"Invalid JSON number {value}")


def read_json(path):
    with path.open(encoding="utf-8") as source:
        value = json.load(source, object_pairs_hook=_unique_keys, parse_constant=_reject_constant)
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return value


def write_json(path, value):
    path.write_text(
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def require_keys(value, expected, description):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError(f"{description} requires exactly these fields: {', '.join(sorted(expected))}")


def validate_arrays(arrays, specs, description):
    require_keys(arrays, specs, description)
    for key, (dtype, shape) in specs.items():
        array = arrays[key]
        if not isinstance(array, np.ndarray) or array.dtype != dtype or array.shape != shape:
            raise ValueError(f"{description} {key!r} must be {np.dtype(dtype).name} with shape {shape}")
        if array.dtype.kind == "f" and not np.isfinite(array).all():
            raise ValueError(f"{description} {key!r} contains nonfinite values")


def read_arrays(path, specs):
    try:
        with np.load(path, allow_pickle=False) as archive:
            if len(archive.files) != len(specs) or set(archive.files) != set(specs):
                raise ValueError(f"Unexpected or duplicate arrays in {path.name}")
            arrays = {key: archive[key] for key in specs}
    except (AttributeError, BadZipFile, EOFError, OSError, TypeError, ValueError) as error:
        raise ValueError(f"Cannot load {path.name}: {error}") from error
    validate_arrays(arrays, specs, path.name)
    return arrays


@contextmanager
def publish_directory(destination, *, completion):
    """Stage a flat directory and publish its completion file last, without clobbering."""
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Output already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as stage:
        stage = Path(stage)
        yield stage
        marker = stage / completion
        if not marker.is_file():
            raise RuntimeError(f"Missing completion file {completion}")
        sources = sorted(path for path in stage.iterdir() if path != marker)
        destination.mkdir()
        published = []
        try:
            for source in (*sources, marker):
                target = destination / source.name
                os.link(source, target)
                published.append(target)
        except BaseException:
            for target in published:
                target.unlink()
            try:
                destination.rmdir()
            except OSError:
                pass
            raise



def write_json_atomic(path, value):
    """Write one study record without exposing partial JSON."""
    path = Path(path)
    with tempfile.TemporaryDirectory(prefix=f".{path.name}-", dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        write_json(temporary, value)
        temporary.replace(path)


def file_digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def publish_receipt(stage, identity, output_names):
    """Seal one complete calculation using the same serialization as benchmark datasets."""
    write_json(Path(stage) / "receipt.json", {
        "identity": identity, "files": {name: file_digest(Path(stage) / name) for name in output_names},
    })


def verify_receipt(directory, identity, output_names):
    directory = Path(directory)
    receipt = read_json(directory / "receipt.json")
    require_keys(receipt, {"identity", "files"}, "Calculation receipt")
    if json_bytes(receipt["identity"]) != json_bytes(identity):
        raise ValueError(f"Incompatible calculation identity at {directory}")
    require_keys(receipt["files"], set(output_names), "Calculation receipt files")
    for name, checksum in receipt["files"].items():
        path = directory / name
        if path.is_symlink() or digest_mismatch(path, checksum):
            raise ValueError(f"Damaged calculation artifact: {path}")


def digest_mismatch(path, checksum):
    return not is_sha256(checksum) or not path.is_file() or file_digest(path) != checksum


@contextmanager
def exclusive_study(directory, *, resume):
    """Serialize writers to a native benchmark directory in the Linux runner."""
    import fcntl

    directory = Path(directory)
    if resume and not directory.is_dir():
        raise FileNotFoundError(f"Cannot resume missing study: {directory}")
    if not resume:
        directory.mkdir(parents=True, exist_ok=False)
    with (directory / ".study-lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Study already has an active writer: {directory}") from error
        yield directory


def package_study(directory, destination, *, extra_logs=None):
    """Export stable study artifacts to a new TAR.GZ with verified member hashes."""
    directory, destination = Path(directory).resolve(), Path(destination).resolve()
    if not destination.name.endswith(".tar.gz"):
        raise ValueError("A study archive must use the .tar.gz extension")
    if not directory.is_dir() or destination == directory or directory in destination.parents:
        raise ValueError("The result archive must be outside the existing study directory")
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    roots = [(directory, Path("study"))]
    if extra_logs is not None:
        log_dir = Path(extra_logs).resolve()
        if not log_dir.is_dir() or log_dir == directory or log_dir in directory.parents:
            raise ValueError("Validation logs must identify their own directory")
        roots.append((log_dir, Path("validation")))
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as tmp:
        path = Path(tmp) / destination.name
        checksums = {}
        with tarfile.open(path, "x:gz") as archive:
            for root, prefix in roots:
                for source in sorted(root.rglob("*")):
                    relative = source.relative_to(root)
                    if any(part.startswith(".") for part in relative.parts) or source.is_symlink() or not source.is_file():
                        continue
                    extensions = (".json", ".npz", ".log", ".txt", ".patch") if prefix.name == "study" else (".json", ".log", ".txt")
                    if source.suffix not in extensions:
                        continue
                    name = (prefix / relative).as_posix()
                    if any(character in name for character in ("\n", "\r", "\\")):
                        raise ValueError("Study archive paths must be representable in SHA256SUMS")
                    checksums[name] = file_digest(source)
                    archive.add(source, arcname=name, recursive=False)
            if not any(name.startswith("study/") for name in checksums):
                raise ValueError("No finalized study evidence to archive")
            manifest = "".join(f"{digest}  {name}\n" for name, digest in checksums.items()).encode("utf-8")
            entry = tarfile.TarInfo("SHA256SUMS")
            entry.size = len(manifest)
            archive.addfile(entry, BytesIO(manifest))
        with gzip.open(path, "rb") as stream, tarfile.open(fileobj=stream, mode="r:") as archive:
            for name, expected in checksums.items():
                member = archive.next()
                if member is None or member.name != name or not member.isfile():
                    raise ValueError(f"Missing or invalid study archive entry: {name}")
                with archive.extractfile(member) as contents:
                    if hashlib.file_digest(contents, "sha256").hexdigest() != expected:
                        raise ValueError(f"Damaged study archive entry: {name}")
            member = archive.next()
            if member is None or member.name != "SHA256SUMS" or not member.isfile():
                raise ValueError("Missing study archive checksum manifest")
            with archive.extractfile(member) as contents:
                if contents.read() != manifest:
                    raise ValueError("Damaged study archive checksum manifest")
            if archive.next() is not None:
                raise ValueError("Unexpected entries after the study archive checksum manifest")
            # Read past the TAR end marker so gzip verifies its CRC and size.
            while stream.read(1024 * 1024):
                pass
        os.link(path, destination)

"""Scientific artifact identity, resume integrity and signal boundaries."""

from collections import Counter
import hashlib
import signal
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest

from persona_lab.benchmark.configuration import native_cases
from persona_lab.benchmark.storage import (
    exclusive_study, package_study, publish_directory, publish_receipt, verify_receipt, write_json_atomic,
)


@pytest.mark.parametrize("matrix,seeds,count", [("pilot", (42,), 2), ("full", (42, 43, 44), 36)])
def test_experiment_f_matrix_is_matched_and_exposes_blocked_cases(tmp_path, matrix, seeds, count):
    case_file = tmp_path / "cases.json"
    write_json_atomic(case_file, {"experiment_f": {
        "matrix": matrix, "identity_weight": 1e-6, "expression_weight": 2e-5,
    }})
    args = SimpleNamespace(native_study="configured", native_cases=case_file, seeds=seeds,
                           native_jacobian="columns", native_differentiation_batch=32)
    rows = native_cases(args)
    assert Counter(row.label for row in rows) == dict.fromkeys(("F00", "F10", "F01", "F11"), count)
    match = Counter((row.seed, row.representation, row.visibility, row.camera) for row in rows)
    assert len(match) == count and set(match.values()) == {4}
    assert all(bool(row.blocked_reason) == (row.label in ("F01", "F11")) for row in rows)
    assert all(bool(row.fit_options) == (row.label in ("F10", "F11")) for row in rows)
    assert all(row.views == 3 and row.variables == "joint" and row.jacobian == "columns" and row.experiment_f
               for row in rows)
    write_json_atomic(case_file, {"experiment_f": {"matrix": matrix, "identity_weight": 1e-6}})
    with pytest.raises(ValueError, match="identity_weight and expression_weight"):
        native_cases(args)


def test_calculation_identity_and_archive_have_verifiable_contents(tmp_path):
    study = tmp_path / "study"
    with exclusive_study(study, resume=False):
        fit = study / "fit"
        identity = {"seed": 42, "observations": ["a", "b"]}
        with publish_directory(fit, completion="receipt.json") as stage:
            write_json_atomic(stage / "result.json", {"fit_status": "converged"})
            publish_receipt(stage, identity, ("result.json",))
        write_json_atomic(study / "manifest.json", {
            "fit": "converged", "diagnostics": "interrupted", "remaining": "not_run",
        })
    with pytest.raises(FileExistsError):
        with exclusive_study(study, resume=False):
            raise AssertionError("existing output unexpectedly opened as new")
    with exclusive_study(study, resume=True):
        verify_receipt(fit, identity, ("result.json",))
        with pytest.raises(ValueError, match="Incompatible calculation identity"):
            verify_receipt(fit, identity | {"observations": ["b", "a"]}, ("result.json",))
        with pytest.raises(ValueError, match=r"\.tar\.gz"):
            package_study(study, tmp_path / "result.zip")
        archive_path = tmp_path / "result.tar.gz"
        package_study(study, archive_path)
    with tarfile.open(archive_path, "r:gz") as archive:
        for line in archive.extractfile("SHA256SUMS").read().decode().splitlines():
            sha, name = line.split("  ", 1)
            assert hashlib.sha256(archive.extractfile(name).read()).hexdigest() == sha
        assert "study/.study-lock" not in archive.getnames()
    write_json_atomic(fit / "result.json", {"fit_status": "changed"})
    with pytest.raises(ValueError, match="Damaged calculation artifact"):
        verify_receipt(fit, identity, ("result.json",))


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_cancellation_exits_active_process_without_next_stage(tmp_path, signum):
    script = """
import signal
import sys
from pathlib import Path
from persona_lab.benchmark.scalability_monitoring import StudyInterrupted, study_signals
try:
    with study_signals():
        print('active', flush=True)
        signal.pause()
        Path(sys.argv[1]).touch()
except StudyInterrupted as error:
    print(str(error), flush=True)
    raise SystemExit(error.exit_code)
"""
    next_stage = tmp_path / "next-stage"
    process = subprocess.Popen([sys.executable, "-u", "-c", script, str(next_stage)],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert process.stdout.readline().strip() == "active"
        process.send_signal(signum)
        stdout, stderr = process.communicate(timeout=15)
        assert process.returncode == 128 + signum, stderr
        assert stdout.strip() == signum.name
        assert not next_stage.exists()
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=15)


def test_empty_study_rejected_and_failed_fit_evidence_preserved(tmp_path):
    study = tmp_path / "study"
    study.mkdir()
    archive_path = tmp_path / "empty.tar.gz"
    with pytest.raises(ValueError, match="No finalized study evidence"):
        package_study(study, archive_path)
    assert not archive_path.exists()
    write_json_atomic(study / "manifest.json", {"exit_code": 1, "status": "smoke_failed"})
    write_json_atomic(study / "result.json", {"status": "no_acceptable_step", "final": [1., 2.]})
    archive_path = tmp_path / "failed.tar.gz"
    package_study(study, archive_path)
    with tarfile.open(archive_path, "r:gz") as archive:
        assert "study/result.json" in archive.getnames()
        import json
        assert json.load(archive.extractfile("study/manifest.json"))["exit_code"] == 1
        assert json.load(archive.extractfile("study/result.json"))["status"] == "no_acceptable_step"

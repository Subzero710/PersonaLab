"""Scientific artifact identity, resume integrity and signal boundaries."""

import hashlib
import signal
import subprocess
import sys
from zipfile import ZipFile

import pytest

from persona_lab.benchmark.storage import (
    exclusive_study, package_study, publish_directory, publish_receipt, verify_receipt, write_json_atomic,
)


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
        archive_path = tmp_path / "result.zip"
        package_study(study, archive_path)
    with ZipFile(archive_path) as archive:
        for line in archive.read("SHA256SUMS").decode().splitlines():
            sha, name = line.split("  ", 1)
            assert hashlib.sha256(archive.read(name)).hexdigest() == sha
        assert "study/.study-lock" not in archive.namelist()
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

"""Manuscript numbers must match the committed artefacts they cite."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "verify_claims", ROOT / "paper" / "submission" / "verify_claims.py"
)
verify = importlib.util.module_from_spec(_SPEC)
sys.modules["verify_claims"] = verify
_SPEC.loader.exec_module(verify)


def test_every_manuscript_claim_matches_its_artefact():
    claims, problems = verify.collect()
    manuscript = verify.normalise(verify.MANUSCRIPT.read_text())
    missing = [c.text for c in claims if verify.normalise(c.text) not in manuscript]
    assert not missing
    assert not [p for p in problems if not p.startswith(verify.SKIPPED)]
    assert not [p for p in verify.pdf_problems(claims) if not p.startswith(verify.SKIPPED)]
    assert len(claims) >= 80


def test_a_changed_manuscript_number_is_detected(tmp_path, monkeypatch):
    altered = verify.MANUSCRIPT.read_text().replace("0.008275 AUC", "0.009275 AUC")
    path = tmp_path / "manuscript.md"
    path.write_text(altered)
    monkeypatch.setattr(verify, "MANUSCRIPT", path)
    assert verify.main([]) == 1


def test_committed_register_is_current():
    claims, _ = verify.collect()
    assert verify.REGISTER.read_text() == verify.render(claims)


def test_a_stale_pdf_number_is_detected():
    import shutil

    import pytest

    if shutil.which("pdftotext") is None:
        pytest.skip("pdftotext not installed")
    fake = verify.Claim("x", "number absent from the PDF", "0.987654321 AUC", "test")
    assert verify.pdf_problems([fake])

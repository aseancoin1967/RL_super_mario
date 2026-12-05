"""Tests for packaging and verifying submission archives (`mario_ppo.package`)."""

import json
import subprocess
import zipfile
from pathlib import Path

import pytest
from omegaconf import OmegaConf


def _make_minimal_pdf(path: Path, num_pages: int) -> None:
    """Write a minimal valid PDF with `num_pages` pages (no external libraries needed)."""
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        f"2 0 obj\n<< /Type /Pages /Kids [{' '.join(f'{i + 3} 0 R' for i in range(num_pages))}] /Count {num_pages} >>\nendobj\n".encode(),
    ]
    for i in range(num_pages):
        obj_id = i + 3
        objects.append(f"{obj_id} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>\nendobj\n".encode())

    header = b"%PDF-1.4\n"
    offsets = []
    body = bytearray()
    for obj in objects:
        offsets.append(len(header) + len(body))
        body.extend(obj)
    xref_pos = len(header) + len(body)
    xref = [f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()]
    for off in offsets:
        xref.append(f"{off:010d} 00000 n \n".encode())
    trailer = (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode()
    )
    path.write_bytes(header + bytes(body) + b"".join(xref) + trailer)


def _init_mini_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "mario_ppo").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "configs").mkdir()
    (repo / "mario_ppo" / "evaluate.py").write_text("# eval baseline\n", encoding="utf-8")
    (repo / "mario_ppo" / "env.py").write_text(
        "def make_env(level='1-1', eval_mode=False):\n"
        "    if eval_mode:\n"
        "        return 'eval'\n"
        "    if not eval_mode:\n"
        "        return 'train'\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_dummy.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    (repo / "pyproject.toml").write_text("[project]\nname='mario-ppo'\n", encoding="utf-8")

    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)
    return repo


def _create_submission_files(repo: Path, pdf_pages: int = 4) -> Path:
    run_dir = repo / "runs" / "1-1" / "baseline-s1"
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "config.yaml").write_text("level: '1-1'\n", encoding="utf-8")
    (run_dir / "progress.csv").write_text("global_step,x_pos\n4096,100\n", encoding="utf-8")
    (run_dir / "evals.csv").write_text("global_step,flag_rate\n5001216,1.0\n", encoding="utf-8")
    (run_dir / "checkpoints" / "step_005001216.pt").write_bytes(b"ckpt")
    (repo / "ket-qua-1-1.json").write_text(json.dumps({"level": "1-1", "flag_rate": 1.0}), encoding="utf-8")
    (repo / "1-1.mp4").write_bytes(b"mp4")
    _make_minimal_pdf(repo / "bao-cao.pdf", pdf_pages)
    (repo / "slide.pptx").write_bytes(b"pptx")

    manifest_path = repo / "configs" / "submission.yaml"
    cfg = OmegaConf.create(
        {
            "group_number": 7,
            "report_pdf": "bao-cao.pdf",
            "slides": "slide.pptx",
            "levels": {
                "1-1": {
                    "config": "runs/1-1/baseline-s1/config.yaml",
                    "progress": "runs/1-1/baseline-s1/progress.csv",
                    "evals": "runs/1-1/baseline-s1/evals.csv",
                    "checkpoint": "runs/1-1/baseline-s1/checkpoints/step_005001216.pt",
                    "eval_json": "ket-qua-1-1.json",
                    "video": "1-1.mp4",
                }
            },
        }
    )
    OmegaConf.save(cfg, manifest_path)
    return manifest_path


def test_build_creates_clean_zip_from_committed_files(tmp_path):
    from mario_ppo.package import build_package

    repo = _init_mini_repo(tmp_path)
    manifest = _create_submission_files(repo, pdf_pages=4)

    # Untracked / forbidden files in working tree must be excluded.
    (repo / ".venv" / "Scripts").mkdir(parents=True)
    (repo / ".venv" / "Scripts" / "python.exe").write_bytes(b"exe")
    (repo / ".specify").mkdir()
    (repo / ".specify" / "feature.json").write_text("{}", encoding="utf-8")
    (repo / "private_notes.txt").write_text("secret", encoding="utf-8")

    out_zip = tmp_path / "nhom-7.zip"
    build_package(manifest, out_zip, group="7", repo_dir=repo)

    with zipfile.ZipFile(out_zip) as zf:
        names = set(zf.namelist())
    assert "nhom-7/mario_ppo/evaluate.py" in names
    assert "nhom-7/ket-qua-1-1.json" in names
    assert "nhom-7/results/1-1/step_005001216.pt" in names
    assert "nhom-7/bao-cao.pdf" in names
    assert "nhom-7/slide.pptx" in names
    assert not any(".venv/" in n or "feature.json" in n or "private_notes.txt" in n for n in names)


def test_build_missing_file_fails_unless_allow_partial(tmp_path):
    from mario_ppo.package import build_package

    repo = _init_mini_repo(tmp_path)
    manifest = _create_submission_files(repo, pdf_pages=4)
    (repo / "bao-cao.pdf").unlink()

    out_zip = tmp_path / "nhom-7.zip"
    with pytest.raises(FileNotFoundError, match="bao-cao.pdf"):
        build_package(manifest, out_zip, group="7", repo_dir=repo, allow_partial=False)

    build_package(manifest, out_zip, group="7", repo_dir=repo, allow_partial=True)
    assert out_zip.exists()


def test_build_is_reproducible(tmp_path):
    from mario_ppo.package import build_package

    repo = _init_mini_repo(tmp_path)
    manifest = _create_submission_files(repo, pdf_pages=4)

    z1 = tmp_path / "a.zip"
    z2 = tmp_path / "b.zip"
    build_package(manifest, z1, group="7", repo_dir=repo)
    build_package(manifest, z2, group="7", repo_dir=repo)

    with zipfile.ZipFile(z1) as f1, zipfile.ZipFile(z2) as f2:
        assert sorted(f1.namelist()) == sorted(f2.namelist())


def test_verify_passes_valid_package(tmp_path):
    from mario_ppo.package import build_package, verify_package

    repo = _init_mini_repo(tmp_path)
    manifest = _create_submission_files(repo, pdf_pages=8)
    out_zip = tmp_path / "nhom-7.zip"
    build_package(manifest, out_zip, group="7", repo_dir=repo)

    report = verify_package(
        out_zip,
        baseline_commit="HEAD",
        repo_dir=repo,
        skip_eval=True,
        skip_pytest=True,
    )
    assert report["ok"] is True
    assert report["files_complete"] is True
    assert report["forbidden_clean"] is True
    assert report["eval_invariant_ok"] is True
    assert report["pdf_pages"] == 8


def test_verify_detects_modified_evaluate_and_forbidden_files(tmp_path):
    from mario_ppo.package import build_package, verify_package

    repo = _init_mini_repo(tmp_path)
    manifest = _create_submission_files(repo, pdf_pages=4)
    out_zip = tmp_path / "nhom-7.zip"
    build_package(manifest, out_zip, group="7", repo_dir=repo)

    # Tamper with evaluate.py and inject a forbidden file inside the archive.
    tampered = tmp_path / "tampered.zip"
    with zipfile.ZipFile(out_zip) as src, zipfile.ZipFile(tampered, "w") as dst:
        for info in src.infolist():
            data = src.read(info.filename)
            if info.filename.endswith("mario_ppo/evaluate.py"):
                data = b"# tampered\n"
            dst.writestr(info, data)
        dst.writestr("nhom-7/.specify/feature.json", b"{}")

    report = verify_package(
        tampered,
        baseline_commit="HEAD",
        repo_dir=repo,
        skip_eval=True,
        skip_pytest=True,
    )
    assert report["ok"] is False
    assert report["eval_invariant_ok"] is False
    assert report["forbidden_clean"] is False


def test_verify_fails_when_pdf_exceeds_8_pages(tmp_path):
    from mario_ppo.package import build_package, verify_package

    repo = _init_mini_repo(tmp_path)
    manifest = _create_submission_files(repo, pdf_pages=9)
    out_zip = tmp_path / "nhom-7.zip"
    build_package(manifest, out_zip, group="7", repo_dir=repo)

    report = verify_package(
        out_zip,
        baseline_commit="HEAD",
        repo_dir=repo,
        skip_eval=True,
        skip_pytest=True,
    )
    assert report["ok"] is False
    assert report["pdf_pages"] == 9

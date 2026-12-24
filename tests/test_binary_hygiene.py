"""Gate 3: Binary hygiene, codesign, full-disassembly NEON/reg-31/NaN-safety audit, manifest & privacy scan."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
ARM64_BIN = ROOT / "dist" / "dml_arm64"
C_BIN = ROOT / "dist" / "dml_c"
C_SIMD_BIN = ROOT / "dist" / "dml_c_simd"
MANIFEST = ROOT / "data" / "manifest.json"

PRIVATE_PATH_RE = re.compile(r"/Users/[A-Za-z0-9_.-]+|/Volumes/[A-Za-z0-9_.-]+")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
ALLOWED_EMAIL_DOMAINS = ("users.noreply.github.com",)
TEXT_SUFFIXES = {".py", ".c", ".h", ".sh", ".md", ".json", ".toml", ".txt", ".yml", ".yaml", ".gitattributes"}


def test_binaries_exist_and_size_limit() -> None:
    assert ARM64_BIN.exists(), f"Missing binary: {ARM64_BIN}"
    size = ARM64_BIN.stat().st_size
    assert 4096 < size <= 65_536, f"Binary size {size} B outside (4096, 65536] ceiling"
    assert C_BIN.exists(), f"Missing scalar C baseline: {C_BIN}"
    assert C_SIMD_BIN.exists(), f"Missing matched NEON-C baseline: {C_SIMD_BIN}"


def test_zero_external_symbols() -> None:
    proc = subprocess.run(["nm", "-u", str(ARM64_BIN)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"nm -u exited with {proc.returncode}:\n{proc.stderr}"
    assert proc.stdout.strip() == "", f"Unexpected external symbols:\n{proc.stdout}"


def test_valid_codesign() -> None:
    proc = subprocess.run(["codesign", "-vvv", str(ARM64_BIN)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"codesign -vvv failed:\n{proc.stdout}\n{proc.stderr}"
    combined = proc.stdout + proc.stderr
    assert "valid on disk" in combined and "satisfies its Designated Requirement" in combined


def test_full_disassembly_neon_reg31_and_nan_safety() -> None:
    disasm = subprocess.check_output(["otool", "-tvj", str(ARM64_BIN)], text=True)
    instr_lines = [ln for ln in disasm.splitlines() if re.match(r"^[0-9a-f]{16}\t", ln)]
    assert len(instr_lines) >= 1500, f"Disassembly unexpectedly short: {len(instr_lines)} insns"

    # Zero undecodable instructions across ENTIRE binary
    bad_decode = [ln for ln in instr_lines if ".long" in ln or "<unknown>" in ln]
    assert bad_decode == [], f"Undecodable instructions found:\n{bad_decode[:5]}"

    # Zero `mov x*, xzr` or `mov w*, wzr` across ENTIRE disassembly
    bad_xzr = [ln for ln in instr_lines if re.search(r"\bmov\s+[xw]\d+,\s*[xw]zr\b", ln)]
    assert bad_xzr == [], f"Found unexpected `mov *, xzr/wzr`:\n{bad_xzr}"

    # Zero NaN-swallowing fmaxnm/fminnm across ENTIRE binary
    bad_fmaxnm = [ln for ln in instr_lines if re.search(r"\bf(max|min)nm\b", ln)]
    assert bad_fmaxnm == [], f"Unsafe NaN-swallowing fmaxnm/fminnm found:\n{bad_fmaxnm}"

    # Entry prologue must NEVER contain `mov x*, sp`
    prologue = instr_lines[:24]
    bad_prologue_sp = [ln for ln in prologue if re.search(r"\bmov\s+x\d+,\s*sp\b", ln)]
    assert bad_prologue_sp == [], f"Found forbidden `mov x*, sp` in entry prologue:\n{bad_prologue_sp}"

    # Across ENTIRE binary, ONLY the 2 intentional ADD #0 stack-buffer moves in `_print_f64_17`
    all_mov_sp = [ln for ln in instr_lines if re.search(r"\bmov\s+x\d+,\s*sp\b", ln)]
    assert len(all_mov_sp) == 2, f"Expected exactly 2 printer `mov x*, sp`, found {len(all_mov_sp)}:\n{all_mov_sp}"
    for ln in all_mov_sp:
        word = int(ln.split()[1], 16)
        assert (word & 0xFFFFFFE0) == 0x910003E0, f"Non-ADD encoding for mov x*, sp: {ln}"

    # Genuine 128-bit NEON FP64 SIMD opcodes & hardware monotonic counter
    neon_lines = [ln for ln in instr_lines if re.search(r"\b(fmla|fmls|fmul|fadd|fsub|faddp|dup)\.2d\b", ln)]
    assert len(neon_lines) >= 50, f"Expected >= 50 NEON .2d opcodes, found {len(neon_lines)}"
    assert any("fmla.2d" in ln for ln in neon_lines), "Missing fmla.2d NEON opcode"
    assert any("faddp.2d" in ln for ln in neon_lines), "Missing faddp.2d NEON opcode"
    assert any("dup.2d" in ln for ln in neon_lines), "Missing dup.2d NEON opcode"
    assert "CNTVCT_EL0" in disasm and "CNTFRQ_EL0" in disasm, "Missing CNTVCT_EL0 / CNTFRQ_EL0 timer reads"


def test_pinned_manifest_checksums() -> None:
    meta = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert meta["data_provenance"] == "PRIMARY_PUBLIC_EMPIRICAL"
    assert len(meta["citations"]) >= 3
    for rel_file, info in meta["files"].items():
        p = ROOT / rel_file
        assert p.exists(), f"Missing manifest file {rel_file}"
        raw = p.read_bytes()
        assert len(raw) == info["bytes"], f"Size mismatch for {rel_file}: {len(raw)} != {info['bytes']}"
        sha = hashlib.sha256(raw).hexdigest()
        assert sha == info["sha256"], f"SHA-256 mismatch for {rel_file}: {sha} != {info['sha256']}"


def test_no_private_leaks_and_no_hosted_workflows() -> None:
    assert not (ROOT / ".github" / "workflows").exists(), "Forbidden .github/workflows directory present"

    local_users = {u for u in (os.environ.get("USER", ""), pathlib.Path.home().name) if len(u) >= 3}
    user_res = [re.compile(rf"(?<![A-Za-z0-9_]){re.escape(u)}(?![A-Za-z0-9_])", re.IGNORECASE) for u in local_users]

    leaks: list[str] = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT)
        if rel.parts[0] in {".git", "assets", "__pycache__", ".pytest_cache", ".ruff_cache"}:
            continue
        if rel.parts[0] == "dist":
            raw_bytes = path.read_bytes()
            for pat in (b"/Users/", b"/Volumes/"):
                if pat in raw_bytes:
                    leaks.append(f"{rel}: raw binary contains {pat.decode()}")
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES and path.name != ".gitattributes":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), 1):
            if path.name == "test_binary_hygiene.py" and (
                "PRIVATE_PATH_RE" in line or "EMAIL_RE" in line or '"/Users/"' in line or 'b"/Users/"' in line
            ):
                continue
            m = PRIVATE_PATH_RE.search(line)
            if m:
                leaks.append(f"{rel}:{lineno}: path {m.group(0)}")
            for em in EMAIL_RE.finditer(line):
                addr = em.group(0)
                if not any(addr.lower().endswith("@" + d) for d in ALLOWED_EMAIL_DOMAINS):
                    leaks.append(f"{rel}:{lineno}: email {addr}")
            for ure in user_res:
                if ure.search(line):
                    leaks.append(f"{rel}:{lineno}: local username token")
    assert leaks == [], "Privacy leaks found in repo:\n" + "\n".join(leaks)

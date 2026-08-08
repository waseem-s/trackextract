#!/usr/bin/env python3
"""
Decrypt .trackz files recursively from a directory.

.trackz files are password-protected zip archives produced by the
Telemetry app (which uses zip4j internally). The password follows
the format:

    42-Telemetry.jar!<trackname>

where <trackname> is the filename without the .trackz extension.

Requirements:
    - 7z (p7zip-full / 7zip) — handles AES-256 + any compression method
      Install: sudo apt install 7zip   (or p7zip-full on older distros)
               brew install p7zip      (macOS)

Fallback order:
    1. 7z   subprocess  (AES-256, DEFLATE64, LZMA, etc.)
    2. pyzipper          (AES via WinZip-style, DEFLATE/STORED)
    3. stdlib zipfile     (ZipCrypto, DEFLATE/STORED)

Usage:
    python decrypt_trackz.py <input_directory> [output_directory]

If no output directory is specified, decrypted files are placed in a
'decrypted' subfolder next to each .trackz file.
"""

import os
import shutil
import subprocess
import sys
import zipfile

try:
    import pyzipper
except ImportError:
    pyzipper = None


def get_password(filepath: str) -> str:
    """Derive the zip password from a .trackz filepath."""
    trackname = os.path.splitext(os.path.basename(filepath))[0]
    return f"42-Telemetry.jar!{trackname}"


def _extract_7z(trackz_path: str, output_dir: str, password: str) -> bool:
    """Extract using 7z (best compatibility with zip4j archives)."""
    sevenzip = shutil.which("7z") or shutil.which("7zz") or shutil.which("7za")
    if not sevenzip:
        return False
    try:
        result = subprocess.run(
            [sevenzip, "x", f"-p{password}", f"-o{output_dir}",
             "-aoa", "-bso0", "-bse0", trackz_path],
            capture_output=True,
            timeout=60,
        )
        return result.returncode == 0
    except Exception:
        return False


def _extract_pyzipper(trackz_path: str, output_dir: str, password: str) -> bool:
    """Extract using pyzipper (handles WinZip-style AES)."""
    if pyzipper is None:
        return False
    pwd = password.encode("utf-8")
    try:
        with pyzipper.AESZipFile(trackz_path, "r") as zf:
            zf.extractall(output_dir, pwd=pwd)
        return True
    except Exception:
        pass
    try:
        with pyzipper.ZipFile(trackz_path, "r") as zf:
            zf.extractall(output_dir, pwd=pwd)
        return True
    except Exception:
        return False


def _extract_zipfile(trackz_path: str, output_dir: str, password: str) -> bool:
    """Extract using stdlib zipfile (ZipCrypto only, no AES)."""
    pwd = password.encode("utf-8")
    try:
        with zipfile.ZipFile(trackz_path, "r") as zf:
            zf.extractall(output_dir, pwd=pwd)
        return True
    except Exception:
        return False


def extract_trackz(trackz_path: str, output_dir: str) -> bool:
    """Try every available backend to extract a .trackz file."""
    password = get_password(trackz_path)
    for fn in [_extract_7z, _extract_pyzipper, _extract_zipfile]:
        if fn(trackz_path, output_dir, password):
            return True
    return False


def main():
    if len(sys.argv) < 2:
        print(__doc__.strip())
        sys.exit(1)

    input_dir = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else None

    if not os.path.isdir(input_dir):
        print(f"Error: '{input_dir}' is not a directory.")
        sys.exit(1)

    if not (shutil.which("7z") or shutil.which("7zz") or shutil.which("7za")):
        print("WARNING: 7z not found. Install it for best compatibility:")
        print("  sudo apt install 7zip        (Ubuntu 23.04+)")
        print("  sudo apt install p7zip-full   (older distros)")
        print("  brew install p7zip            (macOS)")
        print()

    found = 0
    success = 0
    failed = []

    for root, _dirs, files in os.walk(input_dir):
        for fname in sorted(files):
            if not fname.lower().endswith(".trackz"):
                continue

            found += 1
            src = os.path.join(root, fname)
            trackname = os.path.splitext(fname)[0]

            if output_dir:
                rel = os.path.relpath(root, input_dir)
                dest = os.path.join(output_dir, rel, trackname)
            else:
                dest = os.path.join(root, "decrypted", trackname)

            os.makedirs(dest, exist_ok=True)

            password = get_password(src)
            print(f"[{found}] {src}")
            print(f"     pw : {password}")

            if extract_trackz(src, dest):
                success += 1
                extracted = os.listdir(dest)
                print(f"     -> {dest}  ({len(extracted)} file(s))")
            else:
                failed.append(src)
                try:
                    os.rmdir(dest)
                except OSError:
                    pass
                print(f"     FAILED")

    print(f"\nDone: {success}/{found} decrypted successfully.")
    if failed:
        print(f"\nFailed files:")
        for f in failed:
            print(f"  {f}")


if __name__ == "__main__":
    main()
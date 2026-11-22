# SPDX-License-Identifier: MPL-2.0
"""Assemble an offline Windows x64 KRUPP updater from release inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile


INPUTS = {
    "python-3.12.10-embed-amd64.zip": "4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3",
    "mido-1.3.3-py3-none-any.whl": "01033c9b10b049e4436fca2762194ca839b09a4334091dd3c34e7f4ae674fd8a",
    "packaging-26.3-py3-none-any.whl": "d7193f7c8e4e93f444fde0262bf90af30e16fa0ad0ad44cb553c87339b23cd1c",
    "python_rtmidi-1.5.8-cp312-cp312-win_amd64.whl": "052c89933cae4fca354012d8ca7248f4f9e1e3f062471409d48415a7f7d7e59e",
}
INSTALLER_SHA = "9e0f7d14b0bf275456de9ea389719faf9ce492b75a0bbcf63bdc1233bbac6ebc"
TOOLS = Path(__file__).resolve().parent
LAUNCH = b'@echo off\r\n"%~dp0runtime\\python.exe" -B "%~dp0update.py" %*\r\nset "kr_result=%errorlevel%"\r\nif "%~1"=="" pause\r\nexit /b %kr_result%\r\n'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, expected):
    data = path.read_bytes()
    if sha(data) != expected:
        raise ValueError(f"Source digest mismatch: {path}")
    return data


def assemble(args):
    target = json.loads((args.target / "TARGET.json").read_text(encoding="utf8"))
    build = json.loads((args.target / "BUILD.json").read_text(encoding="utf8"))
    if (not target["passed"] or build["generation"] != 9 or target["package_sha256"] != build["package_sha256"]
            or (not args.fixture and build["use"] != "selected-candidate")):
        raise ValueError("Expected a matching qualified V9 firmware and build receipt")
    pkg = "firmware/" + build["package"]
    entries = {pkg: checked(args.target / build["package"], build["package_sha256"]),
               "app/fm1_install.py": checked(args.installer, INSTALLER_SHA),
               "LICENSES/MPL-2.0.txt": args.mpl.read_bytes(),
               "Update KRUPP-NEURAL.bat": LAUNCH, "update.py": (TOOLS / "update.py").read_bytes(),
               "source/build_windows_updater.py": Path(__file__).read_bytes(),
               "source/update.py": (TOOLS / "update.py").read_bytes(),
               "source/README.txt": (TOOLS / "README.txt").read_bytes(),
               "README.txt": (TOOLS / "README.txt").read_bytes()}
    if args.source:
        with zipfile.ZipFile(args.source) as archive:
            indexes = [n for n in archive.namelist() if Path(n).name == "FIRMWARE_SOURCE.json"]
            if len(indexes) != 1:
                raise ValueError("Corresponding source must contain one FIRMWARE_SOURCE.json")
            index = json.loads(archive.read(indexes[0]))
            if (index["package_sha256"] != build["package_sha256"] or
                    index["trained_headers"] != build["supplied_exports"]):
                raise ValueError("The source ZIP represents a different firmware or trained export")
        entries["source/KRUPP-NEURAL-corresponding-source.zip"] = args.source.read_bytes()
    elif not args.fixture:
        raise ValueError("Supply the matching firmware source ZIP with --source")
    for name, expected in INPUTS.items():
        path = args.inputs / name
        checked(path, expected)
        prefix = "runtime/" if name.endswith(".zip") else "runtime/Lib/site-packages/"
        with zipfile.ZipFile(path) as archive:
            for member in archive.infolist():
                if member.is_dir():
                    continue
                data = archive.read(member)
                entries[prefix + member.filename] = data
                basename = Path(member.filename).name
                if "license" in basename.lower() or "copying" in basename.lower():
                    entries["LICENSES/" + name.split("-")[0] + "-" + basename] = data
    entries["runtime/python312._pth"] = b"python312.zip\n.\nLib/site-packages\n../app\n../\n"
    manifest = dict(schema="krupp-windows-updater-v1", purpose="fixture" if args.fixture else "release",
                    version=build["version"], firmware=pkg, firmware_sha256=build["package_sha256"],
                    product="FM-1_2912090000", inputs=INPUTS, files={n: sha(b) for n,b in sorted(entries.items())})
    entries["RELEASE.json"] = (json.dumps(manifest,indent=2) + "\n").encode()
    stem = ("FIXTURE-" if args.fixture else "") + f"KRUPP-NEURAL-Windows-Updater-{build['version']}-{build['package_sha256'][:12]}"
    args.output.mkdir(parents=True, exist_ok=True)
    out = args.output / f"{stem}.zip"
    with tempfile.NamedTemporaryFile(dir=args.output, suffix=".zip.tmp", delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for name, data in sorted(entries.items()):
                member = zipfile.ZipInfo(stem + "/" + name, date_time=(2026,1,1,0,0,0))
                member.compress_type = zipfile.ZIP_DEFLATED
                member.create_system = 0
                archive.writestr(member, data)
        temporary.replace(out)
    finally:
        temporary.unlink(missing_ok=True)
    digest = sha(out.read_bytes())
    out.with_suffix(".zip.sha256").write_text(f"{digest}  {out.name}\n",encoding="ascii")
    print(json.dumps(dict(zip=str(out),bytes=out.stat().st_size,files=len(entries),sha256=digest)))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ("target","inputs","installer","mpl","output"):
        p.add_argument("--"+flag,type=Path,required=True)
    p.add_argument("--source",type=Path,help="Matching firmware corresponding-source ZIP")
    p.add_argument("--fixture",action="store_true",help="Build a verification-only package, with installation disabled")
    assemble(p.parse_args())

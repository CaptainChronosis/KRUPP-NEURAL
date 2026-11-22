# SPDX-License-Identifier: MPL-2.0
"""Verify and install the single KRUPP-NEURAL firmware shipped with this release."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parent
PORT_NAMES = re.compile(r"fm[ -]?1|felucca|sinco|xenolith|krupp|\bota\b", re.I)


def verify():
    manifest = json.loads((ROOT / "RELEASE.json").read_text(encoding="utf8"))
    for name, wanted in manifest["files"].items():
        path = ROOT / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != wanted:
            raise ValueError(f"File integrity check failed for {name}")
    sys.path.insert(0, str(ROOT / "app"))
    import fm1_install
    firmware = ROOT / manifest["firmware"]
    product, _, digest = fm1_install.load_package(str(firmware), False)
    if product != manifest["product"] or digest.hex() != manifest["firmware_sha256"]:
        raise ValueError("The firmware identity differs from the release manifest.")
    return manifest, firmware, fm1_install


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="verify files offline and exit")
    modes.add_argument("--info", action="store_true", help="read the connected FM-1 identity")
    modes.add_argument("--install", action="store_true", help="install the bundled firmware after confirmation")
    parser.add_argument("--port", help="exact connected MIDI input name when an existing firmware uses another name")
    opts = parser.parse_args()
    m, firmware, installer = verify()
    print(f"KRUPP-NEURAL {m['version']}   {m['product']}\nSHA-256 {m['firmware_sha256']}")
    if opts.check:
        print(f"Verified {len(m['files'])} files.")
        return 0
    if m["purpose"] != "release":
        print("This packaging fixture supports only the offline file check.")
        return 2
    action = "i" if opts.install else "v" if opts.info else input(
        "\n[V] View connected instrument    [I] Install    [Enter] Quit\n> ").strip().lower()
    if action not in ("i", "v"):
        return 0
    backend = installer.MidoBackend()
    outputs = backend.output_names()
    def selected(name):
        return name.casefold() == opts.port.casefold() if opts.port else PORT_NAMES.search(name)
    ports = [name for name in backend.input_names() if selected(name) and installer.pair_output(name, outputs)]
    if not ports:
        print("No FM-1 USB MIDI port found. Connect one FM-1 using its USB data cable.")
        return 3
    if len(ports) > 1:
        print("Several matching USB ports are present. Connect one FM-1 at a time:")
        print("\n".join(ports))
        return 3
    installer.PORT_RE = re.compile(installer.PORT_RE.pattern + "|" + PORT_NAMES.pattern
                                   + "|" + re.escape(ports[0]), re.I)
    return installer.main((["--info"] if action == "v" else [str(firmware)]) +
                          ["--port", ports[0]], backend=backend)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, ImportError, EOFError) as exc:
        print(f"Update could not proceed: {exc}", file=sys.stderr)
        sys.exit(2)

KRUPP-NEURAL V9 | Windows x64 USB updater

Extract the complete ZIP to a local folder. Connect one compatible FM-1 with a
USB data cable, quit software holding its MIDI ports and double-click
"Update KRUPP-NEURAL.bat". Choose V to read the instrument's identity or I to
install. The installer displays the source and destination identities and asks
for confirmation. Keep the instrument connected through the final restart.
The upstream installer checks the running identity after the write.

For an offline integrity check, open a terminal inside the extracted folder and run
"Update KRUPP-NEURAL.bat" --check

For a supported instrument whose previous firmware gives it a different USB
name, use --info --port "exact input name" first, then --install with the same
port. The installer checks the instrument identity before presenting the write.

This package contains its own Python interpreter and MIDI libraries. It requires
no network connection, elevated privileges or system Python. Save patches from
other instruments using their own backup tools before switching firmware. The
release contains its firmware in firmware/ and its corresponding instrument
source in source/. Component license texts are in LICENSES/.

To reproduce the updater, use the release's source builder and update.py as
siblings, with this README.txt, the qualified target BUILD.json/TARGET.json and
.fwsc, the corresponding instrument source ZIP, the unmodified charlesvestal/fm1-base
tools/fm1_install.py (pinned SHA-256 in the builder), and its MPL-2.0 license.
The four verified runtime input filenames and digests are pinned in the builder.
CPython's embedded amd64 archive is available from python.org's 3.12.10 release
and the exact mido, packaging and python-rtmidi Windows wheels from PyPI.

python build_windows_updater.py --help

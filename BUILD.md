# Build the firmware on Windows

The complete KRUPP application, generated model arrays and firmware configuration are in `firmware/source`. The source manifest binds these files to the .fwsc digest for this release. It records the two public dependency commits and the included overrides for this instrument's platform. No GPU or training corpus is needed for a rebuild.

Install Python 3.12 with Pillow 12.2.0, Git and the JieLi 2.5.3 Windows pi32v2 toolchain. The pinned compiler and SDK resource hashes are in `FIRMWARE_SOURCE.json`. The package includes the three licensed AC79 resources required by the builder.

```powershell
git clone https://github.com/charlesvestal/fm1-base ../fm1-base
git clone https://github.com/hugelton/felucca-bsp ../felucca-bsp
py -3.12 -m pip install Pillow==12.2.0
py -3.12 tools/build_windows.py --fm1-base ../fm1-base --felucca-bsp ../felucca-bsp --toolchain 'C:/JL/pi32'
```

The builder extracts both recorded Git objects into a temporary directory, applies the included platform sources and compiles against the exact trained headers. It prints and compares the SHA-256 of `firmware/source/build/krupp-9.0.0.fwsc`. Keep the release source in a writable directory. The script only builds on the workstation.

The app targets the M-VAVE FM-1 with 360 MHz timing qualification, three HiFi voices or seven GLO voices, and the V9 identity recorded in the manifest. The device platform and board files are MPL-2.0. Font and SDK attribution are included alongside their assets and in `build-support/licenses`. For the vendor toolchain, see the [official FM-1 development instructions](https://github.com/m-vave/fm1_open/tree/4c7496daac04a95ff10d1afdcc8f9ead2dbabc41).

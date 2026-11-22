# KRUPP-NEURAL teacher and learner

This directory traces a single played note from acoustic calibration to a finite-memory recurrent instrument. The optional teacher check builds and exercises the original Faust physical circuits. The learning code is an inspection snapshot of the bench that produced V9. A complete training replay also needs the sealed performance shards, calibration tapes and recorded experiment checkpoints.

## Acoustic teacher

`teacher/atlas.json` gives the 32 measured centroids and 49 triangles. The triangles describe coverage. Read `atlas32_field.py` for the smooth four-nearest-landmark coefficients actually used to control Faust. A landmark supplies six distinct physical specimens. Within each specimen the twelve acoustic parameters and 27 material sends interpolate across the field. The `physical_bank.json` data contains the production fits with paths and recording records removed. The map and bank are rebound to each other after that export.

`body.dsp` uses the Faust physical libraries at 176,400 Hz. `body.cpp` takes an external 44.1 kHz exciter, drives that graph and applies the production decimation filter. `studio.dsp` and `recording.cpp` apply close-microphone coloration and occasional localized resonance chambers. On this teacher the chamber send stays at zero throughout the nominal region. The learner's performance targets were entirely original Faust renders. Calibration recordings supplied measurements only. The included reference register records source revisions and declared licenses without distributing recordings.

With Faust 2.85.5, its standard libraries and C++ headers, clang++ or g++, Python 3.12, NumPy and SciPy installed, compile and smoke-test the teacher using a fresh scratch directory.

```powershell
py -3.12 -m pip install numpy scipy
py -3.12 teacher/check_teacher.py --output ../teacher-build
```

## RNN and learning

Start with `training/v9/field.py`. A 13→64→64→13 parameter generator and local residuals produce six pitch-aware readout fields on the 81-site table. It bakes them into Q12 coefficients. The integer export, register trims and upper-resonance controls are in the deployable firmware's `v7_atlas.h` and `kn9_field.h`. Their filenames reflect the table format's history. The first physical coefficient fit and the heat-dependent soundboard fit have separate objectives.

Read `source/v9/bridge_step.h` alongside `training/v9/topology9.h`. Twelve complex modes, a loss-funded second-harmonic state and the shared scattering network evolve at each sample. `codegen9.py`, `bptt9.cu` and `render9.py` build the forward operator and its reverse-mode derivatives, including delayed responses. `train_body.py`, `register_fit.py`, `train_hot.py` and `deadline_pass.py` show the successive optimization stages. `verification/project_levels.py` contains the bounded register correction evaluated separately from the trained checkpoint. Training used PyTorch, NumPy, SciPy, CUDA/NVRTC, clang, and a private Windows experiment directory.

Deployable weights, application controls and microphone-free emulator playback come from the separate `firmware/source` package. The optional SEL, EDIT and FX toggles alter physical pole allocation, hidden activation projections or soundboard/drive nonlinearity at playback. The sealed learning run used their normal off position.

## Source and attribution

Original instrument and calibration code retains the terms stated in the repository. The Faust compiler and libraries are external dependencies. Their version, included library file hashes and the source identities of the solver and corpus are recorded in `PROVENANCE.json`. The generated `grounded-tables.lib` includes church-bell coefficients drawn from the Faust physical-model tables and generated membrane data. Refer to the source notices in the upstream [Faust libraries](https://github.com/grame-cncm/faustlibraries) and [Faust compiler](https://github.com/grame-cncm/faust).

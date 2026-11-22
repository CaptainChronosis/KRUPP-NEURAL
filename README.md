# KRUPP-NEURAL

Four-control RNN based synth engine for FM-1.

![KRUPP-NEURAL tube and crossbar artwork](docs/card.png)

Hold a key and travel from struck metal through plucked strings to a bowed body or a sung vowel. Thirty-two acoustic landmarks anchor the field. The space between them is playable.

| Control | What it changes |
| --- | --- |
| LATENT X / Y | Where the key excites the field and which resonant body answers. |
| RECURRENT RESONANCE | Body resonance up to the Faust reference at 30. Above 30, the upper modes exchange energy with a shared resonant soundboard. |
| MEMORY SWEEP | A continuous path through six trained realizations of the current position. Park the knob to keep that realization. |

The instrument synthesizes each sample on the FM-1. Six small neural decoders and a quantized spatial correction field set the tuning, excitation gains, damping and pickups of twelve recurrent modes. A four-line scattering circuit returns part of their energy to the upper modes. Hi-Fi runs the voice core at 44.1 kHz with up to three keyed voices. GLO runs it at half rate for up to seven and reconstructs the 44.1 kHz output.

Original Faust performances supplied the learner's audio targets. Acoustic recordings set the reference positions and timbres during teacher calibration. The trained parameters travel in the firmware.

[Windows x64 installer](https://raw.githubusercontent.com/CaptainChronosis/KRUPP-NEURAL/main/downloads/KRUPP-NEURAL-V9-Windows.zip) · [Firmware](https://raw.githubusercontent.com/CaptainChronosis/KRUPP-NEURAL/main/downloads/krupp-9.0.0.fwsc) · [Field manual](docs/Field-manual.pdf) · [Editable manual](docs/Field-manual.md)

[FM-1 source and weights](firmware/source) · [Faust teacher and training code](lab) · [Build notes](BUILD.md)

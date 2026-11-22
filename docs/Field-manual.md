# KRUPP-NEURAL / FIELD MANUAL

## 01 / Operating controls

Set RECURRENT RESONANCE to 30 and MEMORY SWEEP to 32 for nominal operation. Hold a key while advancing LATENT Y. The excitation changes from impact at the upper edge to continuous drive at the lower edge. Retrigger the key when comparing impact transients.

FIELD indicates the operating point and local modal activity. The index on plate 02 lists each acoustic landmark and its nearest integer panel coordinates.

### Control characteristics

**LATENT X / Y** select the resonant body and its excitation. Across the upper edge, X traverses struck bars and membranes. Across the lower edge it traverses bowed strings and air columns. Intermediate positions interpolate the local body coefficients.

**RECURRENT RESONANCE** sets the coupling. From 0 to 30 the body approaches the nominal Faust response. Above 30 the soundboard loads the upper modes. The audible change depends on the energy present in those modes.

**MEMORY SWEEP** interpolates between six stored realizations at the selected X/Y position. In manual operation a stationary setting maintains a fixed blend. The fundamental provides the pitch reference throughout the sweep.

### Intermediate reference settings

```text
  PLUCKED STRINGS                 A COUPLED MEMBRANE
  17 Piano          63 / 45       25 Tabla         87 / 00
     |                               |
     +-- 18 Guitar  75 / 50          +-- 22 Banjo 107 / 30
     |                               |
     +-- 20 Harp    56 / 57          +-- 02 Kettle 127 / 00
```

For the plucked-string triangle, set X/Y to 65 / 51. Repeat a single pitch while approaching each of the three vertices. For the membrane triangle use 107 / 10. Repeat the traverse above resonance 30 to compare the loaded and nominal responses.

## 02 / Acoustic instrument atlas

![32 instrument coordinates and 49 triangles, with numbered X/Y settings](Acoustic-atlas.png)

Coordinates use the 0-127 panel scale. Dots locate 600 held-out recordings by their acoustic features. The lines delimit 49 regions used to score coverage. The Faust teacher interpolates the four nearest landmark parameter sets at each position.

## 03 / Panel switches

```text
         HOME     display          PLAY     drone latch
         ENV      exciter flip     SEL      modal invert
         EDIT     cortex bend      FX       overdrive
         LFO      atlas walk       GLO      voice rate
                       OCT -    /    OCT +
```

**HOME** selects FIELD or CROSSBAR during operation. CROSSBAR indicates decoder activity, modal response, recurrent feedback and the output spectrum and waveform.

**PLAY** engages the local keyboard latch. Press while holding keys to retain a chord, or press before the first key to arm the latch. Release all keys before entering a replacement chord. A second press releases latched keys. **OCT - / +** shifts the local keyboard, latched notes and generated notes by octaves. Incoming MIDI retains its transmitted pitch.

**ENV / Exciter flip** selects the exciter at (1-X, 1-Y) while retaining the resonant body at (X, Y). A bowed force can therefore drive a bell body.

**SEL / Modal invert** mirrors the excitation gains and decay times of the eleven upper modes in frequency order. Mode frequencies and the fundamental remain fixed.

**EDIT / Cortex bend** applies a repeatable mask to the decoder's hidden activations for upper-mode spacing and decay. Releasing the mode restores the standard projection.

**FX / Overdrive** applies bounded nonlinear drive to the exciter, bridge returns and pickup. **GLO** selects half-rate synthesis for increased polyphony. Change rate between phrases.

**PRESET** sets the keyed voice limit. **ALGORITHM** assigns interval layers to each key. Keys and layers share the available voices.

**LFO / Atlas walk** starts the autonomous generator. A decay follower and timeout determine the next gate. X/Y set its center, resonance sets the base coupling, and MEMORY SWEEP governs its range. The last local key supplies the pitch reference. Press LFO again to restore manual control.

## 04 / Signal path

```text
     X,Y ---> six 2 x 32 x 54 decoders      MEMORY SWEEP
                       |                         |
      spatial field -->+--> adjacent-head blend <-+
                                     |
                             body coefficients
                                     v
       note --> exciter ----> 12 recurrent modes ---> pickup
                               ||                 |       |
                               ||  upper partials |       v
                               ++== soundboard ===+    stereo
                                       ^
                              RECURRENT RESONANCE
```

Each of the twelve modes retains two state values between samples. The decoder sets partial spacing, excitation, pickup gain and decay. Above nominal resonance, upper modes drive the shared four-line soundboard and receive its return. The load depends on the current distribution of modal energy.

### Operational checks

**Exciter selection.** Near BOW, repeat a short phrase with ENV off, then on. The attack should change while the body coordinates remain fixed.

**Specimen recall.** With LFO off and X/Y fixed, compare the same note at MEMORY SWEEP 0, 64 and 127. Return to 64 and compare overtone balance and decay.

**Bridge return.** In Hi-Fi mode, hold two notes and advance recurrence from 30 to 105. Release one note and monitor the remaining tone. Use GLO for chords exceeding three keyed voices.

### Firmware installation

Extract the complete Windows updater ZIP. Connect one FM-1 by USB data cable and launch the supplied batch file. Select V to read the instrument identity, then I to install. Maintain the connection until the instrument restarts.

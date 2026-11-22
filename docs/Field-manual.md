# KRUPP-NEURAL / FIELD MANUAL

## 01 / Play the field

Start with RECURRENT RESONANCE at 30 and MEMORY SWEEP at 32. Press a key. Hold it while moving Y from top to bottom to hear a struck attack give way to sustained excitation. On metal and skin, retrigger the key to hear the new attack.

The FIELD screen shows the current position and the body's response to playing. The next page gives an instrument index and the knob values for returning to each measured position.

### Four knobs

**LATENT X / Y** move the exciter and resonant body together. Near the upper edge, small changes of X can turn a hard ringing attack into a broad drum strike. At the lower edge they move between bow pressure and breath.

**RECURRENT RESONANCE** sets the amount of recurrent colour. From 0 to 30 the body approaches its nominal Faust calibration. Above 30 the shared soundboard loads the upper modes. Try 30, then 100 on the same repeated note. The effect depends on which partials the body excites.

**MEMORY SWEEP** moves smoothly between six stored realizations. Both ends are playable. A stationary control recalls the same blend in manual play. Sweep it slowly on a held vowel, or compare repeated strikes at two settings.

### Two routes through the interior

```text
  PLUCKED STRINGS                 A COUPLED MEMBRANE
  17 Piano          63 / 45       25 Tabla         87 / 00
     |                               |
     +-- 18 Guitar  75 / 50          +-- 22 Banjo 107 / 30
     |                               |
     +-- 20 Harp    56 / 57          +-- 02 Kettle 127 / 00
```

For the string route, set X to 65 and Y to 51. This falls near the middle of the piano, guitar and harp triangle. Repeat one pitch as you move toward each vertex. For the membrane route, start at 107 / 10 and play short strikes. Take the same path again with resonance above 30.

## 02 / Acoustic instrument atlas

![32 instrument coordinates and 49 triangles, with numbered X/Y settings](Acoustic-atlas.png)

Follow the numbered positions on a 0-127 knob scale. Small dots locate the 600 held-out recordings from audio alone. Lines join the landmarks that the Faust score traverses. Four nearby landmarks contribute smoothly to each intermediate teacher body.

## 03 / Front panel

```text
         HOME     display          PLAY     drone latch
         ENV      exciter flip     SEL      modal invert
         EDIT     cortex bend      FX       overdrive
         LFO      atlas walk       GLO      voice rate
                       OCT -    /    OCT +
```

**HOME** switches between FIELD and CROSSBAR. Your note continues across the page change. CROSSBAR follows the decoder into the modal bank, recurrent feedback and output analysis.

**PLAY** latches the keys you hold, or arms a latch for the next chord. Lift all fingers and play a new chord to replace it. Press PLAY again to release latched keys. **OCT - / +** transposes the local keyboard and sounding local, latched or generated notes by an octave. Incoming MIDI notes keep their written pitch.

**ENV / Exciter flip** drives the body from the diagonally opposite exciter position. A bowed force can drive a bell body. The body stays under the cursor.

**SEL / Modal invert** reverses the gains and decay times of the eleven upper modes in frequency order. Their frequencies and the fundamental stay in place.

**EDIT / Cortex bend** applies a fixed mask to the decoder's hidden activations for upper-mode spacing and decay. Return the switch to its original position to recover the original projection.

**FX / Overdrive** softens peak excitation and bends the shared pickup and bridge returns. Listen on repeated attacks with resonance above nominal. **GLO** trades internal sample rate for keyed voices. Change it between phrases for a clean transition.

Turn **PRESET** to set the voice limit within the current mode. Turn **ALGORITHM** to layer intervals on one key. Layers draw from the same voice budget as a chord.

**LFO / Atlas walk** starts autonomous playing. A note's decay helps time the next event. X/Y attract the walk toward your chosen neighborhood, resonance sets its starting colour, and MEMORY SWEEP changes the spread. The last local key sets its pitch center. Press LFO again to return to the four manual controls.

## 04 / Under the glass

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

Each resonant mode carries motion from one sample to the next. The learned field sets properties such as partial spacing and decay. At higher resonance the bridge accepts energy from upper modes and returns it to the running body. A lightly struck bell and a bowed string can load the same circuit quite differently.

### Three listening tests

**Body and gesture.** Near BOW, play the same short phrase with ENV off, then on. The opposite-corner exciter changes how the note starts even though the chosen body's coordinates stay put.

**Six realizations.** Turn LFO off. Hold X/Y and resonance still. Play the same note at MEMORY SWEEP 0, 64 and 127, then return to 64. Compare the weight of the upper partials and the length of the tail.

**Shared resonance.** In Hi-Fi, hold two notes with LFO off. Raise resonance from 30 to 105. Release one key and listen to what the remaining note carries. For more simultaneous keys, switch GLO on between phrases.

### Firmware

The Windows updater has an identity check and an install command. Extract the complete ZIP, connect the FM-1 by USB data cable and open the included batch file. Use the identity check before choosing Install. Leave USB connected through restart.

# dreamcast-aica-pac

PAC is a low-bitrate streamed-audio codec for the Dreamcast's AICA sound chip.
The AICA hardware plays its own 4-bit ADPCM, so PAC is a smarter way of producing
those nibbles. It is meant to replace raw 4-bit stereo ADPCM streams, such as
dca3-game's `.APM` radio stations, at roughly a third of the size.

- **Encoder** (offline, Python + C): a 3.4 kHz band split; a 16 kHz mid voice and
  an 8 kHz side voice for the low band; a mono high-band voice with a 16 ms
  intensity-stereo pan. Each block of nibbles is coded with one of 8 codebook
  subsets, picked by trellis search against perceptual noise budgets. Those
  budgets are computed after the playback path, with masking, BMLD and tonality,
  plus extra margin on speech.
- **Bitstream** (`.pac`): Huffman-coded groups of codes in 2 KiB CD-sector
  packets. Code tables are refreshed every 60 s, and every packet is a seek point.
- **ARM7 decoder** (`arm/pacdec.s`): unpacks a `.pac` stream into AICA ADPCM
  nibbles. On the wren7 ARM7DI model with console timing it takes about 8–12% of
  the ARM per stereo stream.
- **DSP program** (`aica_dsp.py`): one 121-step AICA DSP program serves all
  streams. It holds an allpass-sum crossover, an image filter for 16 kHz voices,
  and a treble shelf. It is checked against the caique AICA model.

Measured on the first 10 minutes of two tracks with the default `small` profile:
about 9.2 KB/s on talk radio (16 kHz source) and 15.4 KB/s on music (32 kHz
source). Raw 4-bit stereo ADPCM at 32 kHz is 32 KB/s.

## Usage

Requires Python 3 with numpy and scipy, a C compiler, and ffmpeg for non-WAV
input.

    # encode + simulate: writes OUT.wav (simulated AICA output) and OUT.pac
    ./dreamcast_aica_codec_sim.py INPUT OUT.wav [-p small|medium|high|max] \
        [--start S] [--duration S] [--post clean|radio] [--coder huffman|range] [--no-split]

`--no-split` is a comparison baseline: full-band mid/side voices, with no band
split and no high voice.

### Checks on hardware models

These need [wren7-rtl](https://github.com/skmp/wren7-rtl) and [caique-rtl](https://github.com/skmp/caique-rtl)
(the fpgadc ARM7DI and AICA models), plus the dc-dca3 `arm-eabi` toolchain.

    # ARM7 decoder on wren7: bit-exact nibbles + MCLK per second of audio
    WREN7RUN=.../wren7run DC_ARM_BIN=.../arm-eabi/bin \
        arm/pacdec_image.py OUT.pac [--seconds S] [--start-packet P]

    # build the caique playback harness, then play voices + DSP program on caique
    g++ -O2 -std=c++17 -I$CAIQUE/model/sample-model -I$CAIQUE/model/src \
        -o dsp/play_caique dsp/play_caique.cpp $CAIQUE/model/sample-model/aica_model.cpp
    dsp/caique_check.py INPUT caique.wav [--start S] [--seconds S] [--no-split]

## Files

| file | what |
|---|---|
| `dreamcast_aica_codec_sim.py` | encoder, `.pac` writer/reader, float playback model, metrics, CLI |
| `aica_enc.c` | bit-exact AICA ADPCM decoder and trellis encoder (built on first use via ctypes) |
| `pac_bitstream.c` | `.pac` Huffman and adaptive range-coder packers/unpackers |
| `aica_dsp.py` | DSP filter design (13-bit coefficients), assembler, float reference |
| `arm/pacdec.s`, `arm/pacdec_image.py` | ARM7DI decoder and its wren7 test harness |
| `dsp/play_caique.cpp`, `dsp/caique_check.py` | caique playback harness and comparison |

## License

MIT, see [LICENSE](LICENSE).

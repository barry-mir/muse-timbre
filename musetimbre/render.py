"""MIDI-track rendering shared by the offline renderer and the on-the-fly loader.

``scripts/render_midi.py`` writes renderings to disk; ``OnTheFlyRenderedDataset``
(in ``musetimbre.data_rendered``) renders the same kind of clip inside the dataloader
instead, which avoids storing ~1M wav files.  Both draw (program, SoundFont) combos the
same way and post-process the audio identically; the only difference is that the
on-the-fly path picks its 10 s window from the MIDI note activity *before* rendering,
so it never has to synthesise a whole track.
"""

import random

import numpy as np

SR = 44100
MIN_NOTES = 10
MIN_DURATION = 3.0
CLIP_DURATION = 10.0            # seconds kept per rendering
PREROLL = 1.0                   # rendered before the window so notes held into it sound

GM_CLASSES = {
    range(0, 8): "piano",
    range(8, 16): "chromatic_percussion",
    range(16, 24): "organ",
    range(24, 32): "guitar",
    range(32, 40): "bass",
    range(40, 48): "strings",
    range(48, 56): "ensemble",
    range(56, 64): "brass",
    range(64, 72): "reed",
    range(72, 80): "pipe",
    range(80, 88): "synth_lead",
    range(88, 96): "synth_pad",
    range(96, 104): "synth_fx",
    range(104, 112): "ethnic",
    range(112, 120): "percussive",
    range(120, 128): "sfx",
}

# Programs each track is additionally re-rendered as, covering the major families.
CROSS_INSTRUMENT_PROGRAMS = [0, 25, 40, 56, 73, 65, 48, 19, 4, 30]

# Classes the training loader never uses (non-pitched or heterogeneous).
DROP_CLASSES = frozenset({"percussive", "sfx", "synth_fx", "drums", "sound_effects"})


def get_gm_class(program):
    for r, name in GM_CLASSES.items():
        if program in r:
            return name
    return "unknown"


def track_is_eligible(inst):
    """The offline renderer's filter: pitched, >= MIN_NOTES notes, >= MIN_DURATION long."""
    if inst.is_drum or len(inst.notes) < MIN_NOTES:
        return False
    duration = max(n.end for n in inst.notes) - min(n.start for n in inst.notes)
    return duration >= MIN_DURATION


def draw_combo(program, sf_paths, n_soundfonts=3, n_cross=3, rng=random):
    """One (program, SoundFont) draw, distributed like the offline renderer's combos.

    The offline renderer makes ``n_soundfonts`` renderings with the original program
    (distinct SoundFonts) and ``n_cross`` with substituted programs (random SoundFont);
    drawing one of those combos uniformly gives the same marginal distribution.
    """
    n_orig = min(n_soundfonts, len(sf_paths))
    if rng.random() < n_orig / (n_orig + n_cross):
        return program, rng.choice(sf_paths)
    others = [p for p in CROSS_INSTRUMENT_PROGRAMS if p != program]
    return rng.choice(others), rng.choice(sf_paths)


def loudest_window_start(notes, end_time, clip=CLIP_DURATION, hop=1.0):
    """Start of the ``clip``-second window (1 s grid) with the most note energy.

    Note energy is velocity^2 x overlap duration, a MIDI-side stand-in for the offline
    renderer's "loudest RMS window" that needs no audio.
    """
    if end_time <= clip:
        return 0.0
    starts = np.arange(0.0, end_time - clip + 1e-6, hop)
    on = np.array([n.start for n in notes])
    off = np.array([n.end for n in notes])
    w = np.array([n.velocity for n in notes], dtype=np.float64) ** 2
    best, best_s = -1.0, 0.0
    for s in starts:
        ov = np.clip(np.minimum(off, s + clip) - np.maximum(on, s), 0.0, None)
        e = float((ov * w).sum())
        if e > best:
            best, best_s = e, float(s)
    return best_s


class SynthPool:
    """One fluidsynth synthesizer with every SoundFont loaded once.

    ``pretty_midi.Instrument.fluidsynth`` reloads the SoundFont on every call, which
    costs ~1 s for the larger banks; a dataloader worker keeps one pool for its life.
    """

    def __init__(self, sf_paths, sr=SR):
        import fluidsynth
        self.sr = sr
        self.synth = fluidsynth.Synth(samplerate=float(sr))
        self.sfids = {p: self.synth.sfload(str(p)) for p in sf_paths}

    def render(self, notes, control_changes, program, sf_path, duration):
        """Render ``notes`` (pretty_midi.Note, times relative to 0) for ``duration`` s."""
        synth = self.synth
        chan = 0
        synth.system_reset()
        synth.program_select(chan, self.sfids[sf_path], 0, int(program))
        events = []
        for cc in control_changes:
            if 0.0 <= cc.time < duration:
                events.append((cc.time, 0, cc.number, cc.value))
        for n in notes:
            # note-offs sort before note-ons at the same time (repeated pitches)
            events.append((max(0.0, n.start), 2, n.pitch, n.velocity))
            events.append((max(0.0, n.end), 1, n.pitch, 0))
        events.sort(key=lambda e: (e[0], e[1]))
        out = np.zeros(int(round(duration * self.sr)), dtype=np.float32)
        pos = 0
        for t, kind, a, b in events:
            tgt = min(len(out), int(round(t * self.sr)))
            if tgt > pos:
                out[pos:tgt] = self._samples(tgt - pos)
                pos = tgt
            if kind == 0:
                synth.cc(chan, a, b)
            elif kind == 1:
                synth.noteoff(chan, a)
            else:
                synth.noteon(chan, a, b)
        if pos < len(out):
            out[pos:] = self._samples(len(out) - pos)
        for p in range(128):                      # silence anything still ringing
            synth.noteoff(chan, p)
        return out

    def _samples(self, n):
        s = self.synth.get_samples(n).astype(np.float32).reshape(-1, 2)
        return s.mean(axis=1) / 32768.0


def postprocess(audio, sr=SR):
    """The offline renderer's audio checks and level: None if the clip is unusable."""
    if len(audio) == 0 or np.abs(audio).max() < 0.01:
        return None
    if np.mean(np.abs(audio) < 0.005) > 0.3:
        return None
    rms = np.sqrt(np.mean(audio ** 2) + 1e-10)
    if rms > 1e-8:
        audio = np.clip(audio * 10 ** ((-18 - 20 * np.log10(rms)) / 20), -1.0, 1.0)
    return audio.astype(np.float32)

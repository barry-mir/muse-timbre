"""Rendering of single MIDI tracks, shared by the offline renderer and the on-the-fly loader.

``scripts/render_midi.py`` writes renderings to disk; ``OnTheFlyRenderedDataset`` (in
``musetimbre.data_rendered``) replays a recipe of the same renderings inside the
dataloader instead, so the ~1M wav files never have to be stored.  Both go through
:func:`render_track`, so a recipe replays its corpus sample for sample.
"""

import numpy as np

from musetimbre.pitch.bp_extract import LATENT_FPS
from musetimbre.pitch.pianoroll import midi_to_pianoroll_176

SR = 44100
MIN_NOTES = 10
MIN_DURATION = 3.0
CLIP_DURATION = 10.0            # seconds kept per rendering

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


def get_gm_class(program):
    for r, name in GM_CLASSES.items():
        if program in r:
            return name
    return "unknown"


def render_track(inst, program, synthesizer):
    """Render one MIDI track as ``program`` and keep its loudest 10 s window.

    ``synthesizer`` is a SoundFont path, or ``(fluidsynth.Synth, sfid)`` to reuse an
    already loaded bank.  Returns ``(audio, offset_sec)`` -- audio at -18 dB RMS, and the
    MIDI time of its first sample -- or None when the rendering is unusable.
    """
    import pretty_midi

    solo_midi = pretty_midi.PrettyMIDI()
    solo_inst = pretty_midi.Instrument(program=program)
    solo_inst.notes = inst.notes
    solo_inst.control_changes = inst.control_changes
    solo_midi.instruments.append(solo_inst)

    if isinstance(synthesizer, tuple):
        synth, sfid = synthesizer
        audio = solo_midi.fluidsynth(synthesizer=synth, sfid=sfid)
    else:
        audio = solo_midi.fluidsynth(fs=SR, synthesizer=str(synthesizer))
    if len(audio) == 0 or np.abs(audio).max() < 0.01:
        return None

    # Trim to the active region (250 ms frames above 1% of the peak).
    frame_size = SR // 4
    n_frames = len(audio) // frame_size
    if n_frames == 0:
        return None
    frame_rms = np.array([
        np.sqrt(np.mean(audio[j * frame_size:(j + 1) * frame_size] ** 2))
        for j in range(n_frames)])
    active = np.where(frame_rms > frame_rms.max() * 0.01)[0]
    if len(active) < 4:
        return None
    start_frame = max(0, active[0] - 2)
    end_frame = min(n_frames, active[-1] + 2)
    audio = audio[start_frame * frame_size:end_frame * frame_size]

    if len(audio) < int(MIN_DURATION * SR):
        return None
    if np.mean(np.abs(audio) < 0.005) > 0.3:
        return None

    # Keep the loudest CLIP_DURATION window.
    clip_samples = int(CLIP_DURATION * SR)
    best_start = 0
    if len(audio) > clip_samples:
        best_rms = 0.0
        for k in range(0, len(audio) - clip_samples, SR):
            rms = np.sqrt(np.mean(audio[k:k + clip_samples] ** 2))
            if rms > best_rms:
                best_rms, best_start = rms, k
        audio = audio[best_start:best_start + clip_samples]

    rms = np.sqrt(np.mean(audio ** 2) + 1e-10)
    if rms > 1e-8:
        audio = np.clip(audio * 10 ** ((-18 - 20 * np.log10(rms)) / 20), -1.0, 1.0)
    return audio.astype(np.float32), (start_frame * frame_size + best_start) / SR


def track_roll(inst, offset_sec, n_samples):
    """Ground-truth roll of ``inst`` for the window starting at MIDI time ``offset_sec``."""
    dur = n_samples / SR
    n_roll = max(1, int(round(dur * LATENT_FPS)))
    notes = [(n.start - offset_sec, n.pitch, n.end - n.start) for n in inst.notes]
    return midi_to_pianoroll_176(notes, n_roll, dur)


def as_pcm16(audio):
    """What writing PCM_16 and reading it back yields (the offline corpus's samples)."""
    pcm = np.clip(np.round(audio.astype(np.float64) * 32767), -32768, 32767).astype(np.int16)
    return pcm, pcm.astype(np.float32) / 32768.0


class SynthPool:
    """One fluidsynth synthesizer with every SoundFont loaded once.

    Loading a bank costs up to a second, so a dataloader worker keeps one pool for its
    life; ``system_reset`` between renderings stops any tail leaking into the next one.
    """

    def __init__(self, sf_paths, sr=SR):
        import fluidsynth
        self.synth = fluidsynth.Synth(samplerate=float(sr))
        self.sfids = {str(p): self.synth.sfload(str(p)) for p in sf_paths}

    def get(self, sf_path):
        self.synth.system_reset()
        return self.synth, self.sfids[str(sf_path)]

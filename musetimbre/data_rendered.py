"""Rendered-MIDI half of the training mixture.

Every sample is one MIDI track rendered with one SoundFont (see
``scripts/render_midi.py``), which gives an exact ground-truth piano roll and, across
SoundFonts and GM programs, a very wide range of timbres for the same notes.

For each rendering the loader takes the two end windows of the clip: the louder one
is the target (reconstruction + pitch condition) and the other one is the timbre
reference.  Renderings are ~10 s and crops are 5 s, so the two windows are disjoint --
the reference has the identical timbre but different notes, and there is no content
to copy directly.
"""

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from musetimbre.config import get_config
from musetimbre.pitch.bp_extract import LATENT_FPS, rendered_cache_path
from musetimbre import render
from musetimbre.pitch.pianoroll import binarize_posteriorgram, midi_to_pianoroll_176

SR = 44100
CLIP_SEC = 5.0
CLIP_SAMPLES = int(CLIP_SEC * SR)
PITCH_FRAMES = int(round(CLIP_SEC * LATENT_FPS))   # 54 frames per 5 s crop


def _is_silent(w, thr_db=-40.0):
    return 20.0 * np.log10(np.sqrt(np.mean(w ** 2) + 1e-12) + 1e-12) < thr_db


def _normalize(audio, target_db=-18.0):
    rms = np.sqrt(np.mean(audio ** 2) + 1e-10)
    if rms <= 1e-8:
        return audio
    gain = 10 ** ((target_db - 20 * np.log10(rms)) / 20)
    return np.clip(audio * gain, -1.0, 1.0)


def _slice_window(roll, head, n_frames=PITCH_FRAMES):
    n = roll.shape[1]
    r = roll[:, 0:n_frames] if head else roll[:, max(0, n - n_frames):n]
    if r.shape[1] < n_frames:
        r = np.pad(r, ((0, 0), (0, n_frames - r.shape[1])))
    return r.astype(np.float32)


class RenderedStemDataset(Dataset):
    """Renderings of single MIDI tracks, indexed as (target crop, reference crop)."""

    # Non-pitched / heterogeneous GM families, identified by the track-directory suffix.
    DROP_INSTRUMENTS = frozenset({"percussive", "sfx", "synth_fx", "drums", "sound_effects"})

    def __init__(self, stems_dir=None, bp_cache=None, scan_cache_dir=None,
                 drop_instruments=None):
        cfg = get_config()
        self.stems_dir = Path(stems_dir or cfg.data.rendered_stems_dir)
        self.bp_cache = Path(bp_cache or cfg.data.bp_cache_rendered)
        scan_cache_dir = Path(scan_cache_dir or cfg.data.scan_cache_dir)
        self.drop_instruments = set(self.DROP_INSTRUMENTS if drop_instruments is None
                                    else drop_instruments)

        # Scanning durations over a large rendered corpus is slow, so the surviving
        # file list is cached on disk. Delete the cache file to force a rescan.
        key = hashlib.md5((str(self.stems_dir) + "|" + ",".join(sorted(self.drop_instruments))
                           + f"|{2 * CLIP_SEC:.0f}").encode()).hexdigest()[:12]
        cache_f = scan_cache_dir / f"rendered_{key}.json"
        self.samples = []
        n_skipped = 0
        if cache_f.exists():
            try:
                self.samples = [{"wav": w} for w in json.load(open(cache_f))]
                print(f"  loaded {len(self.samples)} renderings from {cache_f.name}")
            except Exception:
                self.samples = []
        if not self.samples:
            import soundfile as sf
            from concurrent.futures import ThreadPoolExecutor

            candidates = []
            for midi_dir_path in sorted(self.stems_dir.iterdir()):
                if not midi_dir_path.is_dir():
                    continue
                for track_dir in sorted(midi_dir_path.iterdir()):
                    if not track_dir.is_dir():
                        continue
                    parts = track_dir.name.split("_")
                    instr = "_".join(parts[2:]) if len(parts) > 2 else track_dir.name
                    if instr in self.drop_instruments:
                        continue
                    candidates.extend(str(w) for w in track_dir.glob("*.wav"))
            print(f"  scanning durations of {len(candidates)} renderings...")

            def long_enough(w):
                try:
                    info = sf.info(w)
                    return w if (info.frames / info.samplerate) >= (2 * CLIP_SEC) else None
                except Exception:
                    return None

            with ThreadPoolExecutor(max_workers=32) as ex:
                for r in ex.map(long_enough, candidates, chunksize=64):
                    if r is not None:
                        self.samples.append({"wav": r})
            n_skipped = len(candidates) - len(self.samples)
            try:
                scan_cache_dir.mkdir(parents=True, exist_ok=True)
                json.dump([s["wav"] for s in self.samples], open(cache_f, "w"))
            except OSError:
                pass

        def instrument_of(wav_path):
            parts = Path(wav_path).parent.name.split("_")
            return "_".join(parts[2:]) if len(parts) > 2 else Path(wav_path).parent.name

        self.instrument_of = [instrument_of(s["wav"]) for s in self.samples]
        self.instr_to_indices = defaultdict(list)
        for i, ins in enumerate(self.instrument_of):
            self.instr_to_indices[ins].append(i)

        print(f"RenderedStemDataset: {len(self.samples)} renderings >= {2 * CLIP_SEC:.0f}s "
              f"(skipped {n_skipped}), {len(self.instr_to_indices)} instrument families")

    def __len__(self):
        return len(self.samples)

    def _load_roll(self, wav_path):
        """Ground-truth roll written next to the rendering, else the cached posteriorgram."""
        rp = Path(str(wav_path)[:-4] + "_roll.npy")
        if rp.exists():
            try:
                return np.load(rp).astype(np.float32)
            except Exception:
                pass
        cp = rendered_cache_path(wav_path, self.stems_dir, self.bp_cache)
        if cp.exists():
            try:
                return binarize_posteriorgram(np.load(cp).astype(np.float32))
            except Exception:
                return None
        return None

    def __getitem__(self, idx):
        sample = self.samples[idx]
        try:
            full, _ = librosa.load(sample["wav"], sr=SR, mono=True)
        except Exception:
            full = np.zeros(CLIP_SAMPLES, dtype=np.float32)
        item = make_pair(full, lambda: self._load_roll(sample["wav"]))
        return item if item is not None else self[random.randint(0, len(self.samples) - 1)]


def make_pair(full, load_roll):
    """10 s rendering -> (target, reference) crops: the louder end is the target.

    ``load_roll`` returns the (176, T) roll of ``full`` (called only once the audio
    passes its checks).  Returns None when the clip should be redrawn.
    """
    if len(full) < CLIP_SAMPLES:
        full = np.pad(full, (0, CLIP_SAMPLES - len(full)))

    max_start = len(full) - CLIP_SAMPLES
    head = full[0:CLIP_SAMPLES]
    tail = full[max_start:max_start + CLIP_SAMPLES]
    head_is_target = np.mean(head ** 2) >= np.mean(tail ** 2)
    audio_44k, ref_44k = (head.copy(), tail.copy()) if head_is_target else (tail.copy(), head.copy())

    # A silent target teaches the model to emit silence; a silent reference gives
    # the timbre encoder nothing to read. Resample instead.
    if _is_silent(audio_44k) or _is_silent(ref_44k):
        return None

    audio_44k = _normalize(audio_44k)

    roll = load_roll()
    if roll is None:
        return None
    pitch_roll = _slice_window(roll, head_is_target)

    return {
        "audio_44k": torch.from_numpy(np.ascontiguousarray(audio_44k)).float(),
        "pitch_roll": torch.from_numpy(pitch_roll).float(),
        "timbre_wav": torch.from_numpy(np.ascontiguousarray(ref_44k)).float(),
    }


def _scan_midi(path):
    """Eligible tracks of one MIDI file: [(track_idx, program), ...]."""
    import pretty_midi
    try:
        pm = pretty_midi.PrettyMIDI(str(path))
    except Exception:
        return []
    out = []
    for i, inst in enumerate(pm.instruments):
        if not render.track_is_eligible(inst):
            continue
        if render.get_gm_class(inst.program) in render.DROP_CLASSES:
            continue
        span = max(n.end for n in inst.notes) - min(n.start for n in inst.notes)
        if span < 2 * CLIP_SEC:          # the loader needs a full 10 s window
            continue
        out.append((i, inst.program))
    return out


class OnTheFlyRenderedDataset(Dataset):
    """Rendered-MIDI corpus synthesised inside the dataloader instead of read from disk.

    Indexes every eligible track of every MIDI file under ``midi_dir``; each item draws
    a (program, SoundFont) combo the way ``scripts/render_midi.py`` does, renders the
    track's loudest 10 s window with fluidsynth and returns the same head/tail pair as
    :class:`RenderedStemDataset`, with the exact roll taken from the MIDI.
    """

    def __init__(self, midi_dir=None, sf_paths=None, scan_cache_dir=None, n_soundfonts=3):
        cfg = get_config()
        self.midi_dir = Path(midi_dir or cfg.render.midi_dir)
        self.sf_paths = [str(p) for p in (sf_paths or cfg.soundfont_paths) if Path(p).exists()]
        if not self.sf_paths:
            raise RuntimeError(f"no SoundFonts found under {cfg.render.soundfont_dir}")
        self.n_soundfonts = n_soundfonts
        scan_cache_dir = Path(scan_cache_dir or cfg.data.scan_cache_dir)

        midi_files = sorted(str(p) for ext in ("*.mid", "*.midi")
                            for p in self.midi_dir.rglob(ext))
        key = hashlib.md5(("|".join(midi_files)).encode()).hexdigest()[:12]
        cache_f = scan_cache_dir / f"midi_tracks_{key}.json"
        self.samples = None
        if cache_f.exists():
            try:
                self.samples = json.load(open(cache_f))
            except Exception:
                self.samples = None
        if self.samples is None:
            from concurrent.futures import ProcessPoolExecutor
            print(f"  scanning {len(midi_files)} MIDI files for eligible tracks...")
            self.samples = []
            with ProcessPoolExecutor(max_workers=16) as ex:
                for path, tracks in zip(midi_files, ex.map(_scan_midi, midi_files, chunksize=16)):
                    self.samples.extend({"midi": path, "track": t, "program": p}
                                        for t, p in tracks)
            try:
                scan_cache_dir.mkdir(parents=True, exist_ok=True)
                json.dump(self.samples, open(cache_f, "w"))
            except OSError:
                pass
        self._pool = None
        self._pool_pid = None
        print(f"OnTheFlyRenderedDataset: {len(self.samples)} tracks from {len(midi_files)} "
              f"MIDI files, {len(self.sf_paths)} SoundFonts")

    def __len__(self):
        return len(self.samples)

    def _synth(self):
        # Built lazily so each dataloader worker owns its own synthesizer.
        import os
        if self._pool is None or self._pool_pid != os.getpid():
            self._pool = render.SynthPool(self.sf_paths)
            self._pool_pid = os.getpid()
        return self._pool

    def _render(self, sample):
        import pretty_midi
        try:
            inst = pretty_midi.PrettyMIDI(sample["midi"]).instruments[sample["track"]]
        except Exception:
            return None
        program, sf_path = render.draw_combo(sample["program"], self.sf_paths,
                                             n_soundfonts=self.n_soundfonts)
        notes = inst.notes
        w0 = render.loudest_window_start(notes, max(n.end for n in notes))
        r0 = max(0.0, w0 - render.PREROLL)
        w1 = w0 + 2 * CLIP_SEC
        shifted = [pretty_midi.Note(n.velocity, n.pitch, n.start - r0, n.end - r0)
                   for n in notes if n.end > r0 and n.start < w1]
        # Controllers in force at the render start (sustain, volume, expression...)
        # are re-applied at time 0, then the ones inside the window follow.
        last = {}
        ccs = []
        for cc in sorted(inst.control_changes, key=lambda c: c.time):
            if cc.time <= r0:
                last[cc.number] = cc.value
            elif cc.time < w1:
                ccs.append(pretty_midi.ControlChange(cc.number, cc.value, cc.time - r0))
        ccs = [pretty_midi.ControlChange(k, v, 0.0) for k, v in last.items()] + ccs
        try:
            audio = self._synth().render(shifted, ccs, program, sf_path, w1 - r0)
        except Exception:
            return None
        audio = render.postprocess(audio[int(round((w0 - r0) * SR)):][:2 * CLIP_SAMPLES])
        if audio is None:
            return None
        n_roll = int(round(2 * CLIP_SEC * LATENT_FPS))
        roll_notes = [(n.start - w0, n.pitch, n.end - n.start) for n in notes]
        return audio, lambda: midi_to_pianoroll_176(roll_notes, n_roll, 2 * CLIP_SEC)

    def __getitem__(self, idx):
        for _ in range(20):
            out = self._render(self.samples[idx])
            if out is not None:
                item = make_pair(out[0], out[1])
                if item is not None:
                    return item
            idx = random.randint(0, len(self.samples) - 1)
        raise RuntimeError("20 consecutive renderings were unusable; check the SoundFonts")


def build_rendered_dataloader(stems_dir=None, batch_size=2, num_workers=4,
                              distributed=False, rank=0, world_size=1):
    dataset = RenderedStemDataset(stems_dir)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank) if distributed else None
    return DataLoader(dataset, batch_size=batch_size, shuffle=(sampler is None),
                      sampler=sampler, num_workers=num_workers, pin_memory=True,
                      drop_last=True, persistent_workers=(num_workers > 0))

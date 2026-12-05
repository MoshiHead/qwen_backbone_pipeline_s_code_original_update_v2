"""Voice worker: Aiden TTS + ASR with per-word causal prosody (codec_bench/env).

JSONL protocol on stdin/stdout.

  TTS  in : {"op":"tts","id":3,"text":"Sure, let me check."}
       out: {"id":3,"sr":24000,"ms":412,"dur":1.8,"audio_b64":"<wav>"}

  ASR  in : {"op":"asr","id":4,"wav_b64":"<16k mono wav>"}
       out: {"id":4,"text":"check the weather in berlin",
             "words":[{"w":"check","t0":0.12,"t1":0.41,"vec_b64":"<512 f16>"}], "ms":310}

The words carry the pooled causal Mimi vector over exactly the span the trainer uses
(word_start-0.08 .. word_end+0.16). That is what lets a live voice turn use the same
PROSODY-marker prompt shape as training instead of a clean-text fallback.
"""
from __future__ import annotations

import argparse
import gc
import os
import base64
import io
import json
import queue
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

import gpu_monitor

TTS_MODEL = os.environ.get('AIDEN_TTS_MODEL',
                           '/workspace/chroma_duplex_demo/models/qwen3_tts_1.7b_customvoice')
ASR_PATH = os.environ.get('AIDEN_ASR_MODEL',
                          '/workspace/speech_comparison/models/asr_evaluation/'
                          'models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/'
                          'snapshots/0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf')
MIMI_CKPT = os.environ.get('AIDEN_MIMI',
                          '/workspace/speech_comparison/models/personaplex/'
                          'tokenizer-e351c8d8-checkpoint125.safetensors')
MOSHI_SRC = os.environ.get('AIDEN_MOSHI_SRC',
                          '/workspace/speech_comparison/src/personaplex')
SR = 24000
FRAME_RATE = 12.5
MIMI_CHUNK = 1920 * 10
# GPU log names for each request op (logs/gpu/<run>/voice-<lane>.log).
OP_NAMES = {'tts': 'tts: Qwen3-TTS synthesis', 'asr': 'asr: Whisper + Mimi prosody',
            'partial': 'asr: Whisper partial', 'onset': 'prosody: Mimi onset'}
INSTRUCT = ('Lively, warm, conversational American English. Natural pacing, '
            'a slight smile in the voice, clear articulation.')


def wav_bytes(w, sr):
    buf = io.BytesIO()
    sf.write(buf, np.asarray(w, dtype=np.float32).reshape(-1), sr,
             format='WAV', subtype='PCM_16')
    return buf.getvalue()


class Requests:
    """stdin on a thread, so a 'cancel' line is seen while a synthesis is running.

    {"op":"cancel","id":N} aborts request N: immediately if it is the one being
    generated (checked once per 80 ms codec frame), or before it starts if it is queued.
    """

    def __init__(self):
        self.q = queue.Queue()
        self.cancelled = set()
        self.current = None
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except ValueError:
                continue
            if isinstance(req, dict) and req.get('op') == 'cancel':
                if req.get('id') is not None:
                    self.cancelled.add(req['id'])
                continue
            self.q.put(req)
        self.q.put(None)

    def is_cancelled(self):
        return self.current is not None and self.current in self.cancelled

    def __iter__(self):
        while (req := self.q.get()) is not None:
            if isinstance(req, dict):
                yield req


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('lane', choices=('tts', 'input'))
    args = parser.parse_args()
    t0 = time.time()
    # The server stops workers with SIGTERM; exit through atexit so the GPU monitor can
    # log the unload and write this lane's summary. Logs go to files, never stdout.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    mon = gpu_monitor.init(f'voice-{args.lane}')
    requests = Requests()
    fast_report = None
    tts = asr = mimi = None
    gate = None            # neural speech gate, loaded by the input lane only
    gate_status = 'not used'
    Cancelled = type('NeverRaised', (Exception,), {})  # replaced in the TTS lane
    if args.lane == 'tts':
        from qwen_tts import Qwen3TTSModel
        import tts_fast
        Cancelled = tts_fast.Cancelled
        with mon.phase('load', 'tts: Qwen3-TTS 1.7B CustomVoice', path=TTS_MODEL):
            tts = Qwen3TTSModel.from_pretrained(TTS_MODEL, device_map='cuda:0',
                                                dtype=torch.bfloat16,
                                                attn_implementation='sdpa', local_files_only=True)
        mon.register_modules('after load', {'Qwen3-TTS 1.7B CustomVoice': tts})
    else:
        from faster_whisper import WhisperModel
        # CTranslate2 allocates outside torch: probe=True initialises CUDA first so the
        # device-level free-memory delta isolates Whisper's own weights.
        with mon.phase('load', 'asr: faster-whisper large-v3-turbo (CTranslate2)', probe=True,
                       path=ASR_PATH, note='outside torch allocator; see device used delta'):
            asr = WhisperModel(ASR_PATH, device='cuda', compute_type='float16')
        sys.path.insert(0, MOSHI_SRC)
        from moshi.models.loaders import get_mimi
        with mon.phase('load', 'prosody: Mimi codec', path=MIMI_CKPT):
            mimi = get_mimi(Path(MIMI_CKPT), device='cuda')
            mimi.set_num_codebooks(8)
            mimi.eval()
        mon.register_modules('after load', {'Mimi codec': mimi})

    def release():
        """Drop the models at exit so the unload is measured (runs from the monitor's close)."""
        nonlocal tts, asr, mimi, gate
        with mon.phase('unload', f'voice-{args.lane}: all models', probe=False):
            tts = asr = mimi = gate = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    mon.on_exit(release)

    def synthesize(text):
        return tts.generate_custom_voice(text=text, language='English', speaker='Aiden',
                                         instruct=INSTRUCT, max_new_tokens=256,
                                         do_sample=False)

    def synth_batch(texts):
        n = len(texts)
        return tts.generate_custom_voice(text=list(texts), language='English',
                                         speaker=['Aiden'] * n,
                                         instruct=[INSTRUCT] * n,
                                         max_new_tokens=256, do_sample=False)

    @torch.no_grad()
    def prosody(x16):
        """Causal Mimi latents for a finished utterance -> (frames, n)."""
        import librosa
        x24 = librosa.resample(x16, orig_sr=16000, target_sr=SR, res_type='soxr_hq')
        x24 = np.ascontiguousarray(x24, dtype=np.float32)
        try:
            mimi.reset_streaming()
        except ValueError:
            pass
        mimi.streaming_forever(1)
        outs = []
        for i in range(0, len(x24), MIMI_CHUNK):
            c = x24[i:i + MIMI_CHUNK]
            if len(c) < MIMI_CHUNK:
                c = np.pad(c, (0, MIMI_CHUNK - len(c)))
            outs.append(mimi.encode_to_latent(
                torch.from_numpy(np.ascontiguousarray(c))[None, None].cuda(),
                quantize=False)[0].float().cpu())
        try:
            mimi.reset_streaming()
        except ValueError:
            pass
        lat = torch.cat(outs, dim=-1)
        keep = int(len(x16) // 1280)  # only complete 80 ms frames
        return lat[:, :keep].numpy()

    if args.lane == 'tts':
        # Installs the fast code-predictor path (see tts_fast.py) and warms the model;
        # AIDEN_TTS_FAST=off keeps the original Hugging Face generate path.
        with mon.phase('warmup', 'tts: fast path install + warm-up') as info:
            fast_report = tts_fast.install(tts, lambda: synthesize('Hello.'),
                                           os.environ.get('AIDEN_TTS_FAST', 'graph'),
                                           requests.is_cancelled)
            info['mode'] = (fast_report or {}).get('mode')
    else:
        with mon.phase('warmup', 'asr: Whisper + Mimi warm-up'):
            silence = np.zeros(8000, dtype=np.float32)
            list(asr.transcribe(silence, beam_size=1, language='en', word_timestamps=True)[0])
            prosody(silence)
        import speech_gate
        with mon.phase('load', 'speech gate'):
            gate, gate_status = speech_gate.load()
    ready = {'ready': True, 'lane': args.lane, 'warm_s': round(time.time() - t0, 2)}
    if fast_report is not None:
        ready['tts_fast'] = fast_report.get('mode')
    if args.lane == 'input':
        ready['speech_gate'] = gate_status
    print(json.dumps(ready), flush=True)

    def vector(lat):
        return base64.b64encode(lat.mean(axis=1).astype(np.float16).tobytes()).decode()

    for req in requests:
        op, rid = req.get('op'), req.get('id')
        t0 = time.time()
        if rid is not None and rid in requests.cancelled:
            requests.cancelled.discard(rid)
            print(json.dumps({'id': rid, 'error': 'cancelled'}), flush=True)
            continue
        requests.current = rid
        gpu_phase = mon.begin('inference', OP_NAMES.get(op, str(op)), op=op)
        try:
            if args.lane == 'tts' and op == 'tts':
                texts = req.get('texts')
                if texts is None:
                    texts = [req.get('text') or '']
                texts = [t.strip() for t in texts if t and t.strip()]
                if not texts:
                    print(json.dumps({'id': rid, 'error': 'empty'}), flush=True)
                    continue
                try:
                    if len(texts) == 1:
                        # single-clause path is ~2x faster than the list API
                        wavs, sr = synthesize(texts[0])
                    else:
                        wavs, sr = synth_batch(texts)
                except Cancelled:
                    raise
                except Exception:
                    wavs, sr = [synthesize(t)[0][0] for t in texts], SR
                audios = []
                for w in wavs:
                    w = np.asarray(w, dtype=np.float32).reshape(-1)
                    if sr != SR:
                        import torchaudio
                        w = torchaudio.functional.resample(
                            torch.from_numpy(w), sr, SR).numpy()
                    audios.append({'dur': round(len(w) / SR, 3),
                                   'audio_b64': base64.b64encode(wav_bytes(w, SR)).decode()})
                ms = round((time.time() - t0) * 1000, 1)
                dur = sum(a['dur'] for a in audios)
                out = {'id': rid, 'sr': SR, 'audios': audios, 'ms': ms,
                       'rtf': round(ms / 1000 / dur, 3) if dur else None}
                if len(audios) == 1:
                    out.update(audio_b64=audios[0]['audio_b64'], dur=audios[0]['dur'])
                print(json.dumps(out), flush=True)
            elif args.lane == 'input' and op in ('asr', 'onset', 'partial'):
                raw = base64.b64decode(req.get('wav_b64') or '')
                w, sr = sf.read(io.BytesIO(raw), dtype='float32', always_2d=True)
                mono = w.mean(axis=1) if w.shape[1] > 1 else w[:, 0]
                if sr != 16000:
                    import librosa
                    mono = librosa.resample(mono, orig_sr=sr, target_sr=16000)
                mono = np.ascontiguousarray(mono, dtype=np.float32)
                if op == 'onset':
                    lat = prosody(mono)
                    print(json.dumps({'id': rid, 'vec': vector(lat) if lat.shape[1] else None}),
                          flush=True)
                    continue
                gate_info = None
                if op == 'asr' and gate is not None:
                    # Final transcripts create turns, so check for speech before Whisper
                    # sees the audio: on a click or a tone it invents a word instead.
                    gate_info = gate.check(mono)
                    if not gate_info['speech']:
                        print(json.dumps({'id': rid, 'text': '', 'words': [], 'segments': [],
                                          'vad': gate_info, 'ms': round((time.time() - t0) * 1000, 1)}),
                              flush=True)
                        continue
                segs, _ = asr.transcribe(mono, beam_size=1, language='en',
                                          vad_filter=False,
                                          condition_on_previous_text=False,
                                          word_timestamps=op == 'asr')
                segs = list(segs)
                # Confidence detail for the conversation log. Whisper invents
                # "Thank you." / "you" on near-silent audio, and these three numbers
                # are what separates that from real speech. Reported, never acted on.
                detail = [{'text': s.text.strip(), 'start': round(float(s.start), 2),
                           'end': round(float(s.end), 2),
                           'no_speech_prob': round(float(s.no_speech_prob), 4),
                           'avg_logprob': round(float(s.avg_logprob), 4),
                           'compression_ratio': round(float(s.compression_ratio), 3)}
                          for s in segs]
                if op == 'partial':
                    text = ' '.join(s.text.strip() for s in segs if s.no_speech_prob < .6)
                    print(json.dumps({'id': rid, 'text': text, 'segments': detail,
                                      'ms': round((time.time() - t0) * 1000, 1)}), flush=True)
                    continue
                words, pieces = [], []
                for s in segs:
                    for wd in s.words or []:
                        txt = (wd.word or '').strip()
                        if txt:
                            pieces.append(txt)
                            words.append({'w': txt, 't0': float(wd.start),
                                          't1': float(wd.end)})
                text = ' '.join(pieces)
                if words:
                    lat = prosody(mono)
                    nf = lat.shape[1]
                    for wd in words:
                        f0 = max(0, int((wd['t0'] - 0.08) * FRAME_RATE))
                        f1 = min(nf, int((wd['t1'] + 0.16) * FRAME_RATE))
                        if f1 > f0:
                            wd['vec_b64'] = vector(lat[:, f0:f1])
                print(json.dumps({'id': rid, 'text': text, 'words': words,
                                  'segments': detail, 'vad': gate_info,
                                  'ms': round((time.time() - t0) * 1000, 1)}), flush=True)
            elif op == 'ping':
                print(json.dumps({'pong': True}), flush=True)
            else:
                print(json.dumps({'id': rid, 'error': f'unknown op {op}'}), flush=True)
        except Exception as exc:
            print(json.dumps({'id': rid, 'error': 'cancelled' if isinstance(exc, Cancelled)
                              else repr(exc)[:400]}),
                  flush=True)
        finally:
            mon.end(gpu_phase)
            requests.cancelled.discard(rid)
            requests.current = None


if __name__ == '__main__':
    main()

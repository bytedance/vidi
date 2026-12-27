"""
Copyright 2025 Intelligent Editing Team.
"""
import numpy as np
from subprocess import run
from PIL import Image
from decord import VideoReader, cpu


def load_video(file, fps=1., time_range=None, num_threads=0):
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    vr = VideoReader(str(file), ctx=cpu(0), num_threads=num_threads)
    source_fps = vr.get_avg_fps()
    if time_range is None:
        stride = max(1, round(source_fps / fps))
        frame_idx = list(range(0, len(vr), stride))
    else:
        start, end = time_range
        if not np.isfinite(start) or not np.isfinite(end):
            raise ValueError("time_range must have finite endpoints")
        start = max(0, start)
        end = min(len(vr) / source_fps, end)
        if end <= start:
            raise ValueError("time_range must overlap the video")
        # A valid short interval may round to zero samples or start at len(vr).
        idx_s = min(round(start * source_fps), len(vr) - 1)
        idx_e = min(round(end * source_fps), len(vr) - 1)
        num_steps = max(1, round((end - start) * fps))
        frame_idx = np.linspace(idx_s, idx_e, num_steps, dtype=int)
    video = vr.get_batch(frame_idx).asnumpy()
    video = [Image.fromarray(x).convert('RGB') for x in video]
    
    return video


def load_audio(file, sample_rate=16000, time_range=None):
    # follow whisper's audio loading strategy
    # Ref: https://github.com/openai/whisper/blob/main/whisper/audio.py#L25-L62
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-threads", "0",
        "-i", str(file)
    ]
    if time_range is not None:
        cmd += [
            "-ss", f"{time_range[0]:.2f}",
            "-t", f"{time_range[1]-time_range[0]:.2f}"
        ]
    cmd += [
        "-f", "s16le",
        "-ac", "1",
        "-acodec", "pcm_s16le",
        "-ar", str(sample_rate),
        "-"
    ]
    out = run(cmd, capture_output=True, check=True).stdout
    out = np.frombuffer(out, np.int16).flatten().astype(np.float32) / 32768.0

    return out


def process_audio(audio, audio_processor):
    audios = [
        audio[i:i + audio_processor.n_samples]
        for i in range(0, len(audio), audio_processor.n_samples)
    ]
    audios = audio_processor(
        audios, sampling_rate=audio_processor.sampling_rate,
        return_tensors='pt', return_token_timestamps=True
    )
    length = int(audios.num_frames.sum())

    return audios.input_features, length


def get_media_length(file):
    cmd = [
        'ffprobe',
        '-i', str(file),
        '-show_entries', 'format=duration',
        '-v', 'quiet',
        '-of', 'csv=p=0'
    ]

    duration = run(cmd, capture_output=True, check=True).stdout
    duration = float(duration.strip())
    
    return duration
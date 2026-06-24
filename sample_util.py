# pylint: disable=import-error, no-member
from __future__ import (absolute_import, division, print_function,
                         unicode_literals)

__author__ = "Chanwoo Kim(chanwcom@gmail.com)"

# Standard library imports
import glob
import io
import os
from typing import Dict, Optional

# Third-party imports
import numpy as np
import soundfile as sf
import torch
import torchaudio
import webdataset as wds
from transformers import AutoProcessor

processor: Optional[AutoProcessor] = None


def get_processor() -> AutoProcessor:
    """Return the active Wav2Vec2 processor, loading the base one if needed."""
    global processor
    if processor is None:
        processor = AutoProcessor.from_pretrained("facebook/wav2vec2-base")
    return processor

def preprocess_sample(sample: Dict) -> Dict:
    """Preprocess a single raw sample from the WebDataset.

    This function loads the waveform from the raw bytes using soundfile,
    extracts features using the processor's feature extractor, and tokenizes
    the transcript text.

    Args:
        sample (Dict): A dictionary containing keys 'audio' (raw audio bytes)
            and 'text' (transcript bytes).

    Returns:
        Dict: A dictionary with keys:
            - 'input_values': processed audio feature tensor.
            - 'labels': list of token IDs corresponding to the transcript.
    """
    audio_bytes = sample["audio"]
    transcript = sample["text"]

    if isinstance(transcript, bytes):
        transcript = transcript.decode("utf-8")
    transcript = transcript.strip().upper()

    waveform, sampling_rate = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)

    active_processor = get_processor()
    target_sampling_rate = active_processor.feature_extractor.sampling_rate
    if sampling_rate != target_sampling_rate:
        waveform_tensor = torch.from_numpy(waveform)
        waveform = torchaudio.functional.resample(
            waveform_tensor,
            sampling_rate,
            target_sampling_rate
        ).numpy()

    input_values = active_processor(
        waveform,
        sampling_rate=target_sampling_rate
    ).input_values[0]
    labels = active_processor.tokenizer(transcript).input_ids

    return {
        "input_values": input_values,
        "labels": labels,
        "text": transcript,
        "audio": np.asarray(waveform, dtype=np.float32),
        "sampling_rate": target_sampling_rate,
        "meta": sample.get("meta"),
    }


def make_dataset(data_dir: str) -> wds.WebDataset:
    """Create a WebDataset pipeline that loads and preprocesses data shards.

    It reads all shards named 'shard-*.tar' in the given directory,
    extracts 'wav' and 'txt' entries as tuples, converts them into dictionaries,
    and applies the preprocessing function.

    Args:
        data_dir (str): Path to the directory containing dataset shards.

    Returns:
        wds.WebDataset: The prepared dataset pipeline with preprocessing.
    """
    shards = sorted(glob.glob(os.path.join(data_dir, "shard-*.tar")))
    if not shards:
        raise FileNotFoundError(f"No shard-*.tar files found in {data_dir}")

    dataset = (
        wds.WebDataset(shards, shardshuffle=False)
            .to_tuple("audio", "text", "meta")
            .map(lambda sample: {"audio": sample[0], "text": sample[1], "meta": sample[2]})
            .map(preprocess_sample)
    )
    return dataset

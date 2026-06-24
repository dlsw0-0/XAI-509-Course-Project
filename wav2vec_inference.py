# pylint: disable=import-error, no-member
from __future__ import (absolute_import, division, print_function,
                         unicode_literals)

__author__ = "Chanwoo Kim(chanwcom@gmail.com)"

# Standard imports
import os

# Third-party imports
import torch
from transformers import AutoProcessor
from transformers import pipeline

# Custom imports
import sample_util
from evaluate_wer import evaluate_file

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

db_top_dir = os.path.join(SCRIPT_DIR, "dataset")

test_clean_top_dir = os.path.join(db_top_dir, "test-clean")
test_other_top_dir = os.path.join(db_top_dir, "test-other")
model_dir = os.environ.get(
    "MODEL_DIR",
    os.path.join(SCRIPT_DIR, "models", "wav2vec2_maxent")
)

model_name = os.path.basename(os.path.normpath(model_dir))
if model_name.startswith("checkpoint-"):
    model_name = (
        f"{os.path.basename(os.path.dirname(os.path.normpath(model_dir)))}_"
        f"{model_name}"
    )

result_dir = os.environ.get(
    "RESULT_DIR",
    os.path.join(SCRIPT_DIR, "results", model_name)
)
os.makedirs(result_dir, exist_ok=True)

sample_util.processor = AutoProcessor.from_pretrained(model_dir)

# TODO Complete the following parts:
test_clean_dataset = sample_util.make_dataset(test_clean_top_dir)
test_other_dataset = sample_util.make_dataset(test_other_top_dir)

transcriber = pipeline(
    "automatic-speech-recognition",
    model=model_dir,
    tokenizer=model_dir,
    feature_extractor=model_dir,
    device=0 if torch.cuda.is_available() else -1
)
# End of TODO

# Function to write REF/HYP pairs to a file
def write_results(dataset, transcriber, output_file, split_name):
    print(f"Writing {split_name} predictions to: {output_file}")
    count = 0
    with open(output_file, "w", encoding="utf-8") as f:
        for idx, data in enumerate(dataset, start=1):
            count = idx
            ref = data["text"]
            # TODO complete the following part
            hyp = transcriber({
                "array": data["audio"],
                "sampling_rate": data["sampling_rate"]
            })["text"]
            # End of TODO
            f.write(f"REF: {ref}\n")
            f.write(f"HYP: {hyp}\n\n")  # double newline for readability
            if idx % 100 == 0:
                print(f"  processed {idx} utterances for {split_name}")
    print(f"Finished {split_name}: {count} utterances")

# Write test_clean_dataset
print(f"Using model_dir: {model_dir}")
print(f"Using result_dir: {result_dir}")
test_clean_result_path = os.path.join(result_dir, "test_clean_result.txt")
write_results(
    test_clean_dataset,
    transcriber,
    test_clean_result_path,
    "test-clean"
)
evaluate_file(test_clean_result_path)

# Write test_other_dataset
test_other_result_path = os.path.join(result_dir, "test_other_result.txt")
write_results(
    test_other_dataset,
    transcriber,
    test_other_result_path,
    "test-other"
)
evaluate_file(test_other_result_path)

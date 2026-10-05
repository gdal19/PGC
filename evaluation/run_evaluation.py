from __future__ import annotations

import os
import sys
import threading
import time
import pandas as pd
import torch

PROJECT_DIR = "/content/drive/MyDrive/PGC II" if os.path.exists("/content/drive/MyDrive/PGC II") else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Add the project root to sys.path to ensure absolute imports resolve correctly
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from load_all import load_all_datasets
from preprocessing import TextPreprocessor, clean_whitespace_and_newlines
from metrics import compute_bertscore, compute_bleu, compute_rouge
from run_bart import run_bart
from run_pegasus import run_pegasus
from run_t5 import run_t5
from run_lexrank import run_lexrank
from run_textrank import run_textrank


class GPUMonitor:
    """Samples CUDA GPU memory allocation in a background thread during model execution."""

    def __init__(self, interval: float = 0.1) -> None:
        self.interval = interval
        self.samples: list[float] = []
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Starts background sampling if CUDA is available."""
        self.samples = []
        self._stop_event.clear()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            self._thread = threading.Thread(target=self._sample, daemon=True)
            self._thread.start()

    def _sample(self) -> None:
        """Periodically records memory allocated in MB."""
        while not self._stop_event.is_set():
            mem_mb = torch.cuda.memory_allocated() / (1024 * 1024)
            self.samples.append(mem_mb)
            time.sleep(self.interval)

    def stop(self) -> tuple[float, float]:
        """Stops background thread and returns (average_mb, peak_mb)."""
        if self._thread and self._thread.is_alive():
            self._stop_event.set()
            self._thread.join()

        if not self.samples:
            return 0.0, 0.0

        avg_mb = sum(self.samples) / len(self.samples)
        max_mb = max(self.samples)
        return round(avg_mb, 2), round(max_mb, 2)


def run_evaluation() -> None:
    """Runs all summarization techniques against all datasets for both preprocessing forms.

    Saves evaluation results into separate files:
      - results/results_preprocessing1.csv
      - results/results_preprocessing2.csv
    Also logs runtime and GPU consumption to:
      - results/resource_usage.csv
    """
    # 1. Load raw datasets
    raw_datasets = load_all_datasets()

    # Preprocessor 1: Full preprocessing (lowercase, contractions, punctuation, tokenize, lemmatize)
    full_preprocessor = TextPreprocessor(
        lowercase=True,
        expand_contractions=True,
        remove_punctuation=True,
        tokenize=True,
        lemmatize=True,
        remove_stopwords=False,  # Summarizers perform better with stop words kept
        return_string=True,
    )

    # Map preprocessing methods for execution across all techniques
    preprocessing_methods = {
        "preprocessing1": lambda text: full_preprocessor.preprocess(text),
        "preprocessing2": lambda text: clean_whitespace_and_newlines(text),
    }

    # Define model runners dictionary
    runners = {
        "BART": run_bart,
        "Pegasus": run_pegasus,
        "T5": run_t5,
        "LexRank": run_lexrank,
        "TextRank": run_textrank,
    }

    gpu_monitor = GPUMonitor()
    all_resource_metrics: list[dict[str, str | float]] = []
    cnn_example_summaries: dict[str, dict[str, str]] = {}

    # 2. Iterate through each preprocessing method
    for prep_name, prep_fn in preprocessing_methods.items():
        print(
            f"\n========================================\n"
            f"RUNNING EVALUATION FOR: {prep_name.upper()}\n"
            f"========================================"
        )

        # Prepare preprocessed dataset samples for all models using current preprocessing method
        preprocessed_datasets = {}
        for dataset_name, dataset_samples in raw_datasets.items():
            print(f"Preparing '{prep_name}' preprocessed text for '{dataset_name}'...")
            prep_samples = []
            for sample in dataset_samples:
                prep_samples.append({
                    "source": prep_fn(sample["source"]),
                    "reference": sample["reference"],
                })
            preprocessed_datasets[dataset_name] = prep_samples

        results_list = []

        # Iterate through each dataset and technique combination
        for dataset_name in raw_datasets.keys():
            print(
                f"\n----------------------------------------\n"
                f"Evaluating on Dataset: {dataset_name.upper()} ({prep_name})\n"
                f"----------------------------------------"
            )
            references = [sample["reference"] for sample in raw_datasets[dataset_name]]

            for model_name, runner_fn in runners.items():
                print(f"Running technique '{model_name}' on '{dataset_name}' ({prep_name})...")

                # Get dataset samples preprocessed with the active method
                dataset_samples = preprocessed_datasets[dataset_name]

                # Monitor execution time and GPU memory usage
                start_time = time.perf_counter()
                gpu_monitor.start()

                # Generate predictions using the technique
                predictions = runner_fn(dataset_samples)

                # Capture the first sample summary for CNN/DailyMail across models for direct comparison
                if dataset_name == "cnn" and predictions:
                    cnn_example_summaries.setdefault(prep_name, {})[model_name] = predictions[0]

                # Stop GPU monitor and record duration
                avg_gpu_mb, peak_gpu_mb = gpu_monitor.stop()
                elapsed_seconds = round(time.perf_counter() - start_time, 2)

                print(f"Technique '{model_name}' finished in {elapsed_seconds}s (Avg GPU Memory: {avg_gpu_mb} MB, Peak: {peak_gpu_mb} MB)")

                # Track resource usage
                all_resource_metrics.append({
                    "preprocessing": prep_name,
                    "dataset": dataset_name,
                    "technique": model_name,
                    "execution_time_seconds": elapsed_seconds,
                    "gpu_memory_avg_mb": avg_gpu_mb,
                    "gpu_memory_peak_mb": peak_gpu_mb,
                })

                # Compute metrics
                print(f"Computing metrics for '{model_name}' on '{dataset_name}' ({prep_name})...")
                rouge_scores = compute_rouge(predictions, references)
                bert_scores = compute_bertscore(predictions, references)
                bleu_scores = compute_bleu(predictions, references)

                # Tabulate evaluation metrics
                result_row = {
                    "technique": model_name,
                    "dataset": dataset_name,
                    "rouge1": rouge_scores["rouge1"],
                    "rouge2": rouge_scores["rouge2"],
                    "rougeL": rouge_scores["rougeL"],
                    "bertscore_f1": bert_scores["bertscore_f1"],
                    "bleu": bleu_scores["bleu"],
                }
                results_list.append(result_row)

        # Save DataFrame for current preprocessing method into a separate CSV
        df = pd.DataFrame(results_list)
        csv_filename = f"results_{prep_name}.csv"
        csv_path = os.path.join(RESULTS_DIR, csv_filename)
        df.to_csv(csv_path, index=False)
        print(f"\nPreprocessing method '{prep_name}' finished. Results saved to: {csv_path}")

    # 3. Export aggregated resource usage (execution time and GPU consumption) to resource_usage.csv
    resource_df = pd.DataFrame(all_resource_metrics)
    resource_csv_path = os.path.join(RESULTS_DIR, "resource_usage.csv")
    resource_df.to_csv(resource_csv_path, index=False)
    print(f"\nResource tracking completed. Metrics saved to: {resource_csv_path}")

    # 4. Save an example summary from each model and preprocessing method for CNN/DailyMail
    if "cnn" in raw_datasets and raw_datasets["cnn"] and cnn_example_summaries:
        example_file_path = os.path.join(RESULTS_DIR, "example_summaries.txt")
        first_cnn_sample = raw_datasets["cnn"][0]

        with open(example_file_path, "w", encoding="utf-8") as f:
            f.write("=" * 80 + "\n")
            f.write("CNN/DAILYMAIL DATASET - EXAMPLE SUMMARIES BY MODEL AND PREPROCESSING\n")
            f.write("=" * 80 + "\n\n")

            # Write the shared source text and ground-truth reference for comparison
            f.write("--- ORIGINAL SOURCE ARTICLE (SAMPLE 1) ---\n")
            f.write(first_cnn_sample["source"].strip() + "\n\n")

            f.write("--- REFERENCE SUMMARY (GROUND TRUTH) ---\n")
            f.write(first_cnn_sample["reference"].strip() + "\n\n")

            # Write generated summaries grouped by preprocessing technique and model
            for prep_key, model_summaries in cnn_example_summaries.items():
                f.write("=" * 80 + "\n")
                f.write(f"PREPROCESSING TECHNIQUE: {prep_key.upper()}\n")
                f.write("=" * 80 + "\n\n")

                for model_key, summary_text in model_summaries.items():
                    f.write(f"MODEL: {model_key}\n")
                    f.write("-" * 40 + "\n")
                    f.write(f"{summary_text.strip()}\n\n")

        print(f"Example summaries successfully saved to: {example_file_path}")


if __name__ == "__main__":
    run_evaluation()



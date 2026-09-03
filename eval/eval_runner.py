"""Evaluation Benchmark Runner.

Loads labeled test pairs from CSV (resume_id, jd_id, human_label), runs the matcher pipeline,
and computes aggregate Precision@K, Recall@K, NDCG@K, and MRR.

Stage: Stage 5 - Evaluation Pipeline Runner
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd

from config.config_loader import MasterConfig, load_config
from eval.metrics import ndcg_at_k, precision_at_k, recall_at_k
from matching.matcher_pipeline import MatcherPipeline


class EvaluationRunner:
    """Runs evaluation benchmarks against annotated ground truth datasets."""

    def __init__(
        self,
        dataset_path: Optional[str] = None,
        config: Optional[MasterConfig] = None
    ) -> None:
        self.config = config or load_config()
        self.dataset_path = Path(dataset_path or self.config.evaluation.labeled_dataset_path)

    def load_dataset(self) -> pd.DataFrame:
        """Load labeled evaluation dataset from CSV file.

        Expected columns: resume_id, jd_id, human_label
        """
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Evaluation dataset not found at {self.dataset_path}")
        return pd.read_csv(self.dataset_path)

    def evaluate(
        self,
        predicted_rankings_by_jd: Dict[str, List[str]],
        k_values: Optional[List[int]] = None
    ) -> Dict[str, float]:
        """Compute aggregate evaluation metrics across all evaluated Job Descriptions.

        Stage: Stage 5 - Evaluation Benchmark
        """
        k_list = k_values or self.config.evaluation.k_values
        results: Dict[str, float] = {}
        
        # Initialize metrics
        for k in k_list:
            results[f"Precision@{k}"] = 0.0
            results[f"Recall@{k}"] = 0.0
            results[f"NDCG@{k}"] = 0.0
            
        try:
            df = self.load_dataset()
        except FileNotFoundError:
            print("Warning: Dataset not found. Returning zero metrics.")
            return results
            
        if df.empty or not predicted_rankings_by_jd:
            return results

        # Group ground truth by JD
        jd_groups = df.groupby('jd_id')
        num_jds_evaluated = 0
        
        for jd_id, group in jd_groups:
            if jd_id not in predicted_rankings_by_jd:
                continue
                
            predicted_rankings = predicted_rankings_by_jd[jd_id]
            
            # Extract ground truth mapping for this JD
            # Ensure resume_id and human_label are string and int respectively
            ground_truth = {
                str(row['resume_id']): int(row['human_label']) 
                for _, row in group.iterrows()
            }
            
            num_jds_evaluated += 1
            
            for k in k_list:
                p_k = precision_at_k(predicted_rankings, ground_truth, k)
                r_k = recall_at_k(predicted_rankings, ground_truth, k)
                ndcg_k = ndcg_at_k(predicted_rankings, ground_truth, k)
                
                results[f"Precision@{k}"] += p_k
                results[f"Recall@{k}"] += r_k
                results[f"NDCG@{k}"] += ndcg_k
                
        # Average across JDs
        if num_jds_evaluated > 0:
            for key in results:
                results[key] /= num_jds_evaluated
                
        return results

    def print_results_table(self, metrics: Dict[str, float]) -> None:
        """Print a formatted Markdown table of evaluation metrics."""
        print("\n=== Evaluation Results Benchmark ===")
        print("| Metric | Score |")
        print("| :--- | :--- |")
        for k, v in metrics.items():
            print(f"| {k} | {v:.4f} |")
        print("===================================\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Resume-JD Matcher Evaluation")
    parser.add_argument("--dataset", type=str, default="./eval/sample_eval_dataset.csv", help="Path to labeled CSV")
    args = parser.parse_args()

    # Create dummy mock predictions for testing the runner directly
    # In a real scenario, this would run the full pipeline
    mock_predictions = {
        "jd_001": ["res_001", "res_005", "res_002", "res_004", "res_003"],
        "jd_002": ["res_006", "res_008", "res_007"]
    }

    runner = EvaluationRunner(dataset_path=args.dataset)
    metrics = runner.evaluate(predicted_rankings_by_jd=mock_predictions)
    runner.print_results_table(metrics)

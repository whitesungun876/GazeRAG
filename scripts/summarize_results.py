#!/usr/bin/env python
"""
Summarize experiment results
Aggregate all experiment results to experiments/runs/
"""

import argparse
from pathlib import Path
import sys
import json
import pandas as pd
from typing import List, Dict, Any

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from gazerag.eval.reporter import (
    generate_report,
    save_results_json,
    visualize_results,
    compare_experiments,
    generate_summary_statistics
)
from gazerag.utils.logging import setup_logger
from gazerag.utils.paths import get_output_path


def load_results(results_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Load all experiment results"""
    results = {}
    
    for json_file in results_dir.glob("*.json"):
        if json_file.name.endswith("_summary.json"):
            continue
        
        experiment_name = json_file.stem
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            results[experiment_name] = data
    
    return results


def aggregate_metrics(results: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """Aggregate metrics from all experiments"""
    all_results = []
    
    for exp_name, exp_data in results.items():
        if isinstance(exp_data, dict):
            # Handle different result formats
            for method, method_results in exp_data.items():
                if isinstance(method_results, list):
                    for result in method_results:
                        row = {
                            "experiment": exp_name,
                            "method": method
                        }
                        row.update(result.get("metrics", {}))
                        all_results.append(row)
                elif isinstance(method_results, dict):
                    # Already in summary format
                    row = {
                        "experiment": exp_name,
                        "method": method
                    }
                    row.update(method_results)
                    all_results.append(row)
    
    if not all_results:
        return pd.DataFrame()
    
    return pd.DataFrame(all_results)


def main():
    parser = argparse.ArgumentParser(description="Summarize experiment results")
    parser.add_argument(
        "--results-dir",
        type=str,
        default=None,
        help="Results directory (default: experiments/runs)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Summary output path"
    )
    parser.add_argument(
        "--format",
        type=str,
        default="all",
        choices=["json", "csv", "table", "all"],
        help="Output format"
    )
    
    args = parser.parse_args()
    
    # Setup logger
    logger = setup_logger("summarize_results")
    logger.info("Starting to summarize experiment results")
    
    # Determine results directory
    if args.results_dir is None:
        results_dir = get_output_path("runs")
    else:
        results_dir = Path(args.results_dir)
    
    if not results_dir.exists():
        logger.error(f"Results directory does not exist: {results_dir}")
        return
    
    logger.info(f"Loading results directory: {results_dir}")
    
    # Load all results
    results = load_results(results_dir)
    logger.info(f"Loaded {len(results)} experiment results")
    
    # Aggregate metrics
    df = aggregate_metrics(results)
    
    if df.empty:
        logger.warning("No results found to aggregate")
        return
    
    logger.info(f"Aggregated {len(df)} result records")
    
    # Determine output path
    if args.output is None:
        output_dir = get_output_path("runs")
        output_base = output_dir / "summary"
    else:
        output_base = Path(args.output)
    
    output_base.parent.mkdir(parents=True, exist_ok=True)
    
    # Save results
    if args.format in ["json", "all"]:
        json_path = output_base.with_suffix(".json")
        logger.info(f"Saving JSON results to: {json_path}")
        
        summary_data = {
            "experiments": results,
            "aggregated": df.to_dict("records"),
            "statistics": generate_summary_statistics(df, df.columns[2:].tolist())
        }
        
        save_results_json(summary_data, str(json_path))
    
    if args.format in ["csv", "all"]:
        csv_path = output_base.with_suffix(".csv")
        logger.info(f"Saving CSV results to: {csv_path}")
        df.to_csv(csv_path, index=False)
    
    if args.format in ["table", "all"]:
        # Generate summary table
        summary_table = df.groupby(["experiment", "method"]).agg({
            col: ["mean", "std", "min", "max"]
            for col in df.columns
            if col not in ["experiment", "method"] and df[col].dtype in ["float64", "int64"]
        }).round(4)
        
        table_path = output_base.parent / f"{output_base.name}_table.csv"
        logger.info(f"Saving summary table to: {table_path}")
        summary_table.to_csv(table_path)
        
        # Print summary
        print("\n=== Experiment Results Summary ===")
        print(summary_table)
    
    # Generate visualization (if matplotlib available)
    try:
        metrics_to_plot = ["precision", "recall", "f1", "ndcg"]
        available_metrics = [m for m in metrics_to_plot if m in df.columns]
        
        if available_metrics:
            fig_path = output_base.parent / f"{output_base.name}_figures.png"
            logger.info(f"Generating visualization: {fig_path}")
            visualize_results(df, available_metrics, output_path=str(fig_path))
    except Exception as e:
        logger.warning(f"Failed to generate visualization: {e}")
    
    # Compare experiments
    experiment_summary = {}
    for exp_name, exp_data in results.items():
        if isinstance(exp_data, dict):
            for method, method_data in exp_data.items():
                if isinstance(method_data, list) and method_data:
                    # Compute mean values
                    metrics = {}
                    for record in method_data:
                        for key, value in record.get("metrics", {}).items():
                            if isinstance(value, (int, float)):
                                if key not in metrics:
                                    metrics[key] = []
                                metrics[key].append(value)
                    
                    experiment_summary[f"{exp_name}_{method}"] = {
                        k: sum(v) / len(v) if v else 0.0
                        for k, v in metrics.items()
                    }
    
    if experiment_summary:
        comparison_df = compare_experiments(experiment_summary)
        comparison_path = output_base.parent / f"{output_base.name}_comparison.csv"
        logger.info(f"Saving experiment comparison to: {comparison_path}")
        comparison_df.to_csv(comparison_path)
    
    logger.info("Results summarization completed!")


if __name__ == "__main__":
    main()





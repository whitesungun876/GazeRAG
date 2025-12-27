#!/usr/bin/env python
"""
BGE embedding and FAISS index construction
Build dense retrieval index for corpus
"""

import argparse
import yaml
from pathlib import Path
import sys
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from gazerag.dataio import load_corpus
from gazerag.retrieval import DenseRetriever
from gazerag.utils.logging import setup_logger
from gazerag.utils.paths import get_data_path, get_config_path


def main():
    parser = argparse.ArgumentParser(description="Build dense retrieval index")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/retrieval.yaml",
        help="Configuration file path"
    )
    parser.add_argument(
        "--corpus",
        type=str,
        required=True,
        help="Corpus file path"
    )
    parser.add_argument(
        "--index-output",
        type=str,
        default=None,
        help="Index output path (default: data/processed/vector_index)"
    )
    parser.add_argument(
        "--format",
        type=str,
        default="jsonl",
        choices=["json", "jsonl", "txt"],
        help="Corpus file format"
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config_path = get_config_path(args.config)
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    retrieval_config = config.get("retrieval", {})
    embedding_config = retrieval_config.get("embedding", {})
    vector_store_config = retrieval_config.get("vector_store", {})
    
    # Setup logger
    logger = setup_logger("index_dense")
    logger.info(f"Starting to build dense retrieval index: {args.corpus}")
    
    # Load corpus
    logger.info("Loading corpus...")
    corpus_data = load_corpus(args.corpus, format=args.format)
    
    # Extract document content
    corpus = []
    for doc in corpus_data:
        if isinstance(doc, dict):
            corpus.append(doc.get("content", str(doc)))
        else:
            corpus.append(str(doc))
    
    logger.info(f"Loaded {len(corpus)} documents")
    
    # Initialize retriever
    logger.info("Initializing dense retriever...")
    retriever = DenseRetriever(
        model_name=embedding_config.get("model", "BAAI/bge-base-en-v1.5"),
        device=embedding_config.get("device", "cuda"),
        batch_size=embedding_config.get("batch_size", 32),
        max_length=embedding_config.get("max_length", 512)
    )
    
    # Build index
    logger.info("Starting document vectorization...")
    index_output = args.index_output
    if index_output is None:
        index_output = str(get_data_path("processed", "vector_index"))
    
    retriever.build_index(corpus, index_path=index_output)
    logger.info(f"Index construction completed: {index_output}")
    
    # Save corpus index mapping (for retrieving original documents)
    corpus_mapping_path = Path(index_output).parent / "corpus_mapping.json"
    logger.info(f"Saving corpus mapping: {corpus_mapping_path}")
    
    corpus_mapping = [
        {
            "index": i,
            "content": corpus[i],
            "metadata": corpus_data[i].get("metadata", {}) if isinstance(corpus_data[i], dict) else {}
        }
        for i in range(len(corpus))
    ]
    
    with open(corpus_mapping_path, "w", encoding="utf-8") as f:
        json.dump(corpus_mapping, f, indent=2, ensure_ascii=False)
    
    logger.info("Index construction completed!")
    logger.info(f"  - Index file: {index_output}")
    logger.info(f"  - Corpus mapping: {corpus_mapping_path}")
    logger.info(f"  - Document count: {len(corpus)}")


if __name__ == "__main__":
    main()


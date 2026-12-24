"""Shared string constants for PhenoCLUE benchmark and analysis records."""

from __future__ import annotations

# Benchmark families (stored in every record as ``benchmark``).
BENCHMARK_CONCEPT = "phenotype_concept_understanding"
BENCHMARK_DISEASE = "phenotype_to_disease_inference"

# Concept-understanding task names.
TASK_DEFINITION = "definition"
TASK_SYNONYM = "synonym"
TASK_DIRECT_PARENT = "direct_parent"
CONCEPT_TASKS: tuple[str, ...] = (TASK_DEFINITION, TASK_SYNONYM, TASK_DIRECT_PARENT)

# Expression labels for the paired phenotype-to-disease inference task.
EXPRESSION_PREFERRED = "preferred"
EXPRESSION_SYNONYM = "synonym_replaced"
PAIRED_EXPRESSIONS: tuple[str, ...] = (EXPRESSION_PREFERRED, EXPRESSION_SYNONYM)

# Option types recorded in benchmark items.
OPTION_CORRECT = "correct"
DISTRACTOR_SIBLING = "sibling_distractor"
DISTRACTOR_LEXICAL = "lexical_distractor"
DISTRACTOR_RANDOM = "random_distractor"

"""PhenoCLUE: phenotype concept-level understanding evaluation for LLMs.

The package is organised along the pipeline shown in the PhenoCLUE overview:

``knowledge``
    Parse the HPO ontology (definition / synonym / direct parent) and the
    phenotype-disease association data (preferred and synonym-replaced clinical
    profiles plus distractor diseases).
``benchmark``
    Curate evaluable HPO concepts, select sibling / lexical / random
    distractors, and build the two benchmark families:
    phenotype-concept understanding and phenotype-to-disease inference.
``evaluation``
    Resolve model credentials, call OpenAI-compatible chat endpoints with the
    benchmark generation, generic OpenAI-compatible model evaluation with
    answer parsing, and result analysis.
``analysis``
    Score concept-understanding accuracy and phenotype-to-disease prediction
    consistency, then render JSON/Markdown reports.
"""

__version__ = "0.1.0"

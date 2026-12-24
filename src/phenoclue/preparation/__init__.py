"""Dataset preparation steps for the phenotype-to-disease master file.

The three modules implement the upstream chain::

    phenotype.hpoa + hp.json
        -> disease_clinical_descriptions.json        (clinical.py)
        -> disease_clinical_descriptions_with_synonyms.json  (synonyms.py)
        -> disease_clinical_descriptions_with_noise.json     (noise.py)
"""

from phenoclue.preparation.clinical import (
    build_clinical_description_records,
    generate_clinical_description,
    parse_hpoa,
    run_prepare_clinical_descriptions,
)
from phenoclue.preparation.noise import (
    attach_noise_diseases,
    run_prepare_noise_diseases,
)
from phenoclue.preparation.synonyms import (
    apply_synonym_replacements,
    build_replacement_map,
    run_prepare_synonym_profiles,
)

__all__ = [
    "apply_synonym_replacements",
    "attach_noise_diseases",
    "build_clinical_description_records",
    "build_replacement_map",
    "generate_clinical_description",
    "parse_hpoa",
    "run_prepare_clinical_descriptions",
    "run_prepare_noise_diseases",
    "run_prepare_synonym_profiles",
]

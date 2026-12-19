# Medical Concept Understanding Evaluation for LLMs

Code and Data for paper "Concept-level reliability of largelanguage models in biomedicalinformation processing: Anontology-grounded evaluation"

Please uzip data.zip first.

4 JSON datasets built around the Human Phenotype Ontology (HPO) for medical NLP tasks.

---

## 1. `disease_clinical_descriptions_with_noise.json`

| Field | Type | Description |
| --- | --- | --- |
| `database_id` | string | Disease ID, e.g. `"OMIM:619340"` |
| `disease_name` | string | Disease name |
| `clinical_description` | string | Original clinical description text |
| `num_phenotypes` | int | Number of phenotypes |
| `phenotypes` | array | Structured phenotype list |
| `noise_diseases` | array | Similar distractor diseases (rank, index, database_id, disease_name, similarity_score) |
| `clinical_description_replacement` | string | Description with each phenotype label replaced by its `replacement_synonym` |

Each element of `phenotypes`:

| Field | Type | Description |
| --- | --- | --- |
| `hpo_id` | string | HPO term ID, e.g. `"HP:0011097"` |
| `label` | string | HPO label |
| `frequency` | string | Frequency, e.g. `"1/2"`, `"5%"`, or `""` |
| `onset` / `onset_label` | string | Age of onset (raw / label), often `""` |
| `qualifier` | string | Qualifier, usually `""` |
| `aspect` | string | `P` (phenotype), `M`, `I` (inheritance), `C` (course), `H` |
| `evidence` | string | `PCS`, `TAS`, `IEA` |
| `replacement_synonym` | string | Synonym used to replace `label` |
| `dissimilarity_score` | float | 0.0–1.0, dissimilarity between synonym and label |

---

## 2. `hpo_mcq_eval_dataset_lt80.json`

- Each `item`:

| Field | Type | Description |
| --- | --- | --- |
| `question` | string | Synonym MCQ prompt for a term |
| `term_id` / `term` | string | Target HPO ID / label |
| `options` | array | 4 options (see below) |
| `answer_key` | string | Correct option letter, e.g. `"C"` |
| `answer_id` | string | HPO ID of the correct option |

Each option: `text`, `type` (`correct` / `token_distractor` / `sibling_distractor` / `random_distractor`), `id`, `source`, `key` (`A`–`D`).

---

## 3. `hpo_isa_eval_dataset.json`

Same structure as #2, but the task is **hypernym selection**:

- `question` asks for the most accurate *hypernym*
- Correct option `source` is `parent_distractor`

All other fields are identical to #2.

---

## 4. `hpo_DefRetrievel_eval_dataset.json`

| Field | Type | Description |
| --- | --- | --- |
| `context_candidates` | array | Candidate definition docs, each `{id, definition, score}` |
| `correct_context_order_number` | int | 1-based index of the correct definition |
| `context_in_prompt` | string | Retrieval prompt embedding the numbered documents |


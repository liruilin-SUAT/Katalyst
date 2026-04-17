## Data Processing: UniProt Protein Comments Extraction

This section describes the workflow for extracting structured protein annotation data from the UniProtKB (Swiss-Prot) raw database for downstream tasks.
1. Data Source
- URL：https://ftp.uniprot.org/pub/databases/uniprot/previous_releases/release-2025_03/knowledgebase/uniprot_sprot-only2025_03.tar.gz
- Source File: uniprot_sprot.dat
- Release Version: 2025_03
- MD5 Checksum: 02816e81e2591b399555a8528cc522f1
- Description: The primary source is the Swiss-Prot knowledgebase, which contains manually curated, high-quality protein sequence and functional information.

2. Preprocessing & Extraction

The text data stored in *_protein_comments.json is programmatically extracted from the original .dat file. The extraction logic focuses on converting semi-structured flat files into machine-readable JSON format.

- Extraction Target: Specific focus on the CC (Comments) lines, specifically the FUNCTION and CATALYTIC ACTIVITY sections.

- Processing: text_preprocess.ipynb
    

3. Output Datasets

The processed files are located in the text_datasets/uniprot_text/ directory:
File Name	Description
train_protein_comments.json	Training set containing extracted functional annotations for model fine-tuning.
test_protein_comments.json	Test set used for evaluating model performance on protein-text generation.

4. Directory Structure

```angular2html
project_root/ 
└── text_datasets/
    |── uniprot_sprot.dat                # Raw database file
    └── uniprot_text/
        ├── train_protein_comments.json  # Processed training data
        ├── test_protein_comments.json   # Processed testing data
        ├── function_text/               # Grouped functional descriptions
        └── calaytic_text/               # Grouped catalytic activity data
```


## LLM Generation: Enzyme Functional Annotation

This stage involves generating synthetic or augmented functional descriptions for enzymes using Large Language Models (LLMs). The goal is to produce detailed, high-quality biological text based on specific protein prompts.
1. Generation Framework

- Model: Qwen3-max (via API)

- Input Configuration:

  - Prompt Template: protein_prompt_3_s.txt — This file contains the structured instructions and context used to guide the LLM.

  - Environment: API credentials (API Keys) are securely managed within the .env file.

- Script: gen_prompt.py — The execution script that handles API calls, manages rate limits, and parses the model responses.

2. Sample JSON Format

```json

{
  "FUNCTION": "...",
  "CATALYTIC_ACTIVITY": "...",
  "COFACTOR": "...",
  "ACTIVITY_REGULATION": "..."
}

```

3. Output Datasets
The process generates four distinct JSON files based on the attribute and the dataset split (from description_prompt_3_s_clean_all.json):


|Output File|    Extracted Dimension     |  Subset |
| :--- |:--------------------------:|--------:|
|train_protein_func_comments_clean.json|          FUNCTION          |	Training |
|test_protein_func_comments_clean.json|     	FUNCTION|	Testing |      
|train_protein_cata_comments_clean.json|	CATALYTIC_ACTIVITY|	Training |
|test_protein_cata_comments_clean.json|	CATALYTIC_ACTIVITY| Testing |

## Text Encoder
see tests/text_model/test_text2vec.py file
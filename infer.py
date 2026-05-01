import torch
import numpy as np
from torch.utils.data import Dataset
from scipy.stats import spearmanr
from sklearn.metrics import mean_squared_error, r2_score
import pickle
import json
import os
import re
from tqdm import tqdm
from typing import Union
from copy import deepcopy
import pandas as pd
import esm
from esm.data import BatchConverter, MSABatchConverter
from models.build_vocab import WordVocab
from models.model import Katalyst
from models.text_model import ProteinDesEmbed

# TEST_MASK = np.asarray([True, True, True, True]) 
TEST_MASK = np.asarray([True, True, True, True])

def func_text_clean(text: str) -> str:
    clean = text
    pattern = r'\{ECO:[^}]+\}.'
    if clean.startswith("FUNCTION:"):
        clean = re.sub("FUNCTION:", '', clean).strip()
        clean = re.sub(pattern, '', clean).strip()
    return clean

def predict(
    checkpoint_path: str,
    data: Union[list, np.ndarray, Dataset],
    mode_mask = TEST_MASK,
    ) -> tuple[list, list]:

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    ckpt_path = os.path.join(checkpoint_path, "concat_best_checkpoint.pth")
    if not os.path.exists(ckpt_path):
        raise ValueError("Please provide a checkpoint path for loading the models.")

    aux_lambda = 0.7
    pred_lambda = 0.2
    contrast_lambda = 0.1
    model = Katalyst(device=device, batch_size=1, nhead=8, nhid=1024,
                     nlayers=4, gcn_hidden=512, dropout=0.2, aux_lambda=aux_lambda,
                     pred_lambda=pred_lambda, contrast_lambda=contrast_lambda, mode="test"
                     ).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.test_mask = mode_mask
    model.eval()
    
    predicted_values = []
    
    with torch.no_grad():
        for batch_idx, data in tqdm(enumerate(data), total=len(data), desc="Testing"):
            *_, predicted_kcats = model(data)
            predicted_list = [predicted_kcat[0] for predicted_kcat in predicted_kcats.tolist()]
            predicted_values += predicted_list
    return predicted_values
    
def customized_collate_fn(batch):
    """
    Custom collate function to process a batch of data.
    """
    substrates_list = []
    enzymes_rep_list = []
    products_list = []
    text_list = []
    kcats_list = []
    seq_data = []
    for data_item in batch:
        seq_data.append(data_item[0])
        text_list.append(data_item[1].detach().clone())

    for _data in seq_data:
        substrates_list.append(_data['Substrate_Smiles'])  # substrate SMILES
        enzymes_rep_list.append(torch.tensor(_data['Sequence_Rep']).unsqueeze(dim=0))  # enzyme sequence representation
        products_list.append(_data['Product_Smiles'])  # product SMILES
        kcats_list.append(torch.tensor(float(_data['Value'])).unsqueeze(-1)) # kcat value
    return [substrates_list, enzymes_rep_list, products_list, text_list, kcats_list]


class CustomizedDataset(Dataset):
    def __init__(
            self, 
            seq_path: str,  # Path to the sequence data json file 
            text_desc_path: str=None  # Path to the text description data )
        ):
        with open(seq_path, 'r') as file:
            data_dict = json.load(file)

        # Prepare sequence-relevant data
        chosen_seq_data = {k: v for k, v in data_dict.items() if
                           len(v['Substrate_Smiles']) != 0 and v['Sequence_Rep'] is not None}
        
        self.seq_data = list(chosen_seq_data.values())
        assert len(data_dict) == len(self.seq_data)
        

        # Load text description data if provided
        with open(text_desc_path, 'rb') as file:
            text_desc_dict = pickle.load(file)
        self.text_desc = []
        for k, _ in chosen_seq_data.items():
            self.text_desc.append(text_desc_dict[k])
        assert len(self.seq_data) == len(self.text_desc), f"Length mismatch: {len(self.seq_data)} vs {len(self.text_desc)}"

    def __len__(self):
        return len(self.seq_data)

    def __getitem__(self, idx):
        seq_item = self.seq_data[idx]
        text_item = self.text_desc[idx]
        return seq_item, text_item


def load_dataset(datasets_path: str, dataset_type: str) -> CustomizedDataset:
    """
    Load dataset from specified path
    
    Args:
        datasets_path: Base path to datasets directory
        dataset_type: Type of dataset - 'train' or 'test'
    
    Returns:
        CustomizedDataset: Loaded dataset object
    """
    if dataset_type == 'train':
        prefix = 'concat_train'
    elif dataset_type == 'test':
        prefix = 'concat_test'
    else:
        raise ValueError(f"Invalid dataset_type: {dataset_type}. Must be 'train' or 'test'")
    
    dataset = CustomizedDataset(
        os.path.join(datasets_path, f'{dataset_type}/{prefix}_dataset_final_latest.json'),
        # os.path.join(datasets_path, f'{dataset_type}/llm_create_catalytic_activity_text/{prefix}_protein_comments_emb_catalytic_activity_llm_created.pkl')
        # os.path.join(datasets_path, f'{dataset_type}/llm_create_catalytic_activity_text/{prefix}_protein_comments_emb_catalytic_activity_llm_created.pkl')
        os.path.join(datasets_path, f'{dataset_type}/uniport_function_text_emb/{prefix}_protein_comments_func_emb.pkl')
    )
    return dataset

def get_protein_sequence_rep(model, converter_fun: Union[BatchConverter, MSABatchConverter], sequence: str, alphabet):
    data = [("protein1", sequence)]
    *_, batch_tokens = converter_fun(data)
    batch_lens = (batch_tokens != alphabet.padding_idx).sum(1)
    
    # Extract per-residue representations (on CPU)
    with torch.no_grad():
        results = model(batch_tokens, repr_layers=[33], return_contacts=True)
    token_representations = results["representations"][33]

    # Generate per-sequence representations via averaging
    # NOTE: token 0 is always a beginning-of-sequence token, so the first residue is token 1.
    sequence_representations = []
    for i, tokens_len in enumerate(batch_lens):
        sequence_representations.append(token_representations[i, 1: tokens_len - 1].mean(0))
    # print(sequence_representations[0])
    return sequence_representations[0]

def read_json(path):
    with open(path, 'r') as file:
        data = json.load(file)
    return data

if __name__ == "__main__":
    """Example"""
    ckpt_path = "./ckpt/ckpt_text_GDF-MultiFusion_A-MA-MSE-Pool_seed_131"
    # Load ESM2_t33_650M_UR50D
    ESM2, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    batch_converter = alphabet.get_batch_converter()
    ESM2 = ESM2.eval()  # disables dropout for deterministic results
    print("Loading ESM2_t33_650M_UR50D finished.")

    # Load pubmedbert
    model_path = "./ckpt/pubmedbert"
    pubmed_model = ProteinDesEmbed(model_path=model_path, device="cuda:0")
    print("Loading PubMedBert finished.")

    input_data = []

    substrates = ["C1=CC(=C[N+](=C1)C2C(C(C(O2)COP(=O)([O-])OP(=O)(O)OCC3C(C(C(O3)N4C=NC5=C(N=CN=C54)N)O)O)O)O)C(=O)N"]
    prodcts = [None]
    seq = ("MDQTYSLESFLNHVQKRDPNQTEFAQAVREVMTTLWPFLEQNPKYRQMSLLERLVEPERVIQFRVVWVDDRNQIQVNRAWRVQFSSA"
           "IGPYKGGMRFHPSVNLSILKFLGFEQTFKNALTTLPMGGGKGGSDFDPKGKSEGEVMRFCQALMTELYRHLGADTDVPAGDIGVGGRE"
           "VGFMAGMMKKLSNNTACVFTGKGLSFGGSLIRPEATGYGLVYFTEAMLKRHGMGFEGMRVSVSGSGNVAQYAIEKAMEFGARVITASD"
           "SSGTVVDESGFTKEKLARLIEIKASRDGRVADYAKEFGLVYLEGQQPWSLPVDIALPCATQNELDVDAAHQLIANGVKAVAEGANMP"
           "TTIEATELFQQAGVLFAPGKAANAGGVATSGLEMAQNAARLGWKAEKVDARLHHIMLDIHHACVEHGGEGEQTNYVQGANIAGFVKVADAMLAQGVI")
    text_desc = "Catalyzes the reversible oxidative deamination of glutamate to alpha-ketoglutarate and ammonia."

    # encoder
    seq_emb = get_protein_sequence_rep(model=ESM2, converter_fun=batch_converter,
                                       sequence=seq, alphabet=alphabet).reshape(1, -1)
    func_desc_text = func_text_clean(text_desc)

    text_emb = pubmed_model(func_desc_text)
    input_data.append([[substrates], [seq_emb], [prodcts], [text_emb], [torch.tensor(0.0)]])
    res = predict(checkpoint_path=ckpt_path, data=input_data)
    print(res)

    
    
    
    

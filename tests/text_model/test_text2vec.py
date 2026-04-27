import json
import re
import sys

import pandas as pd

sys.path.append(".")
import pickle
import unittest
import os
import torch

from models.text_model import ProteinDesEmbed


def read_json(file_path):
    import json

    with open(file_path, "r") as f:
        data = json.load(f)
    return data

def save_json(data, file_path):
    import json

    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)

def save_pickle(data, file_path):
    with open(file_path, "wb") as f:
        pickle.dump(data, f)

def func_text_clean(text: str) -> str:
    clean = text
    pattern = r'\{ECO:[^}]+\}.'
    if clean.startswith("FUNCTION:"):
        clean = re.sub("FUNCTION:", '', clean).strip()
        clean = re.sub(pattern, '', clean).strip()
    return clean

def cata_activity_text_clean(text: str) -> str:
    text_seg_cata = text.split("CATALYTIC ACTIVITY:")
    clean_text_list = []
    for seg in text_seg_cata:
        if not len(seg.strip()): continue
        # 清除 Evidence={ECO:0000269|PubMed:17543361,   ECO:0000269|PubMed:2044840}
        cleaned_text = re.sub(r"\sEvidence=\{.*\}[;]", "", seg.strip())
        cleaned_text = re.sub("Reaction=", "", cleaned_text)
        cleaned_text = cleaned_text.replace(" ", "")
        clean_text_list.append(cleaned_text)
    return "".join(clean_text_list)


class TestProteinDesEmbed(unittest.TestCase):
    model_path = "../ckpt/pubmedbert"
    DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

    def test_getcwd(self):
        print("Current working directory:", os.getcwd())
        if os.path.exists("../ckpt"):
            print("Test file exists.")

    def test_filter_unused_text(self):
        """
        Uniprot_sport.dat Text
        filter unused text
        """
        used_key = "FUNCTION:"
        # used_key = "CATALYTIC ACTIVITY:"
        text_path = "../text_datasets/uniprot_text/function_text/test_protein_comments_clean.json"
        save_path = "../text_datasets/test_protein_comments_uniprot_func_clean.json"
        text_data = read_json(text_path)
        for id_, text in text_data.items():
            if used_key.startswith("FUNCTION") or used_key == "FUNCTION:":
                text_data[id_] = func_text_clean(text)
            elif used_key.startswith("CATALYTIC ACTIVITY") or used_key == "CATALYTIC ACTIVITY:":
                text_data[id_] = cata_activity_text_clean(text)
            else:
                raise ValueError("used_key is not FUNCTION or CATALYTIC_ACTIVITY.")

        with open(save_path, "w") as f:
            json.dump(text_data, f, indent=4)

    def test_text2vec(self):
        """embedding function text(from uniport_sprot.dat file) to vector"""
        # train: 21381  test: 5332  total: 26713
        print("Testing ProteinDesEmbed...")
        data_type = "test" # can be "train","test"
        comments_path = f"../text_datasets/{data_type}_protein_comments_uniprot_func_clean.json"
        model = ProteinDesEmbed(model_path=self.model_path, device=self.DEVICE)
        comments_data = read_json(comments_path)
        comments = {k: model(v) for k, v in comments_data.items()}  # models(v).shape = [768*2,]
        print("Comments embedding completed.")
        print(len(comments))
        save_pickle(comments, f"../data/{data_type}/concat_{data_type}_protein_comments_func_emb.pkl")

    def test_text2vec_llm(self):
        """embedding function text(qwen3-max generating) to vector"""
        print("Testing ProteinDesEmbed...")
        data_type = "train" # can be "train", "test"
        model = ProteinDesEmbed(model_path=self.model_path, device=self.DEVICE, max_input_length=512)
        comments_path = f"../text_datasets/llm_create_text/{data_type}_protein_func_comments_clean.json"
        comments_data = read_json(comments_path)
        comments = {k: model(v) for k, v in comments_data.items()}  # models(v).shape = [768*2,]
        print("Comments embedding completed.")
        print("the size of data: ", len(comments))
        save_pickle(comments, f"../data/{data_type}/llm_create_func_text/concat_{data_type}_protein_comments_emb.pkl")


if __name__ == "__main__":
    unittest.main()
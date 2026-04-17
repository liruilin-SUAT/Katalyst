from transformers import AutoTokenizer, AutoModel
import torch
import os


FILE_PATH = os.path.dirname(os.path.abspath(__file__))


class SMILESEmbed:
    def __init__(self, model_path: str=os.path.join(os.path.dirname(FILE_PATH), "ckpt", "chemBERTa"), device="cpu"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(model_path).to(device)
        self.model.eval()
        self.device = device
        # 彻底冻结参数，不计算梯度，节省显存并加速训练
        for param in self.model.parameters():
            param.requires_grad = False

    def encode(self, smiles_list):
        # 对 SMILES 进行分词
        inputs = self.tokenizer(smiles_list, padding=True, truncation=True, return_tensors="pt").to(self.device)
        # 通过模型进行推理
        with torch.no_grad():
            outputs = self.model(**inputs)
        # 提取特征
        # last_hidden_state 维度: (batch_size, sequence_length, hidden_size)
        last_hidden_state = outputs.last_hidden_state

        # 生成分子级别的向量 (Global Representation)
        # 常用方法是取 [CLS] token 的向量，或者对序列取平均值 (Mean Pooling)
        molecule_embeddings = last_hidden_state.mean(dim=1)

        # print(f"分子特征维度: {molecule_embeddings.shape}")
        # 输出通常是 (N, 384)，其中 384 是 ChemBERTa 的隐藏层维度
        return molecule_embeddings


if __name__ == '__main__':
    smile_model = SMILESEmbed()
    smiles_list = ["CC(=O)OC1=CC=CC=C1C(=O)O", "CCO"]
    smiles_embed = smile_model.encode(smiles_list)
    print(smiles_embed)
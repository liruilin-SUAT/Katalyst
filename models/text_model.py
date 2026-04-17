import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from typing import Literal
import esm


def readout_embeddings(
        embeddings: torch.Tensor,  # (bsz, seq_len, hidden_dim)
        attention_mask: torch.Tensor,  # (bsz, text_len)
        readout_fn: Literal["last", "mean", "std", "mix"], 
) -> torch.Tensor:
    """
        Perform a readout operation on the output sequence embeddings of the forward 
        pass, given the attention mask. 
    """
    if readout_fn == "last":
        # inputs must be right padded
        # for left padding simply take the last token and do not use this function
        last_token_indices = attention_mask.sum(dim=1) - 1  # (bsz,)
        batch_indices = torch.arange(
            attention_mask.size(0), 
            device=attention_mask.device
        )  # (bsz,)
        return embeddings[batch_indices, last_token_indices, :]  # (bsz, hidden_dim)

    elif readout_fn == "mean":
        masked_embeddings = embeddings * attention_mask.unsqueeze(-1)
        sum_embeddings = masked_embeddings.sum(dim=1)  # (bsz, hidden_dim)
        count_attn_mask = attention_mask.sum(dim=1, keepdim=True)  # (bsz, 1)
        return sum_embeddings / count_attn_mask  # (bsz, hidden_dim)
    
    elif readout_fn == "std":
        mean_embeddings = readout_embeddings(
            embeddings=embeddings, 
            attention_mask=attention_mask, 
            readout_fn="mean"
        )  # (bsz, hidden_dim)
        diff_embeddings = embeddings - mean_embeddings.unsqueeze(1)
            # (bsz, text_len, hidden_dim)
        diff_embeddings_2 = diff_embeddings.pow(2) 
        masked_diff_embeddings_2 = diff_embeddings_2 * attention_mask.unsqueeze(-1)
        sum_diff_embeddings_2 = masked_diff_embeddings_2.sum(dim=1)  # (bsz, hidden_dim)
        count_attn_mask = attention_mask.sum(dim=1, keepdim=True)  # (bsz, 1)
        return (sum_diff_embeddings_2 / count_attn_mask).sqrt()  # (bsz, hidden_dim)

    elif readout_fn == "mix": 
        mean_embeddings = readout_embeddings(
            embeddings=embeddings, 
            attention_mask=attention_mask, 
            readout_fn="mean"
        )
        std_embeddings = readout_embeddings(
            embeddings=embeddings, 
            attention_mask=attention_mask, 
            readout_fn="std"
        )
        return torch.cat([mean_embeddings, std_embeddings], dim=1)  # (bsz, 2 * hidden_dim)
    else:
        raise ValueError(f"readout_fn must be 'last' or 'mean', not {readout_fn}")


class BatchInfoNCELoss(torch.nn.Module):
    """
        Batch version of InfoNCE loss for contrastive learning. Positive and negative 
        pairs are picked within every batch.

        $L_{\text{InfoNCE}} = -\log \frac{\exp(s(x, x^+)/\tau)}{\sum_{x'} \exp(s(x, x')/\tau)}$

        temperature: float, temperature parameter for the softmax function. The smaller
        the temperature, the sharper the softmax distribution. 
    """
    def __init__(self, temperature: float = 0.05):
        super().__init__()
        self.temperature = temperature

    def forward(self, batch_output1: torch.Tensor, batch_output2: torch.Tensor):
        similarity_matrix = torch.mm(batch_output1, batch_output2.t())
        logits = similarity_matrix / self.temperature  # (bsz, bsz)
        logits = torch.clamp(logits, min=-50., max=50.)
        numerator = torch.exp(torch.diag(logits)).unsqueeze(1)  # (bsz, 1)
        denominator = torch.sum(torch.exp(logits), dim=1, keepdim=True)  # (bsz, 1)
        return - torch.log(numerator / denominator).mean()


class SegmentedBatchInfoNCELoss(torch.nn.Module):
    """Segmented version of BatchInfoNCELoss for contrastive learning."""
    def __init__(self, temperature: float = 0.05):
        super().__init__()
        self.temperature = temperature

    def forward(
            self, 
            segment_output1: torch.Tensor,  # (segment_size, hidden_dim)
            batch_output2: torch.Tensor,  # (bsz, hidden_dim)
            labels: torch.Tensor  # (segment_size,)
        ):
        segment_size = segment_output1.size(0)

        similarity_matrix = torch.mm(segment_output1, batch_output2.t())
        logits = similarity_matrix / self.temperature  # (segment_size, bsz)
        
        numerator = torch.exp(logits[torch.arange(segment_size), labels]).unsqueeze(1)  # (segment_size, 1)
        denominator = torch.sum(torch.exp(logits), dim=1, keepdim=True)  # (segment_size, 1)
        
        return - torch.log(numerator / denominator).mean()


class ProteinDesEmbed:

    def __init__(
        self, 
        model_path: str,
        max_input_length: int = 512,
        device: str="cpu",
    ):
        """
        Args:
            model_path: str, the path of pre-trained language models
            device: str: "cpu" or "cuda:0"
        """
        super().__init__()
        self.device = device
        if max_input_length > 512:
            raise ValueError(f"max_input_length must be less than 512")
        self.max_input_length = max_input_length  # max text length = 512
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(model_path).to(self.device)

    def __call__(self, desc_text: list[str]|str) -> torch.Tensor:
        """
        Args:
            desc_text: str, protein description text
        Returns:
            embedding_des: torch.Tensor, the embedding of description text, 
                             shape=(batch_size, 512, 768)
        """
        if isinstance(desc_text, str):
            desc_text = [desc_text]
        tokenized_des = self.tokenizer(
            desc_text, padding=True, return_tensors="pt", 
            add_special_tokens=True, truncation=True, 
            max_length=self.max_input_length
        ).to(self.device)

        with torch.no_grad():
            embedding_des = self.model(
                input_ids=tokenized_des['input_ids'], 
                attention_mask=tokenized_des["attention_mask"]
            ).last_hidden_state

        return readout_embeddings(
            embeddings=embedding_des,
            attention_mask=tokenized_des["attention_mask"],
            readout_fn="mix"
        )


class ProteinTextAligner(nn.Module):
    def __init__(self, prot_dim: int, text_dim: int, hidden_dim: int, num_heads: int, num_queries: int=32):
        super().__init__()
        self.prot_proj = nn.Linear(prot_dim, hidden_dim)
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        
        self.query_tokens = nn.Parameter(torch.randn(num_queries, hidden_dim))
        self.cross_attn_prot = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.cross_attn_text = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)

        self.ln_prot = nn.LayerNorm(hidden_dim)
        self.ln_text = nn.LayerNorm(hidden_dim)

    def forward(self, protein_embeds, text_embeds):
        """
            protein_embeds: [batch, seq_len, feature_dim]
            text_embeds: [batch, seq_len, feature_dim]
        """
        # align dim
        bsz = protein_embeds.size(0)
        protein_embeds = self.prot_proj(protein_embeds)  # (batch, prot_dim) -> (batch, hidden_dim)
        text_embeds = self.text_proj(text_embeds)  # (batch, text_dim) -> (batch, hidden_dim)
        queries = self.query_tokens.expand(bsz, -1, -1)

        protein_features, _ = self.cross_attn_prot(query=queries, 
                                                   key=protein_embeds, 
                                                   value=protein_embeds)
        protein_refined_queries = self.ln_prot(protein_features + queries)
        protein_text_features, _ = self.cross_attn_text(query=protein_refined_queries,
                                                        key=text_embeds,
                                                        value=text_embeds)
        protein_text_features = self.ln(protein_text_features + protein_features)
        
        return protein_text_features  # (num_queries, hidden_dim)


# def get_protein_sequence_rep(sequence):
#     data = [("protein1", sequence[:1022])]
#     batch_labels, batch_strs, batch_tokens = batch_converter(data)
#     batch_lens = (batch_tokens != alphabet.padding_idx).sum(1)
#
#     # Extract per-residue representations (on CPU)
#     with torch.no_grad():
#         results = ESM2(batch_tokens, repr_layers=[33], return_contacts=True)
#     token_representations = results["representations"][33]
#
#     # Generate per-sequence representations via averaging
#     # NOTE: token 0 is always a beginning-of-sequence token, so the first residue is token 1.
#     sequence_representations = []
#     for i, tokens_len in enumerate(batch_lens):
#         sequence_representations.append(token_representations[i, 1: tokens_len - 1].mean(0))
#     # print(sequence_representations[0])
#     return sequence_representations[0]

if __name__ == "__main__":
    # Load ESM2_t33_650M_UR50D
    # ESM2, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    # batch_converter = alphabet.get_batch_converter()
    # ESM2 = ESM2.eval()  # disables dropout for deterministic results
    # protein_sequence = "MFLLPLPAAARVAVRHLSVKRLWAPGPAAADMTKGLVLGIYSKEKEEDEPQFTSAGENFNKLVSGKLREILNISGPPLKAGKTRTFYGLHEDFPSVVVVGLGKKTAGIDEQENWHEGKENIRAAVAAGCRQIQDLEIPSVEVDPCGDAQAAAEGAVLGLYEYDDLKQKRKVVVSAKLHGSEDQEAWQRGVLFASGQNLARRLMETPANEMTPTKFAEIVEENLKSASIKTDVFIRPKSWIEEQEMGSFLSVAKGSEEPPVFLEIHYKGSPNASEPPLVFVGKGITFDSGGISIKAAANMDLMRADMGGAATICSAIVSAAKLDLPINIVGLAPLCENMPSGKANKPGDVVRARNGKTIQVDNTDAEGRLILADALCYAHTFNPKVIINAATLTGAMDIALGSGATGVFTNSSWLWNKLFEASIETGDRVWRMPLFEHYTRQVIDCQLADVNNIGKYRSAGACTAAAFLKEFVTHPKWAHLDIAGVMTNKDEVPYLRKGMAGRPTRTLIEFLFRFSQDSA"
    # protein_embedding = get_protein_sequence_rep(protein_sequence).reshape(1, -1)

    ckp_path = "/home/liruilin/Downloads/pubmedbert"
    DEVICE = "cuda:0"
    protein_desc_embed = ProteinDesEmbed(model_path=ckp_path, device=DEVICE)
    text = ["FUNCTION: Involved in aliphatic epoxide carboxylation (PubMed:10411892, PubMed:11851420, PubMed:9405410). Catalyzes the reversible oxidation of (R)-2-hydroxypropyl-coenzyme M (R-HPC) to 2-oxopropyl-coenzyme M (2- KPC) (PubMed:10411892, PubMed:11851420, PubMed:15157110, PubMed:20302306). The enzyme is highly specific for the R enantiomers (PubMed:10411892, PubMed:15157110, PubMed:20302306). In vitro can also use achiral 2-propanol and short-chain (R)- and (S)-2-alkanols (PubMed:15157110). {ECO:0000269|PubMed:10411892, ECO:0000269|PubMed:11851420, ECO:0000269|PubMed:15157110, ECO:0000269|PubMed:20302306, ECO:0000269|PubMed:9405410}.",
        "CATALYTIC ACTIVITY: Reaction=(R)-2-hydroxypropyl-coenzyme M + NAD(+) = 2-oxopropyl-coenzyme   M + NADH + H(+); Xref=Rhea:RHEA:13249, ChEBI:CHEBI:15378,   ChEBI:CHEBI:57540, ChEBI:CHEBI:57552, ChEBI:CHEBI:57945,   ChEBI:CHEBI:58458; EC=1.1.1.268;   Evidence={ECO:0000269|PubMed:10411892, ECO:0000269|PubMed:11851420,   ECO:0000269|PubMed:15157110, ECO:0000269|PubMed:20302306}; PhysiologicalDirection=left-to-right; Xref=Rhea:RHEA:13250;   Evidence={ECO:0000269|PubMed:10411892, ECO:0000269|PubMed:11851420,   ECO:0000269|PubMed:15157110, ECO:0000269|PubMed:20302306};",
        "ACTIVITY REGULATION: Inhibited by the arginine-specific modifiers 2,3- butanedione and phenylglyoxal (PubMed:11851420). 2-(2-methyl-2- hydroxypropylthio)ethanesulfonate (M-HPC), an achiral analog of both R- HPC and S-HPC, and (2S)-2-hydroxypropyl-coenzyme M (S-HPC) are competitive inhibitors (PubMed:11851420, PubMed:20302306). Inhibited (at 70%) by the coenzyme M analog 2-bromoethanesulfonate (BES) (PubMed:20551308). {ECO:0000269|PubMed:11851420, ECO:0000269|PubMed:20302306, ECO:0000269|PubMed:20551308}.",
        "BIOPHYSICOCHEMICAL PROPERTIES: Kinetic parameters:   KM=105 uM for R-HPC (at pH 7.5) {ECO:0000269|PubMed:11851420};   KM=102 uM for R-HPC (at pH 7.5) {ECO:0000269|PubMed:15157110};   KM=96 uM for R-HPC {ECO:0000269|PubMed:20302306};   KM=100 uM for S-HPC (at pH 7.5) {ECO:0000269|PubMed:15157110};   KM=220 uM for S-HPC {ECO:0000269|PubMed:20302306};   KM=1726 mM for 2-propanol (at pH 7.5) {ECO:0000269|PubMed:15157110};   KM=328 mM for (R)-2-butanol (at pH 7.5)   {ECO:0000269|PubMed:15157110};   KM=315 mM for (S)-2-butanol (at pH 7.5)   {ECO:0000269|PubMed:15157110};   KM=220 mM for (R)-2-butanol {ECO:0000269|PubMed:20302306};   KM=350 mM for (S)-2-butanol {ECO:0000269|PubMed:20302306};   KM=20 mM for (R)-2-pentanol (at pH 7.5)   {ECO:0000269|PubMed:15157110};   KM=153 mM for (S)-2-pentanol (at pH 7.5)   {ECO:0000269|PubMed:15157110};   KM=4.6 mM for (R)-2-hexanol (at pH 7.5)   {ECO:0000269|PubMed:15157110};   KM=2.64 mM for (R)-2-heptanol (at pH 7.5)   {ECO:0000269|PubMed:15157110};   KM=1.08 mM for (R)-2-octanol (at pH 7.5)   {ECO:0000269|PubMed:15157110};   KM=457 uM for NAD(+) (at pH 7.5) {ECO:0000269|PubMed:11851420};   KM=92 uM for 2-KPC (at pH 7.5) {ECO:0000269|PubMed:11851420};   KM=68 uM for 2-KPC {ECO:0000269|PubMed:20302306};   KM=36.6 uM for NADH (at pH 7.5) {ECO:0000269|PubMed:11851420};   Vmax=54.7 umol/min/mg enzyme for RHPC oxidation (at pH 7.5)   {ECO:0000269|PubMed:11851420};   Vmax=51.9 umol/min/mg enzyme for 2-KPC reduction (at pH 7.5)   {ECO:0000269|PubMed:11851420};   Note=kcat is 25.8 sec(-1) for R-HPC oxidation (at pH 7.5). kcat is   24.5 sec(-1) for 2-KPC reduction (at pH 7.5) (PubMed:11851420). kcat   is 26.8 sec(-1) with R-HPC as substrate. kcat is 0.044 sec(-1) with   S-HPC as substrate. kcat is 2.9 sec(-1) with 2-propanol as substrate.   kcat is 0.98 sec(-1) with (R)-2-butanol as substrate. kcat is 2.2   sec(-1) with (S)-2-butanol as substrate. kcat is 1.1 sec(-1) with   (R)-2-pentanol as substrate. kcat is 2.9 sec(-1) with (S)-2-pentanol   as substrate. kcat is 2.7 sec(-1) with (R)-2-hexanol as substrate.   kcat is 1.8 sec(-1) with (R)-2-heptanol as substrate. kcat is 1.7   sec(-1) with (R)-2-octanol as substrate (PubMed:15157110). kcat is 48   sec(-1) with R-HPC as substrate. kcat is 0.12 sec(-1) with S-HPC as   substrate. kcat is 29 sec(-1) with 2-KPC as substrate   (PubMed:20302306). {ECO:0000269|PubMed:11851420,   ECO:0000269|PubMed:15157110, ECO:0000269|PubMed:20302306};",
        "PATHWAY: Alkene metabolism; propylene degradation. {ECO:0000269|PubMed:10411892, ECO:0000269|PubMed:9405410}.",
        "SUBUNIT: Homodimer in solution (PubMed:11851420, PubMed:9405410). Homotetramer (PubMed:16846226). Component III of the aliphatic epoxide carboxylation complex together with components I, II and IV (PubMed:10411892, PubMed:9405410). {ECO:0000269|PubMed:10411892, ECO:0000269|PubMed:11851420, ECO:0000269|PubMed:16846226, ECO:0000269|PubMed:9405410}.",
        "INDUCTION: By aliphatic and chlorinated alkenes.",
        "DOMAIN: Interactions between the sulfonate of coenzyme M (CoM) and specific arginine residues are key to the enantioselectivity and catalytic efficiency of R-HPCDH (PubMed:15157110, PubMed:16846226). The structure is stabilized by the interaction of the terminal carboxylates of each subunit with divalent metal ions (PubMed:16846226). {ECO:0000269|PubMed:15157110, ECO:0000269|PubMed:16846226}.",
        "MISCELLANEOUS: Enantioselectivity is dictated largely by differences in kcat. {ECO:0000269|PubMed:20302306}.",
        "SIMILARITY: Belongs to the short-chain dehydrogenases/reductases (SDR) family. {ECO:0000305|PubMed:11851420}."]
    
    embedding_feature = protein_desc_embed("".join(text))
    print("text embedding feature:\n", embedding_feature)
    print("\nshape: ",embedding_feature.shape)

    # ** cross attention **
    # alignment = ProteinTextAligner(1280, 768*2, 1024, 8).to(DEVICE)
    # alignment(protein_embeding.to(DEVICE), embedding_feature)

    # ** contrast learning **
    # loss = BatchInfoNCELoss()
    # prot_proj = nn.Linear(1280, 512).to(DEVICE)
    # text_proj = nn.Linear(768*2, 512).to(DEVICE)
    # protein_embedding_proj = prot_proj(protein_embedding.to(DEVICE))
    # embedding_feature_proj = text_proj(embedding_feature)
    # res = loss(protein_embedding_proj, embedding_feature_proj)
    # print(res)

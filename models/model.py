import torch
import torch.nn as nn
import numpy as np
import os

from models.feature_transformer import FeatureTransformerModel, MultiFusion
from models.pretrain_trfm import WordVocab, TrfmSeq2seq
from models.text_model import BatchInfoNCELoss

DIR_PATH = os.path.dirname(os.path.abspath(__file__))

mask_array = np.array([[True, True, True, True],
                       [True, True, True, False]])


class MaskModal(nn.Module):
    """
    Mask modality-specific representation
    """
    def __init__(self):
        super(MaskModal, self).__init__()

    def forward(self, x, mask):
        batch, channel, dimension = x.size()
        y = torch.zeros_like(x)
        y[mask, ...] = x[mask, ...]
        x = y.view(batch, channel, dimension)
        return x


class Katalyst(nn.Module):
    def __init__(
        self,
        device: str,
        batch_size: int,
        nhead: int=8,
        nhid: int=2048,
        nlayers: int=6,
        gcn_hidden: int=128,
        dropout: float=0.1,
        test_mask=None,
        mode: str='train',
        aux_lambda: float=0.7,
        pred_lambda: float=0.2,
        contrast_lambda: float=0.1,
    ):
        """
        Args:
            device: str, "cpu" or "cuda:0"
            batch_size: int, batch size
            nhead: int, number of heads in multi-head attention
            nhid: int, dimension of the feedforward network models in nn.TransformerEncoder
            nlayers: int, number of nn.TransformerEncoderLayer in nn.TransformerEncoder
            gcn_hidden: int, dimension of GCN hidden layer
            dropout: float, dropout rate
            test_mask: np.array, the mask used in validation and test phase
            mode: str, 'train', 'random_mask', 'validation' or  'test'
            aux_lambda: float, weight for auxiliary loss 1
            pred_lambda: float, weight for auxiliary loss 2
            contrast_lambda: float, weight for auxiliary loss 3
        """
        super(Katalyst, self).__init__()

        # Model parameters
        self.nhead = nhead
        self.nhid = nhid
        self.nlayers = nlayers
        self.gcn_hidden = gcn_hidden
        self.dropout = dropout
        self.device = device
        self.batch_size = batch_size
        self.mode = mode
        self.test_mask = test_mask
        self.aux_lambda = aux_lambda
        self.pred_lambda = pred_lambda
        self.contrast_lambda = contrast_lambda

        # Mask mechanism
        self.masker = MaskModal()

        # SMILES transformer parameters
        self.vocab = WordVocab.load_vocab(os.path.join(DIR_PATH, 'vocab.pkl'))
        assert len(self.vocab) == 45
        self.pad_index = 0
        self.unk_index = 1
        self.eos_index = 2
        self.sos_index = 3
        self.mask_index = 4

        # Substrates channel
        self.sub_seq_channel = TrfmSeq2seq(len(self.vocab), 256, len(self.vocab), 4)
        self.sub_seq_channel.load_state_dict(torch.load(os.path.join(DIR_PATH, 'trfm_12_23000.pkl')))

        # Products channel
        self.prod_seq_channel = TrfmSeq2seq(len(self.vocab), 256, len(self.vocab), 4)
        self.prod_seq_channel.load_state_dict(torch.load(os.path.join(DIR_PATH, 'trfm_12_23000.pkl')))

        # Freeze SMILES transformers
        for param in self.sub_seq_channel.parameters():
            param.requires_grad = False
        for param in self.prod_seq_channel.parameters():
            param.requires_grad = False

        # Multimodel representation adaptor
        self.substrates_adaptor = nn.Sequential(
            nn.Linear(in_features=1024, out_features=512),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(in_features=512, out_features=1280)
        )

        self.enzymes_seq_adaptor = nn.Sequential(
            nn.Linear(in_features=1280, out_features=512),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(in_features=512, out_features=1280)
        )

        self.enzymes_graph_adaptor = nn.Sequential(
            nn.Linear(in_features=1024, out_features=512),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(in_features=512, out_features=1280)
        )

        self.products_adaptor = nn.Sequential(
            nn.Linear(in_features=1024, out_features=512),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(in_features=512, out_features=1280)
        )

        self.enzymes_desc_adaptor = nn.Sequential(
            nn.Linear(in_features=768 * 2, out_features=512),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(in_features=512, out_features=1280)
        )

        # Multi-Modal Fusion Transformer
        # self.all_rep_channel = FeatureTransformerModel(ninp=1280, nhead=self.nhead, nhid=self.nhid,
        #                                                nlayers=self.nlayers, nout=1280)
        self.all_rep_channel = MultiFusion(num_heads=self.nhead)

        self.prediction_head = nn.Sequential(
            nn.Linear(1280, 512),
            nn.Linear(512, 1)
        )

        # Auxiliary Regularizer
        self.aux_prediction_head = nn.Sequential(
            nn.Linear(in_features=1280, out_features=512),
            nn.Linear(in_features=512, out_features=1)
        )

        self.pool = nn.AdaptiveAvgPool1d(1)
        self.pool2 = nn.AdaptiveAvgPool2d((4, 1280//4))

        self.loss = nn.MSELoss(reduction='mean')

        # contrast learning
        self.contrast_loss_1 = BatchInfoNCELoss(temperature=0.5)
        self.contrast_loss_2 = BatchInfoNCELoss(temperature=0.5)

        self.init_weight()

    def init_weight(self):
        modules_to_init = [
            self.substrates_adaptor,
            self.enzymes_seq_adaptor,
            self.enzymes_desc_adaptor,
            self.enzymes_graph_adaptor,
            self.products_adaptor,
            self.prediction_head,
            self.aux_prediction_head,

        ]

        for module in modules_to_init:
            for m in module.modules():
                if isinstance(m, nn.Linear):
                    # 使用 kaiming_normal 并显式处理 bias
                    nn.init.kaiming_normal_(m.weight)


    def forward(self, data):
        # Keep SMILES transformers in 'eval' mode to avoid dropout and normalization
        self.sub_seq_channel.eval()
        self.prod_seq_channel.eval()
        # Simulate the interaction among the substrates, the enzymes and the products
        # Divide data into corresponding channel
        substrates_seq = data[0]
        enzymes_seq_rep = data[1]
        # enzymes_graph = data[2]
        products_seq = data[-3]
        enzymes_text_desc = data[-2]
        kcats_list = data[-1]
        # mask
        cur_batch_size = len(substrates_seq)
        if self.mode == 'train' or self.mode == 'random_mask':
            cur_mask_index = np.random.choice(len(mask_array), cur_batch_size)
            cur_mask = torch.from_numpy(mask_array[cur_mask_index])
        elif self.mode == 'validation' or self.mode == 'test':
            cur_mask = torch.from_numpy(self.test_mask).repeat((cur_batch_size, 1))
        else:
            raise NotImplementedError("mode value must be either 'train' | 'randon_mask' or 'validation' | 'test'")

        """substrate feature"""
        # Get substrates modality-specific representation ('Must' available)
        substrates_rep_list = []
        for substrates_sub_set in substrates_seq:
            sub_split = [self.split(sm) for sm in substrates_sub_set]
            xid, xseg = self.get_array(sub_split)
            cur_substrate_rep = self.sub_seq_channel.encode(torch.t(xid).to(self.device))
            cur_substrate_rep = torch.from_numpy(cur_substrate_rep).mean(dim=0).unsqueeze(dim=0)
            substrates_rep_list.append(cur_substrate_rep)
        substrates_seq_rep = torch.stack(substrates_rep_list, dim=0).to(self.device)
        # substrates_seq_rep = self.ln_substrates(substrates_seq_rep)
        substrates_seq_rep = self.substrates_adaptor(substrates_seq_rep)  # batch_size * 1 * dimension

        """enzyme feature"""
        # Enzyme sequence representation ('Must' available)
        enzymes_seq_rep = torch.stack(enzymes_seq_rep, dim=0).to(self.device) #
        enzymes_seq_rep = self.enzymes_seq_adaptor(enzymes_seq_rep)  # batch_size * 1 * dimension

        """text feature"""
        # Enzyme text description representation ('Must' available)
        enzymes_text_desc_rep = torch.stack(enzymes_text_desc, dim=0).to(self.device)
        enzymes_text_desc_rep = self.enzymes_desc_adaptor(enzymes_text_desc_rep)  # batch_size * 1 * dimension
        loss6 = self.contrast_loss_1(enzymes_seq_rep.squeeze(1), enzymes_text_desc_rep.squeeze(1))

        """product feature"""
        # Get products modality-specific representation (Missing in the most cases)
        products_rep_list = []
        for products_sub_set in products_seq:
            if None not in products_sub_set:
                prod_split = [self.split(sm) for sm in products_sub_set]
                xid, xseg = self.get_array(prod_split)
                cur_product_rep = self.prod_seq_channel.encode(torch.t(xid).to(self.device))
                cur_product_rep = torch.from_numpy(cur_product_rep).mean(dim=0).unsqueeze(dim=0)
                products_rep_list.append(cur_product_rep)
            else:
                cur_product_rep = torch.zeros(1, 1024)
                products_rep_list.append(cur_product_rep)
        products_seq_rep = torch.stack(products_rep_list, dim=0).to(self.device)
        products_seq_rep = self.products_adaptor(products_seq_rep)  # batch_size * 1 * dimension

        """Multi-segment alignment"""
        loss3 = self.multi_alignment(enzymes_seq_rep.squeeze(1), substrates_seq_rep.squeeze(1), products_seq_rep.squeeze(1))

        """kcat value"""
        # Get kcat modality-specific representation
        kcats_list = torch.stack(kcats_list, dim=0).to(self.device)

        # Stage one prediction
        # Auxiliary regularization 1: all unmasked features before
        aux_mask_1 = torch.from_numpy(np.array([True, True, True, True])).repeat((cur_batch_size, 1))
        rep_for_reg_1 = self.masker(
            torch.cat(
                [substrates_seq_rep, enzymes_seq_rep, enzymes_text_desc_rep, products_seq_rep],
                dim=1
            ),
            aux_mask_1
        )
        # rep_for_reg_1_for_pre = rep_for_reg_1.view(-1, 4 * 1280)
        rep_for_reg_1_for_pre = self.pool(rep_for_reg_1.permute(0, 2, 1)).permute(0, 2, 1).squeeze(dim=1) # mean(feature1, feature2, feature3, feature4)
        predicted_kcats_x1 = self.aux_prediction_head(rep_for_reg_1_for_pre) # input (1, 1, 1280)
        loss1 = self.loss(predicted_kcats_x1, kcats_list)

        # Auxiliary regularization 2: enzyme graph features are missing
        aux_mask_2 = torch.from_numpy(np.array([True, True, True, False])).repeat((cur_batch_size, 1))
        rep_for_reg_2 = self.masker(
            torch.cat(
                [substrates_seq_rep, enzymes_seq_rep, enzymes_text_desc_rep, products_seq_rep],
                dim=1
            ),
            aux_mask_2)

        # rep_for_reg_2_for_pre = rep_for_reg_2.view(-1, 4 * 1280)
        rep_for_reg_2_for_pre = self.pool(rep_for_reg_2.permute(0, 2, 1)).permute(0, 2, 1).squeeze(dim=1)
        predicted_kcats_x2 = self.aux_prediction_head(rep_for_reg_2_for_pre)
        loss2 = self.loss(predicted_kcats_x2, kcats_list)

        # Stage two prediction, feature confused
        rep_in_all = torch.cat(
            [substrates_seq_rep, enzymes_seq_rep, enzymes_text_desc_rep, products_seq_rep],
            dim=1
        )
        rep_in_all = self.masker(rep_in_all, cur_mask)
        rep_in_all = self.all_rep_channel(rep_in_all)
        rep_in_all = self.pool2(rep_in_all)
        rep_in_all = rep_in_all.permute(0, 1, 3, 2).contiguous().view(-1, 4, 1280)
        rep_in_all = self.pool(rep_in_all.permute(0, 2, 1)).permute(0, 2, 1).squeeze(dim=1)
        predicted_kcats_x5 = self.prediction_head(rep_in_all)
        loss5 = self.loss(predicted_kcats_x5, kcats_list)

        loss1 = loss1 * self.aux_lambda
        loss2 = loss2 * self.aux_lambda
        loss5 = loss5 * self.pred_lambda
        loss3 = loss3 * self.contrast_lambda
        loss6 = loss6 * self.contrast_lambda
        loss = loss1 + loss2 + loss5 + loss6 + loss3

        # return total loss and all predicted kcats.
        return (loss, loss1, loss2, loss5,
                predicted_kcats_x1, predicted_kcats_x2, predicted_kcats_x5)

    def split(self, sm):
        """
        function: Split SMILES into words. Care for Cl, Br, Si, Se, Na etc.
        input: A SMILES
        output: A string with space between words
        """
        arr = []
        i = 0
        while i < len(sm) - 1:
            if not sm[i] in ['%', 'C', 'B', 'S', 'N', 'R', 'X', 'L', 'A', 'M',
                             'T', 'Z', 's', 't', 'H', '+', '-', 'K', 'F']:
                arr.append(sm[i])
                i += 1
            elif sm[i] == '%':
                arr.append(sm[i:i + 3])
                i += 3
            elif sm[i] == 'C' and sm[i + 1] == 'l':  # Cl
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == 'C' and sm[i + 1] == 'a':  # Ca
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == 'C' and sm[i + 1] == 'u':  # Cu
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == 'B' and sm[i + 1] == 'r':  # Br
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == 'B' and sm[i + 1] == 'e':  # Be
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == 'B' and sm[i + 1] == 'a':  # Ba
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == 'B' and sm[i + 1] == 'i':  # Bi
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == 'S' and sm[i + 1] == 'i':  # Si
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == 'S' and sm[i + 1] == 'e':  # Se
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == 'S' and sm[i + 1] == 'r':  # Sr
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == 'N' and sm[i + 1] == 'a':  # Na
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == 'N' and sm[i + 1] == 'i':  # Ni
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == 'R' and sm[i + 1] == 'b':  # Rb
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == 'R' and sm[i + 1] == 'a':  # Ra
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == 'X' and sm[i + 1] == 'e':  # Xe
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == 'L' and sm[i + 1] == 'i':  # Li
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == 'A' and sm[i + 1] == 'l':  # Al
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == 'A' and sm[i + 1] == 's':  # As
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == 'A' and sm[i + 1] == 'g':  # Ag
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == 'A' and sm[i + 1] == 'u':  # Au
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == 'M' and sm[i + 1] == 'g':  # Mg
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == 'M' and sm[i + 1] == 'n':  # Mn
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == 'T' and sm[i + 1] == 'e':  # Te
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == 'Z' and sm[i + 1] == 'n':  # Zn
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == 's' and sm[i + 1] == 'i':  # si
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == 's' and sm[i + 1] == 'e':  # se
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == 't' and sm[i + 1] == 'e':  # te
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == 'H' and sm[i + 1] == 'e':  # He
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == '+' and sm[i + 1] == '2':  # +2
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == '+' and sm[i + 1] == '3':  # +3
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == '+' and sm[i + 1] == '4':  # +4
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == '-' and sm[i + 1] == '2':  # +2
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == '-' and sm[i + 1] == '3':  # -3
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == '-' and sm[i + 1] == '4':  # -4
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == 'K' and sm[i + 1] == 'r':  # Kr
                arr.append(sm[i:i + 2])
                i += 2
            elif sm[i] == 'F' and sm[i + 1] == 'e':  # Fe
                arr.append(sm[i:i + 2])
                i += 2
            else:
                arr.append(sm[i])
                i += 1
        if i == len(sm) - 1:
            arr.append(sm[i])
        return ' '.join(arr)

    def get_array(self, smiles):
        x_id, x_seg = [], []
        for sm in smiles:
            a, b = self.get_inputs(sm)
            x_id.append(a)
            x_seg.append(b)
        return torch.tensor(x_id), torch.tensor(x_seg)

    def get_inputs(self, sm):
        seq_len = 220
        sm = sm.split()
        if len(sm) > 218:
            # print('SMILES is too long ({:d})'.format(len(sm)))
            sm = sm[:109] + sm[-109:]
        ids = [self.vocab.stoi.get(token, self.unk_index) for token in sm]
        ids = [self.sos_index] + ids + [self.eos_index]
        seg = [1] * len(ids)
        padding = [self.pad_index] * (seq_len - len(ids))
        ids.extend(padding), seg.extend(padding)
        return ids, seg

    def multi_alignment(self, enzyme_feature, substrate_feature, prod_feature):
        loss_1 = self.contrast_loss_2(enzyme_feature, substrate_feature)
        loss_2 = self.contrast_loss_2(enzyme_feature, prod_feature)
        return (loss_1 + loss_2 ) / 2

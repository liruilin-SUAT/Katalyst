from argparse import Namespace

import numpy as np
from torch.utils.data import Dataset
from torch.utils.data import random_split
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter
from scipy.stats import spearmanr
from sklearn.metrics import mean_squared_error, r2_score
import pickle
import random
import json
from colorama import Fore, init

from models.model import Katalyst
from models.pretrain_trfm import *
from models.early_stop import *

init(autoreset=True)

current_path = os.path.dirname(os.path.abspath(__file__)) 
# 设置日志相对于脚本的位置
BASE_LOG_DIR = os.path.join(current_path, 'tensorboard_logs')

TEST_MASK = np.asarray([True, True, True, True])  # [seq, graph, text, combined]

def set_seed(seed: int):
    # seeding
    print(Fore.RED + f'Current seed is set as {seed}')
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    print("CUDA Available: ", torch.cuda.is_available())
    print("cuDNN Version: ", torch.backends.cudnn.version())


class CustomizedDataset(Dataset):
    def __init__(
            self, 
            seq_path: str,  # Path to the sequence data json file 
            graph_x_path: str,  # Path to the graph node features pickle file
            graph_edge_index_path: str,  # Path to the graph edge index pickle file
            text_desc_path: str=None  # Path to the text description data )
        ):
        with open(seq_path, 'r') as file:
            data_dict = json.load(file)

        # Prepare sequence-relevant data
        print('Preparing sequence data...')
        chosen_seq_data = {k: v for k, v in data_dict.items() if
                           len(v['Substrate_Smiles']) != 0 and v['Sequence_Rep'] is not None}
        self.seq_data = list(chosen_seq_data.values())
        assert len(data_dict) == len(self.seq_data)

        # Prepare graph-relevant data
        print('Preparing graph data...')
        chosen_graph_data = []
        with open(graph_x_path, 'rb') as file:
            graph_x = pickle.load(file)

        with open(graph_edge_index_path, 'rb') as file:
            graph_edge_index = pickle.load(file)
            
        for index, cur_graph in enumerate(zip(graph_x, graph_edge_index)):
            chosen_graph_data.append(cur_graph)
        self.graph_data = chosen_graph_data

        assert len(self.seq_data) == len(self.graph_data)

        # Load text description data if provided
        print('Preparing protein function describe data...')
        with open(text_desc_path, 'rb') as file:
            text_desc_dict = pickle.load(file)
        self.text_desc = []
        for k, _ in chosen_seq_data.items():
            self.text_desc.append(text_desc_dict[k])
        assert len(self.seq_data) == len(self.text_desc), f"Length mismatch: {len(self.seq_data)} vs {len(self.text_desc)}"

    def __len__(self):
        return len(self.seq_data)

    def __getitem__(self, idx):
        seq_item, graph_item = self.seq_data[idx], self.graph_data[idx]
        text_item = self.text_desc[idx]
        return seq_item, graph_item, text_item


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
        os.path.join(datasets_path, f'{dataset_type}/{prefix}_graph_x_latest.pkl'),
        os.path.join(datasets_path, f'{dataset_type}/{prefix}_graph_edge_index_latest.pkl'),
        os.path.join(datasets_path, f'{dataset_type}/uniport_function_text_emb/{prefix}_protein_comments_func_emb.pkl')
    )
    return dataset

def customized_collate_fn(batch):
    """
    Custom collate function to process a batch of data.
    """
    substrates_list = []
    enzymes_rep_list = []
    enzymes_graph_list = []
    products_list = []
    text_list = []
    kcats_list = []
    seq_data = []
    graph_data = []
    for data_item in batch:
        seq_data.append(data_item[0])
        graph_data.append(data_item[1])
        # text_list.append(torch.tensor(data_item[2]))  # add protein function description data if needed
        text_list.append(data_item[2].detach().clone())

    for _data in seq_data:
        substrates_list.append(_data['Substrate_Smiles'])  # substrate SMILES
        enzymes_rep_list.append(torch.tensor(_data['Sequence_Rep']).unsqueeze(dim=0))  # enzyme sequence representation
        products_list.append(_data['Product_Smiles'])  # product SMILES
        kcats_list.append(torch.tensor(float(_data['Value'])).unsqueeze(-1)) # kcat value
    for _data in graph_data:
        enzymes_graph_list.append(_data)
    return [substrates_list, enzymes_rep_list, enzymes_graph_list, products_list, text_list, kcats_list]

def train(args: Namespace, seed: int):
    # Set global seed
    set_seed(seed)

    save_path = args.checkpoint_path
    if save_path is None:
        raise ValueError("Please provide a checkpoint path for saving the models.")
    os.makedirs(save_path, exist_ok=True)
    print(Fore.RED + f'Model checkpoints will be saved to: {save_path}')

    train_dataset = load_dataset(args.datasets_path, 'train')
    train_ratio = 0.9
    train_size = int(train_ratio * len(train_dataset))
    valid_size = len(train_dataset) - train_size
    train_dataset, valid_dataset = random_split(train_dataset, [train_size, valid_size])

    training_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=False,
                                 collate_fn=customized_collate_fn)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=True, drop_last=False,
                              collate_fn=customized_collate_fn)
    
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(Fore.RED + 'basic_model_mm is training, using {} device!'.format(device))
    model = Katalyst(
        device=device,
        batch_size=args.batch_size,
        nhead=args.nhead,
        nhid=args.nhid,
        nlayers=args.nlayers,
        gcn_hidden=args.gcn_hidden,
        dropout=args.dropout,
        aux_lambda=args.lambda_1,
        pred_lambda=args.lambda_2,
        contrast_lambda=args.lambda_3
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = CosineAnnealingLR(optimizer=optimizer, T_max=args.t_max, eta_min=0)  # learning rate decay
    early_stop = EarlyStopping(patience=args.early_stop_patience, verbose=True, dataset_name='concat')
    writer = SummaryWriter(os.path.join(BASE_LOG_DIR, args.ablation_log))

    for e in range(1, args.epoch + 1):
        # Train models
        model.mode = 'train'
        model.train()
        # models.sub_seq_channel.eval()  # substrate sequence channel in eval mode
        # models.prod_seq_channel.eval()  # product sequence channel in eval mode
        train_loss_total = 0.0
        pbar = tqdm(enumerate(training_loader), total=len(training_loader), desc="Training")
        for batch_idx, data in pbar:
            loss, *_ = model(data)
            train_loss_total += loss.item() * args.batch_size
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            pbar.set_postfix({"epoch":f"{e} ", 'train_loss':f'{train_loss_total / len(train_dataset):.4f}'})
        writer.add_scalar('train_loss', train_loss_total / len(train_dataset), e)
        pbar.close()
        # Valid models
        model.mode = 'validation'
        model.test_mask = TEST_MASK
        model.eval()
        valid_loss_total = 0.0
        with torch.no_grad():
            pbar_test = tqdm(enumerate(valid_loader), total=len(valid_loader), desc="Validation")
            for batch_idx, data in pbar_test:
                loss, *_ = model(data)
                valid_loss_total += loss.item() * args.batch_size
                pbar_test.set_postfix({"epoch":f"{e} ",
                                       'validation_loss':f'{valid_loss_total / len(valid_dataset):.4f}'})
            writer.add_scalar('validation_loss', valid_loss_total / len(valid_dataset), e)
            pbar_test.close()
            # Decide whether to early stop
            early_stop(val_loss=valid_loss_total / len(valid_dataset), model=model, path=save_path)
            if early_stop.early_stop:
                print(Fore.RED + 'Early Stop!!!!')
                break

        scheduler.step()
    writer.close()
    print(Fore.GREEN + 'Training finished!!!!')

def test(args: Namespace) -> tuple[float, float, float, float]:
    """
    测试模型性能
    
    Args:
        args: 包含测试所需参数的命名空间对象
    
    Returns:
        RMSE: 均方根误差
    """

    test_dataset = load_dataset(args.datasets_path, args.mode)
    test_loader = DataLoader(test_dataset,
                             batch_size=args.batch_size, shuffle=False, drop_last=False,
                             collate_fn=customized_collate_fn)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(Fore.RED + 'basic_model_mm is testing!!!!')
    ckpt_path = os.path.join(args.checkpoint_path, "concat_best_checkpoint.pth")
    if not os.path.exists(ckpt_path):
        raise ValueError("Please provide a checkpoint path for loading the models.")

    model = Katalyst(
        device=device, 
        batch_size=args.batch_size, 
        nhead=args.nhead, 
        nhid=args.nhid, 
        nlayers=args.nlayers,
        gcn_hidden=args.gcn_hidden, 
        dropout=args.dropout, 
        aux_lambda=args.lambda_1,
        pred_lambda=args.lambda_2,
        contrast_lambda=args.lambda_3,
        mode="test",
    ).to(device)
    # models.mode = 'test'
    print(Fore.RED + 'Load Best Model!!!!')
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.test_mask = TEST_MASK
    model.eval()
    
    ground_truths = []
    predicted_values = []
    
    with torch.no_grad():
        for batch_idx, data in tqdm(enumerate(test_loader), total=len(test_loader), desc="Testing"):
            loss, *_, predicted_kcats = model(data)
            predicted_list = [predicted_kcat[0] for predicted_kcat in predicted_kcats.tolist()]
            kcat_list = [kcat.item() for kcat in data[-1]]
            ground_truths += kcat_list
            predicted_values += predicted_list
    
    rmse = np.sqrt(mean_squared_error(ground_truths, predicted_values))
    r2 = r2_score(ground_truths, predicted_values)
    res = spearmanr(ground_truths, predicted_values)

    return rmse, r2, res.statistic, res.pvalue


if __name__ == '__main__':
    # Define hyper-parameters for training mmKcat
    parser = argparse.ArgumentParser(description='Run mmKcat for Prediction.')
    parser.add_argument("--mode", type=str, default="train", choices=["train", "test"], help="Mode: train or test")
    # training hyper-parameters
    parser.add_argument('--epoch', type=int, default=1000, help="the maximum number of training iterations")
    parser.add_argument('--nhead', type=int, default=8, help="Number of heads in Multi-Head Attention")
    parser.add_argument('--nhid', type=int, default=1024, help="Deprecated: no longer used")
    parser.add_argument('--nlayers', type=int, default=4, help="Deprecated: no longer used")
    parser.add_argument('--gcn_hidden', type=int, default=512, help="Deprecated: no longer used")
    parser.add_argument('--dropout', type=float, default=0.2, help="Probability for dropout layers")
    parser.add_argument('--lambda_1', type=float, default=0.7, help="coefficient for the auxiliary predictor loss")
    parser.add_argument('--lambda_2', type=float, default=0.2, help=" the coefficient for the kcat predictor loss")
    parser.add_argument('--lambda_3', type=float, default=0.1, help="the coefficient for lambda of text alignment")
    parser.add_argument('--batch_size', type=int, default=32, help="Number of samples per training batch")
    parser.add_argument('--lr', type=float, default=3e-5, help="learning rate")
    parser.add_argument('--t_max', type=int, default=300, help="T_max for CosineAnnealingLR scheduler")
    parser.add_argument('--early_stop_patience', type=int, default=30, help="Patience for early stopping")
    parser.add_argument("--checkpoint_path", type=str, default="./ckpt/ckpt_text_GDF-MultiFusion_A-MA-MSE-Pool",
                        help="Path to the models checkpoint for saving train models or loading test models")
    parser.add_argument("--datasets_path", type=str, default="./data",)
    parser.add_argument("--ablation_log", type=str, default="logs",)
    args = parser.parse_args()

    rmse_list = []
    r2_list = []
    srcc_list = []
    seeds = [24, 42, 123, 131, 1024]
    if args.mode == 'test':
        save_path = args.checkpoint_path
        for seed in seeds:
            args.checkpoint_path = save_path + f"_seed_{seed}"
            if not os.path.exists(args.checkpoint_path):
                print("path not exist")
                continue
            print(f"seed is {seed}")
            rmse, r2, srcc, p_v = test(args)
            rmse_list.append(rmse)
            r2_list.append(r2)
            srcc_list.append(srcc)
            print(Fore.GREEN + f'Testing finished. RMSE: {rmse}, r2: {r2}, srcc: {srcc}, p_value: {p_v}')
        print("rmse mean:", np.mean(rmse_list), "\trmse std:", np.std(rmse_list))
        print("r2 mean:", np.mean(r2_list), "\tr2 std:", np.std(r2_list))
        print("srcc mean:", np.mean(srcc_list), "\tsrcc std:", np.std(srcc_list))
        np.var(rmse_list)
    elif args.mode == 'train':
        save_path = args.checkpoint_path
        log_path = "GDF_ConvFusion-MA-MSE-Trans_2/simple_mlp"

        for seed in seeds:
            args.checkpoint_path = save_path + f"_seed_{seed}"
            if os.path.exists(args.checkpoint_path):
                continue
            args.ablation_log = log_path + f"_seed_{seed}"
            train(args, seed)
            args.mode = "test"
            rmse, r2, srcc, p_v = test(args)
            print(Fore.GREEN + f'Testing finished. RMSE: {rmse}, r2: {r2}, srcc: {srcc}, p_value: {p_v}')
            args.mode = "train"

    else:
        raise ValueError("Invalid mode. Please choose 'train' or 'test'.")

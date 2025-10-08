import argparse
import os, random
import numpy as np
import torch
import pickle
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import to_undirected, remove_self_loops, add_self_loops
from torch_scatter import scatter
from sklearn.neighbors import kneighbors_graph

from logger import Logger, save_result
from dataset import load_dataset
from data_utils import normalize, gen_normalized_adjs, eval_acc, to_sparse_tensor, \
    class_rand_splits ,adj_mul
from eval import evaluate
from parse import parse_method, parser_add_main_args

from torchvision import transforms
from torch.utils.data import DataLoader
from torchvision.datasets import STL10, CIFAR10


import warnings
warnings.filterwarnings('ignore')


# NOTE: for consistent data splits, see data_utils.rand_train_test_idx
def fix_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

### Parse args ###
parser = argparse.ArgumentParser(description='General Training Pipeline',)
parser_add_main_args(parser)
args = parser.parse_args()
print(args)

fix_seed(args.seed)

if args.cpu:
    device = torch.device("cpu")
else:
    device = torch.device("cuda:" + str(args.device)) if torch.cuda.is_available() else torch.device("cpu")


### Load and preprocess data ###
# # 定义数据增强操作
# transform = transforms.Compose([
#     transforms.RandomHorizontalFlip(),  # 随机水平翻转
#     transforms.RandomResizedCrop(96),   # 随机裁剪到 96x96 尺寸
#     transforms.ColorJitter(brightness=0.2, contrast=0.2),  # 调整亮度和对比度
#     transforms.ToTensor()  # 转换为 Tensor
# ])
#
# # 根据你之前的逻辑加载数据集，这里示范 STL10 和 CIFAR10，可以自行修改
# # 你可以根据 args.dataset 动态加载不同的数据集
# # 加载数据集路径
# data_dir = args.data_dir
# # 数据增强完毕后，我们可以使用 DataLoader 进一步进行数据处理
#
# # train_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
# # 加载数据集并进行图形数据的处理
dataset = load_dataset(args.data_dir, args.dataset, args.sub_dataset)
#
if len(dataset.label.shape) == 1:
    dataset.label = dataset.label.unsqueeze(1)
dataset.label = dataset.label.to(device)

dataset_name = args.dataset
if dataset_name.startswith('mini') or dataset_name.startswith('20news') or dataset_name in ['stl10','cifar10','20news']:
# if dataset_name.startswith('mini') or dataset_name in ['stl10','cifar10','20news']:
    adj = kneighbors_graph(dataset.graph['node_feat'],n_neighbors=args.k, include_self=True)
    edge_index = torch.tensor(adj.nonzero(), dtype=torch.long)
    dataset.graph['edge_index'] = edge_index

split_idx_lst = [dataset.get_idx_split(split_type='class', train_prop=args.train_prop, valid_prop=args.valid_prop, label_num_per_class=args.label_num_per_class)
                     for _ in range(args.runs)]

n = dataset.graph['num_nodes']
e = dataset.graph['edge_index'].shape[1]
# infer the number of classes for non one-hot and one-hot labels
c = max(dataset.label.max().item() + 1, dataset.label.shape[1])
d = dataset.graph['node_feat'].shape[1]
print(n, e, c, d)
# whether or not to symmetrize
if not args.directed and args.dataset != 'ogbn-proteins':
    dataset.graph['edge_index'] = to_undirected(dataset.graph['edge_index'])

dataset.graph['edge_index'], dataset.graph['node_feat'] = \
    dataset.graph['edge_index'].to(device), dataset.graph['node_feat'].to(device)
dataset.graph['edge_index'], _ = remove_self_loops(dataset.graph['edge_index'])
dataset.graph['edge_index'], _ = add_self_loops(dataset.graph['edge_index'], num_nodes=n)

print(f"dataset {args.dataset} | num nodes {n} | num edge {e} | num node feats {d} | num classes {c}")

### Load method ###
model = parse_method(args, dataset, n, c, d, device)

### Loss function and metric ###
criterion = nn.NLLLoss()
eval_func = eval_acc

logger = Logger(args.runs, args)

model.train()
print('MODEL:', model)


### Training loop ###
best_emb,best_model=None,None
for run in range(args.runs):
    split_idx = split_idx_lst[run]
    train_idx = split_idx['train'].to(device)
    model.reset_parameters()
    optimizer = torch.optim.Adam(model.parameters(),weight_decay=args.weight_decay, lr=args.lr)
    best_val = float('-inf')
    last_out = torch.tensor([])
    diff_out = torch.tensor([])
    diff_last_out = torch.tensor([])
    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad()

        out , compare_res ,layer_diff = model(dataset.graph['node_feat'], dataset.graph['edge_index'])
        # out = model(dataset.graph['node_feat'], dataset.graph['edge_index'])
        # print([d.shape for d in out])
        # out = F.log_softmax(out, dim=1)
        out = [F.log_softmax(d, dim=1) for d in out]
        out = [criterion(out[i][train_idx], dataset.label.squeeze(1)[train_idx]) for i in range(len(out))]
        # loss = criterion(out[train_idx], dataset.label.squeeze(1)[train_idx])
        loss_extra = sum((out[i + 1] - out[i]).abs().mean() for i in range(len(out) - 1))
        # loss_extra = max(0, (sum((out[i + 1] - out[i]) for i in range(len(out) - 1))))
        loss = out[-1] + args.conreg1 * compare_res + args.conreg2 * loss_extra + 0.000001 * layer_diff
        # loss = out[-1]
        # loss = layer_diff + args.conreg * compare_res + 0.1 * loss_extra
        # loss = criterion(
        #     out[train_idx], dataset.label.squeeze(1)[train_idx])

        # if args.method == 'manireg':
        #     loss += args.manireg * loss_reg
        #if args.method =='conreg':

        loss.backward()
        optimizer.step()

        result = evaluate(model, dataset, split_idx, eval_func, criterion, args)
        logger.add_result(run, result[:-1])

        if result[1] > best_val:
            best_val = result[1]

        if epoch % args.display_step == 0:
            print(f'Epoch: {epoch:02d}, '
                  f'Loss: {loss:.4f}, '
                  f'Train: {100 * result[0]:.2f}%, '
                  f'Valid: {100 * result[1]:.2f}%, '
                  f'Test: {100 * result[2]:.2f}%')
            if args.print_prop:
                pred = out.argmax(dim=-1, keepdim=True)
                print("Predicted proportions:", pred.unique(return_counts=True)[1].float() / pred.shape[0])
    logger.print_statistics(run)


results = logger.print_statistics()

### Save results ###
if args.save_result:
    save_result(args, results)
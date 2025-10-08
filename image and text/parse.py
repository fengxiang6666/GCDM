from gnns import *
from difformer import *
from data_utils import normalize


def parse_method(args, dataset, n, c, d, device):
    if args.method == 'link':
        model = LINK(n, c).to(device)
    elif args.method == 'gcn':
        if args.dataset == 'ogbn-proteins':
            # Pre-compute GCN normalization.
            dataset.graph['edge_index'] = normalize(dataset.graph['edge_index'])
            model = GCN(in_channels=d,
                        hidden_channels=args.hidden_channels,
                        out_channels=c,
                        dropout=args.dropout,
                        save_mem=True,
                        use_bn=args.use_bn).to(device)  #控制是否使用批量归一化
        else:
            model = GCN(in_channels=d,
                        hidden_channels=args.hidden_channels,
                        out_channels=c,
                        num_layers=args.num_layers,
                        dropout=args.dropout,
                        use_bn=args.use_bn).to(device)
    elif args.method == 'mlp' or args.method == 'manireg':
        model = MLP(in_channels=d, hidden_channels=args.hidden_channels,
                    out_channels=c, num_layers=args.num_layers,
                    dropout=args.dropout).to(device)
    elif args.method == 'sgc':
        if args.cached:  #控制某些操作是否使用缓存
            model = SGC(in_channels=d, out_channels=c, hops=args.hops).to(device)
        else:
            model = SGCMem(in_channels=d, out_channels=c,
                           hops=args.hops).to(device)
    elif args.method == 'gprgnn':
        model = GPRGNN(d, args.hidden_channels, c, alpha=args.gpr_alpha).to(device)
    elif args.method == 'appnp':
        model = APPNP_Net(d, args.hidden_channels, c, alpha=args.gpr_alpha).to(device)
    elif args.method == 'gat':
        model = GAT(d, args.hidden_channels, c, num_layers=args.num_layers,
                    dropout=args.dropout, use_bn=args.use_bn, heads=args.gat_heads, out_heads=args.out_heads).to(device)
    elif args.method == 'gat+dense':
        model = GAT(d, args.hidden_channels, c, num_layers=args.num_layers,
                    dropout=args.dropout, use_bn=args.use_bn, heads=args.gat_heads, out_heads=args.out_heads).to(device)
    elif args.method == 'lp':
        mult_bin = args.dataset=='ogbn-proteins'
        model = MultiLP(c, args.lp_alpha, args.hops, mult_bin=mult_bin, num_iters=args.epochs)
    elif args.method == 'mixhop':
        model = MixHop(d, args.hidden_channels, c, num_layers=args.num_layers,
                       dropout=args.dropout, hops=args.hops).to(device)
    elif args.method == 'gcnjk':
        model = GCNJK(d, args.hidden_channels, c, num_layers=args.num_layers,
                        dropout=args.dropout, jk_type=args.jk_type).to(device)
    elif args.method == 'gatjk':
        model = GATJK(d, args.hidden_channels, c, num_layers=args.num_layers,
                        dropout=args.dropout, heads=args.gat_heads,
                        jk_type=args.jk_type).to(device)
    elif args.method == 'h2gcn':
        model = H2GCN(d, args.hidden_channels, c, dataset.graph['edge_index'],
                        dataset.graph['num_nodes'],
                        num_layers=args.num_layers, dropout=args.dropout,
                        num_mlp_layers=args.num_mlp_layers).to(device)
    elif args.method == 'difformer':
        model=DIFFormer(d,args.hidden_channels, c, num_layers=args.num_layers, alpha=args.alpha, dropout=args.dropout, num_heads=args.num_heads, kernel=args.kernel,
                       use_bn=args.use_bn, use_residual=args.use_residual, use_graph=args.use_graph, use_weight=args.use_weight).to(device)
    else:
        raise ValueError('Invalid method')
    return model


def parser_add_main_args(parser):
    # dataset and evaluation
    parser.add_argument('--dataset', type=str, default='stl10')
    parser.add_argument('--sub_dataset', type=str, default='',help='Name of the sub-dataset')
    parser.add_argument('--data_dir', type=str, default='../data/')
    parser.add_argument('--device', type=int, default=0,
                        help='which gpu to use if any (default: 0)')
    parser.add_argument('--seed', type=int, default=46)  # 76
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--epochs', type=int, default=800)
    parser.add_argument('--runs', type=int, default=5,
                        help='number of distinct runs')
    parser.add_argument('--directed', action='store_true',
                        help='set to not symmetrize adjacency')
    parser.add_argument('--train_prop', type=float, default=.6,
                        help='training label proportion')  # 训练集中标签的比例
    parser.add_argument('--valid_prop', type=float, default=.25,
                        help='validation label proportion')  # 验证集中标签的比例
    parser.add_argument('--protocol', type=str, default='semi',
                        help='protocol for cora datasets, semi or supervised')  # 设置 cora 数据集的协议
    parser.add_argument('--rand_split', action='store_true', help='use random splits')
    parser.add_argument('--rand_split_class', action='store_true',
                        help='use random splits with a fixed number of labeled nodes for each class')
    parser.add_argument('--label_num_per_class', type=int, default=10, help='labeled nodes per class(randomly selected)')
    parser.add_argument('--valid_num', type=int, default=1000, help='Total number of validation')
    parser.add_argument('--test_num', type=int, default=None, help='Total number of test')
    parser.add_argument('--metric', type=str, default='acc', choices=['acc', 'rocauc', 'f1'],
                        help='evaluation metric')  # 选择模型的评估指标
    parser.add_argument('--k', type=int, default=6, help='KNN parameters.')  # 定义了 KNN（K-最近邻）算法的参数，通常用于指定 KNN 中的邻居数量

    # difformer model
    parser.add_argument('--method', type=str, default='gat')
    parser.add_argument('--hidden_channels', type=int, default=300)  # 深度学习模型中隐藏层的通道数
    parser.add_argument('--num_layers', type=int, default=12,
                        help='number of layers for deep methods')  # 图神经网络（GNN）层数
    parser.add_argument('--num_heads', type=int, default=1,
                        help='number of heads for attention')
    parser.add_argument('--alpha', type=float, default=0.1, help='weight for residual link')  # 设置残差链接的权重
    parser.add_argument('--use_bn', action='store_false', help='use layer_norm')
    parser.add_argument('--use_residual',action='store_false', help='use residual link for each GNN layer')
    parser.add_argument('--use_graph',action='store_true', help='use pos emb')
    parser.add_argument('--use_weight',action='store_true', help='use weight for GNN convolution')
    parser.add_argument('--kernel', type=str, default='simple', choices=['simple', 'sigmoid'])

    # baseline model
    parser.add_argument('--gat_heads', type=int, default=4,
                        help='attention heads for gat')
    parser.add_argument('--out_heads', type=int, default=1,
                        help='out heads for gat')
    parser.add_argument('--batch_size', type=int, default=64, help='batch_size')  # 32、64、128、256
    parser.add_argument('--manireg', type=float, default=1.0, help='weight for regularization in ManiReg')  # ManiReg 方法中正则化项的权重
    parser.add_argument('--conreg', type=float, default=0.5, help='weight for regularization in Convection Reg')
    parser.add_argument('--conreg1', type=float, default=0.01, help='weight for regularization in Convection Reg')
    parser.add_argument('--conreg2', type=float, default=0.1, help='weight for regularization in Convection Reg')
    parser.add_argument('--hops', type=int, default=1,
                        help='power of adjacency matrix for certain methods')
    parser.add_argument('--lp_alpha', type=float, default=.1,help='alpha for label prop')  # 控制标签的传播程度

    # training 正则化
    parser.add_argument('--lr', type=float, default=0.0005)
    parser.add_argument('--weight_decay', type=float, default=0.1)   # 影响loss和验证集结果,正则化参数
    parser.add_argument('--dropout', type=float, default=0.0)     # 丢弃率

    # display and utility
    parser.add_argument('--display_step', type=int,default=1,
                        help='how often to print')
    parser.add_argument('--cached', action='store_true',
                        help='set to use faster sgc')
    parser.add_argument('--print_prop', action='store_true',
                        help='print proportions of predicted class')
    parser.add_argument('--save_result', action='store_true',
                        help='save result')
    parser.add_argument('--save_model', action='store_true', help='whether to save model')
    parser.add_argument('--model_dir', type=str, default='../../model/')
    parser.add_argument('--get_emb', action='store_true', help='use layer_norm')
    parser.add_argument('--node_remove', type=int, default=0, help='20news node remove.')



    
    
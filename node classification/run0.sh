
## Cora
# DIFFormer-s

    python main.py --dataset cora --method difformer --rand_split_class $lr $channels --weight_decay 0.01 --dropout 0.2 \
    --num_layers 8  --num_heads 1 --kernel simple --use_graph --use_bn --use_residual --alpha 0.5 \
    --runs 5 --epochs 1000 --seed 123 --device 0
# # ## cora
# # # DIFFormer-s
# python main.py --dataset cora --method difformer --rand_split_class $lr $channels --weight_decay 0.01 --dropout 0.2 \
#       --num_layers 8 --hidden_channels 64 --num_heads 1 --kernel simple --use_graph --use_bn --use_residual --alpha 0.5 \
#       --runs 5 --epochs 800 --seed 123 --device 1


# ## CiteSeer
# DIFFormer-s
  python main.py --dataset citeseer --method difformer --rand_split_class $lr $channels --weight_decay 1.0 --dropout 0.2 \
  --num_layers 8  --num_heads 1 --kernel simple --use_graph --use_bn --use_residual --alpha 0.5 \
  --runs 5 --epochs 1000 --seed 123 --device 0

# ## CiteSeer
# # DIFFormer-s
# python main.py --dataset citeseer --method difformer --rand_split_class --lr 0.001 --weight_decay 1.0 --dropout 0.2 \
#  --num_layers 8 --hidden_channels 64 --num_heads 1 --kernel simple --use_graph --use_bn --use_residual --alpha 0.5 \
#   --runs 5 --epochs 800 --seed 123 --device 1


# ## Pubmed
lr=(0.1  0.2  0.5  0.001   0.005)
hidden_channels=(64   128)
# DIFFormer-s
  python main.py --dataset pubmed --method difformer --rand_split_class $lr $channels --weight_decay 0.0001 --dropout 0.2 \
  --num_layers 8  --num_heads 1 --kernel simple --use_graph --use_bn --use_residual --alpha 0.5 \
  --runs 5 --epochs 1000 --seed 123 --device 0
# ## Pubmed
# # DIFFormer-s
# python main.py --dataset pubmed --method difformer --rand_split_class --lr 0.001 --weight_decay 0.0001 --dropout 0.2 \
#   --num_layers 8 --hidden_channels 64 --num_heads 1 --kernel simple --use_graph --use_bn --use_residual --alpha 0.5 \
#  --runs 5 --epochs 800 --seed 123 --device 1



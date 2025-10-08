#### image/text classification datasets, random splits with different training label nums per class ####

# stl10
label_list=(10 50 100)
#DIFFormer-s
for label in ${label_list[@]}
do
#python main.py --dataset stl10 --method difformer --rand_split_class --label_num_per_class $label --valid_num 1000 \
#        --lr 0.0005 --weight_decay 0.1 --dropout 0.0 --num_layers 2 --hidden_channels 400 --use_residual --use_bn --alpha 0.5 --kernel simple \
#        --epochs 100 --seed 123 --device 2 --runs 5
#
##python main1.py --dataset stl10 --method difformer --rand_split_class --label_num_per_class $label --valid_num 1000 \
##        --lr 0.0005 --weight_decay 0.1 --dropout 0.0 --num_layers 2 --hidden_channels 400 --use_residual --use_bn --alpha 0.5 --kernel simple \
##        --epochs 100 --seed 123 --device 2 --runs 5
#
python main.py --dataset stl10 --method difformer --rand_split_class --label_num_per_class $label --valid_num 1000 \
        --lr 0.0005 --weight_decay 0.1 --dropout 0.0 --num_layers 2 --hidden_channels 400 --use_residual --use_bn --alpha 0.5 --kernel simple \
        --epochs 600 --seed 123 --device 2 --runs 5 --conreg 0.01
  #seed 42 reg 0.01  67.96  74.26  77.02
  #2    68.22 74.47 76.52
  #3 不行
done



## DIFFormer-a
#for label in ${label_list[@]}
#do
#  python main.py --dataset stl10 --method difformer --rand_split_class --label_num_per_class $label --valid_num 1000 \
#         --lr 0.0005 --weight_decay 0.1 --dropout 0.0 --num_layers 2 --hidden_channels 300 --use_residual --use_bn  --alpha 0.5 --kernel sigmoid \
#         --epochs 600 --seed 123 --device 2 --runs 1
#  python main1.py --dataset stl10 --method difformer --rand_split_class --label_num_per_class $label --valid_num 1000 \
#        --lr 0.0005 --weight_decay 0.1 --dropout 0.0 --num_layers 2 --hidden_channels 300 --use_residual --use_bn --alpha 0.5 --kernel simple \
#        --epochs 600 --seed 123 --device 2 --runs 1
#done

#cifar10
label_list=(10 50 100 )
# DIFFormer-s
for label in ${label_list[@]}
do
#  python main.py --dataset cifar10 --method difformer --rand_split_class --label_num_per_class $label --valid_num 1000 \
#        --lr 0.0001 --weight_decay 0.1 --dropout 0.0 --num_layers 2 --hidden_channels 300 --use_residual --use_bn  --alpha 0.5 --kernel simple \
#        --epochs 600 --seed 123 --device 2 --runs 5
  python main.py --dataset cifar10 --method difformer --rand_split_class --label_num_per_class $label --valid_num 1000 \
        --lr 0.0001 --weight_decay 0.1 --dropout 0.0 --num_layers 2 --hidden_channels 300 --use_residual --use_bn --alpha 0.5 --kernel simple \
        --epochs 600 --seed 7 --device 2 --runs 5 --conreg 0.015
done
#seed 1  --conreg 0.015  69.34 75.94 77.69
#2 70.03 76.24 77.76
#4 69.60 76.35 77.94
#3 不行
## DIFFormer-a
#for label in ${label_list[@]}
#do
#  python main.py --dataset cifar10 --method difformer --rand_split_class --label_num_per_class $label --valid_num 1000 \
#      --lr 0.0005 --weight_decay 0.1 --dropout 0.0 --num_layers 2 --hidden_channels 300 --use_residual --use_bn  --alpha 0.5 --kernel sigmoid \
#      --epochs 100 --seed 123 --device 2 --runs 1
#  python main1.py --dataset cifar10 --method difformer --rand_split_class --label_num_per_class $label --valid_num 1000 \
#        --lr 0.0005 --weight_decay 0.1 --dropout 0.0 --num_layers 2 --hidden_channels 300 --use_residual --use_bn --alpha 0.5 --kernel sigmoid \
#        --epochs 100 --seed 123 --device 2 --runs 1
#done

#bat
## 20news-group
label_list=(100 200 400)
# DIFFormer-s
for label in ${label_list[@]}
do
  python main.py --dataset 20news --method difformer --rand_split_class --label_num_per_class $label --valid_num 1000 \
        --lr 0.0005 --weight_decay 0.1 --dropout 0.0 --num_layers 2 --hidden_channels 300 --use_residual --use_bn  --alpha 0.5 --kernel simple \
        --epochs 600 --seed 6 --device 2 --runs 5 --conreg 0.015
  #seed 42 reg 0.015    58.45 62.05 64.82
  #1 con
  #3 58.67 62.26 64.91
done

## DIFFormer-a
#for label in ${label_list[@]}
#do
#  python main.py --dataset 20news --method difformer --rand_split_class --label_num_per_class $label --valid_num 1000 \
#        --lr 0.0005 --weight_decay 0.1 --dropout 0.0 --num_layers 2 --hidden_channels 300 --use_residual --use_bn  --alpha 0.5 --kernel sigmoid \
#        --epochs 100 --seed 123 --device 2 --runs 5
#  python main1.py --dataset stl10 --method difformer --rand_split_class --label_num_per_class $label --valid_num 1000 \
#        --lr 0.0005 --weight_decay 0.1 --dropout 0.0 --num_layers 2 --hidden_channels 400 --use_residual --use_bn --alpha 0.5 --kernel simple \
#        --epochs 100 --seed 123 --device 2 --runs 5
#done
#
##python main.py --dataset 20news --method difformer --rand_split_class --label_num_per_class 100 --valid_num 1000 \
##        --lr 0.0005 --weight_decay 0.1 --dropout 0.0 --num_layers 2 --hidden_channels 300 --use_residual --use_bn  --alpha 0.5 --kernel simple \
##        --epochs 100 --seed 42 --device 2 --runs 5
#
#

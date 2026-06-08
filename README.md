# How to run 

```
conda env create -f pytorch.yml

python train.py --name ttbar_particle_level_feb9 --data-path /eos/cms/store/user/sesanche/CPV/minitrees/ttbar_training/     --analysis ttbar_pl  --data-format root --batch-size 1000 --lr 1e-4
```


source ~/miniconda3/etc/profile.d/conda.sh
conda activate eq_cp_1.13
export PATH=~/miniconda3/envs/eq_cp_1.13/bin:$PATH
hash -r



CPU :


    -   train :
python3 /home/cms/pbarbaroux/eq_CP-master/train.py --data-path "/home/cms/pbarbaroux/eq_CP-master/2018/t2" --name "/gridgroup/cms/pbarbaroux/results/5withnewdata/18_variables(3-momentum)/linear"  --analysis singletop_pl

    -   histograms :
python3 /home/cms/pbarbaroux/eq_CP-master/A_plot_histograms.py --data-path "/home/cms/pbarbaroux/eq_CP-master/2018/t2/*.root" --name "/gridgroup/cms/pbarbaroux/results/histograms"

    -   ROC and significance :
python3 /home/cms/pbarbaroux/eq_CP-master/A_plot_ROC.py --model-path "/gridgroup/cms/pbarbaroux/results/linear_BSM_xyz_topspecmass_#6_noCP/best_model_state.pt" --data-format "root" --output "/gridgroup/cms/pbarbaroux/results/linear_BSM_xyz_topspecmass_#6_noCP/ROC_linear_BSM_xyz_topspecmass_#6_noCP2.png" --device "cpu" --data-path "/home/cms/pbarbaroux/eq_CP-master/2018/t2/"

    -   scan number of layers :
python3 /home/cms/pbarbaroux/eq_CP-master/A_plot_loss_vs_layers.py

    -   scan lr :
python3 /home/cms/pbarbaroux/eq_CP-master/A_plot_loss_vs_lr.py

    -   scan amplitude :
python3 /home/cms/pbarbaroux/eq_CP-master/A_plot_amplitude_vs_layers.py


GPU :


    -   train :    
apptainer exec --nv /scratch/pbarbaroux/pytorch_2-6.sif python3 /home/cms/pbarbaroux/eq_CP-master/train.py --device cuda --name /home/cms/pbarbaroux/eq_CP-master/autresvariables

    -   scan number of layers :
apptainer exec --nv /scratch/pbarbaroux/pytorch_2-6.sif python3 /home/cms/pbarbaroux/eq_CP-master/A_plot_loss_vs_layers.py 

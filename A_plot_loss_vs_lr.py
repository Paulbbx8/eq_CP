

import subprocess
import torch
import matplotlib.pyplot as plt
import os
import numpy as np
import glob


lr_values = [1e-2, 5e-3, 1e-3, 5e-4, 1e-4, 5e-5, 1e-5]

valid_lrs = []
valid_losses = []
valid_epochs = []

for lr in lr_values:

    lr_str = f"{lr:.6f}"
    name = f"/gridgroup/cms/pbarbaroux/results/4with_early_stopping/4scan_lr/2study_lr{lr_str}"
    data_path = "/home/cms/pbarbaroux/eq_CP-master/2018/t2"

    #''' if you want to make a plot with already trained models, comment the block below 
    cmd = [
        "python3", "/home/cms/pbarbaroux/eq_CP-master/train.py",
        "--name", name,
        "--data-path", data_path,
        "--analysis", "singletop_pl",
        "--batch-size", "1000",
        "--lr", str(lr)
    ]
    
    print(f"\n--- Training with Learning Rate = {lr} ---")
    subprocess.run(cmd)
    #'''    

    loss_files = glob.glob(os.path.join(name, "testloss_*.pt"))
    
    if loss_files:
        best_loss_for_lr = float('inf')
        best_epoch_for_lr = 0

        for f in loss_files:
            try:
                current_loss = torch.load(f, map_location="cpu").item()
                if current_loss < best_loss_for_lr:
                    best_loss_for_lr = current_loss
                    filename = os.path.basename(f)
                    epoch_str = filename.split('_')[1].replace('.pt', '')
                    best_epoch_for_lr = int(epoch_str) + 1
            except Exception as e:
                print(f"Error while reading {f}: {e}")
                continue
                
        if best_loss_for_lr != float('inf'):
            valid_lrs.append(lr)
            valid_losses.append(best_loss_for_lr)
            if 'valid_epochs' not in locals() and 'valid_epochs' not in globals():
                valid_epochs = []
            valid_epochs.append(best_epoch_for_lr)
            print(f"-> Best Test Loss found for lr={lr} : {best_loss_for_lr:.5e}")
        else:
            print(f"-> Impossible to read loss files for lr={lr}.")
    else:
        print(f"Error : no file testloss_*.pt found in {name}.")


if valid_lrs:
    plt.figure(figsize=(10, 6))
    plt.plot(valid_lrs, valid_losses, marker='o', linestyle='-', color='red')
    
    for i, txt in enumerate(valid_epochs):
        plt.annotate(f"{txt}", 
                     (valid_lrs[i], valid_losses[i]), 
                     textcoords="offset points", 
                     xytext=(0,10), 
                     ha='center', 
                     fontsize=9, 
                     fontweight='bold',
                     color='darkred')

    plt.xscale('log')
    plt.xlabel('Learning Rate')
    plt.xlim(8e-6, 1.5e-2)
    plt.ylim(0, 0.04)
    plt.ylabel('Minimal Test Loss')
    plt.title('Minimal Loss vs Learning Rate (last epoch displayed)')
    plt.grid(True, which="both", ls="-", alpha=0.5)

    plt.savefig("loss_vs_learning_ratetest.png", bbox_inches="tight")
    print("\nPlot saved to 'loss_vs_learning_rate_n.png'")
    plt.show()
else:
    print("\nNo valid data found, unable to generate the plot")
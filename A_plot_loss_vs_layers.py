


import subprocess
import matplotlib.pyplot as plt
import torch
import os
import glob

number_of_layers = range(4, 21) 
valid_layers = []
valid_losses = []
data_path = "/home/cms/pbarbaroux/eq_CP-master/2018/t2"


for n in number_of_layers:
    name = f"/home/cms/pbarbaroux/eq_CP-master/s4_singletop_particle_level_{n}_layers"
    

    cmd = [
        "python3", "/home/cms/pbarbaroux/eq_CP-master/train.py", 
        "--name", name, 
        "--data-path", data_path, 
        "--analysis", "singletop_pl", 
        "--batch-size", "1000", 
        "--lr", "1e-4", 
        "--num-layers", str(n),
        "--epochs", "1000" 
    ]
    
    print(f"--- Training for {n} layers ---")
    subprocess.run(cmd)
    

    loss_files = glob.glob(os.path.join(name, "testloss_*.pt"))
    
    if loss_files:
        best_loss_for_n = float('inf')
        best_epoch_for_n = 0
        

        for f in loss_files:
            try:
                current_loss = torch.load(f, map_location="cpu").item()
                if current_loss < best_loss_for_n:
                    best_loss_for_n = current_loss
                    filename = os.path.basename(f)
                    epoch_str = filename.split('_')[1].replace('.pt', '')
                    best_epoch_for_n = int(epoch_str) + 1
            except Exception as e:
                print(f"Error while reading {f}: {e}")
                continue
                
        if best_loss_for_n != float('inf'):
            valid_layers.append(n)
            valid_losses.append(best_loss_for_n)
            if 'valid_epochs' not in locals() and 'valid_epochs' not in globals():
                valid_epochs = []
            valid_epochs.append(best_epoch_for_n)
            print(f"-> Best Test Loss found for {n} layers : {best_loss_for_n:.5e}")
        else:
            print(f"-> Impossible to read loss files for {n} layers.")
    else:
        print(f"-> Error : no file testloss_*.pt found in {name}")


if valid_layers:
    plt.figure(figsize=(10, 6))
    plt.plot(valid_layers, valid_losses, marker='o', linestyle='-', color='b')
    
    for i, txt in enumerate(valid_epochs):
        plt.annotate(f"{txt}", 
                     (valid_layers[i], valid_losses[i]), 
                     textcoords="offset points", 
                     xytext=(0,10), 
                     ha='center', 
                     fontsize=9, 
                     fontweight='bold',
                     color='darkblue')
    
    plt.title('Minimal Loss vs number of layers (last epoch displayed)')
    plt.xlabel('Number of layers')
    plt.xlim(3, 21)
    plt.ylim(0, 0.06)
    plt.ylabel('Minimal Test Loss')
    plt.grid(True)
    plt.savefig('plot_number_of_layers_minimal_Losstest.png')
    print("Plot saved to  'plot_nombre_de_layers_minimal_Loss_0_06.png'")
    plt.show()
else:
    print("No valid data found, unable to generate the plot")






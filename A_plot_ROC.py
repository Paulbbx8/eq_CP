import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from torch.utils.data import DataLoader
import os

def plot_roc_curves(model_path, train_dataset, test_dataset, device='cpu', output_path='roc_curve_train_test.png'):

    from data_networks_singletop_particle_level import network
    
    net = network(device=device, num_layers=9).to(device)
    model_state = torch.load(model_path, map_location=device)
    net.load_state_dict(model_state)
    net.eval()
    
    train_loader = DataLoader(train_dataset, batch_size=1000, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=1000, shuffle=False)
    
    def get_predictions_and_targets(dataloader):
        all_scores = []
        all_weight_sm = []
        all_weight_lin = []
        
        with torch.no_grad():
            for weight, control, input_vars in dataloader:
                score = net(input_vars.to(device))
                all_scores.append(score.cpu().numpy().flatten())
                all_weight_sm.append(weight[:, 0].cpu().numpy().flatten())
                all_weight_lin.append(weight[:, 1].cpu().numpy().flatten())
        
        scores = np.concatenate(all_scores)
        weight_sm = np.concatenate(all_weight_sm)
        weight_lin = np.concatenate(all_weight_lin)
        
        y_true = np.concatenate([np.ones_like(scores), np.zeros_like(scores)])
        sample_weights = np.concatenate([weight_lin, weight_sm])
        extended_scores = np.concatenate([scores, scores])
        

        extended_scores = np.abs(extended_scores) 
        sample_weights = np.abs(sample_weights) 
        

        fpr, tpr, _ = roc_curve(y_true, extended_scores, sample_weight=sample_weights)
        roc_auc = auc(fpr, tpr)
        
        return fpr, tpr, roc_auc

    print("Calculating curves for Train...")
    fpr_train, tpr_train, auc_train = get_predictions_and_targets(train_loader)
    
    print("Calculating curves for Test...")
    fpr_test, tpr_test, auc_test = get_predictions_and_targets(test_loader)
    

    plt.figure(figsize=(8, 6))
    plt.plot(fpr_train, tpr_train, color='darkorange', lw=2, label=f'Train ROC (AUC = {auc_train:.4f})')
    plt.plot(fpr_test, tpr_test, color='navy', lw=2, linestyle='--', label=f'Test ROC (AUC = {auc_test:.4f})')
    
    plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle=':')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Background Efficiency (SM)')
    plt.ylabel('Signal Efficiency (EFT)')
    plt.title('Courbes ROC - Train vs Test (Singletop)')
    plt.legend(loc="lower right")
    plt.grid(True, linestyle='--', alpha=0.5)
    
    plt.savefig(output_path, dpi=300)
    print(f"Plot saved to : {output_path}")
    plt.clf()

if __name__ == '__main__':
    from data_networks_singletop_particle_level import dataset
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', type=str, required=True, help='Path to the trained model .pt file')
    parser.add_argument('--data-path', type=str, default='/home/cms/pbarbaroux/eq_CP-master/2018/t2', help='Path of the input dataset')
    parser.add_argument('--data-format', type=str, default='root', help='Extension of input files')
    parser.add_argument('--device', type=str, default='cpu', help='Device (cpu, cuda)')
    parser.add_argument('--output', type=str, default='roc_curve_train_test.png', help='Name and path of the output image')
    args = parser.parse_args()
    
    print('Loading of datasets...')
    train_data = dataset(f'{args.data_path}/*.{args.data_format}', device='cpu')
    test_data = dataset(f'{args.data_path}/test/*.{args.data_format}', device='cpu')
    
    plot_roc_curves(args.model_path, train_data, test_data, device=args.device, output_path=args.output)




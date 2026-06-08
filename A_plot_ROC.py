import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from torch.utils.data import DataLoader
import math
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

        #"""
        scores = np.concatenate(all_scores)
        scores_pos = scores[scores<0]
        #"""
      #
        y_true = np.concatenate([np.ones_like(scores_pos), np.zeros_like(scores_pos)])
       # y_true = np.concatenate([weight_lin / weight_sm, np.zeros_like(scores)])
        sample_weights = np.concatenate([weight_lin[scores<0], weight_sm[scores<0]])
        extended_scores = np.concatenate([scores_pos, scores_pos])
        
        #'''
        extended_scores = np.abs(extended_scores) 
        sample_weights = np.abs(sample_weights) 
        #'''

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


#significance fct
def compute_significance(
    model_path,
    train_dataset,
    test_dataset,
    device='cpu',
    n_bins=10
):

    from data_networks_singletop_particle_level import network

    net = network(device=device, num_layers=9).to(device)

    model_state = torch.load(model_path, map_location=device)
    net.load_state_dict(model_state)
    net.eval()

    train_loader = DataLoader(
        train_dataset,
        batch_size=1000,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=1000,
        shuffle=False
    )

    def get_significance(dataloader):

        all_scores = []
        all_weight_sm = []
        all_weight_lin = []

        with torch.no_grad():

            for weight, control, input_vars in dataloader:

                score = net(input_vars.to(device))

                all_scores.append(
                    score.cpu().numpy().flatten()
                )

                all_weight_sm.append(
                    weight[:, 0].cpu().numpy().flatten()
                )

                all_weight_lin.append(
                    weight[:, 1].cpu().numpy().flatten()
                )

        scores = np.concatenate(all_scores)
        weight_sm = np.concatenate(all_weight_sm)
        weight_lin = np.concatenate(all_weight_lin)


        mask = (scores>-1.0) & (scores<1.0)
        #scores = np.abs(scores[mask])
        scores = scores[mask]
        signal_weights = weight_lin[mask]
        background_weights = weight_sm[mask]

        if len(scores) == 0:
            return 0.0

        bins = np.linspace(
            scores.min(),
            scores.max(),
            n_bins + 1
        )
        print(f"Score range: [{scores.min():.4f}, {scores.max():.4f}]")

        signal_hist, _ = np.histogram(
            scores,
            bins=bins,
            weights=signal_weights
        )

        background_hist, _ = np.histogram(
            scores,
            bins=bins,
            weights=background_weights
        )

        llr = 0.0

        print("=" * 80)
        print("bin      signal      background")

        for i in range(n_bins):

            s = signal_hist[i]
            b = background_hist[i]

            print(
                f"{i:2d}   {s:12.4f}   {b:12.4f}"
            )

            if b > 0:
                llr += (
                    (s + b)
                    * math.log(1.0 + s / b)
                    - s
                )

        significance = math.sqrt(2.0 * llr)

        print("=" * 80)
        print(f"LLR = {llr:.6f}")
        print(f"Significance = {significance:.6f}")


        centers = 0.5 * (bins[:-1] + bins[1:])
        width = bins[1] - bins[0]

        plt.figure(figsize=(8,6))

        plt.bar(
            centers,
            background_hist,
            width=width,
            alpha=0.5,
            label="Background",
            color="blue",
            edgecolor="black"
        )

        plt.bar(
            centers,
            signal_hist,
            width=width,
            alpha=0.5,
            label="Signal",
            color="red",
            edgecolor="black"
        )

        plt.xlabel("Network score")
        plt.ylabel("Weighted events")
        plt.title(f" signal vs background (binned)")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.5)

        plt.savefig(f"test2.png", dpi=300)
        plt.clf()


        return significance

    print("\nTrain significance")
    sig_train = get_significance(train_loader)

    print("\nTest significance")
    sig_test = get_significance(test_loader)

    print("\nSummary")
    print(f"Train significance = {sig_train:.6f}")
    print(f"Test  significance = {sig_test:.6f}")



    return sig_train, sig_test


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
    
   # plot_roc_curves(args.model_path, train_data, test_data, device=args.device, output_path=args.output)

    compute_significance(
        model_path=args.model_path,
        train_dataset=train_data,
        test_dataset=test_data,
        device=args.device,
        n_bins=10
    )


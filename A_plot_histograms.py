import torch
import matplotlib.pyplot as plt
import numpy as np
import argparse
import os


from data_networks_singletop_particle_level import dataset

def make_histogram(dataset_obj, output_dir="/gridgroup/cms/pbarbaroux/results/histograms"):

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    var_list = [
            'cosTheta_starZ_new',  'cosTheta_starX_new',  'cosTheta_starY_new', 'cosTheta_starY_WRestFrame_new', 'cosTheta_starX_WRestFrame_new', 
            'cosTheta_starZ_WRestFrame_new', 'cosTheta_star_WRestFrame', 'deltaEta_muon_b_jet', 'deltaR_light_b_jets', 
            'phi_star_new', 'sphericity', 'cosTheta_starY', 'cosTheta_star', 'specJet_mass', 'specJet_pt', 'specJet_eta', 'specJet_phi',
            'lep_eta', 'lep_phi', 'lep_pt', 'nu_pt', 'MET_phi_corr', 'Wboson_transversMass_fixedlep_pt_45', 'top_mass', 'top_pt', 'top_eta', 'top_phi',
            'Mlnubj_forBDT', 'nu_pz', 'nu_px', 'nu_py', 'nu_energy', 'TightBJet_leading_pt', 'TightBJet_leading_eta', 
            'TightBJet_leading_phi', 'TightBJet_leading_mass', 'mlb', 'Wboson_pt', 'Wboson_phi', 'Wboson_rapidity', 'Wboson_mass', 'evWeight', 
            'lep_px',  'lep_py',  'lep_pz', 'specJet_px', 'specJet_py', 'specJet_pz', 'top_px', 'top_py', 'top_pz', 'Wboson_px', 'Wboson_py', 'Wboson_pz', 
            'TightBJet_leading_px', 'TightBJet_leading_py', 'TightBJet_leading_pz'   
    ]


    all_vals = dataset_obj.variables.cpu().numpy()
    weights = dataset_obj.weights.cpu().numpy()
    
    w_sm = weights[:, 0]  
    w_eft = weights[:, 1] 


    for i, var_name in enumerate(var_list):

        
        vals = all_vals[:, i]

        plt.figure(figsize=(8, 6))
        
  
        bins = np.linspace(np.percentile(vals, 1), np.percentile(vals, 99), 50)



        counts_sm, _ = np.histogram(vals, bins=bins, weights=w_sm)
        counts_eft, _ = np.histogram(vals, bins=bins, weights=w_eft)

        bin_width = bins[1] - bins[0] 
        norm_sm = np.sum(counts_sm) * bin_width

        pdf_sm = counts_sm / norm_sm
        pdf_eft = counts_eft / norm_sm  

        
        plt.stairs(pdf_eft, bins, label='EFT (SM+linear)', color='dodgerblue', lw=2)
        plt.stairs(pdf_sm, bins, label='SM', color='orange', lw=2)

        plt.title(f"Distribution : {var_name}")
        plt.xlabel(var_name)
        plt.ylabel("Norm.")
        plt.legend(loc='upper right')
        plt.grid(alpha=0.3)

        output_path = f"{output_dir}/hist_{var_name}.png"
        plt.savefig(output_path)
        print(f"Graphique sauvegardé sous : {output_path}")
        plt.close()



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Générateur d'histogrammes SM vs EFT")
    parser.add_argument("--data-path", type=str, default="/home/cms/pbarbaroux/eq_CP-master/2018/t2/*.root", help="Path of the input dataset")
    parser.add_argument('--device', type=str, default='cpu', help='Device (cpu, cuda)')
    parser.add_argument("--name", type=str, default="/gridgroup/cms/pbarbaroux/results/histograms", help="output directory") 
    
    args = parser.parse_args()


    ds = dataset(path=args.data_path, device=args.device)


    make_histogram(ds, output_dir=args.name)


 
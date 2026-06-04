import torch
import numpy as np 
from tqdm import tqdm
from torch import optim
import os 
import json
import matplotlib.pyplot as plt
from collections import defaultdict 
import os 
import tempfile 
import pdb 

from torch.utils.data import DataLoader


if __name__ == "__main__":

    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument("--device"        ,  type=str  , default="cpu", help="Device (cpu, gpu number)")
    parser.add_argument("--name"          ,  type=str  , default="/gridgroup/cms/pbarbaroux/results/", help="output directory")
    parser.add_argument("--lr"            ,  type=float, default=0.001, help="Learning rate")
    parser.add_argument("--batch-size"    ,  type=int  , default=1000, help="Batch size")
    parser.add_argument("--num-threads"    ,  type=int  , default=16, help="Number of threads when running in cpu")
    parser.add_argument("--epochs"        ,  type=int  , default=1000, help="Number of epochs")
    parser.add_argument("--prefetch"      ,  type=str  , default=None, help="Temporary directory to prefetch data")
    parser.add_argument("--data-format"   ,  type=str  , default='root', help="Extension of input files")
    parser.add_argument("--data-path"     , type=str, default="/home/cms/pbarbaroux/eq_CP-master/2018/t2", help="Path of the input dataset")
    parser.add_argument("--analysis"     , type=str, default="singletop_pl", help="Analysis to run, defines dataset type and neural network")
    parser.add_argument("--load-model"     , type=str, default=None, help="Analysis to run, defines dataset type and neural network")
    parser.add_argument("--noequivariant"  , type=int, default=0, help="NN type")
    parser.add_argument("--no-plot"  ,  action='store_true',  help="Skip plotting" ) 
    parser.add_argument("--num-layers", type=int, default=9, help="Number of layers in the network")


    args = parser.parse_args()
    max_value=1

    if args.analysis == 'ttbar':
        from data_networks_ttbar import dataset, network
    elif args.analysis == 'ttbar_ideal':
        from data_networks_ttbar_ideal import dataset, network
    elif args.analysis == 'ttbar_withneutrinos':
        from data_networks_ttbar_withneutrinos import dataset, network
    elif args.analysis == 'ttbb_godmode':
        from data_networks_ttbb_godmode import dataset, network
    elif args.analysis == 'ttZ_3l':
        from data_networks_ttZ import dataset, network
    elif args.analysis == 'ttZ_3l_v2':
        from data_networks_ttZ_v2 import dataset, network
    elif args.analysis == 'ttA_1l':
        from data_networks_ttA_1l import dataset, network
    elif args.analysis == 'ttW':
        from data_networks_ttW import dataset, network
        max_value=0.05
    elif args.analysis == 'ttbar_pl':
        from data_networks_ttbar_particle_level import dataset
        if bool(args.noequivariant):
           from data_networks_ttbar_particle_level import network_noeq as network
           print("no equivariant")
        else:
           from data_networks_ttbar_particle_level import network
           print("equivariant")
    elif args.analysis == 'singletop_pl':
        from data_networks_singletop_particle_level import dataset
        if bool(args.noequivariant):
           from data_networks_singletop_particle_level import network_noeq as network
           print("no equivariant")
        else:
           from data_networks_singletop_particle_level import network
           print("equivariant")
    elif args.analysis == 'ttA_pl':
        from data_networks_ttA_particle_level import dataset, network
    elif args.analysis == 'ww':
        from data_networks_ww import dataset, network
    elif args.analysis == 'wz':
        from data_networks_wz_particle_level import dataset, network
    elif args.analysis == 'tzq_pl':
        from data_networks_tZq_particle_level import dataset, network
        max_value=0.4
    elif args.analysis == 'ttz_pl':
        from data_networks_ttZ_particle_level import dataset, network
    elif args.analysis == "ttA_delphes": 
        from data_networks_ttA_delphes import dataset, network
    elif args.analysis == "wz_delphes": 
        from data_networks_wz_delphes import dataset, network
    elif args.analysis == "ttZ_reco": 
        from data_networks_ttZ_reco_level import dataset, network
    elif args.analysis == "ttZ_full": 
        from data_networks_full_ttZ_ctZI import dataset, network
    elif args.analysis == "ttZ_ctGI_full": 
        from data_networks_full_ttZ_ctGI import dataset, network
    elif args.analysis == "ttZ_ctZI_4l": 
        from data_networks_full_ttZ4l_ctZI import dataset, network
    elif args.analysis == "tZq_full": 
        from data_networks_full_tZq_ctWI import dataset, network
    elif args.analysis == "tZq_full_peryear": 
        from data_networks_full_tZq_ctWI_peryear import dataset, network
    elif args.analysis == "ttZ_full_peryear": 
        from data_networks_full_ttZ_ctZI_peryear import dataset, network
    elif args.analysis == "ctZI_full_peryear": 
        from data_networks_full_weighted_ctZI_perYear import dataset, network
    elif args.analysis == "ctWI_full_peryear": 
        from data_networks_full_weighted_ctWI_perYear import dataset, network

        
    elif args.analysis == "ctGI_full": 
        from data_networks_full_weighted_ctGI import dataset, network

    else:
        raise NotImplementedError(f"Option {args.analysis} not implemented")

    if args == 'cpu':
        torch.set_num_threads(args.num_threads)
        

    os.makedirs( args.name, exist_ok=True)
    if args.prefetch is not None:
        #dirpath = tempfile.mkdtemp(dir=args.prefetch)
        tempdir = tempfile.TemporaryDirectory(dir=args.prefetch)
        print(f"We are prefetching to {tempdir.name}")
        os.system(f'cp -r {args.data_path}/* {tempdir.name}/.')
        data_path=tempdir.name
    else:
        data_path=args.data_path

    print("Loading training ")
    training =dataset( f'{data_path}/*.{args.data_format}'     , device=args.device)
    print("Loading test ")
    test     =dataset( f'{data_path}/test/*.{args.data_format}', device='cpu')


    net=network(args.device, num_layers=args.num_layers).to(args.device)



    dataloader = DataLoader( training, batch_size=args.batch_size, shuffle=True) 
    test_loader  = DataLoader(test, batch_size=1000)


    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    if args.load_model is not None:
        model_state = torch.load(args.load_model, map_location=args.device)
        net.load_state_dict( model_state ) 
        model_dir, model_file=os.path.split( args.load_model) 
        opt_state   = torch.load( model_dir +  '/optimizer_' + model_file)
        optimizer.load_state_dict(opt_state)
    
    def loss_func( weight, score, control):
        return torch.mean(weight[:,0]*(score[:,0]-(weight[:,1]/weight[:,0]))**2)


    train_loss_history=[]
    test_loss_history =[]

# For early stopping
    patience = 30                
    patience_counter = 0          
    best_test_loss = float('inf') 
    stopped_epoch = args.epochs  
#

    for ep in range(args.epochs):
        print("Epoch", ep)
        loop=tqdm( dataloader)
        loss_per_batch=[]
        for ibatch, (weight, control, input_vars) in enumerate(loop):
            optimizer.zero_grad()
            score=net( input_vars )
            loss=loss_func( weight, score, control)
            loss_per_batch.append( loss.item() )
            loop.set_description("Batch loss: %f"%loss.item())
            loss.backward()
            optimizer.step()
            

        with torch.no_grad():
            



            def do_end_of_era_processing( dataset, name, is_last = False):
                loss=0; count=0
                regressed = defaultdict(list)
                truth     = defaultdict(list)
                sm        = defaultdict(list)

                binnings  = {}

                for_plot_true=torch.empty(0, device=args.device); for_plot_regress=torch.empty(0, device=args.device)
                for weight, control, input_vars in dataset:


                    weight = weight.to(args.device)
                    control = control.to(args.device)

                    score=net(input_vars.to(args.device))
                    loss +=loss_func( weight, score, control)*weight.shape[0] # multiply bc loss gives the average
                    count+=weight.shape[0]
                    

                    if (ep%30== 0 or is_last) and not args.no_plot:
                        all_regressed = defaultdict(list)
                        all_truth     = defaultdict(list)
                        all_sm        = defaultdict(list)
                        
                        for_plot_true   =torch.cat( [for_plot_true   , weight[:,1]/weight[:,0]])
                        for_plot_regress=torch.cat( [for_plot_regress, score])
                        for var in range(control.shape[1]):
                            if hasattr(training, 'var_range'):
                                binning = np.linspace(training.var_range[var][0],training.var_range[var][1])
                            else:
                                binning = np.linspace(-1,1,59)


                            

                            control_np = control[:,var].cpu().numpy()
                            w_regress_np = (weight[:,0]*score[:,0]).cpu().numpy()
                            w_truth_np = weight[:,1].cpu().numpy()
                            w_sm_np = weight[:,0].cpu().numpy()
                            regressed[var].append( np.histogram( control_np, weights=w_regress_np, bins=binning)[0])
                            truth    [var].append( np.histogram( control_np, weights=w_truth_np   , bins=binning)[0])
                            sm       [var].append( np.histogram( control_np, weights=w_sm_np      , bins=binning)[0])
                            binnings [var]=binning


                        

                        bins=np.linspace(-max_value,max_value,26)
                        content,bins=np.histogram( score[:,0].cpu(), weights=(weight[:,0].cpu()*score[:,0].cpu()), bins=bins)
                        regressed[control.shape[1]].append( content)
                        truth    [control.shape[1]].append( np.histogram( score[:,0].cpu(), weights=(weight[:,1].cpu())           , bins=bins)[0])
                        sm       [control.shape[1]].append( np.histogram( score[:,0].cpu(), weights=(weight[:,0].cpu())           , bins=bins)[0])
                        binnings [control.shape[1]]=bins
                    

                if (ep%30== 0 or is_last) and not args.no_plot:

                    plots_epoch={}
                    for what in regressed:
                        
                        all_regressed[what] = sum(regressed[what])
                        all_truth    [what] = sum(truth[what])
                        all_sm       [what] = sum(sm[what])


                        thebinning=(binnings[what][1:]+binnings[what][:-1])/2
                        plt.plot(thebinning, all_truth[what], label='Linear')
                        plt.plot(thebinning, all_sm[what]   , label='SM')            
                        plt.plot([-max_value, max_value], [0,0], 'k')
                        plt.legend()
                        plt.tight_layout()
                        plt.xlabel('Algorithm score')
                        plt.ylabel('Number of events')
                        plt.title(f"Histogram {name} (Epoch {ep})")
                        plt.savefig(f'{args.name}/histogram_{name}_var_{what}_epoch_{ep}.png', bbox_inches="tight")
                        plt.clf()
                        
                        plots_epoch[f'histogram_{name}_{what}']={}
                        plots_epoch[f'histogram_{name}_{what}']['binning']=binnings[what].tolist()
                        plots_epoch[f'histogram_{name}_{what}']['SM']     =(all_sm[what]      ).tolist() 
                        plots_epoch[f'histogram_{name}_{what}']['linear'] =(all_truth[what]).tolist() 
                        

                       
                        with np.errstate(divide='ignore', invalid='ignore'):

                                all_regressed[what] = np.divide(all_regressed[what], all_sm[what], 
                                                                    out=np.zeros_like(all_regressed[what]), 
                                                                    where=all_sm[what]!=0)
    
                                all_truth[what]    = np.divide(all_truth[what], all_sm[what], 
                                                                    out=np.zeros_like(all_truth[what]), 
                                                                    where=all_sm[what]!=0)
                     


                        plt.plot( thebinning, all_regressed[what], label='Regressed')
                        plt.plot( thebinning, all_truth[what]    , label='Truth')
                        plt.tight_layout()
                        plt.title(f"Closure {name} (Epoch {ep})")
                        plt.savefig( f'{args.name}/closure_{name}_var_{what}_epoch_{ep}.png', bbox_inches="tight")
                        plt.clf()
                        plots_epoch[f'closure_{name}_{what}']={}
                        plots_epoch[f'closure_{name}_{what}']['binning']=binnings[what].tolist()
                        plots_epoch[f'closure_{name}_{what}']['regressed'] =all_regressed[what].tolist()
                        plots_epoch[f'closure_{name}_{what}']['truth']     =all_truth[what].tolist()
                    with open(f'{args.name}/plots_{name}_epoch_{ep}.txt', 'w') as f:
                        json.dump(plots_epoch, f)


                return loss/count



# Early stopping



            train_loss = do_end_of_era_processing(dataloader, 'train', is_last=False)
            test_loss  = do_end_of_era_processing(test_loader , 'test', is_last=False)

            current_train_loss = train_loss.detach().cpu().item()
            current_test_loss = test_loss.detach().cpu().item()
            
            train_loss_history.append( current_train_loss )
            test_loss_history.append( current_test_loss )
            
            print(f"Epoch {ep:03d}: Loss (train) {current_train_loss:.5e}, Loss (test): {current_test_loss:.5e}")
            
            
            torch.save( net.state_dict(), f"{args.name}/state_{ep}.pt")
            torch.save( optimizer.state_dict(), f"{args.name}/optimizer_state_{ep}.pt")
            torch.save( test_loss, f"{args.name}/testloss_{ep}.pt")
            torch.save( train_loss, f"{args.name}/trainloss_{ep}.pt")
            

            if current_test_loss < best_test_loss:
                best_test_loss = current_test_loss
                patience_counter = 0
                torch.save(net.state_dict(), f"{args.name}/best_model_state.pt")
                torch.save(optimizer.state_dict(), f"{args.name}/best_optimizer_state.pt")
            else:
                patience_counter += 1

            is_last_epoch = (ep == args.epochs - 1)
            will_stop = (patience_counter >= patience)

            if (is_last_epoch or will_stop):
                stopped_epoch = ep + 1  
                _ = do_end_of_era_processing(dataloader, 'train', is_last=True)
                _ = do_end_of_era_processing(test_loader , 'test', is_last=True)


            epochs_range = [x+1 for x in range(ep+1)]
            plt.plot( epochs_range, train_loss_history, label='Train')
            plt.plot( epochs_range, test_loss_history, label='Test')
            

            plt.legend()
            plt.tight_layout()
            plt.yscale('log')
            plt.xlabel('Epochs')
            plt.ylabel('Loss')
            plt.title(f'Training History (Stopped at Epoch {stopped_epoch})')
            plt.savefig(f"{args.name}/training_history.png", bbox_inches="tight")
            plt.clf()
            


            if patience_counter >= patience:
                print(f" Early Stopping : no ameliorations on test Loss since {patience} epochs. The training stops at epoch {ep}")
                break


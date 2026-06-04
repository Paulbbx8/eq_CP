


from torch.utils.data import Dataset, IterableDataset
import torch.nn as nn
import glob 
import torch 
import uproot 
import tables 
import pandas as pd 
import numpy as np


class dataset( Dataset ):
    def __init__( self, path, device):
        self.files=glob.glob(path)
        self.device=device

        dfs=[]
        for f in self.files:
            if f.endswith('.root'):
                thedata=uproot.open(f)['outputTree'].arrays(library='pd')
            elif f.endswith('.hdf'):
                thedata=pd.read_hdf(f, 'df')
            dfs.append(thedata)

        big_df=pd.concat( dfs )
        self.length=len(big_df)




        #for t data

        """
        lep_eta  = big_df['lep_eta'].values
        lep_phi  = big_df['lep_phi'].values
        lep_pt   = big_df['lep_pt'].values
        
        spec_mass  = big_df['specJet_mass'].values    
        spec_pt  = big_df['specJet_pt'].values
        spec_eta = big_df['specJet_eta'].values
        spec_phi = big_df['specJet_phi'].values
        
        met_phi  = big_df['MET_phi_corr'].values
        nu_pt    = big_df['nu_pt'].values

        top_mass    = big_df['top_mass'].values
        top_pt = big_df['top_pt'].values
        top_eta  = big_df['top_eta'].values
        top_phi  = big_df['top_phi'].values
        
        w_pt     = big_df['Wboson_pt'].values
        w_phi    = big_df['Wboson_phi'].values
        w_rap    = big_df['Wboson_rapidity'].values
        w_transversMass    = big_df['Wboson_transversMass_fixedlep_pt_45'].values

        cosTheta    = big_df['cosTheta_star_WRestFrame'].values

        Bjet_pt    = big_df['TightBJet_leading_pt'].values
        Bjet_eta    = big_df['TightBJet_leading_eta'].values
        Bjet_phi    = big_df['TightBJet_leading_phi'].values

        LHEWeight_SM  = big_df['LHEWeight_SM'].values
        LHEWeight_ctwi_p2  = big_df['LHEWeight_ctwi_p2'].values
        LHEWeight_ctwi_m2  = big_df['LHEWeight_ctwi_m2'].values


        linearweight = 1/4*(LHEWeight_ctwi_p2-LHEWeight_ctwi_m2)

        lep_px = lep_pt * np.cos(lep_phi)
        lep_py = lep_pt * np.sin(lep_phi)
        lep_pz = lep_pt * np.sinh(lep_eta)
        
        spec_px = spec_pt * np.cos(spec_phi)
        spec_py = spec_pt * np.sin(spec_phi)
        spec_pz = spec_pt * np.sinh(spec_eta)
        
        top_px = top_pt * np.cos(top_phi)
        top_py = top_pt * np.sin(top_phi)
        top_pz = top_pt * np.sinh(top_eta)
        
        w_px = w_pt * np.cos(w_phi)
        w_py = w_pt * np.sin(w_phi)
        w_pz = w_pt * np.sinh(w_rap) 

        met_px = nu_pt*np.cos(met_phi)    
        met_py = nu_pt*np.sin(met_phi)

        Bjet_px = Bjet_pt * np.cos(Bjet_phi)
        Bjet_py = Bjet_pt * np.sin(Bjet_phi)
        Bjet_pz = Bjet_pt * np.sinh(Bjet_eta) 

        self.control_vars=torch.Tensor( big_df[['phi_star_new','cosTheta_starY','cosTheta_star_WRestFrame']].values).to(self.device)

        self.weights =torch.Tensor(np.stack([LHEWeight_SM, linearweight], axis=1)).to(self.device)

        #"""
        

        #"""
        cosTheta_starZ_new = big_df['cosTheta_starZ_new'].values
        cosTheta_starY_new = big_df['cosTheta_starY_new'].values
        cosTheta_starX_new = big_df['cosTheta_starX_new'].values

        cosTheta_starY_WRestFrame_new = big_df['cosTheta_starY_WRestFrame_new'].values
        cosTheta_starX_WRestFrame_new = big_df['cosTheta_starX_WRestFrame_new'].values
        cosTheta_starZ_WRestFrame_new = big_df['cosTheta_starZ_WRestFrame_new'].values
        cosTheta_star_WRestFrame = big_df['cosTheta_star_WRestFrame'].values

        deltaEta_muon_b_jet  = big_df['deltaEta_muon_b_jet'].values

        deltaR_light_b_jets  = big_df['deltaR_light_b_jets'].values

        phi_star_new = big_df['phi_star_new'].values

        sphericity = big_df['sphericity'].values

        cosTheta_starY = big_df['cosTheta_starY'].values
        cosTheta_star = big_df['cosTheta_star'].values

        specJet_mass  = big_df['specJet_mass'].values    
        specJet_pt  = big_df['specJet_pt'].values
        specJet_eta = big_df['specJet_eta'].values
        specJet_phi = big_df['specJet_phi'].values

        lep_eta  = big_df['lep_eta'].values
        lep_phi  = big_df['lep_phi'].values
        lep_pt   = big_df['lep_pt'].values

        nu_pt    = big_df['nu_pt'].values
        MET_phi_corr  = big_df['MET_phi_corr'].values

        Wboson_transversMass_fixedlep_pt_45    = big_df['Wboson_transversMass_fixedlep_pt_45'].values

        top_mass    = big_df['top_mass'].values
        top_pt = big_df['top_pt'].values
        top_eta  = big_df['top_eta'].values
        top_phi  = big_df['top_phi'].values

        Mlnubj_forBDT  = big_df['Mlnubj_forBDT'].values        
    
        nu_pz     = big_df['nu_pz'].values
        nu_px    = big_df['nu_px'].values
        nu_py    = big_df['nu_py'].values
        nu_energy    = big_df['nu_energy'].values

        TightBJet_leading_pt    = big_df['TightBJet_leading_pt'].values
        TightBJet_leading_eta    = big_df['TightBJet_leading_eta'].values
        TightBJet_leading_phi    = big_df['TightBJet_leading_phi'].values
        TightBJet_leading_mass    = big_df['TightBJet_leading_mass'].values

        mlb = big_df['mlb'].values

        Wboson_pt     = big_df['Wboson_pt'].values
        Wboson_phi    = big_df['Wboson_phi'].values
        Wboson_rapidity   = big_df['Wboson_rapidity'].values
        Wboson_mass    = big_df['Wboson_mass'].values

        evWeight = big_df['evWeight'].values

        LHEWeight_SM  = big_df['LHEWeight_SM'].values
        LHEWeight_ctwi_p2  = big_df['LHEWeight_ctwi_p2'].values
        LHEWeight_ctwi_m2  = big_df['LHEWeight_ctwi_m2'].values
        LHEWeight_cbwi_p2  = big_df['LHEWeight_cbwi_p2'].values
        LHEWeight_cbwi_m2  = big_df['LHEWeight_cbwi_m2'].values
        LHEWeight_cptbi_p5  = big_df['LHEWeight_cptbi_p5'].values
        LHEWeight_cptbi_m5  = big_df['LHEWeight_cptbi_m5'].values



        linearweight = 1/4*(LHEWeight_ctwi_p2-LHEWeight_ctwi_m2)

        lep_px = lep_pt * np.cos(lep_phi)
        lep_py = lep_pt * np.sin(lep_phi)
        lep_pz = lep_pt * np.sinh(lep_eta)
        
        specJet_px = specJet_pt * np.cos(specJet_phi)
        specJet_py = specJet_pt * np.sin(specJet_phi)
        specJet_pz = specJet_pt * np.sinh(specJet_eta)
        
        top_px = top_pt * np.cos(top_phi)
        top_py = top_pt * np.sin(top_phi)
        top_pz = top_pt * np.sinh(top_eta)
        
        Wboson_px = Wboson_pt * np.cos(Wboson_phi)
        Wboson_py = Wboson_pt * np.sin(Wboson_phi)
        Wboson_pz = Wboson_pt * np.sinh(Wboson_rapidity) 

        TightBJet_leading_px = TightBJet_leading_pt * np.cos(TightBJet_leading_phi)
        TightBJet_leading_py = TightBJet_leading_pt * np.sin(TightBJet_leading_phi)
        TightBJet_leading_pz = TightBJet_leading_pt * np.sinh(TightBJet_leading_eta) 

        
        linear_BSM_weight = LHEWeight_ctwi_p2-LHEWeight_SM

        self.control_vars=torch.Tensor( np.stack([phi_star_new, cosTheta_starY, cosTheta_star_WRestFrame], axis=1)).to(self.device)

        self.weights =torch.Tensor(np.stack([LHEWeight_SM, linearweight], axis=1)).to(self.device)






        #for histograms
        '''
        
        self.variables = torch.Tensor(np.stack([
            cosTheta_starZ_new,  cosTheta_starX_new,  cosTheta_starY_new, cosTheta_starY_WRestFrame_new, cosTheta_starX_WRestFrame_new, 
            cosTheta_starZ_WRestFrame_new, cosTheta_star_WRestFrame, deltaEta_muon_b_jet, deltaR_light_b_jets, 
            phi_star_new, sphericity, cosTheta_starY, cosTheta_star, specJet_mass, specJet_pt, specJet_eta, specJet_phi,
            lep_eta, lep_phi, lep_pt, nu_pt, MET_phi_corr, Wboson_transversMass_fixedlep_pt_45, top_mass, top_pt, top_eta, top_phi,
            Mlnubj_forBDT, nu_pz, nu_px, nu_py, nu_energy, TightBJet_leading_pt, TightBJet_leading_eta, 
            TightBJet_leading_phi, TightBJet_leading_mass, mlb, Wboson_pt, Wboson_phi, Wboson_rapidity, Wboson_mass, evWeight, 
            lep_px,  lep_py,  lep_pz, specJet_px, specJet_py, specJet_pz, top_px, top_py, top_pz, Wboson_px, Wboson_py, Wboson_pz, 
            TightBJet_leading_px, TightBJet_leading_py, TightBJet_leading_pz          
        ], axis=1)).to(self.device)
        #'''






        #"""

        #1 angles, topmass
        '''
        self.variables=torch.Tensor(np.stack(['lep_eta', 'lep_phi', 'lep_pt',
                                             'spec_pt', 'spec_eta', 'spec_phi', 'met_phi',
                                             'top_mass', 'top_eta', 'top_phi', 'w_pt',
                                             'w_phi', 'w_rap','nu_pt'], axis = 1)).to(self.device) 
        
        


        '''        


        #2 xyz metphipt
        
        '''
        self.variables = torch.Tensor(np.stack([
            lep_px,  lep_py,  lep_pz,   # 0, 1, 2  
            spec_px, spec_py, spec_pz,  # 3, 4, 5  
            met_phi,                    # 6        
            top_px, top_py, top_pz, # 7, 8, 9  
            w_px,    w_py,    w_pz,     # 10, 11, 12 
            nu_pt                       # 13       
        ], axis=1)).to(self.device)

        #'''

        #3 allxyz

        '''
        self.variables = torch.Tensor(np.stack([
            lep_px,  lep_py,  lep_pz,   # 0, 1, 2  
            spec_px, spec_py, spec_pz,  # 3, 4, 5       
            top_px, top_py, top_pz, # 6, 7, 8  
            w_px,    w_py,    w_pz,     # 9, 10, 11 
            met_px, met_py               # 12, 13   
        ], axis=1)).to(self.device)
        #'''


        #4 xyz + top mass + wtransvers mass + cosTheta
        '''

        self.variables = torch.Tensor(np.stack([
            Bjet_px ,  Bjet_py ,  Bjet_pz ,   # 0, 1, 2  
            w_transversMass, top_mass, cosTheta,  # 3, 4, 5       
            top_px, top_py, top_pz, # 6, 7, 8  
            w_px,    w_py,    w_pz,     # 9, 10, 11 
            met_px, met_py               # 12, 13   
        ], axis=1)).to(self.device)

        #'''

        #5 variables

        '''

        self.variables = torch.Tensor(np.stack([
            Bjet_px ,  Bjet_py ,  Bjet_pz ,         # 0, 1, 2  
            spec_px, spec_py, top_mass,             # 3, 4, 5       
            top_px, top_py, top_pz,                 # 6, 7, 8  
            w_px,    w_py,    w_pz,                 # 9, 10, 11 
            met_px, met_py                          # 12, 13   
        ], axis=1)).to(self.device)

        #'''




        #6 allxyz + top mass + spec mass
        '''
        self.variables = torch.Tensor(np.stack([
            lep_px,  lep_py,  lep_pz,   # 0, 1, 2  
            spec_px, spec_py, spec_pz,  # 3, 4, 5       
            top_px, top_py, top_pz, # 6, 7, 8  
            w_px,    w_py,    w_pz,     # 9, 10, 11 
            top_mass, spec_mass               # 12, 13   
        ], axis=1)).to(self.device)
        #'''


        #7 18 variables allxyz
        '''
        self.variables = torch.Tensor(np.stack([
            lep_px,  lep_py,  lep_pz,                                                # 0, 1, 2  
            specJet_px, specJet_py, specJet_pz,                                      # 3, 4, 5   
            TightBJet_leading_px ,  TightBJet_leading_py ,  TightBJet_leading_pz ,   # 6, 7, 8    
            Wboson_px,    Wboson_py,    Wboson_pz,                                   # 9, 10, 11 
            top_px, top_py, top_pz,                                                  # 12, 13, 14
            nu_px, nu_py, nu_pz                                                      # 15, 16, 17
                              
        ], axis=1)).to(self.device)
        #'''


        #8 20 variables allxyz + top mass + w mass
        #'''
        self.variables = torch.Tensor(np.stack([
            lep_px,  lep_py,  lep_pz,                                                # 0, 1, 2  
            specJet_px, specJet_py, specJet_pz,                                      # 3, 4, 5   
            TightBJet_leading_px ,  TightBJet_leading_py ,  TightBJet_leading_pz ,   # 6, 7, 8    
            Wboson_px,    Wboson_py,    Wboson_pz,                                   # 9, 10, 11 
            top_px, top_py, top_pz,                                                  # 12, 13, 14
            nu_px, nu_py, nu_pz,                                                      # 15, 16, 17
            top_mass, Wboson_mass                                                       # 18, 19
                              
        ], axis=1)).to(self.device)
        #'''






    def __len__(self):
        return self.length

    def __getitem__(self, i):
        return self.weights[i,:], self.control_vars[i,:], self.variables[i,:]
    


    def name_cvaris(self,index):
        if index == 0:
            return  "phi_star_new"
        elif index == 1:
            return  "cosTheta_starY"
        elif index == 2:
            return  "cosTheta_star_WRestFrame"
               




class network(nn.Module):

    def __init__(self, device, num_layers=9): 
        super().__init__()
        self.device = device
        layers = []
        

        layers.append(nn.Linear(20, 80))
        layers.append(nn.LeakyReLU())
        

        for _ in range(num_layers - 4):
            layers.append(nn.Linear(80, 80))
            layers.append(nn.LeakyReLU())
            
        layers.append(nn.Linear(80, 40))
        layers.append(nn.LeakyReLU())
        layers.append(nn.Linear(40, 20))
        layers.append(nn.LeakyReLU())
        layers.append(nn.Linear(20, 1))
        
        self.main_module = nn.Sequential(*layers)
        self.main_module.to(device)


    def forward(self, x):

        



        
        #1
        """
        cpx = torch.stack([-x[:, 0],   # lep_eta
                           -x[:, 1],   # lep_phi 
                            x[:, 2],   # lep_pt
                            x[:, 3],   # specJet_pt
                           -x[:, 4],   # specJet_eta
                           -x[:, 5],   # specJet_phi
                           -x[:, 6],   # MET_phi_corr
                            x[:, 7],   # top_mass/pt
                           -x[:, 8],   # top_eta
                           -x[:, 9],   # top_phi
                            x[:, 10],  # Wboson_pt
                           -x[:, 11], # Wboson_phi
                           -x[:, 12], # Wboson_rapidity
                            x[:, 13]], # nu_pt
                          dim=1).to(self.device)

        """



        #2
        '''
        cpx = torch.stack([-x[:, 0],   # lep_px
                           -x[:, 1],   # lep_py 
                           -x[:, 2],   # lep_pz
                           -x[:, 3],   # specJet_px
                           -x[:, 4],   # specJet_py
                           -x[:, 5],   # specJet_pz
                           -x[:, 6],   # MET_phi_corr
                           -x[:, 7],   # top_px
                           -x[:, 8],   # top_py
                           -x[:, 9],   # top_pz
                           -x[:, 10],  # Wboson_px
                           -x[:, 11], # Wboson_py
                           -x[:, 12], # Wboson_pz
                            x[:, 13]], # nu_pt
                          dim=1).to(self.device)


        '''
        #3
        '''
        
        cpx = torch.stack([-x[:, 0],   # lep_px
                           -x[:, 1],   # lep_py 
                           -x[:, 2],   # lep_pz
                           -x[:, 3],   # specJet_px
                           -x[:, 4],   # specJet_py
                           -x[:, 5],   # specJet_pz
                           -x[:, 6],   # top_px
                           -x[:, 7],   # top_py
                           -x[:, 8],   # top_pz
                           -x[:, 9],  # Wboson_px
                           -x[:, 10], # Wboson_py
                           -x[:, 11], # Wboson_pz
                            -x[:, 12], # met_px
                            -x[:, 13]], # met_py
                          dim=1).to(self.device)
        #'''

        #4
        '''
        
        cpx = torch.stack([-x[:, 0],   # Bjet_px
                           -x[:, 1],   # Bjet_py 
                           -x[:, 2],   # Bjet_pz
                           x[:, 3],   # wtransversemass
                           x[:, 4],   # top_mass
                           x[:, 5],   # cos_Theta
                           -x[:, 6],   # top_px
                           -x[:, 7],   # top_py
                           -x[:, 8],   # top_pz
                           -x[:, 9],  # Wboson_px
                           -x[:, 10], # Wboson_py
                           -x[:, 11], # Wboson_pz
                            -x[:, 12], # met_px
                            -x[:, 13]], # met_py
                          dim=1).to(self.device)
        #'''



        #5
        '''
        
        cpx = torch.stack([-x[:, 0],   # Bjet_px
                           -x[:, 1],   # Bjet_py 
                           -x[:, 2],   # Bjet_pz
                           -x[:, 3],   # spect_px
                           -x[:, 4],   # spect_py
                           x[:, 5],   # top_mass
                           -x[:, 6],   # top_px
                           -x[:, 7],   # top_py
                           -x[:, 8],   # top_pz
                           -x[:, 9],  # Wboson_px
                           -x[:, 10], # Wboson_py
                           -x[:, 11], # Wboson_pz
                            -x[:, 12], # met_px
                            -x[:, 13]], # met_py
                          dim=1).to(self.device)
        #'''


        #6 allxyz + top mass + spec mass
        '''
        
        cpx = torch.stack([-x[:, 0],   # lep_px
                           -x[:, 1],   # lep_py 
                           -x[:, 2],   # lep_pz
                           -x[:, 3],   # specJet_px
                           -x[:, 4],   # specJet_py
                           -x[:, 5],   # specJet_pz
                           -x[:, 6],   # top_px
                           -x[:, 7],   # top_py
                           -x[:, 8],   # top_pz
                           -x[:, 9],  # Wboson_px
                           -x[:, 10], # Wboson_py
                           -x[:, 11], # Wboson_pz
                            x[:, 12], # top_mass
                            x[:, 13]], # spec_mass
                          dim=1).to(self.device)
        #'''


        #7 18 variables allxyz
        '''

        cpx = torch.stack([-x[:, 0],   # lep_px
                           -x[:, 1],   # lep_py 
                           -x[:, 2],   # lep_pz
                           -x[:, 3],   # specJet_px
                           -x[:, 4],   # specJet_py
                           -x[:, 5],   # specJet_pz
                           -x[:, 6],  # ThightBJet_leading_px
                           -x[:, 7], # ThightBJet_leading_py
                           -x[:, 8], # ThightBJet_leading_pz
                           -x[:, 9],   # Wboson_px
                           -x[:, 10], # Wboson_py
                           -x[:, 11], # Wboson_pz
                           -x[:, 12],   # top_px
                           -x[:, 13],   # top_py
                           -x[:, 14],   # top_pz
                           -x[:, 15], # nu_px
                           -x[:, 16], # nu_py
                           -x[:, 17]], # nu_pz

                          dim=1).to(self.device)
        #'''

        #8 20 variables allxyz + top mass + w mass
        #'''
        cpx = torch.stack([-x[:, 0],   # lep_px
                           -x[:, 1],   # lep_py 
                           -x[:, 2],   # lep_pz
                           -x[:, 3],   # specJet_px
                           -x[:, 4],   # specJet_py
                           -x[:, 5],   # specJet_pz
                           -x[:, 6],  # ThightBJet_leading_px
                           -x[:, 7], # ThightBJet_leading_py
                           -x[:, 8], # ThightBJet_leading_pz
                           -x[:, 9],   # Wboson_px
                           -x[:, 10], # Wboson_py
                           -x[:, 11], # Wboson_pz
                           -x[:, 12],   # top_px
                           -x[:, 13],   # top_py
                           -x[:, 14],   # top_pz
                           -x[:, 15], # nu_px
                           -x[:, 16], # nu_py
                           -x[:, 17], # nu_pz
                           x[:, 18],   # top_mass
                           x[:, 19]],   # Wboson_mass

                          dim=1).to(self.device)
        #'''
        


        return self.main_module(x) - self.main_module(cpx)
        














        
class network_noeq(nn.Module):

    def __init__(self, device, num_layers=9): 
        super().__init__()
        self.device = device
        layers = []
        

        layers.append(nn.Linear(20, 80))
        layers.append(nn.LeakyReLU())
        

        for _ in range(num_layers - 4):
            layers.append(nn.Linear(80, 80))
            layers.append(nn.LeakyReLU())
            
        layers.append(nn.Linear(80, 40))
        layers.append(nn.LeakyReLU())
        layers.append(nn.Linear(40, 20))
        layers.append(nn.LeakyReLU())
        layers.append(nn.Linear(20, 1))
        
        self.main_module = nn.Sequential(*layers)
        self.main_module.to(device)


    def forward(self, x):
        return self.main_module(x)



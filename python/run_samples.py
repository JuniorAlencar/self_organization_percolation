import os
from pathlib import Path
import numpy as np
from src.run_samples_functions import shell_data

# Garante que os scripts shell sejam gerados na pasta shells/ do projeto
os.chdir(Path(__file__).resolve().parent)
# DIM = 2 ==========================================
# L = 512, N_samples = 1400, max_steps = 1500
# L = 1024, N_samples = 1000, max_steps = 2000
# L = 1448, N_samples = 9000, max_steps = 2400
# L = 2048, N_samples = 800, max_steps = 3000
# L = 2896, N_samples = 600, max_steps = 3800
# L = 4096, N_samples = 400, max_steps = 4500
# L = 4598, N_samples = 360, max_steps = 4800
# L = 5161, N_samples = 330, max_steps = 5200
# L = 5793, N_samples = 300, max_steps = 5600
# L = 6502, N_samples = 265, max_steps = 6000
# L = 7298, N_samples = 230, max_steps = 6500
# L = 8192, N_samples = 200, max_steps = 7000
# L = 9742, N_samples = 175, max_steps = 7800
# L = 11585, N_samples = 150, max_steps = 8800
# L = 13777, N_samples = 125, max_steps = 9800
# L = 16384, N_samples = 100, max_steps = 11000

# DIM = 3 ==========================================
# L = 64, N_samples = 700, max_steps = 700
# L = 128, N_samples = 400, max_steps = 800
# L = 256, N_samples = 200, max_steps = 1000
# L = 512, N_samples = 100, max_steps = 1200
# L = 1024, N_samples = 50, max_steps = 1500
# L = 2048, N_samples = 25, max_steps = 2000

# ==============================================================================


# =============================================================================
# PARAMETROS DA SIMULACAO (2D 1-COLOR)
# =============================================================================
seed = -1
dim = 3
nc = 1
c = 0.05
f_T = 0.0
P0 = 0.2

rho = [1.0 / nc]
multi = True
Equilibration = 'false'
Properties = 'false'
Mode = 'growth_test'
InitialLayout = 'alternating'
ControlRule = 'linear'

#Configuração otimizada para cálculo das médias das caudas (DIM = 2)
# CONFIG_2D = {
#     #   L:    (N_samples, max_steps)
#     512:  (15000,  1500),
#     1024:  (14000,  2000),
#     1448:  ( 13000,  2400),
#     2048:  ( 12000,  3000),
#     2896:  ( 11000,  3800),
# #    4096:  ( 400,  4500),
# #    4598:  ( 9500,  4800),
# #    5161:  ( 9000,  5200),
# #    5793:  ( 8500,  5600),
# #    6502:  ( 8000,  6000),
# #    7298:  ( 7500,  6500),
# #    8192:  ( 7000,  7000),
# #    9742:  ( 6500,  7800),
# #    11585:  ( 6000,  8800),
# #    13777:  ( 5500,  9800),
# #    16384:  ( 100, 11000),
# }
CONFIG_2D = {
     #   L:    (N_samples, max_steps)
    512:  (1400,  1500),
    1024:  (1000,  2000),
    1448:  ( 900,  2400),
    2048:  ( 800,  3000),
    2896:  ( 600,  3800),
    #4096:  ( 400,  4500),
    #4598:  ( 360,  4800),
#    5161:  ( 330,  5200),
    #5793:  ( 300,  5600),
    #6502:  ( 265,  6000),
#    7298:  ( 230,  6500),
    #8192:  ( 200,  7000),
    #9742:  ( 175,  7800),
    #11585:  ( 150,  8800),
    #13777:  ( 125,  9800),
    #16384:  ( 100, 11000),
}

# Configuração otimizada para cálculo das médias das caudas (DIM = 3)
CONFIG_3D = {
    #    L:    (N_samples, max_steps)
#        64:  ( 700,   1000),
       #128:  ( 400,   1200),
       #256:  ( 200,  1300),
       #512:  ( 100,  1400),
       645:  (  80,  1500),
       813:  (  65,  1600),
      #1024:  (  50,  1700),
      #1290:  (  40,  1750),
      #1625:  (  30,  1800),
#      2048:  (  25,  2000),
}


config = CONFIG_2D if dim == 2 else CONFIG_3D

#N_samples = [200, 50]
#L_lst = [16384]
#N_samples = [200, 50]
#p0 = 0.8
#p0 = 0.5
p0_2D = 0.8
p0_3D = 0.5
p0 = p0_2D if dim == 2 else p0_3D
#p0_lst = np.linspace(0.01, 1.0, 40)
p0_site = 0.59274605079016
p0_bond = 0.5

p0_site_3D = 0.311608
p0_bond_3D = 0.2488125

#ft_lst = np.linspace(0.01, 0.5, 50)
type_perc_lst = ['node']
#ft_lst = np.linspace(0.01, 0.5, 50)
count = 0
ftmax = 0.5**(1/3.2) / nc
ft_lst = np.arange(1, int(np.floor(ftmax * 100)) + 1) / 100
ft_lst = [0.34, 0.35, 0.36, 0.37, 0.38, 0.39, 0.41, 0.42, 0.43, 0.44, 0.45, 0.46, 0.47, 0.48, 0.49, 0.51, 0.52, 0.53, 0.54, 0.55, 0.56, 0.57, 0.58, 0.59, 0.6, 0.61, 0.62, 0.63, 0.64, 0.65, 0.66, 0.67, 0.68, 0.69, 0.7, 0.71, 0.72, 0.73, 0.74, 0.75, 0.76, 0.77, 0.78, 0.79, 0.8]
#ft_lst = [0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18, 0.19, 0.2, 0.21, 0.22, 0.23, 0.24, 0.25, 0.26]

for type_perc in type_perc_lst:
    for L, (num_runs, max_steps) in config.items():
        # Faixa visível na Fig. 3(b) e (c): xlim(0.0005, 0.4) para site e xlim(0.0005, 0.15) para bond
        if type_perc == 'bond':
            # ~15 pts/década de dp=0.0005 até dp=0.15 (p0 de p_c + 0.0005 até p_c + 0.15)
            # Se quiser ir até p0=1.0 (dp=0.5), troque 0.15 por 0.5 e n=45
            dp_lst = np.geomspace(0.0005, 0.15, 40)
            p0_c = p0_bond if dim == 2 else p0_bond_3D
            p0_lst = p0_c + dp_lst
        else:
            # ~15 pts/década de dp=0.0005 até p_c + 0.15
            dp_lst = np.geomspace(0.0005, 0.15, 40)
            p0_c = p0_site if dim == 2 else p0_site_3D
            p0_lst = p0_c + dp_lst
        
#        for p0 in p0_lst:
        for f_T in ft_lst:
            p0_val = float(p0)
            exec_name = (
                f"L_{L}_ft_{f_T:.4g}_c_{c}_nc_{nc}_dim_{dim}"
                f"_p0_{p0:.6f}_P0_{P0:.3f}_tmax_{max_steps}_{Mode}_{InitialLayout}_{ControlRule}_type_{type_perc}.sh"
            )
            shell_data(
                L=L,
                type_perc=type_perc,
                p0=p0,
                seed=seed,
                c=c,
                f_T=f_T,
                dim=dim,
                num_colors=nc,
                num_runs=num_runs,
                rho=rho,
                exec_name=exec_name,
                P0=P0,
                equlibration=Equilibration,
                multi=multi,
                properties=Properties,
                mode=Mode,
                initial_layout=InitialLayout,
                control_rule=ControlRule,
                max_steps=max_steps,
            )
            count += 1

tmax_summary = ", ".join(
    f"L={L_k}: {ms_k if (ms_k is not None and ms_k > 0) else 'free'}"
    for L_k, (_, ms_k) in config.items()
) or "nenhum L ativo"
print(f"Sucesso! {count} scripts shell gerados na pasta shells/ (TMAX -> {tmax_summary}).")

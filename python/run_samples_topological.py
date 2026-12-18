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

TMAX = None
rho = [1.0 / nc]
multi = True
Equilibration = 'false'
Properties = 'false'
Mode = 'fractions'
InitialLayout = 'alternating'
ControlRule = 'linear'
fraction_gap_over_L = 2.0

#Configuração otimizada para cálculo das médias das caudas (DIM = 2)
CONFIG_2D = {
    #   L:    (fractions_sample, rum_runs)
    512:  (105, 17),
    #1024:  (100, 16),
    #1448:  (95, 15),
    #2048:  (90,14),
    #2896:  (85,13),
    #4096:  (80,12),
    #4598:  (75, 11),
    #5161:  (70,10),
    #5793:  (65,9),
    #6502:  (60,8),
    #7298:  (55,7),
    #8192:  (50, 6),
    #9742:  (45, 5),
    #11585:  (40, 4),
    #13777:  (35, 3),
    #16384:  (30,2)
}

# Configuração otimizada para cálculo das médias das caudas (DIM = 3)
CONFIG_3D = {
    #    L:    (fractions_sample, rum_runs)
    64:  (50,10),
    #128:  (45,9),
    #256:  (40,8),
    #512:  (35,7),
    #645:  (30,6),
    #813:  (25,5),
    #1024:  (20,4),
    #1290:  (15,3),
    #1625:  (10,2),
    #2048:  (5,1),
}

type_perc_lst = ['bond', 'node']

config = CONFIG_2D if dim == 2 else CONFIG_3D

P0 = 0.2
p0_2D = 0.8
p0_3D = 0.5
p0 = p0_2D if dim == 2 else p0_3D

p0_site = 0.59274605079016
p0_bond = 0.5

p0_site_3D = 0.311608
p0_bond_3D = 0.2488125

count = 0
exp_2D = 3.2
exp_3D = 1.3756
exp_use = exp_2D if dim == 2 else exp_3D
ftmax = 0.5**(1/exp_use) / nc
ft_lst = np.arange(1, int(np.floor(ftmax * 100)) + 1) / 100

if(nc==1):
    ft_lst = np.round(np.linspace(0.01, 0.8, 5), 2)
else:
    ft_lst = np.round(np.linspace(0.01, 1/nc, 5), 2)

for type_perc in type_perc_lst:
    for L, (fractions_sample, num_runs) in config.items():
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
            f"_p0_{p0:.6f}_P0_{P0:.3f}_M_{fractions_sample}_gap_{fraction_gap_over_L}L"
            f"_{Mode}_{InitialLayout}_{ControlRule}_type_{type_perc}.sh"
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
                fraction_samples=fractions_sample,
                fraction_gap_over_L=fraction_gap_over_L,
                max_steps=TMAX,   # 0 ou None => unset SOP_MAX_STEPS
                )
            count += 1

tmax_summary = ", ".join(
    f"L={L_k}: {ms_k if (ms_k is not None and ms_k > 0) else 'free'}"
    for L_k, (_, ms_k) in config.items()
) or "nenhum L ativo"

print(f"Sucesso! {count} scripts shell gerados na pasta shells/ (TMAX -> {tmax_summary}).")

"""
Gera dados sintéticos para treino e teste da PINNs
"""

import numpy as np
import pandas as pd
import os

from config import (
    dist_STD, TL_IN_VARIATION, TG_IN_VARIATION,
    TL_IN_NOMINAL, TG_IN_NOMINAL,
    YW_IN_MIN, YW_IN_MAX, L_IN_MIN, L_IN_MAX,
)

from physics import solve_tower


def make_kyam_profile( kyam_inp , n_samples, seed=42):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n_samples)
    dist = rng.normal(0, 0.05, n_samples)


    kyam = kyam_inp * np.ones(n_samples)

    return np.clip(kyam + dist, 0.3, 15.0)


def generate_csv(kyam_start, n_samples,
                 dist_std=dist_STD, seed=42, save_path=None):
    """
    Gera dados dos 4 sensores + Yw_in e L_in variáveis por amostra
    """
    rng = np.random.default_rng(seed)
    kyams = make_kyam_profile(kyam_start, n_samples, seed)

    TL_ins = TL_IN_NOMINAL + rng.uniform(-TL_IN_VARIATION, TL_IN_VARIATION, n_samples)
    TG_ins = TG_IN_NOMINAL + rng.uniform(-TG_IN_VARIATION, TG_IN_VARIATION, n_samples)

    # Gera Yw_in e L_in aleatórios dentro de faixas fisicamente realistas
    Yw_ins = rng.uniform(YW_IN_MIN, YW_IN_MAX, n_samples)
    L_ins  = rng.uniform(L_IN_MIN,  L_IN_MAX,  n_samples)

    records = []
    for i in range(n_samples):
        try:
            res = solve_tower(kyams[i], TL_ins[i], TG_ins[i],
                              Yw_in=Yw_ins[i], L_in=L_ins[i])
            records.append({
                'sample_id': i,
                'kyam_true': round(kyams[i], 4),
                'Yw_in':  round(Yw_ins[i], 6),
                'L_in':   round(L_ins[i], 4),
                'TL_in':  round(TL_ins[i] + rng.normal(0, dist_std), 4),
                'TG_out': round(res['TG_out'] + rng.normal(0, dist_std), 4),
                'TG_in':  round(TG_ins[i] + rng.normal(0, dist_std), 4),
                'TL_out': round(res['TL_out'] + rng.normal(0, dist_std), 4),
            })
        except Exception as e:
            print(f"  Amostra {i} falhou (kyam={kyams[i]:.2f}): {e}")

    df = pd.DataFrame(records)

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        df.to_csv(save_path, index=False)
        print(f"csv salvo: {save_path} ({len(df)} amostras)")

    return df


# ================
# CONFIGURAÇÃO
# ================
if __name__ == '__main__':

    KYAM_START = 5.0

    N_SAMPLES  = 2000   # número de amostras
    dist_STD_ = 0.3     # ruído nos sensores (K)
    SEED = 42

    # --- Saída --------------------------------------------------------------
    OUTPUT_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'workspace')
    OUTPUT_FILE = os.path.join(OUTPUT_DIR, 'dados_PINNs.csv')

    print(f"\nGerando dados...")
    print(f"  kyam   : {KYAM_START}  (N={N_SAMPLES})")
    print(f"  Ruído  : {dist_STD_} K  |  Seed: {SEED}\n")

    df = generate_csv(
        kyam_start=KYAM_START,
        n_samples=N_SAMPLES,
        dist_std=dist_STD_,
        seed=SEED,
        save_path=OUTPUT_FILE,
    )

    print(f"[{df['kyam_true'].min():.2f}, {df['kyam_true'].max():.2f}]")
    print(f"Yw_in: [{df['Yw_in'].min():.4f}, {df['Yw_in'].max():.4f}]")
    print(f"L_in:  [{df['L_in'].min():.2f}, {df['L_in'].max():.2f}]")
    print("\nPrimeiras 5 linhas:")
    print(df.head().to_string(index=False))
    print("\nÚltimas 5 linhas:")
    print(df.tail().to_string(index=False))

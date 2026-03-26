"""
Gera dados sintéticos para treino e teste da PINN.
Cria amostras com kyam variando de 1.5 a 5.5 para cobrir
todos os cenários: saudável, fouling e falha.
"""

import numpy as np
import pandas as pd
import os

from config import (
    NOISE_STD, TL_IN_VARIATION, TG_IN_VARIATION,
    TL_IN_NOMINAL, TG_IN_NOMINAL,
    YW_IN_MIN, YW_IN_MAX, L_IN_MIN, L_IN_MAX,
)
from physics import solve_tower


def generate_csv(kyam_min, kyam_max, n_samples,
                 noise_std=NOISE_STD, seed=42, save_path=None):
    """
    Gera dados dos 4 sensores com kyam uniformemente distribuído
    entre kyam_min e kyam_max.
    """
    rng = np.random.default_rng(seed)

    # kyam distribuído uniformemente
    kyams = rng.uniform(kyam_min, kyam_max, n_samples)

    # Variação nas condições de entrada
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
                'TL_in':  round(TL_ins[i] + rng.normal(0, noise_std), 4),
                'TG_out': round(res['TG_out'] + rng.normal(0, noise_std), 4),
                'TG_in':  round(TG_ins[i] + rng.normal(0, noise_std), 4),
                'TL_out': round(res['TL_out'] + rng.normal(0, noise_std), 4),
            })
        except Exception as e:
            print(f"  Amostra {i} falhou (kyam={kyams[i]:.2f}): {e}")

    df = pd.DataFrame(records)

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        df.to_csv(save_path, index=False)
        print(f"CSV salvo: {save_path} ({len(df)} amostras)")

    return df


if __name__ == '__main__':

    KYAM_MIN   = 3.0
    KYAM_MAX   = 5.0
    N_SAMPLES  = 1000
    NOISE      = 0
    SEED       = 42

    OUTPUT_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'workspace')
    OUTPUT_FILE = os.path.join(OUTPUT_DIR, 'dados_PINNs.csv')

    print(f"\nGerando dados...")
    print(f"  kyam: [{KYAM_MIN}, {KYAM_MAX}]  (N={N_SAMPLES})")
    print(f"  Ruído: {NOISE} K  |  Seed: {SEED}\n")

    df = generate_csv(
        kyam_min=KYAM_MIN,
        kyam_max=KYAM_MAX,
        n_samples=N_SAMPLES,
        noise_std=NOISE,
        seed=SEED,
        save_path=OUTPUT_FILE,
    )

    print(f"\nkyam range: [{df['kyam_true'].min():.2f}, {df['kyam_true'].max():.2f}]")
    print(f"\nPrimeiras 5 linhas:")
    print(df.head().to_string(index=False))
    print(f"\nÚltimas 5 linhas:")
    print(df.tail().to_string(index=False))

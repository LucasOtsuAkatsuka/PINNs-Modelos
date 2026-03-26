"""
pinn_train.py — Treinamento em 2 estágios (vetorizado para GPU)

A diferença principal em relação à versão anterior:
  O loop interno "for j in batch_idx" foi ELIMINADO.
  Todo o mini-batch é processado numa única passada pela rede.

  Antes:  B passadas pela rede + B backward passes por batch → GPU ociosa
  Agora:  1 passada pela rede + 1 backward pass por batch  → GPU saturada

  Resultado típico: de ~3 horas para ~5-15 minutos.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from pinn_model import (
    ProfileNet,
    KyamParams,
    KyamNet,
    get_device,
    # Single-sample (inferência)
    normalize_sensors,
    normalize_inputs,
    # Batch (treino)
    normalize_sensors_batch,
    normalize_inputs_batch,
    make_collocation_batch,
    physics_loss_batch,
    data_loss_batch,
)

from config import (
    Z_T,
    YW_IN,
    L_IN,
    S1_EPOCHS,
    S1_N_COLLOC,
    S1_LR,
    S1_LR_KYAM,
    S1_W_PHYS,
    S1_W_BC,
    S1_GRAD_CLIP,
    S1_BATCH_SIZE,
    S2_EPOCHS,
    S2_LR,
    S2_BATCH_SIZE,
    PINN_TRAIN_SPLIT,
)


# ════════════════════════════════════════════════════════════════
# ESTÁGIO 1 — ProfileNet + kyam livre (VETORIZADO)
# ════════════════════════════════════════════════════════════════

def train_stage1(df_train, device, epochs=None, n_colloc=None, lr=None,
                 lr_kyam=None, w_phys=None, w_bc=None, batch_size=None,
                 progress_callback=None):

    epochs     = epochs     or S1_EPOCHS
    n_colloc   = n_colloc   or S1_N_COLLOC
    lr         = lr         or S1_LR
    lr_kyam    = lr_kyam    or S1_LR_KYAM
    w_phys     = w_phys     if w_phys is not None else S1_W_PHYS
    w_bc       = w_bc       if w_bc   is not None else S1_W_BC
    batch_size = batch_size or S1_BATCH_SIZE

    has_yw_l = 'Yw_in' in df_train.columns and 'L_in' in df_train.columns
    n_tr = len(df_train)

    # Tensores dos dados → device (carregados uma vez)
    TL_in_t  = torch.tensor(df_train['TL_in'].values,  dtype=torch.float32, device=device)
    TG_out_t = torch.tensor(df_train['TG_out'].values, dtype=torch.float32, device=device)
    TG_in_t  = torch.tensor(df_train['TG_in'].values,  dtype=torch.float32, device=device)
    TL_out_t = torch.tensor(df_train['TL_out'].values, dtype=torch.float32, device=device)

    if has_yw_l:
        Yw_in_t = torch.tensor(df_train['Yw_in'].values, dtype=torch.float32, device=device)
        L_in_t  = torch.tensor(df_train['L_in'].values,  dtype=torch.float32, device=device)
    else:
        Yw_in_t = torch.full((n_tr,), YW_IN, dtype=torch.float32, device=device)
        L_in_t  = torch.full((n_tr,), L_IN,  dtype=torch.float32, device=device)

    # Redes e parâmetros → device
    profile_net = ProfileNet().to(device)
    kyam_params = KyamParams(n_tr).to(device)

    optimizer = torch.optim.Adam([
        {'params': profile_net.parameters(), 'lr': lr},
        {'params': kyam_params.parameters(), 'lr': lr_kyam},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {'loss': [], 'phys': [], 'bc': []}

    for epoch in range(epochs):
        profile_net.train()

        prog = epoch / max(epochs - 1, 1)
        w_bc_eff   = w_bc * (1.0 + 2.0 * (1.0 - prog))
        w_phys_eff = w_phys * (0.1 + 0.9 * prog)

        perm = torch.randperm(n_tr, device=device)

        epoch_loss = 0.0
        epoch_phys = 0.0
        epoch_bc   = 0.0
        n_batches  = 0

        for start in range(0, n_tr, batch_size):
            end = min(start + batch_size, n_tr)
            idx = perm[start:end]
            B = end - start

            optimizer.zero_grad()

            # ── Indexa o batch inteiro de uma vez ──
            tl_in_b  = TL_in_t[idx]    # (B,)
            tg_out_b = TG_out_t[idx]
            tg_in_b  = TG_in_t[idx]
            tl_out_b = TL_out_t[idx]
            yw_in_b  = Yw_in_t[idx]
            l_in_b   = L_in_t[idx]

            # kyam para todo o batch: (B, 1)
            kyam_b = kyam_params.get_kyam_batch(idx)

            # Normaliza entradas: cada um (B, 1)
            tl_in_n, tg_in_n, yw_in_n, l_in_n = normalize_inputs_batch(
                tl_in_b, tg_in_b, yw_in_b, l_in_b
            )

            # Pontos de colocação para todo o batch: (B, Nc, 1)
            z_c = make_collocation_batch(B, n_colloc, device=device)

            # ── UMA passada pela rede para physics ──
            p_loss = physics_loss_batch(
                profile_net, z_c,
                tl_in_n, tg_in_n, yw_in_n, l_in_n,
                kyam_b,
            )

            # ── UMA passada pela rede para boundary conditions ──
            b_loss = data_loss_batch(
                profile_net,
                tl_in_b, tg_out_b, tg_in_b, tl_out_b,
                yw_in_b, l_in_b, device,
            )

            loss = w_phys_eff * p_loss + w_bc_eff * b_loss

            # ── UM backward pass ──
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                list(profile_net.parameters()) + list(kyam_params.parameters()),
                max_norm=S1_GRAD_CLIP,
            )
            optimizer.step()

            epoch_loss += loss.item()
            epoch_phys += p_loss.item()
            epoch_bc   += b_loss.item()
            n_batches  += 1

        scheduler.step()

        history['loss'].append(epoch_loss / n_batches)
        history['phys'].append(epoch_phys / n_batches)
        history['bc'].append(epoch_bc / n_batches)

        if progress_callback and (epoch % 50 == 0 or epoch == epochs - 1):
            progress_callback(epoch, epochs, epoch_loss / n_batches)

    # kyam → CPU para o estágio 2
    profile_net.eval()
    with torch.no_grad():
        kyam_values = kyam_params.get_all_kyam().detach().cpu()

    return profile_net, kyam_values, history


# ════════════════════════════════════════════════════════════════
# ESTÁGIO 2 — KyamNet supervisionada (já era vetorizada)
# ════════════════════════════════════════════════════════════════

def train_stage2(df_train, kyam_targets, device, epochs=None, lr=None,
                 batch_size=None, progress_callback=None):

    epochs     = epochs     or S2_EPOCHS
    lr         = lr         or S2_LR
    batch_size = batch_size or S2_BATCH_SIZE

    has_yw_l = 'Yw_in' in df_train.columns and 'L_in' in df_train.columns
    n_tr = len(df_train)

    # Pré-computa sensores normalizados em batch → device
    TL_in_t  = torch.tensor(df_train['TL_in'].values,  dtype=torch.float32, device=device)
    TG_out_t = torch.tensor(df_train['TG_out'].values, dtype=torch.float32, device=device)
    TG_in_t  = torch.tensor(df_train['TG_in'].values,  dtype=torch.float32, device=device)
    TL_out_t = torch.tensor(df_train['TL_out'].values, dtype=torch.float32, device=device)

    if has_yw_l:
        Yw_in_t = torch.tensor(df_train['Yw_in'].values, dtype=torch.float32, device=device)
        L_in_t  = torch.tensor(df_train['L_in'].values,  dtype=torch.float32, device=device)
    else:
        Yw_in_t = torch.full((n_tr,), YW_IN, dtype=torch.float32, device=device)
        L_in_t  = torch.full((n_tr,), L_IN,  dtype=torch.float32, device=device)

    X = normalize_sensors_batch(TL_in_t, TG_out_t, TG_in_t, TL_out_t, Yw_in_t, L_in_t)  # (n_tr, 6)
    Y = kyam_targets.unsqueeze(1).to(device)  # (n_tr, 1)

    kyam_net = KyamNet().to(device)
    optimizer = torch.optim.Adam(kyam_net.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history_s2 = {'loss_s2': []}

    for epoch in range(epochs):
        kyam_net.train()

        perm = torch.randperm(n_tr, device=device)
        epoch_loss = 0.0
        n_batches  = 0

        for start in range(0, n_tr, batch_size):
            end = min(start + batch_size, n_tr)
            idx = perm[start:end]

            pred = kyam_net(X[idx])
            loss = ((pred - Y[idx])**2).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches  += 1

        scheduler.step()
        history_s2['loss_s2'].append(epoch_loss / n_batches)

        if progress_callback and (epoch % 50 == 0 or epoch == epochs - 1):
            progress_callback(epoch, epochs, epoch_loss / n_batches)

    kyam_net.eval()
    return kyam_net, history_s2


# ════════════════════════════════════════════════════════════════
# FUNÇÃO PRINCIPAL — train_pinn
# ════════════════════════════════════════════════════════════════

def train_pinn(csv_path, epochs=None, n_colloc=None,
               progress_callback=None):

    device = get_device()

    df = pd.read_csv(csv_path)
    has_true = 'kyam_true' in df.columns

    n = len(df)
    n_train = int(n * PINN_TRAIN_SPLIT)

    indices = np.random.RandomState(42).permutation(n)
    train_idx = indices[:n_train]
    test_idx  = indices[n_train:]

    df_train = df.iloc[train_idx].reset_index(drop=True)
    df_test  = df.iloc[test_idx].reset_index(drop=True)

    # ── Estágio 1 ──
    def s1_cb(epoch, total, loss):
        if progress_callback:
            progress_callback(epoch, total, loss, stage=1)

    profile_net, kyam_train_values, history_s1 = train_stage1(
        df_train, device,
        epochs=epochs or S1_EPOCHS,
        n_colloc=n_colloc or S1_N_COLLOC,
        progress_callback=s1_cb,
    )

    # ── Estágio 2 ──
    def s2_cb(epoch, total, loss):
        if progress_callback:
            progress_callback(epoch, total, loss, stage=2)

    kyam_net, history_s2 = train_stage2(
        df_train, kyam_train_values, device,
        progress_callback=s2_cb,
    )

    # Combina históricos
    history = {
        'loss': history_s1['loss'],
        'phys': history_s1['phys'],
        'bc':   history_s1['bc'],
        'loss_s2': history_s2['loss_s2'],
    }

    # Move modelos para CPU para avaliação/save/predict
    profile_net = profile_net.cpu()
    kyam_net    = kyam_net.cpu()
    profile_net.eval()
    kyam_net.eval()

    has_yw_l = 'Yw_in' in df.columns and 'L_in' in df.columns

    def evaluate(df_eval, kyam_stage1=None):
        results = []
        with torch.no_grad():
            for idx, row in df_eval.iterrows():
                yw_in_val = row['Yw_in'] if has_yw_l else YW_IN
                l_in_val  = row['L_in']  if has_yw_l else L_IN

                sensors = normalize_sensors(
                    row['TL_in'], row['TG_out'],
                    row['TG_in'], row['TL_out'],
                    yw_in_val, l_in_val,
                )
                kyam_pred = kyam_net(sensors).item()

                r = {
                    'sample_id': int(row.get('sample_id', 0)),
                    'kyam_pred': kyam_pred,
                    'TL_in':  row['TL_in'],
                    'TG_out': row['TG_out'],
                    'TG_in':  row['TG_in'],
                    'TL_out': row['TL_out'],
                    'Yw_in':  yw_in_val,
                    'L_in':   l_in_val,
                }

                if kyam_stage1 is not None:
                    r['kyam_s1'] = kyam_stage1[idx].item()

                if has_true:
                    r['kyam_true'] = row['kyam_true']
                    r['error'] = abs(kyam_pred - row['kyam_true'])
                    if kyam_stage1 is not None:
                        r['error_s1'] = abs(kyam_stage1[idx].item() - row['kyam_true'])

                results.append(r)
        return results

    train_results = evaluate(df_train, kyam_stage1=kyam_train_values)
    test_results  = evaluate(df_test)

    return profile_net, kyam_net, train_results, test_results, history


# ════════════════════════════════════════════════════════════════
# PREDIÇÃO E DIAGNÓSTICO (CPU)
# ════════════════════════════════════════════════════════════════

def predict_single(profile_net, kyam_net, TL_in, TG_out, TG_in, TL_out,
                   Yw_in=None, L_in=None):
    if Yw_in is None:
        Yw_in = YW_IN
    if L_in is None:
        L_in = L_IN

    profile_net.eval()
    kyam_net.eval()

    with torch.no_grad():
        sensors = normalize_sensors(TL_in, TG_out, TG_in, TL_out, Yw_in, L_in)
        kyam = kyam_net(sensors).item()

        z_norm = torch.linspace(0, 1, 200).unsqueeze(1)
        tl_in_n, tg_in_n, yw_in_n, l_in_n = normalize_inputs(TL_in, TG_in, Yw_in, L_in)
        tl_exp = tl_in_n.expand(200, 1)
        tg_exp = tg_in_n.expand(200, 1)
        yw_exp = yw_in_n.expand(200, 1)
        l_exp  = l_in_n.expand(200, 1)

        state = profile_net(z_norm, tl_exp, tg_exp, yw_exp, l_exp)

    z_real = z_norm.squeeze().numpy() * Z_T

    profiles = {
        'z':  z_real,
        'Yw': state[:, 0].numpy(),
        'L':  state[:, 1].numpy(),
        'TG': state[:, 2].numpy(),
        'TL': state[:, 3].numpy(),
    }

    return kyam, profiles


def diagnose(kyam):
    if kyam >= 4.0:
        return "SAUDAVEL", "green"
    elif kyam >= 2.5:
        return "INCRUSTACAO", "orange"
    else:
        return "FALHA MECANICA", "red"


def save_models(profile_net, kyam_net, path='pinn_weights.pth'):
    torch.save({
        'profile_net': profile_net.cpu().state_dict(),
        'kyam_net':    kyam_net.cpu().state_dict(),
    }, path)


def load_models(path='pinn_weights.pth'):
    profile_net = ProfileNet()
    kyam_net    = KyamNet()
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    profile_net.load_state_dict(checkpoint['profile_net'])
    kyam_net.load_state_dict(checkpoint['kyam_net'])
    profile_net.eval()
    kyam_net.eval()
    return profile_net, kyam_net

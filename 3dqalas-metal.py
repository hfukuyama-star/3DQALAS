import os
import sys
import argparse
import time
import numpy as np
import nibabel as nib
import torch
import torch.optim as optim

# ==========================================
# 1. 物理パラメータ設定 (3DQALAS Sequence Params)
# ==========================================
# ※ シーメンスのプロトコルシートやDICOMタグを確認し、必要に応じて微調整してください
PARAMS = {
    'tr': 5.72e-3,     # [sec] Repetition Time (TR) [sec] dcm2niix JSON "RepetitionTimeInversion"; readout内TRとして使用（仮定）
    'ti': 110e-3,     # [sec] Inversion Time (反転パルスから1stブロック中心まで)
    'td': 900e-3,     # [sec] Delay Time (ブロック間の待ち時間)
    'fa': 4.0,        # [deg] Flip Angle (度数法)
    't2prep': 120e-3,  # [sec] T2 Preparation duration (T2強調ブロックの実効TE)
    'segments': 129   # [num] Segments per block (Echo Train Length / Turbo Factor)
}

# ==========================================
# 2. 解析設定
# ==========================================
MASK_THRESHOLD = 0.1  # 背景除去の閾値 (最大信号強度の10%)
LEARNING_RATE = 0.1   # 最適化の学習率
ITERATIONS = 1000     # 反復回数

# ==========================================
# 3. デバイス選択 (M2 Mac / NVIDIA / CPU)
# ==========================================
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
    print("🚀 Using Apple M2 GPU (MPS)")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    print("🚀 Using NVIDIA GPU (CUDA)")
else:
    DEVICE = torch.device("cpu")
    print("⚠️ Using CPU")

# ==========================================
# 4. 信号モデル (Physics Model)
# ==========================================
def qalas_signal_model(t1, t2, m0, params):
    """
    3DQALAS 物理モデル (Look-Locker補正込み)
    """
    tr = params['tr']
    ti = params['ti']
    td = params['td']
    fa_rad = params['fa'] * np.pi / 180.0
    t2prep = params['t2prep']
    seg = params['segments']
    
    t_acq = seg * tr # 1ブロックの収集時間
    
    # --- Look-Locker 補正係数 ---
    # 読み出しパルス列による磁化の飽和を考慮
    e1_tr = torch.exp(-tr / t1)
    cos_alpha = np.cos(fa_rad)
    r1_star = (1.0 / t1) - (torch.log(torch.tensor(cos_alpha)) / tr)
    t1_star = 1.0 / r1_star
    m_ss_star = m0 * (1 - e1_tr) / (1 - cos_alpha * e1_tr)
    
    # --- シーケンスシミュレーション ---
    # 1. Inversion Pulse (完全反転を仮定)
    m_current = -m0 
    
    # 2. Block 1 (Inversion Recovery)
    t_delay1 = ti - (t_acq / 2.0)
    if t_delay1 < 0: t_delay1 = 0
    m_current = m0 - (m0 - m_current) * torch.exp(-t_delay1 / t1) # 回復
    
    # 読み出し (中心k空間の信号を計算)
    m_center_b1 = m_ss_star + (m_current - m_ss_star) * torch.exp(-(t_acq/2.0) / t1_star)
    s1 = m_center_b1 * np.sin(fa_rad)
    
    # ブロック終了時の磁化
    m_current = m_ss_star + (m_current - m_ss_star) * torch.exp(-t_acq / t1_star)
    
    # 3. Block 2 (Delay -> Readout)
    m_current = m0 - (m0 - m_current) * torch.exp(-td / t1)
    m_center_b2 = m_ss_star + (m_current - m_ss_star) * torch.exp(-(t_acq/2.0) / t1_star)
    s2 = m_center_b2 * np.sin(fa_rad)
    m_current = m_ss_star + (m_current - m_ss_star) * torch.exp(-t_acq / t1_star)
    
    # 4. Block 3 (Delay -> T2 Prep -> Readout)
    m_current = m0 - (m0 - m_current) * torch.exp(-td / t1)
    m_current = m_current * torch.exp(-t2prep / t2) # T2減衰
    
    m_center_b3 = m_ss_star + (m_current - m_ss_star) * torch.exp(-(t_acq/2.0) / t1_star)
    s3 = m_center_b3 * np.sin(fa_rad)
    m_current = m_ss_star + (m_current - m_ss_star) * torch.exp(-t_acq / t1_star)
    
    # 5. Block 4 (Delay -> Readout)
    m_current = m0 - (m0 - m_current) * torch.exp(-td / t1)
    m_center_b4 = m_ss_star + (m_current - m_ss_star) * torch.exp(-(t_acq/2.0) / t1_star)
    s4 = m_center_b4 * np.sin(fa_rad)
    m_current = m_ss_star + (m_current - m_ss_star) * torch.exp(-t_acq / t1_star)
    
    # 6. Block 5 (Delay -> Readout)
    m_current = m0 - (m0 - m_current) * torch.exp(-td / t1)
    m_center_b5 = m_ss_star + (m_current - m_ss_star) * torch.exp(-(t_acq/2.0) / t1_star)
    s5 = m_center_b5 * np.sin(fa_rad)
    
    return torch.stack([torch.abs(s1), torch.abs(s2), torch.abs(s3), torch.abs(s4), torch.abs(s5)])

# ==========================================
# 5. データ読み込みと前処理
# ==========================================
def load_data(filepath):
    print(f"Loading: {filepath}")
    img = nib.load(filepath)
    data = img.get_fdata()
    header = img.header
    affine = img.affine
    
    print(f"Original NIfTI Shape: {data.shape}")
    
    # PyTorchでの処理用に (Time, Depth, Height, Width) に並べ替える
    # NIfTI標準は (H, W, D, T) = (144, 144, 112, 5)
    
    if data.ndim == 4:
        if data.shape[-1] == 5:
            # (H, W, D, T) -> (T, D, H, W)
            # 軸の対応: 0->H, 1->W, 2->D, 3->T
            # ターゲット: 3, 2, 0, 1
            print("Transposing (H, W, D, T) -> (T, D, H, W)")
            data = np.transpose(data, (3, 2, 0, 1))
            
        elif data.shape[0] == 5:
            # (T, H, W, D) -> (T, D, H, W)
            print("Transposing (T, H, W, D) -> (T, D, H, W)")
            data = np.transpose(data, (0, 3, 1, 2))
    else:
        print(f"Warning: Unexpected dimensions {data.shape}. Assuming 5 phases exist.")
        
    return torch.tensor(data, dtype=torch.float32).to(DEVICE), affine, header

# ==========================================
# 6. メイン処理
# ==========================================
def main():
    # コマンドライン引数の処理
    parser = argparse.ArgumentParser(description="3DQALAS T1/T2 Mapping")
    parser.add_argument("input_file", type=str, help="Path to input NIfTI file")
    parser.add_argument("--output_prefix", type=str, default="", help="Prefix for output files")
    args = parser.parse_args()

    if not os.path.exists(args.input_file):
        print(f"Error: File not found: {args.input_file}")
        sys.exit(1)

    # 出力ファイル名の決定
    base_name = os.path.splitext(os.path.basename(args.input_file))[0]
    if base_name.endswith('.nii'): base_name = base_name[:-4]
    out_base = f"{args.output_prefix}_{base_name}" if args.output_prefix else base_name

    start_time = time.time()
    
    # --- 1. データ読み込み ---
    y_obs, affine, header = load_data(args.input_file)
    
    # --- 2. 前処理 ---
    # 信号強度を正規化 (学習の安定化のため)
    scale_factor = torch.quantile(y_obs, 0.99)
    y_obs = y_obs / scale_factor
    
    # 背景マスク作成 (Phase 5の信号強度に基づく)
    mask = (y_obs[4] > MASK_THRESHOLD).float()
    print(f"Voxels to process: {mask.sum().item():.0f}")

    # --- 3. パラメータ初期化 (修正版: Leaf Tensorとして定義) ---
    shape = y_obs.shape[1:] # (D, H, W)
    
    # torch.full を使い、requires_grad=True を指定して変数として定義
    log_t1 = torch.full(shape, np.log(1.0), device=DEVICE, requires_grad=True) # 初期値 T1=1.0s
    log_t2 = torch.full(shape, np.log(0.1), device=DEVICE, requires_grad=True) # 初期値 T2=100ms
    
    # M0 (PD) は画像から推定した値を初期値にする
    # 計算結果を .clone().detach() して新しい葉テンソルを作成
    log_m0 = torch.log(y_obs[4] + 1e-6).clone().detach().to(DEVICE).requires_grad_(True)

    optimizer = optim.Adam([log_t1, log_t2, log_m0], lr=LEARNING_RATE)

    # --- 4. 最適化ループ ---
    print("Starting optimization...")
    for i in range(ITERATIONS):
        optimizer.zero_grad()
        
        # モデル予測 (expを取って元のスケールに戻して計算)
        y_pred = qalas_signal_model(torch.exp(log_t1), torch.exp(log_t2), torch.exp(log_m0), PARAMS)
        
        # 損失計算 (マスク内のみ)
        loss = torch.sum(mask * (y_pred - y_obs) ** 2) / mask.sum()
        
        loss.backward()
        optimizer.step()
        
        if i % 100 == 0:
            print(f"Iter {i}: Loss = {loss.item():.6f}")

    print(f"Finished in {time.time() - start_time:.1f} sec")

    # --- 5. 結果保存 (軸の修正を含む) ---
    # PyTorchの計算空間 (D, H, W) から NIfTIの空間 (H, W, D) に戻す必要があります
    # 転置: (0, 1, 2) -> (1, 2, 0)  つまり (Depth, Height, Width) -> (Height, Width, Depth)
    
    # T1 Map (ms単位)
    t1_map = torch.exp(log_t1).detach().cpu().numpy() * mask.cpu().numpy() * 1000.0
    t1_map = np.transpose(t1_map, (1, 2, 0)) # 軸の修正
    
    # T2 Map (ms単位)
    t2_map = torch.exp(log_t2).detach().cpu().numpy() * mask.cpu().numpy() * 1000.0
    t2_map = np.transpose(t2_map, (1, 2, 0)) # 軸の修正
    
    # PD Map (元のスケールに戻す)
    pd_map = torch.exp(log_m0).detach().cpu().numpy() * mask.cpu().numpy() * scale_factor.item()
    pd_map = np.transpose(pd_map, (1, 2, 0)) # 軸の修正

    # ファイル書き出し
    out_t1 = f"{out_base}_T1.nii.gz"
    out_t2 = f"{out_base}_T2.nii.gz"
    out_pd = f"{out_base}_PD.nii.gz"

    nib.save(nib.Nifti1Image(t1_map, affine, header), out_t1)
    nib.save(nib.Nifti1Image(t2_map, affine, header), out_t2)
    nib.save(nib.Nifti1Image(pd_map, affine, header), out_pd)
    
    print(f"Saved successfully:\n  - {out_t1}\n  - {out_t2}\n  - {out_pd}")

if __name__ == "__main__":
    main()


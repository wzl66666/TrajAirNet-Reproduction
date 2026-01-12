import argparse
import os
# Workaround: avoid OpenMP runtime collision on Windows (libiomp5md.dll)
# - KMP_DUPLICATE_LIB_OK=TRUE allows multiple runtimes (unsafe but pragmatic for quick viz)
# - Limit threads to avoid oversubscription
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import torch
import numpy as np
import matplotlib
# Use non-interactive backend so plotting works on headless machines
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import DataLoader

# 引入项目模块
from model.trajairnet import TrajAirNet
from model.utils import TrajectoryDataset, seq_collate, ade, fde

def plot_trajectory(obs, gt, preds, save_path, seq_id, epoch=None):
    """
    绘制单条轨迹图（论文风格）
    obs: (obs_len, 2) 过去轨迹
    gt: (pred_len, 2) 真实未来
    preds: (samples, pred_len, 2) 预测的多种未来
    """
    plt.figure(figsize=(8, 8))

    # 1. 过去轨迹（蓝色）
    plt.plot(obs[:, 0], obs[:, 1], color='C0', linewidth=3, label='Observation (Past)', marker='o')
    plt.scatter(obs[0, 0], obs[0, 1], color='C0', s=80, marker='*')

    # 2. 真实未来（绿色）
    plt.plot(gt[:, 0], gt[:, 1], color='C1', linewidth=3, label='Ground Truth (Future)', marker='o')
    plt.scatter(gt[-1, 0], gt[-1, 1], color='C1', s=80, marker='X')

    # 3. 多样性预测（红色，低透明度）
    max_to_plot = min(preds.shape[0], 50)
    for i in range(max_to_plot):
        plt.plot(preds[i, :, 0], preds[i, :, 1], color='red', alpha=0.15, linewidth=1, linestyle='--')

    # 4. 平均预测（黑色虚线）
    mean_pred = preds.mean(axis=0)
    plt.plot(mean_pred[:, 0], mean_pred[:, 1], color='black', linewidth=2, linestyle='--', label='Mean Prediction')
    plt.scatter(mean_pred[-1, 0], mean_pred[-1, 1], color='black', s=80, marker='D', label='Mean End')

    # 5. 计算并展示均值 ADE/FDE
    try:
        ades = [ade(preds[i], gt) for i in range(preds.shape[0])]
        fdes = [fde(preds[i], gt) for i in range(preds.shape[0])]
        mean_ade = np.mean(ades)
        mean_fde = np.mean(fdes)
        stats_txt = f"Mean ADE: {mean_ade:.3f}\nMean FDE: {mean_fde:.3f}"
        plt.gca().text(0.02, 0.98, stats_txt, transform=plt.gca().transAxes, va='top', ha='left', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    except Exception:
        pass

    # 6. 版式与保存
    plt.title(f'Trajectory Prediction Sample #{seq_id}' + (f' (epoch {epoch})' if epoch is not None else ''))
    plt.xlabel('X Coordinate (Normalized)')
    plt.ylabel('Y Coordinate (Normalized)')
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.gca().set_aspect('equal', adjustable='box')
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()

def main():
    # 参数设置（保持和 test.py 一致）
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_folder', type=str, default='/dataset/')
    parser.add_argument('--dataset_name', type=str, default='7days1')
    parser.add_argument('--epoch', type=int, required=True)
    parser.add_argument('--obs', type=int, default=11)
    parser.add_argument('--preds', type=int, default=120)
    parser.add_argument('--preds_step', type=int, default=10)
    parser.add_argument('--input_channels', type=int, default=3)
    parser.add_argument('--tcn_channel_size', type=int, default=256)
    parser.add_argument('--tcn_layers', type=int, default=2)
    parser.add_argument('--tcn_kernels', type=int, default=4)
    parser.add_argument('--num_context_input_c', type=int, default=2)
    parser.add_argument('--num_context_output_c', type=int, default=7)
    parser.add_argument('--cnn_kernels', type=int, default=2)
    parser.add_argument('--gat_heads', type=int, default=16)
    parser.add_argument('--graph_hidden', type=int, default=256)
    parser.add_argument('--dropout', type=float, default=0.05)
    parser.add_argument('--alpha', type=float, default=0.2)
    parser.add_argument('--cvae_hidden', type=int, default=128)
    parser.add_argument('--cvae_channel_size', type=int, default=128)
    parser.add_argument('--cvae_layers', type=int, default=2)
    parser.add_argument('--mlp_layer', type=int, default=32)
    parser.add_argument('--delim', type=str, default=' ')
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--samples_per_seq', type=int, default=20) # 画 20 条预测线
    parser.add_argument('--model_dir', type=str, default="/saved_models/")
    
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 准备保存图片的文件夹
    viz_dir = os.path.join(os.getcwd(), 'viz_output')
    os.makedirs(viz_dir, exist_ok=True)
    print(f"🖼️  Visualization images will be saved to: {viz_dir}")

    # 加载数据
    curr_dir = os.getcwd()
    datapath = os.path.join(curr_dir, args.dataset_folder.strip('/\\'), args.dataset_name, "processed_data")
    dataset_test = TrajectoryDataset(os.path.join(datapath, "test"), obs_len=args.obs, pred_len=args.preds, step=args.preds_step, delim=args.delim)
    loader_test = DataLoader(dataset_test, batch_size=1, shuffle=True, collate_fn=seq_collate) # Batch size 必须是 1 方便画图

    # 加载模型
    model = TrajAirNet(args)
    model.to(device)
    model_filename = "model_" + args.dataset_name + "_" + str(args.epoch) + ".pt"
    clean_model_dir = args.model_dir.strip('/\\')
    model_path = os.path.join(curr_dir, clean_model_dir, model_filename)
    
    if not os.path.exists(model_path):
        # 尝试找 latest
        fallback = os.path.join(curr_dir, clean_model_dir, "latest_checkpoint.pt")
        if os.path.exists(fallback):
            model_path = fallback
        else:
            print("❌ Model not found!")
            return

    print(f"Loading model: {model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    # 开始画图
    model.eval()
    latent = getattr(model.cvae, 'latent_size', 128)
    
    plot_count = 0
    max_plots = 20 # 🛑 限制：只画 20 张图，想多画就改大这个数

    print("🎨 Start drawing trajectories...")
    
    with torch.no_grad():
        for batch in tqdm(loader_test):
            if plot_count >= max_plots:
                break

            # move tensors to device
            batch = [tensor.to(device) for tensor in batch]
            obs_traj, pred_traj_gt, _, _, context, seq_start = batch

            # seq_start: tensor of shape (num_seqs_in_batch, 2)
            seq_start_np = seq_start.cpu().numpy()

            # iterate sequences in this batch (usually one when batch_size=1)
            for (start, end) in seq_start_np:
                if plot_count >= max_plots:
                    break

                num_agents = int(end - start)
                if num_agents <= 0:
                    continue

                # slice this sequence's agents
                obs_seq = obs_traj[:, start:end, :]           # (obs_len, N, feat)
                pred_seq = pred_traj_gt[:, start:end, :]      # (pred_len, N, feat)
                context_seq = context[:args.obs, start:end, :]  # (obs_len, N, context_c)

                # only plot the first agent of the sequence for simplicity
                agent_idx = 0

                adj = torch.ones((num_agents, num_agents), device=device)

                # 采样生成 args.samples_per_seq 次
                preds_list = []
                for _ in range(args.samples_per_seq):
                    z = torch.randn(1, latent, device=device)
                    try:
                        recon_y = model.inference(obs_seq, z, adj, context_seq)
                    except Exception as e:
                        print(f"Warning: inference failed for seq {plot_count}, skipping sample. Error: {e}")
                        continue

                    if recon_y is None or len(recon_y) <= agent_idx:
                        print(f"Warning: inference returned None or missing agent for seq {plot_count}")
                        continue

                    pred_one_sample = recon_y[agent_idx]
                    if pred_one_sample.dim() == 3 and pred_one_sample.shape[0] == 1:
                        pred_one_sample = pred_one_sample.squeeze(0)
                    pred_one_sample = pred_one_sample.cpu().numpy()  # (pred_len, 2)
                    preds_list.append(pred_one_sample)

                if len(preds_list) == 0:
                    print(f"No valid predictions for seq {plot_count}, skipping.")
                    continue

                preds_array = np.array(preds_list)  # (samples, pred_len, 2)

                # 准备画图数据 (取第一个 agent)
                obs_np = obs_seq[:, agent_idx, :2].cpu().numpy()   # (obs_len, 2)
                gt_np = pred_seq[:, agent_idx, :2].cpu().numpy()   # (pred_len, 2)

                # 保存图片
                save_name = os.path.join(viz_dir, f"sample_{plot_count}_ep{args.epoch}.png")
                plot_trajectory(obs_np, gt_np, preds_array, save_name, plot_count, epoch=args.epoch)

                plot_count += 1

    print(f"✅ Done! Check the folder '{viz_dir}' to see your results.")

if __name__ == '__main__':
    main()
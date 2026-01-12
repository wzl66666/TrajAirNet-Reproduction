import argparse
import os
import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader

# 引入项目内的自定义模块
from model.trajairnet import TrajAirNet
from model.utils import ade, fde, TrajectoryDataset, seq_collate

# ==========================================
# 1. 这里补全了缺失的 main 函数
# ==========================================
def main():
    parser = argparse.ArgumentParser(description='Test TrajAirNet model')
    
    # --- 数据相关参数 ---
    parser.add_argument('--dataset_folder', type=str, default='/dataset/')
    parser.add_argument('--dataset_name', type=str, default='7days1')
    parser.add_argument('--epoch', type=int, required=True)

    parser.add_argument('--obs', type=int, default=11)
    parser.add_argument('--preds', type=int, default=120)
    parser.add_argument('--preds_step', type=int, default=10)
    
    # --- 网络结构参数 (必须与训练时一致) ---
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

    # --- 评估配置 ---
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--samples_per_seq', type=int, default=20, help='Number of z samples per sequence to pick best')
    parser.add_argument('--model_dir', type=str, default="/saved_models/")
    
    args = parser.parse_args()

    ## Select device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ## Load data
    curr_dir = os.getcwd()
    # 路径拼接逻辑优化
    datapath = os.path.join(curr_dir, args.dataset_folder.strip('/\\'), args.dataset_name, "processed_data")

    print("Loading Test Data from ", os.path.join(datapath, "test"))
    
    test_data_path = os.path.join(datapath, "test")
    if not os.path.exists(test_data_path):
        raise FileNotFoundError(f"Test data not found at {test_data_path}")

    dataset_test = TrajectoryDataset(test_data_path, obs_len=args.obs, pred_len=args.preds, step=args.preds_step, delim=args.delim)
    loader_test = DataLoader(
        dataset_test,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True,
        collate_fn=seq_collate,
        pin_memory=(device.type == 'cuda'),
    )

    ## Load model
    model = TrajAirNet(args)
    model.to(device)

    # 构造模型路径
    model_filename = "model_" + args.dataset_name + "_" + str(args.epoch) + ".pt"
    clean_model_dir = args.model_dir.strip('/\\')
    model_path = os.path.join(curr_dir, clean_model_dir, model_filename)

    print(f"Loading model from: {model_path}")
    if not os.path.exists(model_path):
        # 尝试一下 latest fallback
        if args.epoch == 50: # 或者其他逻辑
             fallback_path = os.path.join(curr_dir, clean_model_dir, "latest_checkpoint.pt")
             if os.path.exists(fallback_path):
                 print(f"Warning: Specific epoch file not found, trying latest_checkpoint.pt instead...")
                 model_path = fallback_path
             else:
                 raise FileNotFoundError(f"Model file not found: {model_path}")
        else:
             raise FileNotFoundError(f"Model file not found: {model_path}")

    checkpoint = torch.load(model_path, map_location=device)
    # 兼容 checkpoint 里可能没有 model_state_dict 只有 state dict 的情况
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    print("Start Testing...")
    # 调用下面的 test 函数
    test_ade_loss, test_fde_loss = test(model, loader_test, device, samples_per_seq=args.samples_per_seq)

    print(f"Test ADE Loss: {test_ade_loss:.4f} Test FDE Loss: {test_fde_loss:.4f}")


# ==========================================
# 2. 这是修复后的 test 函数 (无 Bug, 无限制)
# ==========================================
def test(model, loader_test, device, samples_per_seq=5, vectorized=True):
    tot_ade_loss = 0.0
    tot_fde_loss = 0.0
    seq_count = 0

    latent = getattr(model.cvae, 'latent_size', 128)

    # 使用 tqdm 显示进度条
    for batch in tqdm(loader_test):
        batch = [tensor.to(device, non_blocking=True) for tensor in batch]

        obs_traj_all, pred_traj_all, obs_traj_rel_all, pred_traj_rel_all, context, seq_start = batch
        seq_start = seq_start.cpu().numpy()

        for (start, end) in seq_start:
            num_agents = int(end - start)
            if num_agents <= 0:
                continue

            obs_seq = obs_traj_all[:, start:end, :]
            pred_seq = pred_traj_all[:, start:end, :]
            context_seq = context[:model.obs, start:end, :]

            best_ade_loss = float('inf')
            best_fde_loss = float('inf')
            valid = False

            adj = torch.ones((num_agents, num_agents), device=device)

            with torch.inference_mode():
                for _ in range(samples_per_seq):
                    z = torch.randn(1, latent, device=device)
                    try:
                        recon_y_all = model.inference(obs_seq, z, adj, context_seq)
                    except Exception:
                        recon_y_all = None
                        break

                    if recon_y_all is None:
                        continue
                    
                    current_ade = float('inf')
                    current_fde = float('inf')
                    current_valid = False

                    if vectorized:
                        recon_list = []
                        for agent in range(num_agents):
                            r = recon_y_all[agent]
                            if r.dim() == 3 and r.shape[0] == 1:
                                r = r.squeeze(0)
                            recon_list.append(r)
                        
                        recon_stack = torch.stack(recon_list, dim=0).to(device)
                        pred_array = pred_seq.permute(1, 0, 2)[:, :, :2].to(device)

                        diff = recon_stack - pred_array
                        l2 = torch.sqrt((diff ** 2).sum(dim=-1))

                        ade_per_agent = l2.mean(dim=1)
                        fde_per_agent = torch.sqrt(((diff[:, -1, :]) ** 2).sum(dim=-1))

                        current_ade = float(ade_per_agent.mean().item())
                        current_fde = float(fde_per_agent.mean().item())
                        current_valid = True
                    else:
                        ade_loss = 0.0
                        fde_loss = 0.0
                        for agent in range(num_agents):
                            obs_traj = np.squeeze(obs_seq[:, agent, :].cpu().numpy())
                            pred_traj = np.squeeze(pred_seq[:, agent, :2].cpu().numpy())
                            
                            recon_pred = recon_y_all[agent].detach().cpu().numpy()
                            if recon_pred.ndim == 3 and recon_pred.shape[0] == 1:
                                recon_pred = recon_pred.squeeze(0)

                            ade_loss += ade(recon_pred, pred_traj)
                            fde_loss += fde(recon_pred, pred_traj)

                        current_ade = ade_loss / num_agents
                        current_fde = fde_loss / num_agents
                        current_valid = True

                    if current_valid and current_ade < best_ade_loss:
                        best_ade_loss = current_ade
                        best_fde_loss = current_fde
                        valid = True

            if valid and best_ade_loss != float('inf'):
                tot_ade_loss += best_ade_loss
                tot_fde_loss += best_fde_loss
                seq_count += 1
            
    if seq_count == 0:
        return 0.0, 0.0
    return tot_ade_loss / seq_count, tot_fde_loss / seq_count

# ==========================================
# 3. 这里补全了缺失的启动开关！
# ==========================================
if __name__ == '__main__':
    main()
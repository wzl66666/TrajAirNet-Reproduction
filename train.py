import argparse
import os
from tqdm import tqdm
import torch
import time
import gc
from concurrent.futures import ThreadPoolExecutor
from torch.utils.data import DataLoader
from torch import optim
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler

# 引入自定义的模型和工具函数
# 确保你的 model/trajairnet.py 已经是之前给你的那个“极速修复版”
import sys
import signal
from model.trajairnet import TrajAirNet
from model.utils import TrajectoryDataset, seq_collate, loss_func
from test import test

# Robust import for logger_utils (fallback to project root; if missing, no-op)
try:
    from logger_utils import log_experiment
except Exception:
    try:
        proj_root = os.path.dirname(os.path.abspath(__file__))
        if proj_root not in sys.path:
            sys.path.insert(0, proj_root)
        from logger_utils import log_experiment
    except Exception:
        def log_experiment(*args, **kwargs):
            # Fallback: print a short message and continue
            print("[logger_utils] not found, skipping experiment logging")
            return None

def train():
    # -------------------------------------------------------------------
    # 1. 参数配置部分 (Argument Parsing)
    # -------------------------------------------------------------------
    parser = argparse.ArgumentParser(description='Train TrajAirNet model')

    # --- 数据集相关 ---
    parser.add_argument('--dataset_folder', type=str, default='/dataset/')
    parser.add_argument('--dataset_name', type=str, default='7days1')
    parser.add_argument('--obs', type=int, default=11)
    parser.add_argument('--preds', type=int, default=120)
    parser.add_argument('--preds_step', type=int, default=10)
    
    # [修改] 训练参数：默认 Batch=32 (配合极速版代码)，Worker=0 (Windows防报错)
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size (default: 32)')
    parser.add_argument('--accumulate_steps', type=int, default=1) # Batch大时通常不需要累积梯度，改回1
    parser.add_argument('--num_workers', type=int, default=0) 

    # --- 网络结构相关 ---
    parser.add_argument('--input_channels', type=int, default=3)
    parser.add_argument('--tcn_channel_size', type=int, default=256)
    parser.add_argument('--tcn_layers', type=int, default=2)
    parser.add_argument('--tcn_kernels', type=int, default=4)

    # Context
    parser.add_argument('--num_context_input_c', type=int, default=2)
    parser.add_argument('--num_context_output_c', type=int, default=7)
    parser.add_argument('--cnn_kernels', type=int, default=2)

    # GAT
    parser.add_argument('--gat_heads', type=int, default=16)
    parser.add_argument('--graph_hidden', type=int, default=256)
    parser.add_argument('--dropout', type=float, default=0.05)
    parser.add_argument('--alpha', type=float, default=0.2)

    # CVAE
    parser.add_argument('--cvae_hidden', type=int, default=128)
    parser.add_argument('--cvae_channel_size', type=int, default=128)
    parser.add_argument('--cvae_layers', type=int, default=2)
    parser.add_argument('--mlp_layer', type=int, default=32)

    # --- 训练控制 ---
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--total_epochs', type=int, default=50)
    parser.add_argument('--delim', type=str, default=' ')

    # small helper to accept flexible boolean-like args
    def str2bool(v):
        if isinstance(v, bool):
            return v
        if v.lower() in ('yes', 'true', 't', 'y', '1'):
            return True
        if v.lower() in ('no', 'false', 'f', 'n', '0'):
            return False
        raise argparse.ArgumentTypeError('Boolean value expected.')

    parser.add_argument('--evaluate', type=str2bool, default=True)
    parser.add_argument('--save_model', type=str2bool, default=True)
    parser.add_argument('--resume', type=str2bool, default=True)
    parser.add_argument('--resume_skip_eval', type=str2bool, default=False)
    parser.add_argument('--log_csv_path', type=str, default=None)

    # Saving / evaluation controls
    parser.add_argument('--save_every', type=int, default=5, help='Save model file every N epochs (default: 5). Set 1 to save every epoch.')
    parser.add_argument('--save_async', type=str2bool, default=True, help='Save model files asynchronously to avoid blocking the training loop')
    parser.add_argument('--quick_eval', type=str2bool, default=False, help='Run quick eval with fewer samples per sequence')
    parser.add_argument('--test_samples_per_seq', type=int, default=1, help='Number of z samples per sequence during eval when quick_eval is False')

    # Evaluation specific performance flags
    parser.add_argument('--eval_batch_size', type=int, default=None, help='Batch size for evaluation. Defaults to --batch_size')
    parser.add_argument('--test_num_workers', type=int, default=None, help='num_workers for test DataLoader. Defaults to --num_workers')
    parser.add_argument('--vectorized_eval', type=str2bool, default=True, help='Use vectorized evaluation to speed up ADE/FDE computation')

    parser.add_argument('--background_eval', type=str2bool, default=False, help='Run evaluation asynchronously in background on CPU to avoid blocking training')
    parser.add_argument('--eval_interval', type=int, default=1, help='How many epochs between scheduling evaluation jobs (default: 1)')

    # Auto-tune helpers (if enabled, script will override some settings for maximum stable throughput)
    parser.add_argument('--auto_tune', type=str2bool, default=False, help='Automatically tune num_workers, num_threads, prefetch and batch sizes for best throughput on this machine')
    parser.add_argument('--target_effective_batch_size', type=int, default=128, help='Target effective batch size (train batch_size * accumulate_steps) used by auto-tune')

    # Performance-related flags
    parser.add_argument('--persistent_workers', type=str2bool, default=False)
    parser.add_argument('--prefetch_factor', type=int, default=2)
    parser.add_argument('--num_threads', type=int, default=0)

    parser.add_argument('--model_pth', type=str, default="/saved_models/fast_repro/") 

    args = parser.parse_args()

    # -------------------------------------------------------------------
    # 2. 硬件与数据准备
    # -------------------------------------------------------------------
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    # Auto-tune compute / loader settings if requested
    def auto_tune_settings(args):
        cpu_count = os.cpu_count() or 1
        # sensible defaults based on common laptop/desktop configs
        recommended_workers = min(6, max(1, cpu_count - 2))
        recommended_threads = max(1, cpu_count - 2)

        gpu_mem_gb = 0
        cuda_avail = torch.cuda.is_available()
        if cuda_avail:
            try:
                props = torch.cuda.get_device_properties(0)
                gpu_mem_gb = int(props.total_memory / (1024 ** 3))
            except Exception:
                gpu_mem_gb = 0

        # eval batch size: prefer larger eval batches if GPU memory permits
        if cuda_avail and gpu_mem_gb >= 6:
            recommended_eval_bs = min(args.batch_size * 2, 128)
        else:
            recommended_eval_bs = args.batch_size

        # prefetch and persistent defaults
        recommended_prefetch = 4
        recommended_persistent = True if recommended_workers > 0 else False

        # set gradient accumulation to reach a target effective batch size
        target = max(1, int(getattr(args, 'target_effective_batch_size', 128)))
        accum = max(1, target // max(1, args.batch_size))

        # apply recommendations unless user explicitly asked for different values (auto overrides when desired)
        args.num_workers = recommended_workers
        args.num_threads = recommended_threads
        args.eval_batch_size = recommended_eval_bs
        args.test_num_workers = args.num_workers if args.test_num_workers is None else args.test_num_workers
        args.persistent_workers = recommended_persistent
        args.prefetch_factor = recommended_prefetch
        args.accumulate_steps = accum

        # set environment variables to limit OpenMP/MKL threads and PyTorch threads
        os.environ.setdefault('OMP_NUM_THREADS', str(recommended_threads))
        os.environ.setdefault('MKL_NUM_THREADS', str(recommended_threads))
        torch.set_num_threads(recommended_threads)
        torch.set_num_interop_threads(recommended_threads)

        print("Auto-tune recommendations applied:")
        print(f" - CPU cores detected: {cpu_count}")
        print(f" - CUDA available: {cuda_avail}, GPU mem (GB): {gpu_mem_gb}")
        print(f" - num_workers: {args.num_workers}")
        print(f" - num_threads: {args.num_threads}")
        print(f" - eval_batch_size: {args.eval_batch_size}")
        print(f" - test_num_workers: {args.test_num_workers}")
        print(f" - persistent_workers: {args.persistent_workers}")
        print(f" - prefetch_factor: {args.prefetch_factor}")
        print(f" - accumulate_steps: {args.accumulate_steps}")

        return args

    if args.auto_tune:
        args = auto_tune_settings(args)

    # Limit CPU threads if requested (can improve dataloader/CPU-bound performance)
    if getattr(args, 'num_threads', 0) and args.num_threads > 0:
        torch.set_num_threads(args.num_threads)
        torch.set_num_interop_threads(args.num_threads)
        print(f"Using {args.num_threads} CPU threads for PyTorch")

    # Final args summary for debugging / reproducibility
    print("Final training configuration:")
    for k, v in sorted(vars(args).items()):
        print(f" - {k}: {v}")
    sys.stdout.flush()

    # Wrap the main body with a try/except to surface errors instead of silently exiting
    try:
        # --------------------- Continue with dataset and loader setup ---------------------
        datapath = os.path.join(os.getcwd(), args.dataset_folder.strip('/\\'), args.dataset_name, "processed_data")

        train_path = os.path.normpath(os.path.join(datapath, "train"))
        test_path = os.path.normpath(os.path.join(datapath, "test"))

        print("Loading Train Data from ", train_path, flush=True)
        if not os.path.isdir(train_path):
            raise FileNotFoundError(f"Train data directory not found: {train_path}")
        dataset_train = TrajectoryDataset(train_path, obs_len=args.obs, pred_len=args.preds, step=args.preds_step, delim=args.delim)

        print("Loading Test Data from ", test_path, flush=True)
        if not os.path.isdir(test_path):
            print(f"Warning: Test data directory not found: {test_path} (evaluation will fail if enabled)")
        dataset_test = TrajectoryDataset(test_path, obs_len=args.obs, pred_len=args.preds, step=args.preds_step, delim=args.delim)

        if len(dataset_train) == 0:
            raise RuntimeError(f"No training samples found in {train_path}")

        # [DataLoader building code remains unchanged after this try block]
    except Exception as e:
        import traceback
        print("Error during setup:")
        traceback.print_exc()
        sys.stdout.flush()
        raise

    # --------------------- Continue with original flow (DataLoader creation etc.) ---------------------
    # 路径处理
    datapath = os.path.join(os.getcwd(), args.dataset_folder.strip('/\\'), args.dataset_name, "processed_data")

    # 确保保存模型的文件夹存在（normalize path）
    save_dir = os.path.normpath(os.path.join(os.getcwd(), args.model_pth.strip('/\\')))
    os.makedirs(save_dir, exist_ok=True)



    # [修改] 使用 args.batch_size
    print(f"Dataloader Config: Batch Size = {args.batch_size}, Workers = {args.num_workers}")

    # Build DataLoader kwargs conditionally to avoid invalid args when num_workers == 0
    common_train_kwargs = dict(
        dataset=dataset_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == 'cuda'),
        shuffle=True,
        collate_fn=seq_collate,
    )
    if args.num_workers > 0:
        common_train_kwargs.update(
            persistent_workers=bool(args.persistent_workers),
            prefetch_factor=int(args.prefetch_factor),
        )
    loader_train = DataLoader(**common_train_kwargs)

    eval_bs = args.eval_batch_size if (args.eval_batch_size is not None and args.eval_batch_size > 0) else args.batch_size
    eval_workers = args.test_num_workers if (args.test_num_workers is not None) else args.num_workers

    common_test_kwargs = dict(
        dataset=dataset_test,
        batch_size=eval_bs,
        num_workers=eval_workers,
        pin_memory=(device.type == 'cuda'),
        shuffle=False,  # test set should not be shuffled
        collate_fn=seq_collate,
    )
    if eval_workers > 0:
        common_test_kwargs.update(
            persistent_workers=bool(args.persistent_workers),
            prefetch_factor=int(args.prefetch_factor),
        )
    loader_test = DataLoader(**common_test_kwargs)  # evaluation supports batch>1 now
    print(f"Evaluation DataLoader: batch_size={eval_bs}, num_workers={eval_workers}")

    # -------------------------------------------------------------------
    # 3. 初始化模型
    # -------------------------------------------------------------------
    model = TrajAirNet(args)
    writer = SummaryWriter('runs/trajair_fast_exp')
    model.to(device)

    scaler = GradScaler() if torch.cuda.is_available() else None
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # Optional thread pool for async saves and eval (avoids blocking main loop)
    executor = ThreadPoolExecutor(max_workers=2) if args.save_async or args.background_eval else None

    def _async_save(save_path, save_dict):
        def _save():
            try:
                torch.save(save_dict, save_path)
                print(f"Async saved checkpoint to {save_path}")
            except Exception as e:
                print(f"Async save failed for {save_path}: {e}")
        if executor is not None:
            executor.submit(_save)
        else:
            _save()

    def _run_eval_job(epoch, model_state_dict, samples_per_seq, vectorized, eval_bs, eval_workers):
        """Runs evaluation in a background thread/process on CPU and returns (epoch, ade, fde)"""
        try:
            # build a fresh model on CPU
            model_cpu = TrajAirNet(args)
            # load state dict into CPU tensors
            cpu_state = {k: v.cpu() for k, v in model_state_dict.items()}
            model_cpu.load_state_dict(cpu_state)
            model_cpu.to('cpu')

            # build a local DataLoader for evaluation on CPU
            from torch.utils.data import DataLoader as _DL
            local_loader = _DL(
                dataset_test,
                batch_size=eval_bs,
                num_workers=max(0, int(eval_workers)),
                pin_memory=False,
                shuffle=False,
                collate_fn=seq_collate,
            )

            ade, fde = test(model_cpu, local_loader, torch.device('cpu'), samples_per_seq=samples_per_seq, vectorized=vectorized)
            return (epoch, float(ade), float(fde))
        except Exception as e:
            import traceback
            print(f"Background eval job failed for epoch {epoch}: {e}")
            traceback.print_exc()
            return (epoch, None, None)

    # track background eval future
    eval_future = None
    eval_future_epoch = None

    # helper to save latest checkpoint (used during normal loop and on signals)
    def save_latest_checkpoint(epoch):
        try:
            latest_path = os.path.join(save_dir, "latest_checkpoint.pt")
            args_for_ckpt = {k: v for k, v in vars(args).items() if isinstance(v, (str, int, float, bool))}
            save_dict = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'ade': global_best_ade,
                'fde': global_best_fde,
                'args': args_for_ckpt
            }
            if scaler is not None:
                save_dict['scaler_state_dict'] = scaler.state_dict()
            torch.save(save_dict, latest_path)
            print(f"Saved latest checkpoint to {latest_path}")
        except Exception as e:
            print(f"Failed to save latest checkpoint at epoch {epoch}: {e}")

    # track current epoch for signal handler (initialized to 1; will be updated on resume)
    current = {'epoch': 1}

    def _signal_handler(sig, frame):
        print("Received interrupt signal, saving latest checkpoint...")
        try:
            epoch_to_save = current.get('epoch', 1)
            save_latest_checkpoint(epoch_to_save)
        finally:
            sys.exit(0)

    signal.signal(signal.SIGINT, _signal_handler)

    print("Starting Training....")

    # -------------------------------------------------------------------
    # 4. 训练主循环
    # -------------------------------------------------------------------
    # 初始化全局最优记录（在训练循环开始前）
    global_best_ade = float('inf')
    global_best_fde = float('inf')

    # 尝试从 latest_checkpoint.pt 恢复训练（若存在）
    start_epoch = 1
    latest_checkpoint = os.path.join(save_dir, "latest_checkpoint.pt")
    if args.resume and os.path.exists(latest_checkpoint):
        try:
            ckpt = torch.load(latest_checkpoint, map_location=device)
            # 载入模型/优化器/Scaler（存在则载入）
            if 'model_state_dict' in ckpt:
                model.load_state_dict(ckpt['model_state_dict'])
            if 'optimizer_state_dict' in ckpt:
                try:
                    optimizer.load_state_dict(ckpt['optimizer_state_dict'])
                except Exception as e:
                    print(f"Warning: optimizer state could not be loaded: {e}")
            if scaler is not None and 'scaler_state_dict' in ckpt:
                try:
                    scaler.load_state_dict(ckpt['scaler_state_dict'])
                except Exception as e:
                    print(f"Warning: scaler state could not be loaded: {e}")

            global_best_ade = ckpt.get('ade', global_best_ade)
            global_best_fde = ckpt.get('fde', global_best_fde)
            start_epoch = ckpt.get('epoch', 0) + 1
            print(f"Resuming from latest checkpoint (epoch {start_epoch-1}).")
        except Exception as e:
            print(f"Failed to load latest checkpoint: {e}. Starting from scratch.")

    # 将后续训练从 start_epoch 开始
    for epoch in range(start_epoch, args.total_epochs + 1):
        # update current epoch for signal handler and checkpointing
        current['epoch'] = epoch
        model.train()
        batch_count = 0
        tot_loss = 0
        accum_loss = 0 

        # throughput/timing
        samples_seen = 0
        start_time = time.time()

        progress_bar = tqdm(loader_train, desc=f"Epoch {epoch}/{args.total_epochs}")
        
        for batch in progress_bar:
            batch_count += 1
            
            # 搬运数据
            batch = [tensor.to(device, non_blocking=True) for tensor in batch]
            obs_traj, pred_traj, obs_traj_rel, pred_traj_rel, context, seq_start = batch

            # [关键修改] 以前这里有 torch.transpose，现在不需要了
            # 极速版模型 (model/trajairnet.py) 内部会自动处理维度
            # 我们只需要把数据原封不动传进去即可
            
            # 推断本批次的 agent 数量（通常由 pred_traj 或 obs_traj 提供）
            if pred_traj.dim() == 3:
                # (PredLen, N, F)
                N = pred_traj.shape[1]
            elif obs_traj.dim() == 3:
                N = obs_traj.shape[1]
            elif obs_traj.dim() == 4:
                if obs_traj.shape[1] == args.obs:
                    N = obs_traj.shape[2]
                else:
                    N = obs_traj.shape[1]
            else:
                N = 1

            adj = torch.ones((N, N), device=device)

            # clear gradients (faster with set_to_none)
            optimizer.zero_grad(set_to_none=True)

            # mixed precision only when CUDA is available
            with autocast(enabled=(device.type == 'cuda')):
                recon_y_list, m_list, var_list = model(obs_traj, pred_traj, adj, context)

                # 在 device 上初始化 loss
                loss = torch.tensor(0.0, device=device)

                # 把 pred_traj 统一为 (B, N, PredLen, Feat)
                if pred_traj.dim() == 3:
                    # (PredLen, N, F) -> (1, N, PredLen, F)
                    target = pred_traj.permute(1, 0, 2).unsqueeze(0).to(device)
                elif pred_traj.dim() == 4:
                    target = pred_traj.to(device)
                else:
                    raise RuntimeError(f"Unexpected pred_traj dim: {pred_traj.dim()}")

                current_agents_num = len(recon_y_list)
                # 对每个 agent 累加 loss
                for i in range(min(current_agents_num, target.shape[1])):
                    recon = recon_y_list[i]
                    if recon.dim() == 2:
                        recon = recon.unsqueeze(0)  # (1, Len, 2)

                    gt = target[:, i, :, :][:, :, :2].to(device)  # 仅使用(x,y)
                    l = loss_func(recon, gt, m_list[i].to(device), var_list[i].to(device))
                    loss = loss + l

            # 反向传播
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            
            # 梯度累积与更新
            if batch_count % args.accumulate_steps == 0:
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accum_loss = 0

            tot_loss += loss.item()
            # count number of agents processed for throughput
            if hasattr(obs_traj, 'shape') and obs_traj.dim() >= 2:
                # obs_traj: (Obs, agents, feat) or (B,N,Obs,feat) depending on collate
                agents_processed = obs_traj.shape[1] if obs_traj.dim() >= 2 else 1
            else:
                agents_processed = 1
            try:
                # accumulate into an epoch counter (create if missing)
                samples_seen += agents_processed
            except NameError:
                samples_seen = agents_processed
            
            # 更新进度条
            progress_bar.set_postfix(loss=loss.item())

            tot_loss += loss.item()
            
            # 更新进度条
            progress_bar.set_postfix(loss=loss.item())

        avg_loss = tot_loss / max(1, len(loader_train))
        epoch_time = 0
        try:
            epoch_time = max(1e-9, time.time() - start_time)
        except NameError:
            epoch_time = 0

        samples_per_sec = samples_seen / epoch_time if epoch_time > 0 else 0
        print(f"EPOCH: {epoch} | Train Avg Loss: {avg_loss:.4f} | {samples_per_sec:.2f} agents/s")
        writer.add_scalar('Loss/train', avg_loss, epoch)
        writer.add_scalar('Throughput/samples_per_sec', samples_per_sec, epoch)

        # -------------------------------------------------------------------
        # 5. 保存模型（每轮，可选）
        # -------------------------------------------------------------------
        if args.save_model:
            # Only save per-epoch model every `save_every` epochs to reduce IO overhead
            if args.save_every <= 1 or (epoch % args.save_every == 0):
                try:
                    model_path = os.path.join(save_dir, f"model_{args.dataset_name}_{epoch}.pt")
                    args_for_ckpt = {k: v for k, v in vars(args).items() if isinstance(v, (str, int, float, bool))}
                    save_dict = {
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'loss': avg_loss,
                        'args': args_for_ckpt
                    }
                    if scaler is not None:
                        save_dict['scaler_state_dict'] = scaler.state_dict()
                    # use async save helper
                    _async_save(model_path, save_dict)
                except Exception as e:
                    print(f"Failed to save model for epoch {epoch}: {e}")
            else:
                print(f"Skipping full model save at epoch {epoch} (save_every={args.save_every})")

        # -------------------------------------------------------------------
        # 6. 测试（支持后台异步评估）
        # -------------------------------------------------------------------
        # First, check if any background eval finished and process the result
        if eval_future is not None:
            if eval_future.done():
                try:
                    res_epoch, res_ade, res_fde = eval_future.result()
                    if res_ade is None:
                        print(f"Background eval at epoch {res_epoch} failed (no metrics)")
                    else:
                        print(f"Background eval finished for epoch {res_epoch}: ADE={res_ade:.4f}, FDE={res_fde:.4f}")
                        # process improvements
                        if res_ade < global_best_ade:
                            global_best_ade = res_ade
                            global_best_fde = res_fde
                            model_version = f"{args.dataset_name}_ep{res_epoch}"
                            log_experiment(model_version=model_version,
                                           batch_size=args.batch_size,
                                           learning_rate=args.lr,
                                           best_ade=global_best_ade,
                                           best_fde=global_best_fde,
                                           note=f"New Best at Epoch {res_epoch} (async)",
                                           csv_path=args.log_csv_path)
                            print(f"New async best found and logged at epoch {res_epoch}: ADE={global_best_ade:.4f}, FDE={global_best_fde:.4f}")
                            if args.save_model:
                                try:
                                    save_path = os.path.join(save_dir, f"best_model_{args.dataset_name}_ep{res_epoch}_ade{global_best_ade:.4f}.pt")
                                    args_for_ckpt = {k: v for k, v in vars(args).items() if isinstance(v, (str, int, float, bool))}
                                    best_dict = {
                                        'epoch': res_epoch,
                                        'model_state_dict': model.state_dict(),
                                        'optimizer_state_dict': optimizer.state_dict(),
                                        'ade': global_best_ade,
                                        'fde': global_best_fde,
                                        'args': args_for_ckpt
                                    }
                                    if scaler is not None:
                                        best_dict['scaler_state_dict'] = scaler.state_dict()
                                    torch.save(best_dict, save_path)
                                    print(f"Saved async best model to {save_path}")
                                except Exception as e:
                                    print(f"Failed to save async best model at epoch {res_epoch}: {e}")
                except Exception as e:
                    print(f"Failed to retrieve background eval result: {e}")
                finally:
                    eval_future = None
                    eval_future_epoch = None

        # Decide whether to schedule a new eval for this epoch
        if args.evaluate and (epoch - start_epoch) % args.eval_interval == 0:
            if epoch == start_epoch and start_epoch > 1 and args.resume_skip_eval:
                print(f"Skipping evaluation for resumed epoch {epoch} due to --resume_skip_eval")
            else:
                samples_per_seq = 1 if args.quick_eval else int(args.test_samples_per_seq)
                if args.background_eval and executor is not None:
                    # submit background eval job using current model state
                    try:
                        model_state = model.state_dict()
                        eval_bs = args.eval_batch_size
                        eval_workers = args.test_num_workers if args.test_num_workers is not None else args.num_workers
                        eval_future = executor.submit(_run_eval_job, epoch, model_state, samples_per_seq, args.vectorized_eval, eval_bs, eval_workers)
                        eval_future_epoch = epoch
                        print(f"Scheduled background evaluation for epoch {epoch} (samples_per_seq={samples_per_seq}, eval_bs={eval_bs})")
                    except Exception as e:
                        print(f"Failed to schedule background eval for epoch {epoch}: {e}")
                else:
                    # synchronous/blocking evaluation
                    try:
                        model.eval()  # 【重要】设置模型为评估模式，禁用 Dropout/BatchNorm
                        with torch.no_grad():
                            test_ade_loss, test_fde_loss = test(model, loader_test, device, samples_per_seq=samples_per_seq, vectorized=args.vectorized_eval)
                        model.train()  # 恢复训练模式
                        print(f"Epoch {epoch}: Test ADE={test_ade_loss:.4f}, Test FDE={test_fde_loss:.4f} (samples_per_seq={samples_per_seq}, vectorized={args.vectorized_eval})")
                        # force a GC and free CUDA cache after evaluation to avoid memory buildup
                        gc.collect()
                        if torch.cuda.is_available():
                            try:
                                torch.cuda.empty_cache()
                            except Exception:
                                pass
                        # 若 ADE 有所提升则记录并写 CSV + 保存模型
                        if test_ade_loss < global_best_ade:
                            global_best_ade = test_ade_loss
                            global_best_fde = test_fde_loss
                            model_version = f"{args.dataset_name}_ep{epoch}"
                            # pass csv path if provided
                            log_experiment(model_version=model_version,
                                           batch_size=args.batch_size,
                                           learning_rate=args.lr,
                                           best_ade=global_best_ade,
                                           best_fde=global_best_fde,
                                           note=f"New Best at Epoch {epoch}",
                                           csv_path=args.log_csv_path)
                            print(f"New best found and logged at epoch {epoch}: ADE={global_best_ade:.4f}, FDE={global_best_fde:.4f}")

                            # 如果配置允许，保存模型 checkpoint
                            if args.save_model:
                                try:
                                    save_path = os.path.join(save_dir, f"best_model_{args.dataset_name}_ep{epoch}_ade{global_best_ade:.4f}.pt")
                                    args_for_ckpt = {k: v for k, v in vars(args).items() if isinstance(v, (str, int, float, bool))}
                                    best_dict = {
                                        'epoch': epoch,
                                        'model_state_dict': model.state_dict(),
                                        'optimizer_state_dict': optimizer.state_dict(),
                                        'ade': global_best_ade,
                                        'fde': global_best_fde,
                                        'args': args_for_ckpt
                                    }
                                    if scaler is not None:
                                        best_dict['scaler_state_dict'] = scaler.state_dict()
                                    torch.save(best_dict, save_path)
                                    print(f"Saved best model to {save_path}")
                                except Exception as e:
                                    print(f"Failed to save best model at epoch {epoch}: {e}")
                    except Exception as e:
                        print(f"Testing failed at epoch {epoch}, skipping. Error: {e}")

        # -------------------------------------------------------------------
        # 每轮结束时覆盖保存 latest_checkpoint.pt（无论是否为 best）
        # -------------------------------------------------------------------
        # 使用 helper 保存最新 checkpoint（覆盖）
        save_latest_checkpoint(epoch)
            
    writer.close()

if __name__ == '__main__':
    train()
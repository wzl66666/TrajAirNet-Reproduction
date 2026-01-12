import torch
from torch import nn
from model.tcn_model import TemporalConvNet
from model.gat_fast import VectorizedGAT  # 引用加速版
from model.cvae_base import CVAE
from model.utils import acc_to_abs

class TrajAirNet(nn.Module):
    def __init__(self, args):
        super(TrajAirNet, self).__init__()
        # 参数配置
        input_size = args.input_channels
        n_classes = int(args.preds / args.preds_step)
        
        # TCN 参数
        num_channels = [args.tcn_channel_size] * args.tcn_layers
        num_channels.append(n_classes)
        tcn_kernel_size = args.tcn_kernels
        dropout = args.dropout

        # --- GAT 维度修正 ---
        # 以前算出来是 139，实际数据是 19。这里使用动态计算
        # 输入给 GAT 的特征 = (TCN输出) + (Context特征)
        gat_in = n_classes + args.num_context_output_c
        gat_out = args.graph_hidden 
        graph_hidden = args.graph_hidden

        # CVAE 参数
        # use encoded_y size (n_classes) as the CVAE input size (was n_classes*n_classes before)
        cvae_encoder = [n_classes]
        for layer in range(args.cvae_layers): cvae_encoder.append(args.cvae_channel_size)
        cvae_decoder = [args.cvae_channel_size] * args.cvae_layers
        # decoder should output a vector of size `mlp_layer` that is then
        # mapped by linear_decoder to `n_classes`
        cvae_decoder.append(args.mlp_layer)

        # 实例化模块
        self.tcn_encoder_x = TemporalConvNet(input_size, num_channels, kernel_size=tcn_kernel_size, dropout=dropout)
        self.tcn_encoder_y = TemporalConvNet(input_size, num_channels, kernel_size=tcn_kernel_size, dropout=dropout)
        
        self.cvae = CVAE(encoder_layer_sizes=cvae_encoder, latent_size=args.cvae_hidden,
                         decoder_layer_sizes=cvae_decoder, conditional=True, num_labels=gat_out + gat_in)

        # 使用加速版 GAT
        self.gat = VectorizedGAT(n_feat=gat_in, n_hid=graph_hidden, n_classes=gat_out, 
                                 dropout=dropout, alpha=args.alpha, n_heads=args.gat_heads)

        # map decoder output to PredLen * 2 (x,y per time step)
        self.linear_decoder = nn.Linear(args.mlp_layer, n_classes * 2)
        self.context_conv = nn.Conv1d(in_channels=args.num_context_input_c, out_channels=1, kernel_size=args.cnn_kernels)
        # compute conv output length and set linear in_features dynamically to avoid hard-coded assumptions
        conv_out_len = args.obs - args.cnn_kernels + 1
        self.context_linear = nn.Linear(conv_out_len * self.context_conv.out_channels, args.num_context_output_c)
        self.relu = nn.ReLU()
        # store obs length for robust reshaping
        self.obs = args.obs
        self.init_weights()

    def init_weights(self):
        self.linear_decoder.weight.data.normal_(0, 0.05)
        self.context_linear.weight.data.normal_(0, 0.05)
        self.context_conv.weight.data.normal_(0, 0.1)

    def _smart_reshape(self, x, y):
        """Normalize inputs to shape [B, N, Obs, Feat].

        Accepts common formats returned by `seq_collate` or external code:
        - (Obs, N, F) -> (1, N, Obs, F)
        - (Obs, B, F) -> (B, 1, Obs, F)
        - (B, N, Obs, F) or (B, Obs, N, F)
        - (B, N, F, Obs) etc.

        This function is conservative: it uses self.obs to identify the time dimension
        and otherwise falls back to reasonable defaults.
        """
        def to_4d(tensor):
            if tensor is None:
                return None
            # already 4D
            if tensor.dim() == 4:
                # prefer (B,N,Obs,F)
                if tensor.shape[2] == self.obs:
                    return tensor
                if tensor.shape[1] == self.obs:
                    return tensor.permute(0, 2, 1, 3)
                if tensor.shape[3] == self.obs:
                    return tensor.permute(0, 1, 3, 2)
                return tensor

            # common 3D outputs from seq_collate: (Obs, BatchAgents, F)
            if tensor.dim() == 3:
                if tensor.shape[0] == self.obs:
                    # (Obs, N, F) -> (1, N, Obs, F)
                    return tensor.permute(1, 0, 2).unsqueeze(0)
                if tensor.shape[1] == self.obs:
                    # (B, Obs, F) -> (B, 1, Obs, F)
                    return tensor.unsqueeze(1)
                if tensor.shape[2] == self.obs:
                    # (B, F, Obs) -> (B, 1, Obs, F)
                    return tensor.permute(0, 2, 1).unsqueeze(1)
                # fallback: treat middle dim as agents
                return tensor.permute(1, 0, 2).unsqueeze(0)

            # 2D tensors -> broadcast
            if tensor.dim() == 2:
                if tensor.shape[0] == self.obs:
                    return tensor.unsqueeze(1).unsqueeze(0)
                # assume (N, C) or (B, C)
                return tensor.unsqueeze(0).unsqueeze(2)

            raise RuntimeError(f"Unsupported tensor dimension {tensor.dim()} in _smart_reshape")

        x4 = to_4d(x)
        y4 = to_4d(y) if y is not None else None
        return x4, y4

    def forward(self, x, y, adj, context, sort=False):
        # 1. 维度修正 (统一为 (B, N, Obs, F))
        x, y = self._smart_reshape(x, y)

        # 规范 context 为 (B, N, C, Obs)
        if context is None:
            context = torch.zeros((x.shape[0], x.shape[1], self.context_conv.in_channels, x.shape[2]), device=x.device)
        else:
            if context.dim() == 3:
                # common: (Obs, N, C) or (Obs, B, C) -> (1, N, C, Obs)
                if context.shape[0] == x.shape[2]:
                    context = context.permute(1, 2, 0).unsqueeze(0)
                elif context.shape[0] == x.shape[0] and context.shape[1] == x.shape[1]:
                    # already (B,N,C)
                    context = context.unsqueeze(-1).expand(x.shape[0], x.shape[1], context.shape[2], x.shape[2])
                else:
                    # fallback (Obs, Batch, C) -> (1, Batch, C, Obs)
                    context = context.permute(1, 2, 0).unsqueeze(0)
            elif context.dim() == 4:
                # ensure batch is first dimension
                if context.shape[0] != x.shape[0]:
                    context = context.permute(1, 0, 2, 3)
            elif context.dim() == 2:
                # (N, C) or (B, C) -> expand into time
                context = context.unsqueeze(2).unsqueeze(3).expand(x.shape[0], x.shape[1], context.shape[1], x.shape[2])
            else:
                # fallback
                context = context.unsqueeze(0)

        B, N, Obs, F = x.shape
        Pred_Len = y.shape[2]

        # 2. 展平 (Merge Batch & Agents)
        x_flat = x.permute(0, 1, 3, 2).contiguous().view(B*N, F, Obs)
        y_flat = y.permute(0, 1, 3, 2).contiguous().view(B*N, F, Pred_Len)
        c_flat = context.contiguous().view(B*N, -1, Obs)

        # 3. 编码
        encoded_x = self.tcn_encoder_x(x_flat)[:, :, -1]
        encoded_y = self.tcn_encoder_y(y_flat)[:, :, -1]
        conv_out = self.context_conv(c_flat)
        conv_flat = conv_out.view(conv_out.size(0), -1)
        encoded_context = self.relu(self.context_linear(conv_flat))

        appended_x = torch.cat((encoded_x, encoded_context), dim=1)

        # 4. GAT 交互 (Batch并行)
        gat_input = appended_x.view(B, N, -1)
        if adj.dim() == 2: adj = adj.unsqueeze(0).repeat(B, 1, 1)
        elif adj.shape[0] != B: adj = torch.ones((B, N, N)).to(x.device)

        gat_output = self.gat(gat_input, adj)
        
        # 5. CVAE 解码
        gat_output_flat = gat_output.view(B*N, -1)
        H_x = torch.cat((appended_x, gat_output_flat), dim=1)
        H_y = encoded_y

        H_yy, means, log_var, z = self.cvae(H_y, H_x)
        H_yy = H_yy.view(B*N, -1)
        
        recon_y = self.linear_decoder(H_yy).view(B, N, Pred_Len, 2)
        
        # 6. 转回绝对坐标
        last_pos = x[:, :, -1, :].unsqueeze(2) 
        recon_y = acc_to_abs(recon_y, last_pos)

        # 7. 返回 List (兼容原代码接口)
        return [recon_y[:, i, :, :] for i in range(N)], \
               [means.view(B, N, -1)[:, i, :] for i in range(N)], \
               [log_var.view(B, N, -1)[:, i, :] for i in range(N)]

    def inference(self, x, z, adj, context):
        # Standardize x to (B,N,Obs,F)
        x, _ = self._smart_reshape(x, None)

        # Standardize context similar to forward
        if context is None:
            context = torch.zeros((x.shape[0], x.shape[1], self.context_conv.in_channels, x.shape[2]), device=x.device)
        else:
            if context.dim() == 3:
                if context.shape[0] == x.shape[2]:
                    context = context.permute(1, 2, 0).unsqueeze(0)
                else:
                    context = context.permute(1, 2, 0).unsqueeze(0)
            elif context.dim() == 4 and context.shape[0] != x.shape[0]:
                context = context.permute(1, 0, 2, 3)

        B, N, Obs, F = x.shape
        x_flat = x.permute(0, 1, 3, 2).contiguous().view(B*N, F, Obs)
        c_flat = context.contiguous().view(B*N, -1, Obs)

        encoded_x = self.tcn_encoder_x(x_flat)[:, :, -1]
        conv_out = self.context_conv(c_flat)
        conv_flat = conv_out.view(conv_out.size(0), -1)
        encoded_context = self.relu(self.context_linear(conv_flat))
        appended_x = torch.cat((encoded_x, encoded_context), dim=1)

        gat_input = appended_x.view(B, N, -1)
        if adj.dim() == 2: adj = adj.unsqueeze(0).repeat(B, 1, 1)
        elif adj.shape[0] != B: adj = torch.ones((B, N, N)).to(x.device)
            
        gat_output = self.gat(gat_input, adj).view(B*N, -1)
        H_x = torch.cat((appended_x, gat_output), dim=1)
        
        # make z match batch size if necessary
        if z is not None:
            if z.dim() > 2:
                z = z.view(-1, z.shape[-1])
            if z.shape[0] == 1 and (B*N) > 1:
                z = z.expand(B*N, -1).contiguous()

        H_yy = self.cvae.inference(z, H_x).view(B*N, -1)
        
        recon_y = self.linear_decoder(H_yy).view(B, N, -1, 2)
        last_pos = x[:, :, -1, :].unsqueeze(2)
        recon_y = acc_to_abs(recon_y, last_pos)

        # return list of tensors, each of shape (B, PredLen, 2)
        return [recon_y[:, i, :, :] for i in range(N)]
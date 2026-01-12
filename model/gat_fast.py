import torch
import torch.nn as nn
import torch.nn.functional as F

class VectorizedGATLayer(nn.Module):
    def __init__(self, in_features, out_features, dropout, alpha, concat=True):
        super(VectorizedGATLayer, self).__init__()
        self.dropout = dropout
        self.in_features = in_features
        self.out_features = out_features
        self.alpha = alpha
        self.concat = concat
        self.W = nn.Parameter(torch.empty(size=(in_features, out_features)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)
        self.a = nn.Parameter(torch.empty(size=(2*out_features, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)
        self.leakyrelu = nn.LeakyReLU(self.alpha)

    def forward(self, h, adj):
        # h: [Batch, Agents, Features]
        B, N, _ = h.size()
        Wh = torch.matmul(h, self.W) 
        Wh_rep_1 = Wh.unsqueeze(2).repeat(1, 1, N, 1)
        Wh_rep_2 = Wh.unsqueeze(1).repeat(1, N, 1, 1)
        a_input = torch.cat([Wh_rep_1, Wh_rep_2], dim=-1)
        e = self.leakyrelu(torch.matmul(a_input, self.a).squeeze(-1))
        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(adj > 0, e, zero_vec)
        attention = F.softmax(attention, dim=2)
        attention = F.dropout(attention, self.dropout, training=self.training)
        h_prime = torch.matmul(attention, Wh)
        return F.elu(h_prime) if self.concat else h_prime

class VectorizedGAT(nn.Module):
    def __init__(self, n_feat, n_hid, n_classes, dropout, alpha, n_heads):
        super(VectorizedGAT, self).__init__()
        self.dropout = dropout
        self.attentions = nn.ModuleList([
            VectorizedGATLayer(n_feat, n_hid, dropout=dropout, alpha=alpha, concat=True) 
            for _ in range(n_heads)
        ])
        self.out_att = VectorizedGATLayer(n_hid * n_heads, n_classes, dropout=dropout, alpha=alpha, concat=False)

    def forward(self, x, adj):
        x = F.dropout(x, self.dropout, training=self.training)
        x = torch.cat([att(x, adj) for att in self.attentions], dim=-1)
        x = F.dropout(x, self.dropout, training=self.training)
        return F.elu(self.out_att(x, adj))
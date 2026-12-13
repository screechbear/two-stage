import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from util.annotation import network
from abstract.BaseNet import BaseNet

@network("CO-GNN")
class COGNN(BaseNet):
    def __init__(self, args, hidden_dim=512, msg_passing_layers=2):
        """
        补充注意力机制的CO-GNN初始化
        :param N_t: 基站天线数
        :param R: RIS反射单元数
        :param K_plus_L: 合法用户数K + 监听者数L
        :param hidden_dim: MLP隐藏层维度（论文用512）
        :param msg_passing_layers: 消息传递层数（论文用1）
        """
        BaseNet.__init__(self, args)
        self.N_t = args.N_t
        self.R = args.R
        self.K_plus_L = args.K + args.L  # 修正：原代码错写为self.K，应是K+L
        self.msg_layers = msg_passing_layers
        self.hidden_dim = hidden_dim
        self.K = args.K
        self.L = args.L
        self.device = args.device
        self.zero = torch.complex(
            torch.zeros((args.batch_size, self.L, self.N_t)),
            torch.zeros((args.batch_size, self.L, self.N_t))
        ).to(self.device)

        # -------------------------- 1. 输入层MLP（论文Input Layer） --------------------------
        self.user_mlp_in = nn.Sequential(
            nn.Linear(2 * (args.N_t + args.R), hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.irs_mlp_in = nn.Sequential(
            nn.Linear(2 * (args.N_t + args.R), hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        # -------------------------- 新增：注意力机制层（论文核心） --------------------------
        # 1. 节点级注意力（Node-Level Attention）：对用户/IRS节点特征加权
        self.node_attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),  # 输出每个节点的注意力权重
            nn.Softmax(dim=1)  # 归一化权重（用户节点维度）
        )
        # 2. 语义级注意力（Semantic-Level Attention）：对特征语义维度加权
        self.semantic_attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim),  # 输出每个语义维度的权重
            nn.Softmax(dim=-1)  # 归一化权重（特征维度）
        )

        # -------------------------- 2. 消息传递层（论文Message Passing Layers） --------------------------
        self.user_msg_mlp = nn.ModuleList([
            nn.Sequential(
                nn.Linear(2 * hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            ) for _ in range(msg_passing_layers)
        ])
        self.irs_msg_mlp = nn.ModuleList([
            nn.Sequential(
                nn.Linear(2 * hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            ) for _ in range(msg_passing_layers)
        ])

        # -------------------------- 3. 输出层MLP（论文Output Layer） --------------------------
        self.beamforming_mlp = nn.Sequential(
            nn.Linear(hidden_dim, 2 * args.N_t),
            nn.Tanh()
        )
        self.ris_phase_mlp = nn.Sequential(
            nn.Linear(hidden_dim, 2 * args.R),
            nn.Tanh()
        )

    def complex2real(self, x):
        """复数转实虚部拼接的实数张量"""
        real = x.real
        imag = x.imag
        return torch.cat([real, imag], dim=-1)

    def real2complex(self, x):
        """实数张量转回复数张量"""
        d = x.shape[-1] // 2
        real = x[..., :d]
        imag = x[..., d:]
        return torch.complex(real, imag)

    # -------------------------- 修改：消息传递层融入节点级注意力 --------------------------
    def message_passing_user(self, user_feat, irs_feat):
        """
        用户节点消息传递：注意力加权聚合IRS+邻居用户特征（替代固定Mean-Pooling）
        :param user_feat: [batch_size, K+L, hidden_dim]
        :param irs_feat: [batch_size, hidden_dim]
        :return: 更新后的用户特征 [batch_size, K+L, hidden_dim]
        """
        batch_size = user_feat.shape[0]
        # IRS特征扩维 [batch_size, K+L, hidden_dim]
        irs_feat_expand = irs_feat.unsqueeze(1).repeat(1, self.K, 1)

        # 节点级注意力：计算每个用户节点的注意力权重 [batch_size, K+L, 1]
        user_attention_weights = self.node_attention(user_feat)
        # 注意力加权聚合：用户特征*权重 + IRS特征*权重（自适应替代固定均值）
        agg_feat = user_feat * user_attention_weights + irs_feat_expand * (1 - user_attention_weights)

        # 组合：拼接原特征+聚合特征
        combine_feat = torch.cat([user_feat, agg_feat], dim=-1)
        return combine_feat

    def message_passing_irs(self, user_feat, irs_feat):
        """
        IRS节点消息传递：注意力加权聚合所有用户特征（替代固定Max-Pooling）
        :param user_feat: [batch_size, K+L, hidden_dim]
        :param irs_feat: [batch_size, hidden_dim]
        :return: 更新后的IRS特征 [batch_size, hidden_dim]
        """
        # 节点级注意力：计算每个用户节点对IRS的权重 [batch_size, K+L, 1]
        user_irs_attention = self.node_attention(user_feat)
        # 注意力加权聚合所有用户特征 [batch_size, hidden_dim]
        agg_feat = torch.sum(user_feat * user_irs_attention, dim=1)

        # 组合：拼接原IRS特征+聚合特征
        combine_feat = torch.cat([irs_feat, agg_feat], dim=-1)
        return combine_feat

    def get_ris_diag(self, phase_feat):
        """生成RIS复数对角矩阵（保持不变）"""
        batch_size = phase_feat.shape[0]
        phase_complex = self.real2complex(phase_feat)
        phase_complex = phase_complex / torch.norm(phase_complex, dim=-1, keepdim=True)
        ris_diag = torch.diag_embed(phase_complex)
        return ris_diag

    def forward(self, data):
        H = data["H"]
        s_u = data["s_u"][:, :self.K, :]
        r_u = data["r_u"][:, :self.K, :]

        batch_size = H.shape[0]
        # 步骤1：信道特征融合+复数转实数（保持不变）
        user_chan = torch.cat([s_u, r_u], dim=-1)
        user_chan_real = self.complex2real(user_chan)
        irs_chan_real = torch.mean(user_chan_real, dim=1)

        # 步骤2：输入层MLP特征提取（保持不变）
        user_feat = self.user_mlp_in(user_chan_real)
        irs_feat = self.irs_mlp_in(irs_chan_real)

        # 步骤3：消息传递层+注意力特征更新
        for i in range(self.msg_layers):
            # 用户节点特征更新（含节点级注意力）
            user_combine = self.message_passing_user(user_feat, irs_feat)
            user_feat = self.user_msg_mlp[i](user_combine)
            # IRS节点特征更新（含节点级注意力）
            irs_combine = self.message_passing_irs(user_feat, irs_feat)
            irs_feat = self.irs_msg_mlp[i](irs_combine)

            # 新增：语义级注意力（对特征语义维度加权）
            user_feat = user_feat * self.semantic_attention(user_feat)  # [batch_size, K+L, hidden_dim]
            irs_feat = irs_feat * self.semantic_attention(irs_feat)  # [batch_size, hidden_dim]

        # 步骤4：输出层生成波束赋形+RIS相位（保持不变）
        beamform_real = self.beamforming_mlp(user_feat)
        beamform_complex = self.real2complex(beamform_real)
        ris_phase_real = self.ris_phase_mlp(irs_feat)
        ris_diag = self.get_ris_diag(ris_phase_real)

        # 步骤5：波束赋形+监听者0噪声拼接（保持不变）
        beamform_user = beamform_complex
        beamform_noise = torch.cat([beamform_user, self.zero], dim=1)

        return {
            "beamforming": beamform_noise,
            "phi": ris_diag,
        }
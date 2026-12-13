import torch
import torch.nn as nn
import torch.nn.functional as F
from util.annotation import *
from abstract.BaseNet import BaseNet

@network("BHGNN")
class BHGNN(BaseNet):
    """
    严格遵循论文的 Beamforming Heterogeneous Graph Neural Network (BHGNN)
    输出维度：
    ① 波束赋形向量 (含监听者零向量)：[batch, K+L, N_t] (复数)
    ② RIS 相位对角矩阵：[batch, R, R] (复数)
    """

    def __init__(self, args, T: int = 2, hidden_dim: int = 256):
        """
        初始化参数
        :param N_t: 基站天线数
        :param R: RIS单元数 (论文中 M 对应此处 R)
        :param K: 合法用户数 + 监听者数 (K+L)
        :param T: 消息传递迭代次数 (论文中 T=3)
        :param hidden_dim: 隐藏层维度
        """
        BaseNet.__init__(self, args)
        self.N_t = args.N_t
        self.R = args.R  # RIS单元数
        self.K = args.K
        self.K2 = args.K
        self.L = args.L
        self.zero = torch.zeros(args.batch_size, self.L, self.N_t * 2).to(args.device)
        self.T = T  # 消息传递轮数
        self.hidden_dim = hidden_dim
        self.complex_dim = 2  # 复数->实部+虚部

        # -------------------------- 论文核心模块：异构图消息传递组件 --------------------------
        # 1. 边特征嵌入 (论文公式16：e_{s,k} = [Re(H[s,k]), Im(H[s,k])])
        self.edge_embed = nn.Linear(self.complex_dim * self.N_t, hidden_dim)

        # 2. 顶点初始化嵌入
        self.user_vertex_init = nn.Linear(self.complex_dim * self.N_t, hidden_dim)  # 用户顶点特征初始化
        self.ris_vertex_init = nn.Linear(self.complex_dim * self.N_t, hidden_dim)  # RIS单元顶点特征初始化

        # 3. 消息传递函数 (论文公式19：phi^t 和 psi^t)
        self.phi = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim * 2 + hidden_dim, hidden_dim),  # b_s + u_k + e_{s,k}
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            ) for _ in range(T)
        ])
        self.psi = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim * 2 + hidden_dim, hidden_dim),  # u_k + b_s + e_{s,k}
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            ) for _ in range(T)
        ])

        # 4. 顶点更新函数 (论文公式17-18：U^t 和 B^t)
        self.user_update = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim + self.complex_dim * self.N_t + hidden_dim, hidden_dim),  # u_prev + w_prev + c_k
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            ) for _ in range(T)
        ])
        self.ris_update = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim + self.complex_dim + 1 + hidden_dim, hidden_dim),
                # b_prev + theta_prev + beta_prev + d_s
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            ) for _ in range(T)
        ])

        # 5. 输出映射函数 (论文公式20：W, C, D)
        self.beamforming_head = nn.Linear(hidden_dim, self.complex_dim * self.N_t)  # 波束赋形向量
        self.ris_theta_head = nn.Linear(hidden_dim, 2)  # RIS相位 (T/R区域各1维，论文公式27)
        self.ris_beta_head = nn.Linear(hidden_dim, 1)  # RIS幅度系数 (论文公式27)

    def complex_to_real(self, x: torch.Tensor) -> torch.Tensor:
        """复数转实数 (实部+虚部拼接)"""
        return torch.cat([x.real, x.imag], dim=-1)

    def real_to_complex(self, x: torch.Tensor) -> torch.Tensor:
        """实数转复数"""
        d = x.shape[-1] // 2
        return torch.complex(x[..., :d], x[..., d:])

    def forward(self, data):
        H = data["H"]
        s_u = data["s_u"][:, :self.K, :]
        r_u = data["r_u"][:, :self.K, :]
        with_normal = True
        batch_size = H.shape[0]

        # -------------------------- 步骤1：修复等效信道计算 (论文公式14) --------------------------
        # 等效信道定义：H_eq[k, s] = r_u[k, s] * H[s, :] (逐元素乘法后求和)
        # 维度逻辑：r_u [batch, K+L, R] × H [batch, R, N_t] → H_eq [batch, K+L, N_t]
        # 修复：使用matmul确保广播维度匹配，避免bmm的严格维度限制
        H_eq = torch.matmul(r_u.unsqueeze(-2), H.unsqueeze(-3)).squeeze(-2)  # [batch, K+L, N_t] (复数)
        H_eq_real = self.complex_to_real(H_eq)  # [batch, K+L, 2*N_t]

        # -------------------------- 步骤2：初始化顶点和边特征 --------------------------
        # 边特征 e_{s,k} (论文公式16)：[batch, R, K+L, hidden_dim]
        # 优化：避免双重for循环，用矩阵广播提升效率
        H_eq_real_expand = H_eq_real.unsqueeze(1).repeat(1, self.R, 1, 1)  # [batch, R, K+L, 2*N_t]
        edge_feat = self.edge_embed(H_eq_real_expand)  # [batch, R, K+L, hidden_dim]

        # 用户顶点特征初始化 u_k^(0)：[batch, K+L, hidden_dim]
        s_u_real = self.complex_to_real(s_u)  # [batch, K+L, 2*N_t]
        u = self.user_vertex_init(s_u_real)  # [batch, K+L, hidden_dim]

        # RIS单元顶点特征初始化 b_s^(0)：[batch, R, hidden_dim]
        H_real = self.complex_to_real(H)  # [batch, R, 2*N_t]
        b = self.ris_vertex_init(H_real)  # [batch, R, hidden_dim]

        # 初始化波束赋形向量、RIS相位和幅度
        w_prev = torch.zeros(batch_size, self.K, self.complex_dim * self.N_t, device=u.device)  # [batch, K+L, 2*N_t]
        theta_prev = torch.zeros(batch_size, self.R, 2, device=b.device)  # [batch, R, 2] (T/R区域)
        beta_prev = torch.ones(batch_size, self.R, 1, device=b.device) * 0.5  # [batch, R, 1] (初始均分能量)

        # -------------------------- 步骤3：异构图消息传递 (论文算法2 HGMP) --------------------------
        for t in range(self.T):
            # 3.1 用户顶点更新 (论文公式17、19a)
            # 聚合所有RIS单元到该用户的消息：c_k = sum(phi^t(b_s, u_k, e_{s,k}))
            # 广播维度：b [batch, R, hidden_dim] → [batch, R, 1, hidden_dim] → [batch, R, K+L, hidden_dim]
            b_expand = b.unsqueeze(2).repeat(1, 1, self.K, 1)
            # u [batch, K+L, hidden_dim] → [batch, 1, K+L, hidden_dim] → [batch, R, K+L, hidden_dim]
            u_expand = u.unsqueeze(1).repeat(1, self.R, 1, 1)
            # 拼接特征：b_s + u_k + e_{s,k} → [batch, R, K+L, 3*hidden_dim]
            phi_input = torch.cat([b_expand, u_expand, edge_feat], dim=-1)
            phi_out = self.phi[t](phi_input)  # [batch, R, K+L, hidden_dim]
            c = phi_out.sum(dim=1)  # [batch, K+L, hidden_dim] (sum pooling，修复维度聚合)

            # 更新用户顶点特征：u_k^(t) = U^t(u_k^(t-1), w_k^(t-1), c_k^(t))
            u_input = torch.cat([u, w_prev, c], dim=-1)  # [batch, K+L, hidden_dim + 2*N_t + hidden_dim]
            u = self.user_update[t](u_input)  # [batch, K+L, hidden_dim]

            # 生成当前迭代的波束赋形向量 (论文公式20a)
            w_prev = self.beamforming_head(u)  # [batch, K+L, 2*N_t]

            # 3.2 RIS顶点更新 (论文公式18、19b)
            # 聚合所有用户到该RIS单元的消息：d_s = sum(psi^t(u_k, b_s, e_{s,k}))
            psi_input = torch.cat([u_expand, b_expand, edge_feat], dim=-1)  # [batch, R, K+L, 3*hidden_dim]
            psi_out = self.psi[t](psi_input)  # [batch, R, K+L, hidden_dim]
            d = psi_out.sum(dim=2)  # [batch, R, hidden_dim] (sum pooling，修复维度聚合)

            # 更新RIS顶点特征：b_s^(t) = B^t(b_s^(t-1), theta_s^(t-1), beta_s^(t-1), d_s^(t))
            b_input = torch.cat([b, theta_prev, beta_prev, d], dim=-1)  # [batch, R, hidden_dim + 2 + 1 + hidden_dim]
            b = self.ris_update[t](b_input)  # [batch, R, hidden_dim]

            # 生成当前迭代的RIS相位和幅度 (论文公式20b、20c)
            theta_prev = self.ris_theta_head(b)  # [batch, R, 2]
            beta_prev = torch.sigmoid(self.ris_beta_head(b))  # [batch, R, 1] (0<=beta<=1)

        # -------------------------- 步骤4：生成最终输出 --------------------------
        # 4.1 波束赋形向量 (论文公式23-26)
        beamforming_real = self.beamforming_head(u)  # [batch, K, 2*N_t]
        beamforming_real = torch.cat((beamforming_real, self.zero), dim=1)
        beamforming = self.real_to_complex(beamforming_real)  # [batch, K, N_t] (复数)

        # 监听者零向量处理 (方案②：监听者输入保留，输出置零)
        # 假设前 K_legal 个为合法用户，后 L 个为监听者 (可根据实际场景调整 K_legal)

        # 4.2 RIS相位对角矩阵 (论文公式1、27)
        # 相位 theta 归一化到 [0, 2pi]，生成 e^(j*theta)
        theta_t = torch.sigmoid(theta_prev[..., 0]) * 2 * torch.pi  # T区域相位 [batch, R]
        theta_r = torch.sigmoid(theta_prev[..., 1]) * 2 * torch.pi  # R区域相位 [batch, R]
        # 论文中 STAR-RIS 同时支持T和R区域，输出合并后的相位对角矩阵
        ris_phase = torch.exp(1j * (theta_t + theta_r) / 2)  # [batch, R] (复数)

        # 构建 [batch, R, R] 对角矩阵 (修复维度广播逻辑)
        diag_mask = torch.eye(self.R, device=ris_phase.device).unsqueeze(0)  # [1, R, R]
        RIS_diag = ris_phase.unsqueeze(-1) * diag_mask  # [batch, R, R] (复数，仅对角线有值)

        return {
            "beamforming": beamforming,
            "phi": RIS_diag
        }
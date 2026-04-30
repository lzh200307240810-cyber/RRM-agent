# ==========================================
# 模块 3: 双轨神经网络 PPO-BiGRU-MHSA (依据论文 Table V)
# ==========================================
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from gymnasium import spaces


class RadarPolicyNet(BaseFeaturesExtractor):
    def __init__(self, observation_space: spaces.Dict, features_dim: int = 192):
        super(RadarPolicyNet, self).__init__(observation_space, features_dim)

        # ---------------------------------------------------------
        # 1. Scan History -> NatureCNN (针对 48x48 输入) [cite: 814, 815, 827]
        # ---------------------------------------------------------
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 2 * 2, 128), nn.ReLU()  # 修正：(48->11->4->2)，展平为 256
        )

        # ---------------------------------------------------------
        # 2. Track List -> MHSA + BiGRU [cite: 811-813, 857-859]
        # ---------------------------------------------------------
        # 2.1 投影层：将 7 维特征升维到 64 维，以满足 MHSA 的 embed_dim 需求
        self.track_embed = nn.Linear(7, 64)

        # 2.2 多头自注意力层
        self.mhsa = nn.MultiheadAttention(embed_dim=64, num_heads=4, batch_first=True)

        # 2.3 BiGRU 层 (接收 MHSA 出来的 64 维特征)
        # 论文指定 BiGRU 隐藏层为 32 (双向即输出 64) [cite: 827]
        self.bigru = nn.GRU(input_size=64, hidden_size=32, batch_first=True, bidirectional=True)

    def forward(self, observations):
        # --- 提取图像特征 ---
        cnn_out = self.cnn(observations["scan_history"])  # -> [Batch, 128]

        # --- 提取序列特征 ---
        track_seq = observations["track_list"]  # -> [Batch, Seq_len, 7]

        # 1. 升维投影
        x = self.track_embed(track_seq)  # -> [Batch, Seq_len, 64]

        # 2. 过 MHSA 提取航迹间的注意力关联
        attn_out, _ = self.mhsa(x, x, x)  # -> [Batch, Seq_len, 64]

        # 3. 过 BiGRU，并将序列转化为向量
        _, hidden = self.bigru(attn_out)
        # hidden 的 shape 为 [num_layers * num_directions, Batch, hidden_size] -> [2, Batch, 32]

        # 取 BiGRU 正向和反向的最后一步隐藏状态进行拼接，作为整个序列的表征向量
        # 这样就不需要手动做 torch.mean() 池化了，更符合 RNN 处理序列的标准范式
        track_out = torch.cat((hidden[-2], hidden[-1]), dim=1)  # -> [Batch, 64]

        # --- 拼接进入最后的 MLP ---
        # 总维度 128 (CNN) + 64 (Track) = 192 [cite: 816]
        return torch.cat((cnn_out, track_out), dim=1)

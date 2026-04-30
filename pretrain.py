import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from network import RadarPolicyNet  # 假设你把之前的网络结构保存在了 network.py 里
from gymnasium import spaces

# ==========================================
# 新增：自动检测 GPU
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🔥 当前使用的硬件加速设备: {device}")


# ==========================================
# 阶段 1: 自编码器 (Auto-encoder) 预训练
# 目标：让 BiGRU+MHSA 学会无监督地压缩和还原航迹序列
# ==========================================

class TrackAutoEncoder(nn.Module):
    def __init__(self, feature_extractor):
        super(TrackAutoEncoder, self).__init__()
        # 借用我们策略网络中的航迹处理部分作为 Encoder
        self.encoder_embed = feature_extractor.track_embed
        self.encoder_mhsa = feature_extractor.mhsa
        self.encoder_bigru = feature_extractor.bigru

        # 定义一个简单的 Decoder，试图从 64 维特征还原回 (Seq_len, 7) 的原始矩阵
        self.decoder = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 7)  # 还原回 7 个物理特征
        )

    def forward(self, track_seq):
        # --- Encoder 阶段 ---
        x = self.encoder_embed(track_seq)
        attn_out, _ = self.encoder_mhsa(x, x, x)
        gru_out, _ = self.encoder_bigru(attn_out)
        # 这里用整个序列的输出送给 Decoder 逐帧还原

        # --- Decoder 阶段 ---
        # 对序列中的每一个时间步进行还原
        reconstructed = self.decoder(gru_out)
        return reconstructed


def generate_ae_data(num_samples=50000, max_tracks=20):
    """生成完全随机的假航迹数据用于 AE 无监督训练"""
    print(f"生成 {num_samples} 条 AE 预训练数据...")
    # 论文中提到使用范围在 [-1, 1] 之间的随机数矩阵
    return torch.FloatTensor(np.random.uniform(-1, 1, size=(num_samples, max_tracks, 7)))


def train_autoencoder(feature_extractor, epochs=20, batch_size=64):
    print("\n--- 开始 Phase 1: 自编码器 (AE) 预训练 ---")
    # 修改：将 AE 模型部署到 GPU
    ae_model = TrackAutoEncoder(feature_extractor).to(device)
    optimizer = optim.Adam(ae_model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()  # 均方误差损失

    dataset = generate_ae_data()

    ae_model.train()
    for epoch in range(epochs):
        epoch_loss = 0
        permutation = torch.randperm(dataset.size()[0])
        for i in range(0, dataset.size()[0], batch_size):
            indices = permutation[i:i + batch_size]

            # 修改：将每一个 batch 的数据搬到 GPU
            batch_x = dataset[indices].to(device)

            optimizer.zero_grad()
            reconstructed = ae_model(batch_x)
            loss = criterion(reconstructed, batch_x)  # 目标是让自己等于自己
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        print(f"AE Epoch {epoch + 1}/{epochs} | Loss: {epoch_loss / (dataset.size()[0] / batch_size):.4f}")

    print("自编码器预训练完成。网络权重已更新。")
    return feature_extractor


# ==========================================
# 阶段 2: 行为克隆 (Behavior Cloning) 预训练
# 目标：让完整的网络(CNN+RNN)学会模仿一种基础的扫描策略 (如 Random Search)
# ==========================================

class BCClassifier(nn.Module):
    def __init__(self, feature_extractor, num_actions=100):
        super(BCClassifier, self).__init__()
        self.feature_extractor = feature_extractor
        # 添加一个临时的分类头，模拟 PPO 的 Actor 输出动作概率
        self.classification_head = nn.Sequential(
            nn.Linear(192, 128),  # 192 是 feature_extractor 的输出维度
            nn.ReLU(),
            nn.Linear(128, num_actions)
        )

    def forward(self, obs_dict):
        features = self.feature_extractor(obs_dict)
        action_logits = self.classification_head(features)
        return action_logits


def generate_bc_data(num_samples=5000, grid_size=48, max_tracks=20, num_actions=100):
    """模拟环境收集数据：这里我们假设目标策略是 Random Search"""
    print(f"\n生成 {num_samples} 条 BC 行为克隆数据...")
    obs_scan = torch.FloatTensor(np.random.rand(num_samples, 1, grid_size, grid_size))
    obs_track = torch.FloatTensor(np.random.randn(num_samples, max_tracks, 7))

    # 模拟“随机搜索策略” (Random Policy) 产生的动作标签
    actions = torch.LongTensor(np.random.randint(0, num_actions, size=(num_samples,)))

    return {"scan_history": obs_scan, "track_list": obs_track}, actions


def train_behavior_cloning(feature_extractor, epochs=30, batch_size=64):
    print("\n--- 开始 Phase 2: 行为克隆 (BC) 预训练 ---")

    # 修改：将 BC 模型部署到 GPU
    bc_model = BCClassifier(feature_extractor).to(device)
    optimizer = optim.Adam(bc_model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()  # 分类任务损失函数

    obs_dict, action_labels = generate_bc_data()
    num_samples = action_labels.size(0)

    bc_model.train()
    for epoch in range(epochs):
        epoch_loss = 0
        permutation = torch.randperm(num_samples)
        for i in range(0, num_samples, batch_size):
            indices = permutation[i:i + batch_size]

            # 修改：将字典里对应 batch 的 Tensor 分别搬到 GPU
            batch_obs = {
                "scan_history": obs_dict["scan_history"][indices].to(device),
                "track_list": obs_dict["track_list"][indices].to(device)
            }
            # 修改：标签也搬到 GPU
            batch_labels = action_labels[indices].to(device)

            optimizer.zero_grad()
            logits = bc_model(batch_obs)
            loss = criterion(logits, batch_labels)  # 预测的动作尽量逼近标签动作
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        print(f"BC Epoch {epoch + 1}/{epochs} | Loss: {epoch_loss / (num_samples / batch_size):.4f}")

    print("行为克隆预训练完成。特征提取网络已具备初始感知和决策能力。")
    return feature_extractor


# ==========================================
# 主流程：执行预训练并保存权重
# ==========================================
if __name__ == "__main__":
    # 1. 实例化我们自定义的空的特征提取器
    # 构建与 Gym 环境一致的 observation_space 虚拟字典
    obs_space = spaces.Dict({
        "scan_history": spaces.Box(low=0.0, high=1.0, shape=(1, 48, 48), dtype=np.float32),
        "track_list": spaces.Box(low=-np.inf, high=np.inf, shape=(20, 7), dtype=np.float32)
    })

    base_feature_extractor = RadarPolicyNet(obs_space, features_dim=192)

    # 2. 执行 Phase 1: AE 预训练 (训练 BiGRU+MHSA)
    base_feature_extractor = train_autoencoder(base_feature_extractor)

    # 3. 执行 Phase 2: BC 预训练 (训练 CNN + 整体融合)
    base_feature_extractor = train_behavior_cloning(base_feature_extractor)

    # 修改：保存之前把模型强制拉回 CPU，这样你在 main.py 加载时不容易报设备冲突错误
    base_feature_extractor.to("cpu")

    # 4. 剥离并保存最核心的预训练特征提取网络权重
    save_path = "pretrained_radar_features.pth"
    torch.save(base_feature_extractor.state_dict(), save_path)
    print(f"\n✅ 成功！所有预训练权重已保存至: {save_path}")
    print("下一步：在你的 main.py 中加载此权重启动 PPO 训练。")
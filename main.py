import os

import numpy as np
import torch
from matplotlib import pyplot as plt

from stonesoup.models.transition.linear import CombinedLinearGaussianTransitionModel
from datetime import datetime, timedelta
from gymnasium import spaces
import gymnasium as gym
from network import RadarPolicyNet
from stable_baselines3 import PPO
from stonesoup.models.transition.linear import ConstantVelocity
from stonesoup.predictor.kalman import KalmanPredictor
from stonesoup.updater.kalman import UnscentedKalmanUpdater
from stonesoup.hypothesiser.distance import DistanceHypothesiser
from stonesoup.measures import Mahalanobis
from stonesoup.dataassociator.neighbour import NearestNeighbour
from stonesoup.deleter.error import CovarianceBasedDeleter
from stonesoup.initiator.simple import SimpleMeasurementInitiator
from stonesoup.models.measurement.linear import LinearGaussian
from stonesoup.sensor.radar.radar import RadarRotatingElevationBearingRange
from stonesoup.simulator.simple import MultiTargetGroundTruthSimulator
from stonesoup.types.array import StateVector
from stonesoup.types.state import GaussianState



class StoneSoupMTTEngine:
    def __init__(self):
        # ==========================================
        # 1. 时间与环境配置
        # ==========================================
        self.time = datetime.now()
        self.time_step = timedelta(seconds=0.05)  # 论文中设定的 50ms 仿真步长

        # 维护的系统航迹集合
        self.tracks = set()

        # ==========================================
        # 2. 追踪器核心组件配置 [cite: 688, 689]
        # ==========================================
        # 转移模型：组合 3 个 1D 的恒定速度模型，构成 3D 模型 (6 个状态: x, vx, y, vy, z, vz)
        self.transition_model = CombinedLinearGaussianTransitionModel(
            [ConstantVelocity(noise_diff_coeff=0.1),
             ConstantVelocity(noise_diff_coeff=0.1),
             ConstantVelocity(noise_diff_coeff=0.1)]
        )

        # 测量模型：假设雷达能直接测得 x, y, z 位置 (简化版)
        self.measurement_model = LinearGaussian(
            ndim_state=6, mapping=(0, 2, 4), noise_covar=np.diag([10, 10, 10])
        )

        # 预测器与更新器
        self.predictor = KalmanPredictor(self.transition_model)
        self.updater = UnscentedKalmanUpdater(measurement_model=self.measurement_model)

        # 数据关联：马氏距离 + 最近邻
        self.hypothesiser = DistanceHypothesiser(
            self.predictor, self.updater, measure=Mahalanobis(), missed_distance=3
        )
        self.data_associator = NearestNeighbour(self.hypothesiser)

        # 航迹删除器：当协方差矩阵的迹大于 5000 时删除该航迹
        self.deleter = CovarianceBasedDeleter(covar_trace_thresh=5000)

        # 航迹初始化器：基于未关联的测量数据直接生成新航迹
        self.initiator = SimpleMeasurementInitiator(
            prior_state=GaussianState(np.zeros((6, 1)), np.diag([100, 10, 100, 10, 100, 10])),
            measurement_model=self.measurement_model
        )

        # ==========================================
        # 3. 仿真器与雷达传感器配置
        # ==========================================
        # 为保持代码简洁，我们在 step 中用一个函数模拟生成当前 FOV 内的 Ground Truth
        self.fov_angle = 15.0  # 瞬时视场 9 度
        initial_target_state = GaussianState(
            StateVector([0, 10, 5000, -50, 1000, 0]),
            # 方差保持不变
            np.diag([500, 10, 500, 10, 100, 10]) ** 2,
            timestamp=self.time
        )
        self.ground_truth_simulator = MultiTargetGroundTruthSimulator(
            transition_model=self.transition_model,
            initial_state=initial_target_state,
            birth_rate=0.05,  # 每步新目标出生概率
            death_probability=0.01,  # 每步目标消亡概率
            number_steps=10000  # 仿真总步数
        )
        # 初始化真值生成器迭代器
        self.truth_gen = self.ground_truth_simulator.groundtruth_paths_gen()
        # 2. 初始化 3D 旋转相控阵雷达模型
        self.sensor = RadarRotatingElevationBearingRange(
            ndim_state=6,
            position_mapping=(0, 2, 4),  # 映射状态向量中的 x, y, z
            noise_covar=np.diag([np.radians(0.5) ** 2, np.radians(0.5) ** 2, 50 ** 2]),  # 俯仰角、方位角、距离的测量噪声
            position=StateVector([0, 0, 0]),  # 雷达部署在坐标原点
            fov_angle=np.radians(15.0),
            vertical_extent=np.radians(15.0),
            dwell_centre=StateVector([0.0, 0.0]),  # 初始波束指向
            tilt_centre=StateVector([0.0]),
            rpm=60,
            max_range=100000  # 最大探测距离
        )

    def _mock_radar_scan(self, azimuth, elevation, current_time):
        """
        真实复现：调用 Stone Soup 的传感器物理引擎进行视场扫描。
        """
        # 1. 推进物理世界，获取当前时刻天空中所有目标的真实位置 (Ground Truths)
        ground_truths = set()
        # 推进生成器到当前时间步
        time_step_truths = next(self.truth_gen)
        # 取出当前时刻依然存活的目标
        for path in time_step_truths[1]:
            ground_truths.add(path[-1])

            # 2. 更新雷达的波束指向 (Dwell Centre)
        # Agent 传进来的动作 (方位角和俯仰角) 直接控制雷达伺服系统
        self.sensor.dwell_centre = StateVector([azimuth, elevation])

        # 3. 发射波束并接收回波 (核心物理运算)
        # sensor.measure 会自动计算 ground_truths 中哪些目标落在了 9 度 FOV 内，
        # 并自动叠加设定的高斯测量噪声，返回真正的 Detections。
        # 如果 FOV 内没有目标，detections 将是一个空集合。
        detections = self.sensor.measure(ground_truths, noise=True)

        return detections

    # ==========================================
    # 核心推进逻辑：完整的追踪闭环
    # ==========================================
    def step(self, azimuth, elevation):
        """
        执行一个仿真步长，包含物理环境更新和雷达数据处理 [cite: 710-716]
        """
        # 1. 推进系统时间
        self.time += self.time_step
        gt_positions = []
        time_step_truths = next(self.truth_gen)
        for path in time_step_truths[1]:
            # 提取 x, y 坐标
            pos = [path[-1].state_vector[0, 0], path[-1].state_vector[2, 0]]
            gt_positions.append(pos)
        # 2. 传感器观测 (Sensor Dwell)
        # 将雷达波束指向 Agent 决定的方位角和俯仰角 [cite: 775, 776]
        # 并获取该波束内的雷达回波 (Detections)
        detections = self._mock_radar_scan(azimuth, elevation, self.time)

        # ------------------------------------------
        # 追踪环 (Tracking Loop)
        # ------------------------------------------
        # 3. 预测 (Predict)：预测所有现有航迹在当前时间的位置
        for track in self.tracks:
            track.state = self.predictor.predict(track.state, timestamp=self.time)

        # 4. 数据关联 (Associate)：将预测的航迹与雷达刚刚观测到的点进行匹配
        associations = self.data_associator.associate(self.tracks, detections, self.time)

        # 5. 更新 (Update)：根据关联结果，利用卡尔曼滤波修正航迹状态
        unassociated_detections = set(detections)
        for track, hypothesis in associations.items():
            if hypothesis.measurement:
                # 匹配成功，使用测量数据更新航迹
                track.state = self.updater.update(hypothesis)
                # 从未关联集合中移除该测量点
                unassociated_detections.remove(hypothesis.measurement)
            else:
                # 匹配失败 (Missed Detection)，该航迹在当前步长仅作预测，不更新
                pass

                # 6. 初始化 (Initiate)：用未能匹配到现有航迹的孤立观测点，建立新的航迹
        new_tracks = self.initiator.initiate(unassociated_detections, self.time)
        self.tracks.update(new_tracks)

        # 7. 删除 (Delete)：清理掉长时间未更新、不确定性(协方差)过大的老旧航迹
        obsolete_tracks = self.deleter.delete_tracks(self.tracks)
        self.tracks -= obsolete_tracks

        # ------------------------------------------
        # 状态提取 (State Extraction)
        # ------------------------------------------
        # 将当前的 Track 列表转换为强化学习 Agent 需要的状态矩阵和协方差
        num_tracks = len(self.tracks)

        # 提取各个目标的协方差范数用于计算 Reward (公式 6) [cite: 794]
        cov_norms = []
        for track in self.tracks:
            # 取当前航迹状态的协方差矩阵计算 Frobenius 范数
            cov_norms.append(np.linalg.norm(track.covar, 'fro'))

        return num_tracks, cov_norms,gt_positions

# ==========================================
# 模块 2: Gymnasium 环境封装 (依据论文 Section III)
# ==========================================
class RadarSearchTrackEnv(gym.Env):
    """
    基于 Gymnasium 封装的雷达多目标搜索与跟踪环境。
    完全对应论文 "Section III. DEMONSTRATIVE SENSOR MANAGEMENT PROBLEM"
    """

    def __init__(self):
        super(RadarSearchTrackEnv, self).__init__()

        # 初始化底层的 Stone Soup 追踪与仿真引擎
        self.mt_engine = StoneSoupMTTEngine()

        # ==========================================
        # 1. 动作空间 (Action Space) [cite: 769-778]
        # ==========================================
        # 论文设定离散动作空间，计算公式为 Na = [FOV / (0.707 * IFOV)][cite: 774].
        # 假设大视场 FOV=120度(±60度)，IFOV=9度，约等于 10x10=100 个网格点
        self.N_a = 10
        self.action_space = spaces.Discrete(self.N_a * self.N_a)

        # ==========================================
        # 2. 观察空间 (Observation Space) [cite: 779-790]
        # ==========================================
        self.max_tracks = 20  # 论文中设定的最大处理航迹数 N_track [cite: 781]
        self.grid_size = 48  # 扫描历史特征图的尺寸 48x48 [cite: 789]

        self.observation_space = spaces.Dict({
            # s_SH: 扫描历史图，单通道 48x48 [cite: 789]
            "scan_history": spaces.Box(low=0.0, high=1.0, shape=(1, self.grid_size, self.grid_size), dtype=np.float32),
            # s_TL: 航迹列表 [N_track, 7]，不足则补零
            # 7维特征: x, vx, y, vy, z, vz, Frobenius_norm [cite: 786]
            "track_list": spaces.Box(low=-np.inf, high=np.inf, shape=(self.max_tracks, 7), dtype=np.float32)
        })

        # 记录环境内部状态
        self.scan_history = np.zeros((1, self.grid_size, self.grid_size), dtype=np.float32)
        self.prev_cov_norm_sum = 0.0  # 用于计算奖励 (协方差缩减量) [cite: 794]
        self.current_step = 0
        self.max_steps = 1000  # 每个 Episode 的最大步数
        self.episode_history = {
            "gt_positions": [],  # 真实目标轨迹
            "beam_actions": []  # 雷达扫描落点 (方位, 俯仰)
        }

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # 重置环境状态
        self.mt_engine = StoneSoupMTTEngine()
        self.scan_history = np.zeros((1, self.grid_size, self.grid_size), dtype=np.float32)
        self.prev_cov_norm_sum = 0.0
        self.current_step = 0
        self.episode_history = {"gt_positions": [], "beam_actions": []}
        # 返回初始全零观测
        obs = {
            "scan_history": self.scan_history,
            "track_list": np.zeros((self.max_tracks, 7), dtype=np.float32)
        }
        return obs, {}

    def step(self, action):
        self.current_step += 1

        # ==========================================
        # 第一步：离散动作映射到连续物理角度 (公式 2)
        # ==========================================
        # 解析 1D action 到 2D 坐标 (a_x, a_y)
        a_x = action % self.N_a
        a_y = action // self.N_a

        # 映射到 [-pi/3, pi/3] (即 -60度 到 +60度)
        azimuth = (np.pi / 3) * ((2 * a_x) / (self.N_a - 1) - 1)
        elevation = (np.pi / 3) * ((2 * a_y) / (self.N_a - 1) - 1)

        # ==========================================
        # 第二步：更新光栅化扫描历史图像 (Scan History) [cite: 789]
        # ==========================================
        # 1. 模拟旧扫描记录的时间衰减扩散 (Diffusion)
        self.scan_history *= 0.90

        # 2. 将当前动作照射的区域点亮
        # 将 [0, N_a-1] 映射到 [0, 47] 的图像像素坐标
        px = int(a_x * (self.grid_size / self.N_a))
        py = int(a_y * (self.grid_size / self.N_a))
        # 假设波束在图像上覆盖 5x5 的像素斑点
        patch_size = 5
        x_start, x_end = max(0, px - patch_size // 2), min(self.grid_size, px + patch_size // 2 + 1)
        y_start, y_end = max(0, py - patch_size // 2), min(self.grid_size, py + patch_size // 2 + 1)
        self.scan_history[0, y_start:y_end, x_start:x_end] = 1.0  # 1.0 表示刚刚被扫描过

        # 获取该区域在扫描前的历史值 (用于计算搜索奖励)
        ssv_cost = np.mean(self.scan_history[0, y_start:y_end, x_start:x_end])

        # ==========================================
        # 第三步：推进底层雷达与追踪器 [cite: 710-716]
        # ==========================================
        # 调用我们之前写好的 Stone Soup 物理引擎
        num_tracks, _, gt_positions = self.mt_engine.step(azimuth, elevation)
        if gt_positions:
            self.episode_history["gt_positions"].extend(gt_positions)
        self.episode_history["beam_actions"].append((np.degrees(azimuth), np.degrees(elevation)))
        # ==========================================
        # 第四步：构建观测空间 (s_TL 零填充)
        # ==========================================
        track_list_obs = np.zeros((self.max_tracks, 7), dtype=np.float32)
        current_cov_norm_sum = 0.0

        # 遍历引擎中维护的航迹
        for i, track in enumerate(self.mt_engine.tracks):
            if i >= self.max_tracks:
                break  # 防止超出预设的最大航迹数

            # 提取 6 维状态: x, vx, y, vy, z, vz [cite: 786]
            state_vector = track.state.state_vector.flatten()

            # 计算该航迹的协方差 Frobenius 范数 (用于表示不确定度) [cite: 786]
            cov_norm = np.linalg.norm(track.covar, 'fro')

            # 填入状态矩阵 (公式 3) [cite: 786]
            track_list_obs[i, :6] = state_vector
            track_list_obs[i, 6] = cov_norm

            # 累加当前时间步的系统总不确定度
            current_cov_norm_sum += cov_norm

        # ==========================================
        # 第五步：计算奖励函数 (公式 6)
        # ==========================================
        # 奖励项 1：跟踪奖励 (协方差缩减量)
        # 如果波束打在目标上，协方差下降，缩减量为正；如果目标掉失，协方差膨胀，缩减量为负 。
        reward_tracking = 0.0

        # 奖励项 1：跟踪分 (状态保持奖励)
        for track in self.mt_engine.tracks:
            cov_norm = np.linalg.norm(track.covar, 'fro')
            # 设计逻辑：只要有航迹，基础给 +50 分。
            # max(0, ...) 确保如果跟丢了导致协方差极大，最多不得分，不会倒扣分。
            track_score = max(0.0, 50.0 - cov_norm * 0.005)
            reward_tracking += track_score

        # 奖励项 2：搜索奖励 (负的 SSV 代价，依然保留)
        reward_search = -ssv_cost

        # 总奖励
        total_reward = float(reward_tracking + reward_search)

        # 更新记录
        self.prev_cov_norm_sum = current_cov_norm_sum

        # ==========================================
        # 第六步：环境终止条件
        # ==========================================
        truncated = False
        terminated = False
        if self.current_step >= self.max_steps:
            truncated = True  # 达到最大步数，截断回合

        # 组合最终的观测字典
        obs = {
            "scan_history": np.copy(self.scan_history),
            "track_list": track_list_obs
        }

        # Gymnasium 标准返回格式
        return obs, total_reward, terminated, truncated, {}

    def plot_episode_summary(self):
        """画出这一局游戏里的目标真实轨迹，以及雷达看过的区域分布"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle(f"Episode Summary (Steps: {self.current_step})", fontsize=16)

        # 左图：真实战场轨迹 (物理 X-Y 空间)
        gts = np.array(self.episode_history["gt_positions"])
        if len(gts) > 0:
            ax1.scatter(gts[:, 0], gts[:, 1], c='green', s=5, alpha=0.5, label='Target Trajectories')
        ax1.scatter(0, 0, c='red', marker='^', s=100, label='Radar Location')
        ax1.set_title("Physical Battlefield (Top-down View)")
        ax1.set_xlabel("X Position (m)")
        ax1.set_ylabel("Y Position (m)")
        ax1.grid(True, linestyle='--', alpha=0.7)
        ax1.legend()

        # 右图：Agent 的注意力热力图 (视角空间)
        beams = np.array(self.episode_history["beam_actions"])
        if len(beams) > 0:
            # 使用 hexbin 画出高密度扫描区域
            hb = ax2.hexbin(beams[:, 0], beams[:, 1], gridsize=15, cmap='magma', mincnt=1)
            fig.colorbar(hb, ax=ax2, label='Dwell Count')
        ax2.set_xlim(-60, 60)
        ax2.set_ylim(-60, 60)
        ax2.set_title("Agent Beam Attention Distribution")
        ax2.set_xlabel("Azimuth Angle (deg)")
        ax2.set_ylabel("Elevation Angle (deg)")
        ax2.grid(True, linestyle=':', alpha=0.5)

        plt.tight_layout()
        plt.show()



# ==========================================
# 主程序：启动训练
# ==========================================
if __name__ == "__main__":
    # 实例化环境
    env = RadarSearchTrackEnv()

    # 配置 PPO 和自定义网络 [cite: 827]
    policy_kwargs = dict(
        features_extractor_class=RadarPolicyNet,
        features_extractor_kwargs=dict(features_dim=192),
        net_arch=[dict(pi=[128, 128], vf=[128, 128])]  # Core MLP [cite: 827]
    )

    model = PPO("MultiInputPolicy", env, policy_kwargs=policy_kwargs, verbose=1)
    pretrained_path = "pretrained_radar_features.pth"
    if os.path.exists(pretrained_path):
        print(f"--- 发现预训练权重文件: {pretrained_path} ---")

        # 自动识别设备 (GPU/CPU)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 加载权重字典
        # 使用 map_location 确保在没有 GPU 的机器上也能加载 GPU 训练的模型
        state_dict = torch.load(pretrained_path, map_location=device)

        # 将权重注入到 PPO 内部的特征提取器中
        # model.policy.features_extractor 对应的就是我们的 RadarPolicyNet 实例
        try:
            model.policy.features_extractor.load_state_dict(state_dict, strict=True)
            print("✅ 预训练权重注入成功！Agent 现在具备了基础感知能力。")
        except RuntimeError as e:
            print(f"❌ 权重维度不匹配: {e}")
            print("请检查 network.py 中的架构是否与预训练时的架构完全一致。")
    else:
        print("⚠️ 警告: 未找到预训练权重文件，Agent 将从随机状态开始训练。")
    print("开始训练 Agent...")
    model.learn(total_timesteps=100000)
    model.save("ppo_radar_agent")
    print("训练结束！")

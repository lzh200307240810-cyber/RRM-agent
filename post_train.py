from stable_baselines3 import PPO
from main import RadarSearchTrackEnv

if __name__ == "__main__":
    # 1. 重新实例化你的物理环境
    env = RadarSearchTrackEnv()

    # 2. 加载你之前跑完 10 万步保存的模型
    # 注意：一定要把 env 传进去，让模型和新环境绑定
    print("📥 正在唤醒 10 万步的 Agent...")
    model = PPO.load("ppo_radar_agent", env=env)

    # 3. 继续开启训练！
    # ⭐ 核心参数：reset_num_timesteps=False
    print("🚀 开始进阶修炼 (再跑 20 万步)...")
    model.learn(
        total_timesteps=1000000,
        reset_num_timesteps=False  # 这个参数极其重要！
    )

    # 4. 训练完后，存成一个新名字，保留历史版本
    model.save("ppo_radar_agent_300k")
    print("🎉 30 万步进阶版本已保存！")
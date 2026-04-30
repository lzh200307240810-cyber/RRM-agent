import torch
from stable_baselines3 import PPO
from main import RadarSearchTrackEnv

# 1. 实例化环境
env = RadarSearchTrackEnv()

# 2. 加载你训练好的模型 (假设你训练完保存了 PPO 模型，或者直接用你的主干网络跑)
# 注意：你需要先在 main.py 训练完后执行 model.save("ppo_radar_agent")
print("加载训练好的 Agent...")
model = PPO.load("ppo_radar_agent", env=env)

# 3. 开始一局完整的测试评估
obs, info = env.reset()
done = False
total_reward = 0

print("正在运行仿真测试 (1000 步)...")
while not done:
    # 让 Agent 预测动作
    action, _states = model.predict(obs, deterministic=True)

    # 环境执行动作
    obs, reward, terminated, truncated, info = env.step(action)
    total_reward += reward
    done = terminated or truncated

print(f"测试结束！本回合总奖励: {total_reward:.2f}")

# 4. 调用画图方法，展示复盘结果
env.plot_episode_summary()
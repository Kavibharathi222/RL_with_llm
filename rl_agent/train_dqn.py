from stable_baselines3 import DQN

def train_dqn(env, timesteps=50):
    model = DQN("MlpPolicy", env, verbose=0)
    model.learn(total_timesteps=timesteps)
    return model

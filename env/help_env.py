import gym
import numpy as np
from gym import spaces
from sklearn.preprocessing import LabelEncoder

from model.bilstm_model import build_bilstm
from model.train_bilstm import train_model
from model.evaluate_bilstm import evaluate_model
from env.reward_function import calculate_reward


class HyperparamEnv(gym.Env):
    def __init__(self, data, vocab_size):
        super().__init__()

        X_train, X_val, y_train_raw, y_val_raw = data
        self.vocab_size = vocab_size

        # 🔐 ENCODE LABELS (THIS FIXES YOUR ERROR)
        encoder = LabelEncoder()
        encoder.fit(np.concatenate([y_train_raw, y_val_raw]))

        self.X_train = X_train
        self.X_val = X_val
        self.y_train = encoder.transform(y_train_raw).astype("float32")
        self.y_val = encoder.transform(y_val_raw).astype("float32")

        # RL action space
        self.action_space = spaces.Discrete(3)

        # Observation = last validation accuracy
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(1,), dtype=np.float32
        )

    def step(self, action):
        units_options = [32, 64, 128]

        params = {
            "embed_dim": 128,
            "units": units_options[action],
            "dropout": 0.3,
            "epochs": 2,
            "batch_size": 32
        }

        model = build_bilstm(self.vocab_size, params)

        train_model(model, self.X_train, self.y_train, params)
        acc = evaluate_model(model, self.X_val, self.y_val)

        reward = calculate_reward(acc)

        obs = np.array([acc], dtype=np.float32)

        # Gym-compatible return
        return obs, reward, True, {}

    def reset(self):
        return np.array([0.0], dtype=np.float32)

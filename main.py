from utils.data_loader import load_data
from env.help_env import HyperparamEnv
from rl_agent.train_dqn import train_dqn
from llm.llm_interface import call_llm

# Load data
X_train, X_val, y_train, y_val, word_index = load_data("data/cleaned_dataset.csv")

# Initialize RL environment
env = HyperparamEnv(
    data=(X_train, X_val, y_train, y_val),
    vocab_size=len(word_index)
)

# Train DQN agent
dqn_model = train_dqn(env, timesteps=50)

# Gemini API for LLM suggestions
training_summary = "Last episode reward=85%, units=[32,64,128], dropout=0.3"
gemini_suggestions = call_llm(training_summary)
print("Gemini Suggested Hyperparameters:", gemini_suggestions)

import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)

import gymnasium as gym
import numpy as np
import random
import time
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import collections
import matplotlib.pyplot as plt
from heapq import heappush, heappop

# Hyperparameters
GAMMA = 0.99
LEARNING_RATE = 0.0001  # Reduced for finer updates
BUFFER_SIZE = 100000
BATCH_SIZE = 64  # Increased for more diverse samples
EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY_STEPS = 100000  # Already set for longer exploration
TARGET_UPDATE_FREQ = 500  # Reduced for faster target updates
NUM_EPISODES = 5000  # Already extended
MAX_STEPS = 500
WARMUP_STEPS = 5000
SOLVED_THRESHOLD = 200  # Targeting raw reward
N_STEPS = 5  # Increased for longer-term planning
PER_ALPHA = 0.6
PER_BETA_START = 0.4
PER_BETA_END = 1.0

class PrioritizedReplayBuffer:
    """Prioritized Experience Replay buffer with n-step returns."""
    def __init__(self, capacity, alpha=PER_ALPHA, n_steps=N_STEPS):
        self.buffer = collections.deque(maxlen=capacity)
        self.priorities = collections.deque(maxlen=capacity)
        self.n_step_buffer = collections.deque(maxlen=n_steps)
        self.capacity = capacity
        self.alpha = alpha
        self.n_steps = n_steps
        self.max_priority = 1.0

    def push(self, state, action, reward, next_state, done):
        self.n_step_buffer.append((state, action, reward, next_state, done))
        if len(self.n_step_buffer) == self.n_steps or done:
            state, action, n_reward, next_state, done = self._compute_n_step()
            self.buffer.append((state, action, n_reward, next_state, done))
            self.priorities.append(self.max_priority)
    
    def _compute_n_step(self):
        state, action = self.n_step_buffer[0][0], self.n_step_buffer[0][1]
        next_state, done = self.n_step_buffer[-1][3], self.n_step_buffer[-1][4]
        n_reward = 0.0
        for i, (_, _, r, _, _) in enumerate(self.n_step_buffer):
            n_reward += (GAMMA ** i) * r
        return state, action, n_reward, next_state, done

    def sample(self, batch_size, beta=PER_BETA_START):
        probs = np.array(self.priorities, dtype=np.float64) ** self.alpha
        probs /= probs.sum()
        indices = np.random.choice(len(self.buffer), batch_size, p=probs)
        samples = [self.buffer[idx] for idx in indices]
        weights = (len(self.buffer) * probs[indices]) ** (-beta)
        weights /= weights.max()
        states, actions, rewards, next_states, dones = zip(*samples)
        return (tf.convert_to_tensor(states, dtype=tf.float32),
                tf.convert_to_tensor(actions, dtype=tf.int32),
                tf.convert_to_tensor(rewards, dtype=tf.float32),
                tf.convert_to_tensor(next_states, dtype=tf.float32),
                tf.convert_to_tensor(dones, dtype=tf.float32),
                tf.convert_to_tensor(weights, dtype=tf.float32),
                indices)

    def update_priorities(self, indices, td_errors):
        for idx, error in zip(indices, td_errors):
            self.priorities[idx] = min(abs(error) + 1e-5, self.max_priority)
            self.max_priority = max(self.max_priority, self.priorities[idx])

    def __len__(self):
        return len(self.buffer)

def build_dueling_model(obs_size, n_actions, hidden_units=128):
    """Dueling network architecture without raw TensorFlow ops on KerasTensors."""
    inputs = layers.Input(shape=(obs_size,))
    x = layers.Dense(hidden_units, activation='relu')(inputs)
    x = layers.Dense(hidden_units, activation='relu')(x)
    
    # Value stream
    value = layers.Dense(1)(x)
    
    # Advantage stream
    advantage = layers.Dense(n_actions)(x)
    adv_mean = layers.Lambda(
        lambda a: tf.reduce_mean(a, axis=1, keepdims=True),
        output_shape=(1,)
    )(advantage)
    advantage = layers.Subtract()([advantage, adv_mean])
    
    # Combine streams
    q_values = layers.Add()([value, advantage])
    
    model = keras.Model(inputs=inputs, outputs=q_values)
    optimizer = keras.optimizers.Adam(learning_rate=LEARNING_RATE, clipnorm=1.0)
    model.compile(optimizer=optimizer, loss='mse')
    return model

class RainbowAgent:
    def __init__(self, env):
        self.env = env
        self.memory = PrioritizedReplayBuffer(BUFFER_SIZE)
        self.epsilon = EPSILON_START
        obs_size = env.observation_space.shape[0]
        n_actions = env.action_space.n
        self.q_network = build_dueling_model(obs_size, n_actions)
        self.target_network = build_dueling_model(obs_size, n_actions)
        self.target_network.set_weights(self.q_network.get_weights())
        self.total_steps = 0
        self.beta = PER_BETA_START

    def select_action(self, state, training=True):
        if training and random.random() < self.epsilon:
            return self.env.action_space.sample()
        state = tf.expand_dims(tf.convert_to_tensor(state, dtype=tf.float32), 0)
        q_values = self.q_network(state, training=False)
        return int(tf.argmax(q_values[0]))

    @tf.function
    def update_step(self, states, actions, rewards, next_states, dones, weights):
        next_q_values = self.q_network(next_states, training=False)
        next_actions = tf.argmax(next_q_values, axis=1, output_type=tf.int32)
        target_q_values = self.target_network(next_states, training=False)
        max_next_q = tf.gather(target_q_values, next_actions, batch_dims=1)
        targets = rewards + (GAMMA ** N_STEPS) * max_next_q * (1 - dones)
        
        with tf.GradientTape() as tape:
            q_values = self.q_network(states, training=True)
            action_masks = tf.one_hot(actions, self.env.action_space.n)
            q_values_selected = tf.reduce_sum(q_values * action_masks, axis=1)
            td_errors = targets - q_values_selected
            loss = tf.reduce_mean(weights * tf.keras.losses.MSE(targets, q_values_selected))
        
        grads = tape.gradient(loss, self.q_network.trainable_variables)
        self.q_network.optimizer.apply_gradients(zip(grads, self.q_network.trainable_variables))
        return loss, td_errors

    def update(self):
        if len(self.memory) < BATCH_SIZE:
            return 0.0, None
        states, actions, rewards, next_states, dones, weights, indices = self.memory.sample(BATCH_SIZE, self.beta)
        loss, td_errors = self.update_step(states, actions, rewards, next_states, dones, weights)
        self.memory.update_priorities(indices, td_errors.numpy())
        return loss.numpy()

    def warmup(self, steps=WARMUP_STEPS):
        state = self.env.reset()[0]
        for _ in range(steps):
            action = self.env.action_space.sample()
            next_state, reward, done, _, _ = self.env.step(action)
            # Use raw reward for warmup
            self.memory.push(state, action, reward, next_state, done)
            state = next_state if not done else self.env.reset()[0]
            self.total_steps += 1
            self.epsilon = max(EPSILON_END, EPSILON_START * (EPSILON_END / EPSILON_START) ** (self.total_steps / EPSILON_DECAY_STEPS))
            self.beta = PER_BETA_START + (PER_BETA_END - PER_BETA_START) * min(1.0, self.total_steps / EPSILON_DECAY_STEPS)

    def train(self, episodes):
        rewards_list = []  # Shaped rewards (if any)
        raw_rewards_list = []  # Raw rewards
        losses_list = []
        print("Starting warmup phase...")
        self.warmup()
        print(f"Warmup complete. Buffer size: {len(self.memory)}")
        
        for episode in range(episodes):
            state = self.env.reset()[0]
            total_reward = 0  # Shaped (if used)
            total_raw_reward = 0  # Raw
            for t in range(MAX_STEPS):
                action = self.select_action(state)
                next_state, raw_reward, done, _, _ = self.env.step(action)
                # Use raw reward for training
                reward = raw_reward  # Removed shaping: reward * 2 - abs(next_state[2]) * 0.1
                self.memory.push(state, action, reward, next_state, done)
                loss = self.update()
                losses_list.append(loss)
                state = next_state
                total_reward += reward  # For consistency, total_reward tracks training reward
                total_raw_reward += raw_reward
                self.total_steps += 1
                self.epsilon = max(EPSILON_END, EPSILON_START * (EPSILON_END / EPSILON_START) ** (self.total_steps / EPSILON_DECAY_STEPS))
                self.beta = PER_BETA_START + (PER_BETA_END - PER_BETA_START) * min(1.0, self.total_steps / EPSILON_DECAY_STEPS)
                
                if self.total_steps % TARGET_UPDATE_FREQ == 0:
                    self.target_network.set_weights(self.q_network.get_weights())
                
                if done:
                    break
            
            rewards_list.append(total_reward)
            raw_rewards_list.append(total_raw_reward)
            
            # Print more frequently (every 10 episodes)
            if episode % 50 == 0 and episode > 0:
                avg_reward = np.mean(rewards_list[-100:]) if len(rewards_list) >= 100 else np.mean(rewards_list)
                avg_raw_reward = np.mean(raw_rewards_list[-100:]) if len(raw_rewards_list) >= 100 else np.mean(raw_rewards_list)
                avg_loss = np.mean(losses_list[-50:]) if losses_list else 0.0
                print(f"Episode {episode + 1:3d} | Raw Reward: {total_raw_reward:5.1f} | Avg Raw Reward (last 100): {avg_raw_reward:.1f} | Avg Loss: {avg_loss:.4f} | Epsilon: {self.epsilon:.3f}")
                if len(raw_rewards_list) >= 100 and avg_raw_reward >= SOLVED_THRESHOLD:
                    print(f"Solved at episode {episode + 1} with avg raw reward {avg_raw_reward:.1f}")
                    break
        
        plot_scores(raw_rewards_list)  # Plot raw rewards
        return raw_rewards_list

    def evaluate(self, episodes=100, render=False):
        """Evaluates the agent's performance after training."""
        eval_env = gym.make("CartPole-v1", render_mode="human" if render else None)
        total_rewards = []
        
        for ep in range(episodes):
            state = eval_env.reset()[0]
            total_reward = 0
            done = False
            step_count = 0
            
            while not done:
                action = self.select_action(state, training=False)
                state, reward, done, _, _ = eval_env.step(action)
                total_reward += reward  # Raw reward
                step_count += 1
                if render:
                    eval_env.render()
            
            total_rewards.append(total_reward)
            print(f"Evaluation Episode {ep + 1}: Reward = {total_reward:.1f}, Steps = {step_count}")
        
        eval_env.close()
        
        avg_reward = np.mean(total_rewards)
        std_reward = np.std(total_rewards)
        min_reward = np.min(total_rewards)
        max_reward = np.max(total_rewards)
        print(f"\nEvaluation Summary over {episodes} episodes:")
        print(f"Average Reward: {avg_reward:.1f}")
        print(f"Standard Deviation: {std_reward:.1f}")
        print(f"Min Reward: {min_reward:.1f}")
        print(f"Max Reward: {max_reward:.1f}")
        
        return total_rewards

def plot_scores(scores, filename=None):
    """Plots the scores obtained during training and saves without displaying."""
    if filename is None:
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        filename = f'rainbow_dqn_scores_{timestamp}.png'

    plt.style.use('dark_background')
    plt.figure(figsize=(10, 6))
    plt.plot(scores, color='#9b4dca', linewidth=2)
    plt.xlabel('Episode', fontsize=14, color='white')
    plt.ylabel('Raw Score', fontsize=14, color='white')  # Updated to reflect raw rewards
    plt.title('Rainbow DQN Performance on CartPole-v1', fontsize=16, color='white', pad=15)
    plt.grid(True, color='#7209b7', linestyle='--', alpha=0.5)
    plt.legend(['Raw Reward'], loc='upper left', fontsize=12, frameon=False, labelcolor='white')
    plt.tick_params(colors='white')
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='#1a1a1a')
    plt.close()

def main():
    env = gym.make("CartPole-v1")
    agent = RainbowAgent(env)
    
    print("Training started...")
    rewards = agent.train(NUM_EPISODES)
    print("Training completed.")
    plot_scores(rewards)
    
    print("\nStarting evaluation...")
    eval_rewards = agent.evaluate(episodes=100, render=False)  # 100 episodes, no rendering by default
    plot_scores(eval_rewards, filename=f'rainbow_dqn_eval_scores_{time.strftime("%Y%m%d-%H%M%S")}.png')
    
    env.close()

if __name__ == "__main__":
    main()
import os
import logging
# Suppress TensorFlow logging for cleaner output
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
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


# Hyperparameters for the DQN agent
GAMMA = 0.99  # Discount factor for future rewards
LEARNING_RATE = 0.00025  # Learning rate for the optimizer
BUFFER_SIZE = 100000  # Maximum size of the replay buffer
BATCH_SIZE = 64  # Number of samples per training batch
EPSILON_START = 1.0  # Initial exploration rate
EPSILON_END = 0.01  # Minimum exploration rate
EPSILON_DECAY_STEPS = 25000  # Steps over which epsilon is decayed
TARGET_UPDATE_FREQ = 50  # Frequency of updating the target network
NUM_EPISODES = 1000  # Number of episodes to train
MAX_STEPS = 200  # Maximum steps per episode
WARMUP_STEPS = 2000  # Steps to populate the replay buffer before training
SOLVED_THRESHOLD = 195  # Average reward threshold to consider the problem solved

class ReplayBuffer:
    """A simple replay buffer to store and sample experience tuples.

    Attributes:
        buffer (collections.deque): A deque to store experience tuples with a maximum length.
    """
    
    def __init__(self, capacity):
        """Initializes the replay buffer.

        Args:
            capacity (int): The maximum number of experiences to store in the buffer.
        """
        self.buffer = collections.deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        """Stores a transition in the buffer.

        Args:
            state (array-like): The current state.
            action (int): The action taken.
            reward (float): The reward received.
            next_state (array-like): The next state after the action.
            done (bool): Whether the episode is done.
        """
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        """Samples a batch of experiences from the buffer.

        Args:
            batch_size (int): The number of experiences to sample.

        Returns:
            tuple: A tuple containing batches of states, actions, rewards, next_states, and dones.
        """
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (tf.convert_to_tensor(states, dtype=tf.float32),
                tf.convert_to_tensor(actions, dtype=tf.int32),
                tf.convert_to_tensor(rewards, dtype=tf.float32),
                tf.convert_to_tensor(next_states, dtype=tf.float32),
                tf.convert_to_tensor(dones, dtype=tf.float32))
    
    def __len__(self):
        """Returns the current size of the buffer.

        Returns:
            int: The number of experiences currently stored in the buffer.
        """
        return len(self.buffer)

def build_model(obs_size, n_actions, hidden_units=64):
    """Builds a neural network model for the Q-function.

    Args:
        obs_size (int): The size of the observation space.
        n_actions (int): The number of possible actions.
        hidden_units (int, optional): The number of units in the hidden layers. Defaults to 64.

    Returns:
        keras.Model: A compiled Keras model representing the Q-function.
    """
    model = keras.Sequential([
        layers.Input(shape=(obs_size,)),
        layers.Dense(hidden_units, activation='relu'),
        layers.Dense(hidden_units, activation='relu'),
        layers.Dense(n_actions)
    ])
    optimizer = keras.optimizers.Adam(learning_rate=LEARNING_RATE, clipnorm=1.0)
    model.compile(optimizer=optimizer, loss='mse')
    return model

class DQNAgent:
    """Deep Q-Network agent for training and evaluating on an environment.

    Attributes:
        env (gym.Env): The environment to interact with.
        memory (ReplayBuffer): The replay buffer to store experiences.
        epsilon (float): The exploration rate for epsilon-greedy policy.
        q_network (keras.Model): The Q-network for estimating action values.
        target_network (keras.Model): The target network for stable updates.
        total_steps (int): The total number of steps taken in the environment.
    """
    
    def __init__(self, env):
        """Initializes the DQN agent.

        Args:
            env (gym.Env): The environment to interact with.
        """
        self.env = env
        self.memory = ReplayBuffer(BUFFER_SIZE)
        self.epsilon = EPSILON_START
        obs_size = env.observation_space.shape[0]
        n_actions = env.action_space.n
        
        # Initialize Q-network and target network
        self.q_network = build_model(obs_size, n_actions)
        self.target_network = build_model(obs_size, n_actions)
        self.target_network.set_weights(self.q_network.get_weights())
        self.total_steps = 0
    
    def select_action(self, state, training=True):
        """Selects an action using epsilon-greedy policy.

        Args:
            state (array-like): The current state.
            training (bool, optional): Whether the agent is in training mode. Defaults to True.

        Returns:
            int: The action selected.
        """
        if training and random.random() < self.epsilon:
            return self.env.action_space.sample()
        state = tf.expand_dims(tf.convert_to_tensor(state, dtype=tf.float32), 0)
        q_values = self.q_network(state, training=False)
        return int(tf.argmax(q_values[0]))

    @tf.function
    def update_step(self, states, actions, rewards, next_states, dones):
        """Performs a single update step on the Q-network.

        Args:
            states (tf.Tensor): Batch of states.
            actions (tf.Tensor): Batch of actions.
            rewards (tf.Tensor): Batch of rewards.
            next_states (tf.Tensor): Batch of next states.
            dones (tf.Tensor): Batch of done flags.

        Returns:
            tf.Tensor: The loss value for the update step.
        """
        # Double DQN: Use q_network to select actions, target_network for values
        next_q_values = self.q_network(next_states, training=False)
        next_actions = tf.argmax(next_q_values, axis=1, output_type=tf.int32)
        target_q_values = self.target_network(next_states, training=False)
        max_next_q = tf.gather(target_q_values, next_actions, batch_dims=1)
        targets = rewards + GAMMA * max_next_q * (1 - dones)
        
        with tf.GradientTape() as tape:
            q_values = self.q_network(states, training=True)
            action_masks = tf.one_hot(actions, self.env.action_space.n)
            q_values_selected = tf.reduce_sum(q_values * action_masks, axis=1)
            loss = tf.keras.losses.MSE(targets, q_values_selected)
        
        grads = tape.gradient(loss, self.q_network.trainable_variables)
        self.q_network.optimizer.apply_gradients(zip(grads, self.q_network.trainable_variables))
        return loss
    
    def update(self):
        """Updates the Q-network using a batch of experiences.

        Returns:
            float: The loss value for the update step.
        """
        if len(self.memory) < BATCH_SIZE:
            return 0.0
        states, actions, rewards, next_states, dones = self.memory.sample(BATCH_SIZE)
        loss = self.update_step(states, actions, rewards, next_states, dones)
        return loss.numpy()
    
    def warmup(self, steps=WARMUP_STEPS):
        """Populates the replay buffer with initial experiences.

        Args:
            steps (int, optional): The number of steps to populate the buffer. Defaults to WARMUP_STEPS.
        """
        state = self.env.reset()[0]
        for _ in range(steps):
            action = self.env.action_space.sample()
            next_state, reward, done, _, _ = self.env.step(action)
            reward = reward * 2 - abs(next_state[2]) * 0.1  # Scale + shaping
            self.memory.push(state, action, reward, next_state, done)
            state = next_state if not done else self.env.reset()[0]
            self.total_steps += 1
            self.epsilon = max(EPSILON_END, EPSILON_START * (EPSILON_END / EPSILON_START) ** (self.total_steps / EPSILON_DECAY_STEPS))
    
    def train(self, episodes):
        """Trains the agent over a specified number of episodes.

        Args:
            episodes (int): The number of episodes to train the agent.

        Returns:
            list: A list of total rewards obtained in each episode.
        """
        rewards_list = []
        losses_list = []
        print("Starting warmup phase...")
        self.warmup()
        print(f"Warmup complete. Buffer size: {len(self.memory)}")
        
        for episode in range(episodes):
            state = self.env.reset()[0]
            total_reward = 0
            for t in range(MAX_STEPS):
                action = self.select_action(state)
                next_state, reward, done, _, _ = self.env.step(action)
                reward = reward * 2 - abs(next_state[2]) * 0.1  # Scale + shaping
                self.memory.push(state, action, reward, next_state, done)
                loss = self.update()
                losses_list.append(loss)
                state = next_state
                total_reward += reward
                self.total_steps += 1
                self.epsilon = max(EPSILON_END, EPSILON_START * (EPSILON_END / EPSILON_START) ** (self.total_steps / EPSILON_DECAY_STEPS))
                
                if self.total_steps % TARGET_UPDATE_FREQ == 0:
                    self.target_network.set_weights(self.q_network.get_weights())
                
                if done:
                    break
            
            rewards_list.append(total_reward)
            
            if episode % 50 == 0 and episode > 0:
                avg_reward = np.mean(rewards_list[-50:])
                avg_loss = np.mean(losses_list[-50:]) if losses_list else 0.0
                print(f"Episode {episode + 1:3d} | Reward: {total_reward:5.1f} | Avg Reward (last 50): {avg_reward:.1f} | Avg Loss: {avg_loss:.4f} | Epsilon: {self.epsilon:.3f}")
                if avg_reward >= SOLVED_THRESHOLD:
                    print(f"Solved at episode {episode + 1} with avg reward {avg_reward:.1f}")
                    break
        
        plot_scores(rewards_list)
        return rewards_list
    
    def evaluate(self, episodes=5):
        """Evaluates the agent's performance on the environment.

        Args:
            episodes (int, optional): The number of episodes to evaluate. Defaults to 5.
        """
        env = gym.make("CartPole-v1", render_mode="human")
        total_rewards = []
        for ep in range(episodes):
            state = env.reset()[0]
            total_reward = 0
            done = False
            while not done:
                action = self.select_action(state, training=False)
                state, reward, done, _, _ = env.step(action)
                total_reward += reward  # Unscaled for evaluation
                env.render()
            total_rewards.append(total_reward)
            print(f"Evaluation Episode {ep + 1}: Reward = {total_reward:.1f}")
        env.close()
        print(f"Average evaluation reward: {np.mean(total_rewards):.1f}")

def plot_scores(scores, filename=None):
    """Plots the scores obtained during training.

    Args:
        scores (list): A list of scores (total rewards) obtained in each episode.
        filename (str, optional): The filename to save the plot. If None, a timestamped filename is generated.
    """
    if filename is None:
        timestamp = time.strftime("%Y%m%d-%H%M%S") 
        filename = f'dqn_scores_{timestamp}.png'

    plt.style.use('dark_background')
    plt.figure(figsize=(10, 6))
    plt.plot(scores, color='#9b4dca', linewidth=2) 
    plt.xlabel('Episode', fontsize=14, color='white')
    plt.ylabel('Score', fontsize=14, color='white')
    plt.title('DQN Performance on CartPole-v1', fontsize=16, color='white', pad=15)
    plt.grid(True, color='#7209b7', linestyle='--', alpha=0.5)
    plt.legend(['Total Reward'], loc='upper left', fontsize=12, frameon=False, labelcolor='white')
    plt.tick_params(colors='white')
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='#1a1a1a')
    plt.show()
    plt.close()

def main():
    """Main function to create the environment, train, and evaluate the agent."""
    env = gym.make("CartPole-v1")
    agent = DQNAgent(env)
    rewards = agent.train(NUM_EPISODES)
    agent.evaluate()
    env.close()

if __name__ == "__main__":
    main()
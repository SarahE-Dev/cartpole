# FLGF24-W22D1

# After-Class Assignment: Deep Q-Network (DQN) on CartPole

## Objective

- **Goal**: Implement a **Deep Q-Network** that learns to balance the `CartPole-v1` environment.
- **Starter Code**: `dqn_cartpole_starter.py` is provided with partial skeletons for the agent and training loop.

## Instructions

1. **Open `dqn_cartpole_starter.py`**  
   - Review the code structure. Note the placeholder comments (`# TODO:`) indicating where you need to implement or complete logic.
2. **Implement Missing Parts**  
   - **Neural Network Model**: Fill in the architecture in `build_model()`.  
   - **Experience Replay**: Ensure you’re storing `(state, action, reward, next_state, done)` transitions in a buffer.  
   - **Target Network**: Periodically update the target network to stabilize training.  
   - **Epsilon-Greedy Strategy**: Control exploration vs. exploitation.
3. **Run & Observe**  
   - Train for ~500 episodes. Watch the console log or episode rewards.  
   - (Optional) Add a plot for reward vs. episode to see learning progress.
4. **Document & Submit**  
   - If your institution requires submission on Canvas, upload your final `dqn_cartpole_starter.py` or link to your GitHub repo.  
   - Add brief comments on any interesting findings (hyperparameter tweaks, reward shaping, etc.).

## Success Criteria

- **Consistent Performance**: Aim for average returns above 200 steps for multiple consecutive episodes.  
- **Demonstration of Understanding**: Show that you can implement or modify the core DQN components.

## Tips

- **Check Gym**: Make sure `gym` is installed. If not:
  ```bash
  pip install gym

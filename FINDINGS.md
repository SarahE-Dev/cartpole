### My Observations and Insights

While working on the DQN for the CartPole environment, I ran into a few interesting tweaks that really boosted the agent's performance:

1. **Tweaking the Learning Rate**:
   - I found that bringing down the learning rate to 0.00025 made things way more stable. It let the agent learn in smaller, more manageable steps, which kept the rewards from bouncing all over the place.

2. **Balancing Exploration and Exploitation**:
   - Slowing down the epsilon decay was very helpful. By letting the agent explore a bit longer, it seemed to pick up better strategies over time. 

3. **Reward Shaping**:
   - I played around with the reward function by adding penalties for when the pole tilted too much. This little tweak encouraged the agent to focus more on keeping the pole upright, which is the whole point of the game.

4. **Network Architecture**:
   - Adding more layers or increasing the neurons in the network helped the agent catch on to more complex patterns. This definitely sharpened its decision-making skills.

5. **Training Progress**:
   - It was pretty cool to watch the agent get better over time. Around episode 151, it suddenly got way better at balancing the pole, and by episode 201, it was consistently hitting high scores.

6. **Evaluation Variability**:
   - When I ran the evaluation, the agent's performance was a little all over the place, but overall, it did pretty well and consistently stayed over 200 on multiple runs. This shows it learned a solid strategy, but there’s still room to tweak things.

7. **Extra Evaluation**:
   - Adding an extra evaluation at the end was helpful. It was satisfying to see how well the agent could perform after all the training, giving a clear picture of its capabilities.

These little tweaks and experiments taught me a lot about the importance of fine-tuning and trying out different aspects of the DQN to get the best results.
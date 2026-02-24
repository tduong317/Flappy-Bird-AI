import torch
import pygame
import matplotlib.pyplot as plt
from flappy import FlappyGame
from agent import Agent


def main():
    game = FlappyGame(render=False)
    agent = Agent()

    episodes = 5000
    rewards_history = []
    score_history = []

    for ep in range(episodes):
        state = game.reset()
        total_reward = 0

        while True:
            action = agent.act(state)
            next_state, reward, done = game.step(action)

            agent.remember(state, action, reward, next_state, done)
            agent.train()

            state = next_state
            total_reward += reward

            if done:
                rewards_history.append(total_reward)
                score_history.append(game.score)

                print(
                    f"Ep {ep+1:4d} | "
                    f"Score: {game.score:3d} | "
                    f"Reward: {total_reward:7.2f} | "
                    f"Epsilon: {agent.epsilon:.3f}"
                )
                break

    torch.save(agent.policy_net.state_dict(), "flappy_ai.pth")

    # 📈 Plot
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(rewards_history)
    plt.title("Total Reward")

    plt.subplot(1, 2, 2)
    plt.plot(score_history)
    plt.title("Score")

    plt.show()

    pygame.quit()


if __name__ == "__main__":
    main()

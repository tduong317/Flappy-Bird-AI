import pygame
import torch
from flappy import FlappyGame
from model import DQN


game = FlappyGame(render=True)

model = DQN()
model.load_state_dict(torch.load("flappy_ai.pth"))
model.eval()

state = game.reset()
clock = pygame.time.Clock()

while True:
    clock.tick(60)
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            exit()

    with torch.no_grad():
        action = torch.argmax(
            model(torch.FloatTensor(state).unsqueeze(0))
        ).item()

    state, _, done = game.step(action)
    if done:
        state = game.reset()

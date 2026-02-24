import random
import torch
import torch.nn.functional as F
import torch.optim as optim
from collections import deque
from model import DQN


class Agent:
    def __init__(self):
        self.state_size = 5
        self.action_size = 2

        # Q-Network & Target Network
        self.policy_net = DQN(self.state_size, self.action_size)
        self.target_net = DQN(self.state_size, self.action_size)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=0.0005)

        self.memory = deque(maxlen=50000)

        self.gamma = 0.99
        self.batch_size = 32

        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.9995

        self.learn_step = 0
        self.target_update = 1000

    def act(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, 1)

        state = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            return torch.argmax(self.policy_net(state)).item()

    def remember(self, s, a, r, s_, done):
        self.memory.append((s, a, r, s_, done))

    def train(self):
        if len(self.memory) < self.batch_size:
            return

        batch = random.sample(self.memory, self.batch_size)

        states = torch.FloatTensor([b[0] for b in batch])
        actions = torch.LongTensor([b[1] for b in batch]).unsqueeze(1)
        rewards = torch.FloatTensor([b[2] for b in batch])
        next_states = torch.FloatTensor([b[3] for b in batch])
        dones = torch.FloatTensor([b[4] for b in batch])

        # Q(s,a)
        q_values = self.policy_net(states).gather(1, actions).squeeze()

        # 🔥 DOUBLE DQN
        next_actions = torch.argmax(self.policy_net(next_states), dim=1)
        next_q = self.target_net(next_states).gather(
            1, next_actions.unsqueeze(1)
        ).squeeze().detach()

        targets = rewards + self.gamma * next_q * (1 - dones)

        loss = F.mse_loss(q_values, targets)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # update epsilon
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        # update target network
        self.learn_step += 1
        if self.learn_step % self.target_update == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

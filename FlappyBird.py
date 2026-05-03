import pygame
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# =====================
# SETTINGS
# =====================
WIDTH = 400
HEIGHT = 600

# =====================
# POLICY NETWORK
# =====================
class PolicyNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 128)
        self.fc2 = nn.Linear(128, 2)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        return F.softmax(self.fc2(x), dim=-1)

# =====================
# GAME ENVIRONMENT
# =====================
class FlappyGame:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Flappy RL Improved")
        self.clock = pygame.time.Clock()
        self.reset()

    def reset(self):
        self.bird_y = HEIGHT // 2
        self.velocity = 0

        self.pipe_x = WIDTH
        self.pipe_gap_y = random.randint(150, 450)

        self.score = 0
        return self.get_state()

    def get_state(self):
        return [
            self.bird_y / HEIGHT,
            self.velocity / 20,   # better scaling
            self.pipe_x / WIDTH,
            self.pipe_gap_y / HEIGHT
        ]

    def step(self, action):
        # Jump
        if action == 1:
            self.velocity = -6   # smoother jump

        # Gravity
        self.velocity += 0.5
        self.bird_y += self.velocity

        # Move pipe
        self.pipe_x -= 3   # slower movement

        reward = 0.1
        done = False

        # Encourage staying near gap
        distance = abs(self.bird_y - self.pipe_gap_y)
        reward += 1.0 - (distance / HEIGHT)

        # Collision with ground/ceiling
        if self.bird_y <= 0 or self.bird_y >= HEIGHT:
            reward = -10
            done = True

        # Collision with pipe
        if 40 < self.pipe_x < 80:
            if abs(self.bird_y - self.pipe_gap_y) > 80:
                reward = -10
                done = True

        # Passed pipe
        if self.pipe_x < 0:
            self.pipe_x = WIDTH
            self.pipe_gap_y = random.randint(150, 450)
            reward += 20
            self.score += 1

        self.render()

        return self.get_state(), reward, done

    def render(self):
        self.screen.fill((0, 0, 0))

        # Bird
        pygame.draw.circle(self.screen, (255, 255, 0), (80, int(self.bird_y)), 10)

        # Pipes
        pygame.draw.rect(self.screen, (0, 255, 0),
                         (self.pipe_x, 0, 40, self.pipe_gap_y - 80))
        pygame.draw.rect(self.screen, (0, 255, 0),
                         (self.pipe_x, self.pipe_gap_y + 80, 40, HEIGHT))

        pygame.display.flip()
        self.clock.tick(30)   # slower = better learning

# =====================
# RL FUNCTIONS
# =====================
def select_action(policy, state):
    state = torch.FloatTensor(state)
    probs = policy(state)

    dist = torch.distributions.Categorical(probs)
    action = dist.sample()

    return action.item(), dist.log_prob(action)

def compute_returns(rewards, gamma=0.99):
    G = []
    total = 0
    for r in reversed(rewards):
        total = r + gamma * total
        G.insert(0, total)
    return G

def update_policy(optimizer, log_probs, rewards):
    returns = compute_returns(rewards)
    returns = torch.tensor(returns)

    # normalize
    returns = (returns - returns.mean()) / (returns.std() + 1e-9)

    loss = []

    for log_prob, G in zip(log_probs, returns):
        loss.append(-log_prob * G)

    loss = torch.stack(loss).sum()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# =====================
# TRAINING LOOP
# =====================
def train():
    env = FlappyGame()
    policy = PolicyNetwork()
    optimizer = optim.Adam(policy.parameters(), lr=0.001)

    for episode in range(2000):
        state = env.reset()

        log_probs = []
        rewards = []

        done = False

        while not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return

            action, log_prob = select_action(policy, state)

            next_state, reward, done = env.step(action)

            log_probs.append(log_prob)
            rewards.append(reward)

            state = next_state

        update_policy(optimizer, log_probs, rewards)

        print(f"Episode {episode}, Score: {env.score}")

# =====================
# RUN
# =====================
if __name__ == "__main__":
    train()
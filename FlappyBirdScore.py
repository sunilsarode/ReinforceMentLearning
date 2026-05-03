import pygame
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import os

# =====================
# SETTINGS
# =====================
WIDTH = 400
HEIGHT = 600
MODEL_PATH = "flappy_policy.pth"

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
        pygame.display.set_caption("Flappy RL Full")
        self.clock = pygame.time.Clock()

        # Fonts
        self.font = pygame.font.SysFont("Arial", 32)
        self.big_font = pygame.font.SysFont("Arial", 48)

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
            self.velocity / 20,
            self.pipe_x / WIDTH,
            self.pipe_gap_y / HEIGHT
        ]

    def step(self, action):
        if action == 1:
            self.velocity = -6

        # Gravity
        self.velocity += 0.5
        self.bird_y += self.velocity

        # Move pipe
        self.pipe_x -= 3

        reward = 0.1
        done = False

        # Reward shaping
        distance = abs(self.bird_y - self.pipe_gap_y)
        reward += 1.0 - (distance / HEIGHT)

        # Ground/ceiling collision
        if self.bird_y <= 0 or self.bird_y >= HEIGHT:
            reward = -10
            done = True

        # Pipe collision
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

        self.render(game_over=done)
        return self.get_state(), reward, done

    def render(self, game_over=False):
        self.screen.fill((0, 0, 0))

        # Bird
        pygame.draw.circle(self.screen, (255, 255, 0), (80, int(self.bird_y)), 10)

        # Pipes
        pygame.draw.rect(self.screen, (0, 255, 0),
                         (self.pipe_x, 0, 40, self.pipe_gap_y - 80))
        pygame.draw.rect(self.screen, (0, 255, 0),
                         (self.pipe_x, self.pipe_gap_y + 80, 40, HEIGHT))

        # Score UI
        score_text = self.font.render(f"Score: {self.score}", True, (255, 255, 255))
        self.screen.blit(score_text, (10, 10))

        # Game Over UI
        if game_over:
            text = self.big_font.render("GAME OVER", True, (255, 0, 0))
            restart_text = self.font.render("Press R to Restart", True, (255, 255, 255))

            self.screen.blit(text, (WIDTH//2 - 140, HEIGHT//2 - 40))
            self.screen.blit(restart_text, (WIDTH//2 - 150, HEIGHT//2 + 20))

        pygame.display.flip()
        self.clock.tick(30)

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

    returns = (returns - returns.mean()) / (returns.std() + 1e-9)

    loss = []
    for log_prob, G in zip(log_probs, returns):
        loss.append(-log_prob * G)

    loss = torch.stack(loss).sum()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# =====================
# SAVE / LOAD
# =====================
def save_model(policy, episode):
    torch.save(policy.state_dict(), MODEL_PATH)
    print(f"✅ Model saved at episode {episode}")

def load_model(policy):
    if os.path.exists(MODEL_PATH):
        policy.load_state_dict(torch.load(MODEL_PATH))
        policy.eval()
        print("✅ Loaded saved model")

# =====================
# TRAINING
# =====================
def train():
    env = FlappyGame()
    policy = PolicyNetwork()
    optimizer = optim.Adam(policy.parameters(), lr=0.001)

    load_model(policy)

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

        if episode % 100 == 0:
            save_model(policy, episode)

# =====================
# PLAY MODE
# =====================
def play():
    env = FlappyGame()
    policy = PolicyNetwork()

    load_model(policy)

    while True:
        state = env.reset()
        done = False

        while not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return

            state_tensor = torch.FloatTensor(state)
            probs = policy(state_tensor)

            action = torch.argmax(probs).item()
            state, _, done = env.step(action)

        # Game over screen + restart
        waiting = True
        while waiting:
            env.render(game_over=True)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return

                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_r:
                        waiting = False

# =====================
# MAIN
# =====================
if __name__ == "__main__":
    #train()   # Train agent
    play()  # Uncomment to watch trained agent
import pygame
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

WIDTH = 400
HEIGHT = 600
GAMMA = 0.99

# =====================
# ACTOR-CRITIC NETWORK
# =====================
class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 128)

        # Actor
        self.policy_head = nn.Linear(128, 2)

        # Critic
        self.value_head = nn.Linear(128, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))

        probs = F.softmax(self.policy_head(x), dim=-1)
        value = self.value_head(x)

        return probs, value

# =====================
# GAME ENVIRONMENT
# =====================
class FlappyGame:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Flappy Bird - Actor Critic")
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
            self.velocity / 20,
            self.pipe_x / WIDTH,
            self.pipe_gap_y / HEIGHT
        ]

    def step(self, action):
        if action == 1:
            self.velocity = -6

        # Physics
        self.velocity += 0.5
        self.bird_y += self.velocity
        self.pipe_x -= 3

        reward = 0.1
        done = False

        # Reward shaping
        distance = abs(self.bird_y - self.pipe_gap_y)
        reward += 1.0 - (distance / HEIGHT)

        # Ground / ceiling collision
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

        self.render(done)

        return self.get_state(), reward, done

    def render(self, done=False):
        self.screen.fill((0, 0, 0))

        # Bird
        pygame.draw.circle(self.screen, (255, 255, 0), (80, int(self.bird_y)), 10)

        # Pipes
        pygame.draw.rect(self.screen, (0, 255, 0),
                         (self.pipe_x, 0, 40, self.pipe_gap_y - 80))
        pygame.draw.rect(self.screen, (0, 255, 0),
                         (self.pipe_x, self.pipe_gap_y + 80, 40, HEIGHT))

        # =====================
        # SCORE
        # =====================
        font = pygame.font.Font(None, 36)
        score_text = font.render(f"Score: {self.score}", True, (255, 255, 255))
        self.screen.blit(score_text, (10, 10))

        # =====================
        # GAME OVER
        # =====================
        if done:
            game_over_font = pygame.font.Font(None, 64)
            game_over_text = game_over_font.render("GAME OVER", True, (255, 0, 0))

            text_rect = game_over_text.get_rect(center=(WIDTH // 2, HEIGHT // 2))
            self.screen.blit(game_over_text, text_rect)

        pygame.display.flip()
        self.clock.tick(30)

# =====================
# TRAINING
# =====================
def train():
    env = FlappyGame()
    model = ActorCritic()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for episode in range(2000):
        state = torch.FloatTensor(env.reset())
        done = False

        while not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return

            # Forward pass
            probs, value = model(state)

            dist = torch.distributions.Categorical(probs)
            action = dist.sample()

            next_state, reward, done = env.step(action.item())
            next_state = torch.FloatTensor(next_state)

            _, next_value = model(next_state)

            # =====================
            # TD ERROR
            # =====================
            td_target = reward + GAMMA * next_value * (1 - int(done))
            td_error = td_target - value

            # =====================
            # LOSSES
            # =====================
            actor_loss = -dist.log_prob(action) * td_error.detach()
            critic_loss = td_error.pow(2)

            loss = actor_loss + critic_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            state = next_state

        print(f"Episode {episode}, Score: {env.score}")

        # Pause to show GAME OVER
        pygame.time.delay(500)

# =====================
# RUN
# =====================
if __name__ == "__main__":
    train()
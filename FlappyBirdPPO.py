import pygame
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

WIDTH = 400
HEIGHT = 600
GAMMA = 0.99
EPS_CLIP = 0.2
K_EPOCHS = 4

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
# MEMORY
# =====================
class Memory:
    def __init__(self):
        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []

    def clear(self):
        self.__init__()


# =====================
# GAME ENVIRONMENT
# =====================
class FlappyGame:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Flappy Bird - PPO")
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
        return torch.FloatTensor([
            self.bird_y / HEIGHT,
            self.velocity / 20,
            self.pipe_x / WIDTH,
            self.pipe_gap_y / HEIGHT
        ])

    def step(self, action):
        if action == 1:
            self.velocity = -6

        self.velocity += 0.5
        self.bird_y += self.velocity
        self.pipe_x -= 3

        reward = 0.1
        done = False

        distance = abs(self.bird_y - self.pipe_gap_y)
        reward += 1.0 - (distance / HEIGHT)

        if self.bird_y <= 0 or self.bird_y >= HEIGHT:
            reward = -10
            done = True

        if 40 < self.pipe_x < 80:
            if abs(self.bird_y - self.pipe_gap_y) > 80:
                reward = -10
                done = True

        if self.pipe_x < 0:
            self.pipe_x = WIDTH
            self.pipe_gap_y = random.randint(150, 450)
            reward += 20
            self.score += 1

        self.render(done)
        return self.get_state(), reward, done

    def render(self, done=False):
        self.screen.fill((0, 0, 0))

        pygame.draw.circle(self.screen, (255, 255, 0), (80, int(self.bird_y)), 10)

        pygame.draw.rect(self.screen, (0, 255, 0),
                         (self.pipe_x, 0, 40, self.pipe_gap_y - 80))
        pygame.draw.rect(self.screen, (0, 255, 0),
                         (self.pipe_x, self.pipe_gap_y + 80, 40, HEIGHT))

        font = pygame.font.Font(None, 36)
        score_text = font.render(f"Score: {self.score}", True, (255, 255, 255))
        self.screen.blit(score_text, (10, 10))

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
    optimizer = optim.Adam(model.parameters(), lr=0.0003)
    memory = Memory()

    for episode in range(2000):
        state = env.reset()
        done = False

        while not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return

            probs, value = model(state)
            dist = torch.distributions.Categorical(probs)
            action = dist.sample()

            next_state, reward, done = env.step(action.item())

            # Store
            memory.states.append(state)
            memory.actions.append(action)
            memory.log_probs.append(dist.log_prob(action))
            memory.values.append(value.squeeze())
            memory.rewards.append(reward)
            memory.dones.append(done)

            state = next_state

        # =====================
        # COMPUTE RETURNS
        # =====================
        returns = []
        G = 0

        for reward, done in zip(reversed(memory.rewards), reversed(memory.dones)):
            if done:
                G = 0
            G = reward + GAMMA * G
            returns.insert(0, G)

        returns = torch.tensor(returns)
        states = torch.stack(memory.states)
        actions = torch.stack(memory.actions)
        old_log_probs = torch.stack(memory.log_probs).detach()
        values = torch.stack(memory.values)

        advantages = returns - values.detach()

        # =====================
        # PPO UPDATE
        # =====================
        for _ in range(K_EPOCHS):
            probs, new_values = model(states) # we use old states to get new probs distribution and new values
            dist = torch.distributions.Categorical(probs)

            # What is the probability of the SAME actions under new policy?
        
            new_log_probs = dist.log_prob(actions) # we use new probs distribution to get new log probs for the actions taken in the episode
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_log_probs - old_log_probs)

            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - EPS_CLIP, 1 + EPS_CLIP) * advantages

            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = (returns - new_values.squeeze()).pow(2).mean()

            loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        memory.clear()

        print(f"Episode {episode}, Score: {env.score}")
        pygame.time.delay(300)


# =====================
# RUN
# =====================
if __name__ == "__main__":
    train()
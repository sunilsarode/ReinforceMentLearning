import pygame
import random
import time

# ----------------------------
# Grid settings
# ----------------------------
SIZE = 5
CELL_SIZE = 100
WIDTH = SIZE * CELL_SIZE
HEIGHT = SIZE * CELL_SIZE

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
BLUE = (50, 150, 255)   # Agent
RED = (255, 50, 50)     # Enemy
GREEN = (0, 200, 0)     # Goal
GRAY = (120, 120, 120)  # Stones

# Actions
ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT"]

# Q-table
Q = {(x, y): {a: 0 for a in ACTIONS} for x in range(SIZE) for y in range(SIZE)}

# Hyperparameters
alpha = 0.1
gamma = 0.9
epsilon = 0.3

goal = (4, 4)
obstacles = [(2, 2), (3, 2)]

# ----------------------------
# Enemy movement
# ----------------------------
def move_enemy(enemy):
    x, y = enemy
    action = random.choice(ACTIONS)

    if action == "UP": y = min(y+1, SIZE-1)
    if action == "DOWN": y = max(y-1, 0)
    if action == "RIGHT": x = min(x+1, SIZE-1)
    if action == "LEFT": x = max(x-1, 0)

    return (x, y)

# ----------------------------
# Step function
# ----------------------------
def step(state, action, enemy):
    x, y = state

    # Move agent
    if action == "UP": y = min(y+1, SIZE-1)
    if action == "DOWN": y = max(y-1, 0)
    if action == "RIGHT": x = min(x+1, SIZE-1)
    if action == "LEFT": x = max(x-1, 0)

    new_state = (x, y)

    # Move enemy
    enemy = move_enemy(enemy)

    # Enemy collision 💀
    if new_state == enemy:
        return new_state, enemy, -10

    # Obstacle 🪨
    if new_state in obstacles:
        return state, enemy, -5

    # Goal 🎯
    if new_state == goal:
        return new_state, enemy, 10

    return new_state, enemy, -1

# ----------------------------
# Pygame setup
# ----------------------------
pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("RL Game: Agent vs Enemy")

font = pygame.font.SysFont(None, 36)

# ----------------------------
# Draw function
# ----------------------------
def draw(agent_pos, enemy_pos, ep):
    screen.fill(WHITE)

    # Grid
    for x in range(SIZE):
        for y in range(SIZE):
            rect = pygame.Rect(x*CELL_SIZE, y*CELL_SIZE, CELL_SIZE, CELL_SIZE)
            pygame.draw.rect(screen, BLACK, rect, 1)

    # Goal 🏁
    gx, gy = goal
    pygame.draw.rect(screen, GREEN, (gx*CELL_SIZE, gy*CELL_SIZE, CELL_SIZE, CELL_SIZE))

    # Stones 🪨
    for ox, oy in obstacles:
        pygame.draw.circle(
            screen, GRAY,
            (ox*CELL_SIZE + CELL_SIZE//2, oy*CELL_SIZE + CELL_SIZE//2),
            CELL_SIZE//3
        )

    # Enemy 😈
    ex, ey = enemy_pos
    pygame.draw.circle(
        screen, RED,
        (ex*CELL_SIZE + CELL_SIZE//2, ey*CELL_SIZE + CELL_SIZE//2),
        CELL_SIZE//3
    )
    pygame.draw.circle(screen, WHITE, (ex*CELL_SIZE + 30, ey*CELL_SIZE + 40), 5)
    pygame.draw.circle(screen, WHITE, (ex*CELL_SIZE + 70, ey*CELL_SIZE + 40), 5)

    # Agent 🙂
    ax, ay = agent_pos
    pygame.draw.circle(
        screen, BLUE,
        (ax*CELL_SIZE + CELL_SIZE//2, ay*CELL_SIZE + CELL_SIZE//2),
        CELL_SIZE//3
    )
    pygame.draw.circle(screen, WHITE, (ax*CELL_SIZE + 30, ay*CELL_SIZE + 40), 5)
    pygame.draw.circle(screen, WHITE, (ax*CELL_SIZE + 70, ay*CELL_SIZE + 40), 5)

    # Episode text
    text = font.render(f"Episode: {ep}", True, BLACK)
    screen.blit(text, (10, 10))

    pygame.display.flip()

# ----------------------------
# Training loop
# ----------------------------
episodes = 200

for ep in range(episodes):
    state = (0, 0)
    enemy = (3, 0)

    while state != goal:

        # Close window
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                exit()

        # Explore vs Exploit
        if random.random() < epsilon:
            action = random.choice(ACTIONS)
        else:
            action = max(Q[state], key=Q[state].get)

        # Take step
        next_state, enemy, reward = step(state, action, enemy)

        # Q-learning update
        best_next = max(Q[next_state].values())
        Q[state][action] += alpha * (
            reward + gamma * best_next - Q[state][action]
        )

        state = next_state

        # Draw UI
        draw(state, enemy, ep)

        time.sleep(0.08)

    print(f"Episode {ep} complete")

    # Reduce exploration over time
    epsilon *= 0.995

pygame.quit()
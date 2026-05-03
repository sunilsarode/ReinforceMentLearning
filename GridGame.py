import pygame
import numpy as np
import random
import time

# Grid settings
SIZE = 5
CELL_SIZE = 100
WIDTH = SIZE * CELL_SIZE
HEIGHT = SIZE * CELL_SIZE

# Colors
WHITE = (255, 255, 255)
BLUE = (50, 150, 255)
GREEN = (0, 200, 0)

BLACK = (0, 0, 0)
RED = (200, 0, 0)

# Actions
ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT"]

# Q-table
Q = {(x, y): {a: 0 for a in ACTIONS} for x in range(SIZE) for y in range(SIZE)}

alpha = 0.1
gamma = 0.9
epsilon = 0.3

goal = (4, 4)
obstacles = [(2,2), (3,2)]

def step(state, action):
    x, y = state

    if action == "UP": y = min(y+1, SIZE-1)
    if action == "DOWN": y = max(y-1, 0)
    if action == "RIGHT": x = min(x+1, SIZE-1)
    if action == "LEFT": x = max(x-1, 0)

    new_state = (x, y)

    if new_state in obstacles:
        return state, -5

    if new_state == goal:
        return new_state, 10

    return new_state, -1

# Pygame init
pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("RL Grid World")

def draw(agent_pos):
    screen.fill(WHITE)

    # Draw grid
    for x in range(SIZE):
        for y in range(SIZE):
            rect = pygame.Rect(x*CELL_SIZE, y*CELL_SIZE, CELL_SIZE, CELL_SIZE)
            pygame.draw.rect(screen, BLACK, rect, 1)

    # Draw goal
    gx, gy = goal
    pygame.draw.rect(screen, GREEN, (gx*CELL_SIZE, gy*CELL_SIZE, CELL_SIZE, CELL_SIZE))

    # Draw obstacles
    for ox, oy in obstacles:
        pygame.draw.rect(screen, RED, (ox*CELL_SIZE, oy*CELL_SIZE, CELL_SIZE, CELL_SIZE))

    # Draw agent
    ax, ay = agent_pos
    pygame.draw.rect(screen, BLUE, (ax*CELL_SIZE, ay*CELL_SIZE, CELL_SIZE, CELL_SIZE))

    pygame.display.flip()

# Training + Visualization
episodes = 200

for ep in range(episodes):
    state = (0, 0)

    while state != goal:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                exit()

        # Explore vs exploit
        if random.random() < epsilon:
            action = random.choice(ACTIONS)
        else:
            action = max(Q[state], key=Q[state].get)

        next_state, reward = step(state, action)

        # Q update
        best_next = max(Q[next_state].values())
        Q[state][action] += alpha * (reward + gamma * best_next - Q[state][action])

        state = next_state

        draw(state)
        time.sleep(0.1)

    print(f"Episode {ep} complete") 
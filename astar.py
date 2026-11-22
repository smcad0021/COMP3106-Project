import heapq

def manhattan_distance(pos, goal):
    # Estimate distance from current position to goal
    return abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])


def reconstruct_path(came_from, current):
    path = [current]

    while current in came_from:
        current = came_from[current]
        path.append(current)

    path.reverse()
    return path


def get_action(current, next_pos):
    dr = next_pos[0] - current[0]
    dc = next_pos[1] - current[1]

    directions = {
        (-1, 0): 0,  # Up
        (1, 0): 1,   # Down
        (0, -1): 2,  # Left
        (0, 1): 3    # Right
    }

    return directions[(dr, dc)]

# Find a path from the agent's position to the goal.
# Returns a list of (row, col) positions
def astar(env):
    start = env.agent_pos
    goal = env.goal

    # Priority queue: (f_score, position)
    open_set = []
    heapq.heappush(
        open_set,
        (manhattan_distance(start, goal), start)
    )

    # Tracks where each node was reached from
    came_from = {}

    # Best known cost from start to each node
    g_score = {start: 0}

    # Directions: up, down, left, right
    directions = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1)
    ]

    while open_set:
        current_f, current = heapq.heappop(open_set)

        # Ignore outdated queue entries
        expected_f = (
            g_score[current] +
            manhattan_distance(current, goal)
        )
        if current_f > expected_f:
            continue

        # Goal reached
        if current == goal:
            return reconstruct_path(came_from, current)

        # Explore adjacent cells
        for dr, dc in directions:
            neighbor = (
                current[0] + dr,
                current[1] + dc
            )

            # Skip obstacles, hazards, and boundaries
            if not env.is_valid_move(*neighbor):
                continue

            # Each movement costs 1
            tentative_g = g_score[current] + 1

            # Only update if this path is better
            if tentative_g < g_score.get(neighbor, float("inf")):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g

                f_score = (
                    tentative_g +
                    manhattan_distance(neighbor, goal)
                )

                heapq.heappush(
                    open_set,
                    (f_score, neighbor)
                )

    # No valid path exists
    return None

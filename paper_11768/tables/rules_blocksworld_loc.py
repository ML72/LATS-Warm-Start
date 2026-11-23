import itertools

def entities(state, goal):
    """Returns all blocks present in the current state."""
    blocks = set()
    for stack in state.stacks:
        for block in stack:
            blocks.add(block)
    return list(blocks)

def progress(state, goal):
    """
    Measures progress by counting blocks that are already in their 
    correct final position relative to the goal.
    """
    correct_blocks = 0
    # Map goal stacks to a searchable format
    goal_stacks = goal['stacks']
    
    for stack in state.stacks:
        # For each block in the current stack, check if it's in the same 
        # position and has the same base as in the goal
        for i, block in enumerate(stack):
            for g_stack in goal_stacks:
                if i < len(g_stack) and g_stack[i] == block:
                    # Check if all blocks below it match the goal
                    if stack[:i] == tuple(g_stack[:i]):
                        correct_blocks += 1
                        break
    return correct_blocks

def role_is_misplaced(x, state, goal):
    """True if block x is not in its goal position."""
    for stack in state.stacks:
        if x in stack:
            idx = stack.index(x)
            for g_stack in goal['stacks']:
                if idx < len(g_stack) and g_stack[idx] == x:
                    if stack[:idx] == tuple(g_stack[:idx]):
                        return False
                    break
    return True

def role_blocks_goal(x, state, goal):
    """True if block x is on top of a block that needs to be moved."""
    for stack in state.stacks:
        if x in stack:
            idx = stack.index(x)
            # Check if any block below x is misplaced
            for i in range(idx):
                below = stack[i]
                if role_is_misplaced(below, state, goal):
                    return True
    return False

def relation_on_top_of(x, y, state, goal):
    """True if x is immediately on top of y."""
    for stack in state.stacks:
        for i in range(len(stack) - 1):
            if stack[i] == y and stack[i+1] == x:
                return True
    return False

def relation_goal_on_top(x, y, state, goal):
    """True if x is supposed to be immediately on top of y."""
    for g_stack in goal['stacks']:
        for i in range(len(g_stack) - 1):
            if g_stack[i] == y and g_stack[i+1] == x:
                return True
    return False

def relation_is_wrong_pair(x, y, state, goal):
    """True if x is on top of y but they should not be."""
    return relation_on_top_of(x, y, state, goal) and not relation_goal_on_top(x, y, state, goal)

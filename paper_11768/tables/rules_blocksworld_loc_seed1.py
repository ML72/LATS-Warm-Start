import itertools

def entities(state, goal):
    """The blocks in the state."""
    all_blocks = set()
    for stack in state.stacks:
        for block in stack:
            all_blocks.add(block)
    return list(all_blocks)

def progress(state, goal):
    """Number of blocks that are currently in their correct final position 
    relative to the bottom of their target stack."""
    correct_count = 0
    # Map each block to its target stack and target index (from bottom)
    target_pos = {}
    for stack in goal['stacks']:
        for i, block in enumerate(stack):
            target_pos[block] = (tuple(stack[:i]), stack[i])
            
    for stack in state.stacks:
        for i, block in enumerate(stack):
            # A block is correctly placed if it is in the right stack 
            # and the blocks below it are the correct ones.
            if block in target_pos:
                target_below, target_block = target_pos[block]
                if tuple(stack[:i]) == target_below:
                    correct_count += 1
    return correct_count

def role_is_misplaced(x, state, goal):
    """Is the block not in the correct position according to the goal?"""
    # Find current stack and index
    current_idx = -1
    current_stack = None
    for stack in state.stacks:
        if x in stack:
            current_stack = stack
            current_idx = stack.index(x)
            break
    
    # Find goal stack and index
    for g_stack in goal['stacks']:
        if x in g_stack:
            g_idx = g_stack.index(x)
            # Correct if stack matches up to this point
            if current_idx != g_idx or tuple(current_stack[:current_idx]) != tuple(g_stack[:g_idx]):
                return True
            return False
    return True

def relation_on_top_of(x, y, state, goal):
    """Is block x directly on top of block y?"""
    for stack in state.stacks:
        for i in range(len(stack) - 1):
            if stack[i] == y and stack[i+1] == x:
                return True
    return False

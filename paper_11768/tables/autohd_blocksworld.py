def heuristic(state, goal):
    # Map each block to its target support (the block below it in the goal)
    target_support = {}
    for stack in goal['stacks']:
        for i, block in enumerate(stack):
            target_support[block] = stack[i-1] if i > 0 else None

    current_stacks = state.stacks
    must_move = set()
    
    # Identify blocks that are misplaced or sitting on misplaced blocks
    for stack in current_stacks:
        for i, block in enumerate(stack):
            current_support = stack[i-1] if i > 0 else None
            # A block must move if it's on the wrong support OR any block below it must move
            if (i > 0 and stack[i-1] in must_move) or (target_support.get(block) != current_support):
                must_move.add(block)

    if not must_move:
        return 0

    # Pruning: Each block that must move requires at least one move.
    if len(must_move) > state.moves_left:
        return float("inf")

    cost = 0
    for block in must_move:
        # Base cost: 1 move to get the block from its current (incorrect) position
        cost += 1
        
        # Additional cost: if the block's final destination is not the table, 
        # it will eventually require a second move to be placed on its target support.
        # Exception: if it's already on the table, the first move is the placement move.
        is_on_table = False
        for stack in current_stacks:
            if stack and stack[0] == block:
                is_on_table = True
                break
        
        if target_support.get(block) is not None:
            if not is_on_table:
                cost += 1
            else:
                # It's on table, but not its target support (which is a block),
                # so the move to the target support is the 1 move already counted.
                pass
        else:
            # Target is table. If it's not on table, it takes 1 move to put it there.
            # That is already covered by the base cost.
            pass

    return cost

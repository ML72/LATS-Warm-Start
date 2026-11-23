from fractions import Fraction
import math

def heuristic(state, goal):
    target = goal['target']
    n = len(state)
    
    # Base case: Goal reached
    if n == 1:
        return 0 if state[0] == target else float('inf')
    
    # If target is already in the state, it's highly promising.
    # We can treat this as a distance of 0 for the "best pair" logic.
    if any(x == target for x in state):
        # We still need to combine the remaining (n-1) numbers.
        # Since we don't know if they can be neutralized (e.g., via *1 or +0),
        # we return a low value reflecting the remaining steps.
        return float(n - 1)

    min_dist = float('inf')
    
    # Check all pairs and all operations to see how close we can get to target
    # The goal is to find a combination that gets us closest to the target.
    for i in range(n):
        for j in range(i + 1, n):
            a, b = state[i], state[j]
            
            # Possible results of operations
            possibilities = [a + b, a - b, b - a, a * b]
            if b != 0: possibilities.append(a / b)
            if a != 0: possibilities.append(b / a)
            
            for res in possibilities:
                dist = abs(target - res)
                if dist < min_dist:
                    min_dist = dist
                    if min_dist == 0:
                        break
            if min_dist == 0:
                break
        if min_dist == 0:
            break
                    
    if min_dist == float('inf'):
        return float('inf')
        
    # Heuristic: cost to reach goal is at least (n-1) steps.
    # We add a penalty based on the distance to the target.
    # Using a power of the distance (or simply the distance) is often more 
    # effective than log for target-reaching puzzles.
    # We use a small multiplier for the distance to keep (n-1) significant.
    return (n - 1) + float(min_dist)

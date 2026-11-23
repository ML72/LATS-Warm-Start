from fractions import Fraction

def entities(state, goal):
    return list(state)

def progress(state, goal):
    # Episode ends when 1 number remains. 
    # Progress is the number of operations already performed.
    # If we started with N numbers, and now have len(state), we did N - len(state) ops.
    # However, since the initial N varies per task, we can use the number of elements removed.
    # But the prompt implies a general sense of advancement.
    return -len(state)

def role_is_unit(x, state, goal):
    return x == 1

def relation_sum_is_target(x, y, state, goal):
    return (x + y) == goal['target']

def relation_diff_is_target(x, y, state, goal):
    return abs(x - y) == goal['target']

def relation_prod_is_target(x, y, state, goal):
    return (x * y) == goal['target']

def relation_is_factor(x, y, state, goal):
    if x == 0: return False
    return y % x == 0

def relation_close_to_target(x, y, state, goal):
    # Returns a label if the combination is very close to the target
    res = x + y
    if abs(res - goal['target']) <= 1:
        return "near"
    return "far"

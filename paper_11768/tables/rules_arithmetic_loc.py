from fractions import Fraction

def entities(state, goal):
    return list(state)

def progress(state, goal):
    # The episode advances as the number of available numbers decreases.
    # Start: N numbers. End: 1 number.
    # We can return the number of elements removed from the initial set.
    # However, since we don't know the initial set, we can use the current count.
    # A smaller count means more progress.
    return -len(state)

def role_is_unit(x, state, goal):
    return x == 1

def relation_sum_is_target(x, y, state, goal):
    return x + y == goal['target']

def relation_diff_is_target(x, y, state, goal):
    return abs(x - y) == goal['target']

def relation_prod_is_target(x, y, state, goal):
    return x * y == goal['target']

def relation_is_factor_of(x, y, state, goal):
    if x == 0: return False
    return y % x == 0

def relation_comparative_size(x, y, state, goal):
    # Helps identify if numbers are growing too large to be brought back by available ops
    if x == y: return "equal"
    return "larger" if x > y else "smaller"

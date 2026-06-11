import math

# For how much to step each transition step call
PLANE_TRANSITION_STEP = 0.25


def is_same_plane_level(a: float, b: float):
    '''To check whether based on plane level the agent should interact.'''
    return abs(a - b) <= PLANE_TRANSITION_STEP + 1e-6

def resolve_plane_number(plane_number: float):
    '''Helper to resolve which plane to use based on the floating point plane number.'''
    num = math.floor(plane_number + 0.499)
    num = max(0, num)
    return num

def round_to_half(x):
    '''Helper to round plane number to half way between plane if not on exact plane.'''
    int_x = int(x)
    if x > int_x:
        return int_x + 0.5
    return int_x


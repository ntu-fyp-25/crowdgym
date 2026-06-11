
'''
These were once enums, but to allow for more types it has become a registry
with a singleton pattern, where to extend just create an object from the desired
class and use that object as the enum type.
'''

class RL_Type:
    '''These are to define what the main physical component used to move the agents are.'''
    _registry = {}

    __slots__ = ("name",)

    def __new__(cls, name: str):
        if not isinstance(name, str) or not name:
            raise ValueError("RL_Type name must be a non-empty string")

        name = name.upper()

        if name in cls._registry:
            return cls._registry[name]

        obj = super().__new__(cls)
        cls._registry[name] = obj
        obj.name = name
        return obj

    def __repr__(self):
        return f"RL_Type({self.name})"

    # value-based equality (cross-process safe)
    def __eq__(self, other):
        return isinstance(other, RL_Type) and self.name == other.name

    def __hash__(self):
        return hash(self.name)

    # explicit string conversion
    def __str__(self):
        return self.name
    
    # for pickling rebuild
    def __reduce__(self):
        return (self.__class__, (str(self),))
    
# init the types
RL_Type_FORCE = RL_Type("FORCE")
RL_Type_VELOCITY = RL_Type("VELOCITY")
RL_Type_ACCELERATION = RL_Type("ACCELERATION")

# ==================================================================================

class SimulationDesireType:
    '''
    This is to represent what the simulation model expects as the starting movement (force / velocity / direction)
    to handle the resulting environment interactions.
    eg. The direction the agent wants to travel to reach a waypoint in that timestep.
    '''
    _registry = {}

    __slots__ = ("name",)

    def __new__(cls, name: str):
        if not isinstance(name, str) or not name:
            raise ValueError("SimulationDesireType name must be a non-empty string")

        name = name.upper()

        if name in cls._registry:
            return cls._registry[name]

        obj = super().__new__(cls)
        cls._registry[name] = obj
        obj.name = name
        return obj

    def __repr__(self):
        return f"SimulationDesireType({self.name})"

    # value-based equality (cross-process safe)
    def __eq__(self, other):
        return isinstance(other, SimulationDesireType) and self.name == other.name

    def __hash__(self):
        return hash(self.name)

    # explicit string conversion
    def __str__(self):
        return self.name
    
    # for pickling rebuild
    def __reduce__(self):
        return (self.__class__, (str(self),))
    
# init the types
SimulationDesireType_DESIRED_DIRECTION = SimulationDesireType("DESIRED_DIRECTION")
SimulationDesireType_DESIRED_FORCE = SimulationDesireType("DESIRED_FORCE")
SimulationDesireType_DESIRED_VELOCITY = SimulationDesireType("DESIRED_VELOCITY")

# ==================================================================================

class SimulationModelType:
    '''
    This is to represent the resulting movement action from the model that the agent will get.
    eg. If set to force, the agent will get a force action and should be updated using force instead of velocity.
    '''
    _registry = {}

    __slots__ = ("name",)

    def __new__(cls, name: str):
        if not isinstance(name, str) or not name:
            raise ValueError("SimulationModelType name must be a non-empty string")

        name = name.upper()

        if name in cls._registry:
            return cls._registry[name]

        obj = super().__new__(cls)
        cls._registry[name] = obj
        obj.name = name
        return obj

    def __repr__(self):
        return f"SimulationModelType({self.name})"

    # value-based equality (cross-process safe)
    def __eq__(self, other):
        return isinstance(other, SimulationModelType) and self.name == other.name

    def __hash__(self):
        return hash(self.name)

    # explicit string conversion
    def __str__(self):
        return self.name
    
    # for pickling rebuild
    def __reduce__(self):
        return (self.__class__, (str(self),))
    
# init the types
SimulationModelType_FORCE = SimulationModelType("FORCE")
SimulationModelType_VELOCITY = SimulationModelType("VELOCITY")
SimulationModelType_ACCELERATION = SimulationModelType("ACCELERATION")

# ==================================================================================



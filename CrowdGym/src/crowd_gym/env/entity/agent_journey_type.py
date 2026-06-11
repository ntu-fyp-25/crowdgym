class JourneyAllocType:
    '''
    Singleton Enum for type of allocation type to use in Agent Director.
    '''

    _registry = {}

    __slots__ = ("name",)

    def __new__(cls, name: str):
        if not isinstance(name, str) or not name:
            raise ValueError("JourneyAllocType name must be a non-empty string")

        name = name.upper()

        if name in cls._registry:
            return cls._registry[name]

        obj = super().__new__(cls)
        cls._registry[name] = obj
        obj.name = name
        return obj

    def __repr__(self):
        return f"JourneyAllocType({self.name})"

    # value-based equality (cross-process safe)
    def __eq__(self, other):
        return isinstance(other, JourneyAllocType) and self.name == other.name

    def __hash__(self):
        return hash(self.name)

    # explicit string conversion
    def __str__(self):
        return self.name
    
    # for pickling rebuild
    def __reduce__(self):
        return (self.__class__, (str(self),))


JourneyAllocType_WEIGHT = JourneyAllocType("WEIGHT")
JourneyAllocType_DISTANCE = JourneyAllocType("DISTANCE")
JourneyAllocType_ROUND_ROBIN = JourneyAllocType("ROUND_ROBIN")
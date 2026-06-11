from abc import ABC, abstractmethod
import torch


class ObsModuleInterface(ABC):
    '''
    An interface for a observation module to compute a part of the observations.
    '''
    def __init__(self):
        ABC.__init__(self)

    @abstractmethod
    def compute(
        self, 
        env     # CrowdSimEnv
    ) -> dict[str, torch.Tensor]:
        raise NotImplementedError


class ObservationBuilderInterface(ABC):
    '''
    An interface for a observation builder that the env will use to create the observation dict.
    '''
    def __init__(self):
        ABC.__init__(self)

    @abstractmethod
    def build(
        self, 
        env     # CrowdSimEnv
    ) -> dict[str, torch.Tensor]:
        """
        Function the environment calls to generate the observations in the form of a dictionary.
        To be implemented by the user.

        Args:
            env (CrowdSimEnv): The environment to retrieve information needed from.

        Returns:
            dict[str, torch.Tensor]: _description_
        """        
        raise NotImplementedError


class BlankObservationBuilder(ObservationBuilderInterface):
    '''
    A blank observation builder to return an empty dict for observations.
    Used as a placeholder.
    '''

    def __init__(self):
        super().__init__()

    def build(
        self, 
        env     # CrowdSimEnv
    ) -> dict:
        return dict()



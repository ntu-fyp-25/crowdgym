from abc import ABC, abstractmethod
import torch
from crowd_gym.env.entity.agent import BaseAgent


class RewardModuleInterface(ABC):
    '''
    An interface for a reward module to compute a part of the rewards.
    '''
    def __init__(self):
        ABC.__init__(self)

    @abstractmethod
    def compute(
        self, 
        agent: BaseAgent,
        env     # CrowdSimEnv
    ) -> float:
        '''
        Interface to integrate with the reward builder.
        '''
        raise NotImplementedError


class RewardBuilderInterface(ABC):
    '''
    An interface for a reward builder that the env will use to create the reward tensor.
    '''
    def __init__(self):
        ABC.__init__(self)

    @abstractmethod
    def build(
        self, 
        env     # CrowdSimEnv
    ) -> torch.Tensor:
        """
        Used to calculate the rewards for each agent / action.
        To be implemented by the user.
        
        Args:
            env (CrowdSimEnv): The environment to retrieve the lookups / data from.

        Returns:
            torch.Tensor: Reward tensor.
        """    
        raise NotImplementedError


class BlankRewardBuilder(RewardBuilderInterface):
    '''
    A blank reward builder to return a (1,) zero tensor.
    Used as a placeholder.
    '''
    def __init__(self):
        ABC.__init__(self)

    def build(
        self, 
        env     # CrowdSimEnv
    ) -> torch.Tensor:
        return torch.zeros(1)

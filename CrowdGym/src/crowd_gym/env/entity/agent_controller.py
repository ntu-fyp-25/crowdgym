import atexit
from multiprocessing import shared_memory
import multiprocessing

import numpy as np
from crowd_gym.env.entity.agent import BaseAgent
from crowd_gym.env.entity.area_lookup import AgentProximityMap


class AgentController():
    '''
    This is more of a manager object, controlling the agent memory buffer and containing the agent objects.
    Update of the agent states are through the agents themselves.
    Contains a dictionary to find agents by id, and the spactial lookup object.
    '''
    def __init__(self, agent_class: type[BaseAgent] = BaseAgent):
        super().__init__()

        self.agent_class = agent_class
        self.agents: dict[int, BaseAgent] = dict()

        self.agent_lookup = AgentProximityMap()

        self.memory_arr: np.ndarray = None
        self._memory_shm: shared_memory.SharedMemory = None

        self.removed_agent_ids = list()                         # agent obj refs removed
        self._agents_to_despawn_list: list[BaseAgent] = []      # mark for removal from main lookup maps
        self._agents_just_despawned: list[BaseAgent] = []       # agents removed from main lookup maps

        self.spawned_agent_count = 0

    def _cleanup(self):
        '''
        Do not call this, this is an internal function for cleanup, call reset instead.
        '''

        # ensure this agent controller is on the main
        if multiprocessing.current_process().name != "MainProcess":
            return
        
        # check there is a mem array
        if self._memory_shm is None:
            return

        # try to cleanup
        try:
            self._memory_shm.close()
            self._memory_shm.unlink()
            self._memory_shm = None
            self.memory_arr = None
            print(f"Freed shared memory")

        except FileNotFoundError:
            pass  # already freed

    # =======================
    # Functions
    # =======================

    def reset(self, num_planes: int):
        '''
        Used to free the agent memory buffer.
        '''
        self._cleanup()
        atexit.unregister(self._cleanup)

        self.agents.clear()

        self.removed_agent_ids.clear()
        self._agents_to_despawn_list.clear()
        self._agents_just_despawned.clear()

        self.spawned_agent_count = 0

        self.agent_lookup.set_num_planes(num_planes)
        self.agent_lookup.set_agents_iterator(self.get_agents())
    
    # =======================
    # Memory
    # =======================

    def set_shared_memory(self, shm: shared_memory.SharedMemory, shm_arr: np.ndarray):
        '''
        Used to set the shared memory buffer the agent controller is to manage / free.
        '''

        if self._memory_shm is not None:
            raise "Agent Controller Memory already set"

        self._memory_shm = shm
        self.memory_arr = shm_arr

        # Register cleanup once
        atexit.register(self._cleanup)

    def get_shared_memory(self):
        '''Get the shared memory array of size (N,x) where N is the num of spawned agents.'''
        return self.memory_arr[:self.spawned_agent_count]
    
    def overwrite_shared_memory(self, mem: np.ndarray):
        """Overwrite the shared memory array.

        Args:
            mem (np.ndarray): (N,x)
        """        
        self.memory_arr[:self.spawned_agent_count] = mem

    def get_shared_memory_details(self):
        """Get the details of the shared memory buffer.

        Returns:
            tuple[str,shape,dtype]: The details needed to access the buffer as array through numpy.
        """        
        return self._memory_shm.name, self.memory_arr.shape, self.memory_arr.dtype
    
    # =======================
    # Agent counts
    # =======================

    def get_num_allocated_agents(self):
        '''
        Get the total number of rows of the shared memory array.
        '''
        return self.memory_arr.shape[0]

    def get_spawned_agent_count(self):
        '''
        Get the number of spawned agents.
        '''
        return self.spawned_agent_count

    def get_cur_agent_count(self):
        '''
        Get the current number of active agents in the environment.
        '''
        return len(self.agents)

    # =======================
    # Agent access
    # =======================

    def get_agent_dict(self):
        """Get a dictionary to lookup agents by their ID.

        Returns:
            dict[int, BaseAgent]: Map of agents by ID.
        """        
        return self.agents

    def get_agent_list(self):
        '''
        Get agents as a list, slower with index access.
        '''
        return list(self.agents.values())
    
    def get_agents(self):
        '''
        Get the agents as dict_values, faster and cheaper for iteration, no index access.
        '''
        return self.agents.values()

    def get_agent(self, agent_id: int):
        '''Get an agent by ID.'''
        return self.agents.get(agent_id, None)
  
    def get_active_agent_ids(self):
        '''Get the ids of the agents currently active.'''
        return self.agents.keys()

    def refresh_agent_lookup(self):
        '''Rebuild / refresh the spatial lookup for agents.'''
        self.agent_lookup.build_tree()

    def get_agent_lookup(self):
        '''Get the spatial lookup for agents.'''
        return self.agent_lookup
    
    # =======================
    # Agent Add
    # =======================

    def add_agent(self, uid: int, new_agent: BaseAgent):
        '''To add a new agent.'''
        self.agents[uid] = new_agent            # store to dict
        self.spawned_agent_count += 1

    # =======================
    # Agent Despawn
    # =======================

    def mark_agent_for_despawn(self, agent: BaseAgent):
        '''Helper to mark an agent to be despawned, will still be in environment until despawn_agents() is called.'''
        agent.mark_despawned()
        self._agents_to_despawn_list.append(agent)

    def despawn_agents(self):
        '''
        Disable agents marked for despawn, and remove the agents from the agent controller and environment.
        '''
        # despawn
        for agent in self._agents_to_despawn_list:
            self.remove_agent(agent)

        # clear list to despawn
        self._agents_just_despawned = self._agents_to_despawn_list
        self._agents_to_despawn_list = []

    def get_agents_marked_for_despawn(self):
        '''Get the agents currently marked to be despawned.'''
        return self._agents_to_despawn_list

    def get_agents_just_despawned(self):
        '''
        Returns list of agent objects that have just been despawned.
        '''
        return self._agents_just_despawned

    # =======================
    # Agent Remove Private do not use outside
    # =======================

    def remove_agent(self, agent: BaseAgent):
        '''Used to remove the agent from controller and environment.'''
        del self.agents[agent.get_id()]         # remove from dict
        self.removed_agent_ids.append(agent.get_id())

    def remove_agent_by_id(self, agent_id: int):
        '''Used to remove the agent from controller and environment.'''
        agent = self.agents.get(agent_id, None)
        assert agent is not None, "Agent already removed"
        self.remove_agent(agent)

    def get_removed_agent_ids(self):
        '''Get the ids of the agents removed.'''
        return self.removed_agent_ids

    def clear_removed_agent_ids(self):
        '''Clear the list of the agent ids that have been removed.'''
        self.removed_agent_ids.clear()



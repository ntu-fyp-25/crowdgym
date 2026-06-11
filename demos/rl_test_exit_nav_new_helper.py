from collections import defaultdict
from typing import Callable

from crowd_gym.env.entity.agent_journey_director import AgentJourneyDirector
import numpy as np
import torch
import torch.nn as nn
from crowd_gym.common.utils import util_create_bounding_box
from crowd_gym.env.entity.agent import BaseAgent
from crowd_gym.env.entity.path_planning_dataclasses import PathPlanRequest
from crowd_gym.env.environment import CrowdSimEnv
from crowd_gym.env.map.plane import BasePlane
from crowd_gym.env.map.zone_and_point import ExitPoint, ExitZone
from crowd_gym.learning.observation_interface import ObsModuleInterface
from crowd_gym.learning.reward_interface import RewardModuleInterface
from crowd_gym.sim_models.collision_free_speed_model_wrapper import CollisionFreeSpeed_SimulationModel
from crowd_gym.sim_models.force_model_wrapper import SocialForce_SimulationModel

# =======================================================
# Helper
# =======================================================

def extract_exits(plane: BasePlane) -> tuple[list[ExitZone | ExitPoint], list[float]]:
    exit_objs = [obj for obj in plane.get_zones() if isinstance(obj, ExitZone) or isinstance(obj, ExitPoint)]
    exit_sizes = []
    for exit_obj in exit_objs:
        if isinstance(exit_obj, ExitZone):
            lower_x, lower_y, upper_x, upper_y = util_create_bounding_box(exit_obj.get_poly_points())
            exit_sizes.append(max(upper_x-lower_x, upper_y-lower_y))
        elif isinstance(exit_obj, ExitPoint):
            exit_sizes.append(exit_obj.get_radius() * 2)
        else:
            raise NotImplementedError
        
    return exit_objs, exit_sizes

# =======================================================
# Extend Director
# To ensure it does not distribute the journey
# so the RL model can distribute
# =======================================================

class AgentJourneyDirectorExtended(AgentJourneyDirector):
    def ensure_agents_have_path(self, agents, get_path_callback, obstacle_lookup = None):
        pass

    def distribute_journeys(self, agents):
        pass

# =======================================================
# Extend envrionment to handle actions differently
# =======================================================

class CrowdGymEnvExtended(CrowdSimEnv):
    '''
    This is a very simple extended env to train a RL model to get the agents to choose an exit in a N exit room.
    '''

    def __init__(self, 
        env_name, 
        rng_seed, 
        agent_journey_director,
        spawner,
        pathing_batch_size,
        max_iterations = 10000
    ):
        super().__init__(
            env_name=env_name, 
            rng_seed=rng_seed, 
            agent_journey_director=agent_journey_director, 
            spawner=spawner, 
            max_iterations=max_iterations,
            pathing_batch_size=pathing_batch_size
        )

        # overwrite action dim size
        self.RL_ACTION_DIM = 1

        # set sim model
        self.set_sim_model(
            CollisionFreeSpeed_SimulationModel()
        )

        # pathing handled by default path planner
        self.set_use_default_pathing(True)

    def reset(self, seed = None, options = dict()):
        # deafult reset
        obs = super().reset(seed, options)

        # extract the exits for the first plane
        self.exit_objs, _ = extract_exits(self.get_planes()[0])

        return obs

    # Overwrite the function on handling action
    def RL_take_action(self, action: np.ndarray | torch.Tensor):

        def _get_path(agent: BaseAgent, exit_idx: int):
            # get the exit
            exit_obj: ExitZone | ExitPoint = self.exit_objs[exit_idx]
            exit_coords = exit_obj.get_center_point()

            # make new path for the agent
            request = PathPlanRequest(
                agent_id=agent.get_id(),
                start_x=agent.x,
                start_y=agent.y,
                goal_x=exit_coords[0],
                goal_y=exit_coords[1],
                plane_num=agent.get_plane_to_use(),
                to_exit=True
            )
            self.get_new_path(request)

        def _update_exit_choice(agent: BaseAgent, new_exit_idx: int) -> bool:
            dd = agent.get_local_data_dict() # get data dict
            current_exit_idx = dd.get("current_exit_idx", -1) # get current exit
            exit_changed = (new_exit_idx != current_exit_idx) # check if exit changed

            dd["prev_exit_idx"] = current_exit_idx  # update exit selection
            dd["current_exit_idx"] = new_exit_idx   #

            if exit_changed:
                dd["num_switches"] = dd.get("num_switches", 0) + 1
            
            return exit_changed

        # get required controllers
        agent_controller = self.get_agent_controller() # get agent controller
        director = self.get_agent_journey_director()   # get agent journey director for path waypoint updater function

        # sanity check
        assert agent_controller.get_spawned_agent_count() == len(action), \
            f"Number of actions ({len(action)}) does not match number of agents spawned ({agent_controller.get_spawned_agent_count()})"
        
        # convert to np if is tensor
        if torch.is_tensor(action):
            action = action.detach().cpu().numpy()

        # loop through agents to set the path / exit choice
        for agent in agent_controller.get_agents():

            act = action[agent.get_id()]    # get action
            new_exit_idx = int(act)         # convert action to int (exit number)
            exit_changed = _update_exit_choice(agent, new_exit_idx) # save exit choice to agent

            # if exit changed, pathfind to new exit choice
            if exit_changed:
                _get_path(agent, new_exit_idx)
                
            # else continue to current exit choice
            else:
                director.update_current_waypoint(
                    agent=agent,
                    obstacle_lookup=self.get_obstacle_lookup()
                )
            
        self.get_new_path_flush()   # make sure to pass the path plan requests to planner
        self.assign_queued_paths()  # give the path to each agent

        self.sim_step(increment_iter=False, call_post_step=False) # update position + handle exit / stairs using simulation model

# =======================================================
# Observation plugins
# =======================================================

class ExitObsModule(ObsModuleInterface):
    '''
    An observation module to create the observations of the K nearest neighbour agent states.
    '''
    def __init__(
        self,
    ):
        super().__init__()
        self.OBS_STATE_FEATURE_SIZE = 10
        self.exit_objs = None

    def set_exit_objs(self, exit_objs: list[ExitZone | ExitPoint], exit_sizes: list[float]):
        self.exit_objs = exit_objs
        self.exit_sizes = exit_sizes
        self.num_exits_to_observe = len(exit_objs)

        # ------------------------------
        # compute exit sizes
        # ------------------------------
        self._MAX_EXIT_SIZE = max(self.exit_sizes)
        self._norm_exit_sizes = [
            np.clip(size / self._MAX_EXIT_SIZE, 0, 1)
            for size in self.exit_sizes
        ]

        self._mean_norm_exit_size = np.mean(self._norm_exit_sizes)

        self._relative_exit_sizes = [
            s - self._mean_norm_exit_size
            for s in self._norm_exit_sizes
        ]

    def compute(
        self, 
        env: CrowdSimEnv
    ) -> dict[str, torch.Tensor]:
        
        # sanity check
        assert isinstance(env, CrowdSimEnv)

        # get agent and numbers
        agent_controller = env.get_agent_controller()
        agents = agent_controller.get_agents()
        num_spawned_agents = agent_controller.get_spawned_agent_count()
        num_active_agents = agent_controller.get_cur_agent_count()

        # calculate time progression
        time_progression = env.get_current_iter() / env.get_max_iterations()

        # create return tensor
        obs_arr = np.zeros(
            (num_spawned_agents, self.num_exits_to_observe, self.OBS_STATE_FEATURE_SIZE),
            dtype=np.float32
        )
        mask = np.zeros(
            (num_spawned_agents),
            dtype=np.bool
        )

        # ------------------------------
        # precompute distances
        # ------------------------------
        exit_to_agent_distances_dict = dict()
        agent_to_exit_distances_dict = defaultdict(list)

        for exit_idx, (exit_obj, exit_size) in enumerate(zip(self.exit_objs, self.exit_sizes)):
            
            # for typing
            exit_obj: ExitZone | ExitPoint = exit_obj
            
            exit_to_agent_distances_list = []

            exit_obj_pt = np.asarray(exit_obj.get_center_point())
            for agent in agents:
                # calc distance
                rel_vec = exit_obj_pt - agent.pos
                dist = abs(rel_vec[0]) + abs(rel_vec[1])    # manhat dist for speed
                # for exit, add dist to agent
                exit_to_agent_distances_list.append(
                    (dist, agent)
                )
                # for agent, add dist to exit
                agent_to_exit_distances_dict[agent.get_id()].append((dist, exit_obj, exit_idx))
            
            # sort for each exit
            exit_to_agent_distances_list.sort(key=lambda x: x[0])

            # store exit dist to each agent in dicct
            exit_to_agent_distances_dict[exit_obj.get_name()] = exit_to_agent_distances_list

        # ------------------------------
        # compute exit choice commitments
        # ------------------------------
        
        exit_commitments = [0 for _ in range(self.num_exits_to_observe)]
        for agent in agents:
            dd = agent.get_local_data_dict()
            commited_exit_idx = dd.get("current_exit_idx", -1)
            if commited_exit_idx == -1:
                continue
            exit_commitments[commited_exit_idx] += 1
        exit_commitments = [x / max(1, num_active_agents) for x in exit_commitments]
        mean_commitment = np.mean(exit_commitments)

        # ------------------------------
        # compute exit observations
        # ------------------------------

        _CONGESTION_MAX = (1 / 10) * num_spawned_agents
        _MAX_DIST_TO_EXIT = 50

        for agent in agents:

            # get dist to each exit
            dist_to_exits: list[tuple[float, ExitZone | ExitPoint, int]] = agent_to_exit_distances_dict[agent.get_id()]

            # get agent data dict
            dd = agent.get_local_data_dict()
            obs_congestion_amts = dd.setdefault("observed_congestions", [0 for _ in range(self.num_exits_to_observe)])
            assert obs_congestion_amts is not None

            # Pass 1
            # calculate the congestion
            congestion_per_exit = [None for _ in range(self.num_exits_to_observe)]
            for dist, exit_obj, exit_idx in dist_to_exits:
                # compute congestion
                congestion_amt = 0
                congestion_count = 0

                exit_to_agent_dists = exit_to_agent_distances_dict[exit_obj.get_name()]
                dist_to_exit = 0
                for other_agent_dist, other_agent in exit_to_agent_dists:
                    if other_agent == agent:
                        dist_to_exit = dist
                        break
                    congestion_amt += 1 / (other_agent_dist + 1)
                    congestion_count += 1
                
                congestion_per_exit[exit_idx] = (congestion_amt, congestion_count, dist_to_exit)

            # compute normalized congestion scores
            norm_congestion_scores = [
                1 - np.clip(amt / _CONGESTION_MAX, 0, 1)
                for amt, _, _ in congestion_per_exit
            ]
            mean_norm_congestion = np.mean(norm_congestion_scores)

            # compute normalized distance scores
            norm_dist_scores = [
                1 - np.clip(d / _MAX_DIST_TO_EXIT, 0, 1)
                for _, _, d in congestion_per_exit
            ]
            mean_norm_dist = np.mean(norm_dist_scores)

            # Pass 2
            # build the individual observation for each exit
            for dist, exit_obj, exit_idx in dist_to_exits:
                
                # get observed congestions
                congestion_amt, congestion_count, dist_to_exit = congestion_per_exit[exit_idx]

                # compute whether the exit is the current commited one
                dd = agent.get_local_data_dict()
                committed = (exit_idx == dd.get("current_exit_idx", -1))

                # get row idx
                row_idx = agent.get_id()

                # store 
                row = obs_arr[row_idx][exit_idx]
                row[0] = norm_congestion_scores[exit_idx]                               # observed congestion amt
                row[1] = 1 - np.clip(congestion_count / num_active_agents, 0, 1)        # observed congestion by num of agents
                row[2] = norm_dist_scores[exit_idx] - mean_norm_dist                    # relative dist to exit
                row[3] = self._norm_exit_sizes[exit_idx]                                # absolute exit size
                row[4] = committed                                                      # whether currently commiting to this exit
                row[5] = norm_congestion_scores[exit_idx] - mean_norm_congestion        # relative congestion
                row[6] = exit_commitments[exit_idx] - mean_commitment                   # relative commitment count
                row[7] = self._norm_exit_sizes[exit_idx] - self._mean_norm_exit_size    # relative exit size
                row[8] = norm_dist_scores[exit_idx]                                     # abs dist to exit
                row[9] = time_progression                                               # iter progression wrt max iter

                # store congestion in dd
                obs_congestion_amts[exit_idx] = 1 - np.clip(congestion_amt / _CONGESTION_MAX, 0, 1)

                # mask
                mask[row_idx] = 1

        return {
            "exit_obs": torch.from_numpy(obs_arr),
            "mask": torch.from_numpy(mask),
        }
      
# =======================================================
# Reward plugins
# =======================================================

class RewardExitModule(RewardModuleInterface):
    def __init__(
        self,
        max_iter: int,
        get_iter_callback: Callable[[None], int],
        exit_reward = 300.0,
        failure_to_exit_penalty = -100.0,
        time_penalty = -1.0,
    ):
        super().__init__()
        self.max_iter = max(1, max_iter)
        self.get_iter_callback = get_iter_callback
        self.exit_reward = exit_reward
        self.failure_to_exit_penalty = failure_to_exit_penalty
        self.time_penalty = time_penalty

    def compute(
        self, 
        agent: BaseAgent,
        env: CrowdSimEnv
    ) -> float:

        if not agent.is_enabled():
            return self.exit_reward

        if env.get_current_iter() == env.get_max_iterations():
            return self.failure_to_exit_penalty
        
        return self.time_penalty


class RewardExitChoiceSwitchModule(RewardModuleInterface):
    def __init__(
        self,
        max_iter: int,
        get_iter_callback: Callable[[None], int],
        switch_penalty = -30.0,
        alpha = 0.5
    ):
        super().__init__()
        self.max_iter = max(1, max_iter)
        self.get_iter_callback = get_iter_callback
        self.switch_penalty = switch_penalty
        self.alpha = alpha

    def compute(
        self, 
        agent: BaseAgent,
        env: CrowdSimEnv
    ) -> float:
        
        # get data dict
        dd = agent.get_local_data_dict()

        # get current and prev exit choice
        current_idx = dd.get("current_exit_idx", -1)
        prev_idx = dd.get("prev_exit_idx", -1)

        # get number of swithces
        num_swithces = dd.get("num_switches", 0)
        
        # ensure not the start
        if prev_idx == -1:
            return 0
        
        # penalty for switching
        if current_idx != prev_idx:
            return self.switch_penalty * (1 + self.alpha * num_swithces)
        
        return 0

# OFFED
class RewardExitChoiceModule(RewardModuleInterface):
    def __init__(
        self,
        congestion_penalty_coeff = -1.0,
        exit_size_reward_coeff = 1.0,
    ):
        super().__init__()
        self.congestion_penalty_coeff = congestion_penalty_coeff
        self.exit_size_reward_coeff = exit_size_reward_coeff

    def set_exit_objs(self, exit_objs: list[ExitZone | ExitPoint], exit_sizes: list[float]):
        self.exit_objs = exit_objs
        self.exit_sizes = exit_sizes
        self.num_exits_to_observe = len(exit_objs)
        self.max_exit_size = max(exit_sizes)

    def compute(
        self, 
        agent: BaseAgent,
        env: CrowdSimEnv
    ) -> float:
        
        return 0
        
        # get data dict
        dd = agent.get_local_data_dict()

        # get current exit choice
        current_exit_idx = dd.get("current_exit_idx", -1)
        if current_exit_idx == -1:
            return 0
        
        # get congestion
        congestion_list = dd.get("observed_congestions", None)
        congestion_penalty = self.congestion_penalty_coeff * congestion_list[current_exit_idx]

        # Exit size bias (constant per step)
        exit_size_norm = self.exit_sizes[current_exit_idx] / self.max_exit_size
        # penalty is negative, smaller for larger exits
        size_penalty = -self.exit_size_reward_coeff * (1.0 - exit_size_norm)

        return congestion_penalty + size_penalty
            
# =======================================================
# Models
# =======================================================

class ExitScoringModel(nn.Module):
    def __init__(
        self,
        exit_feature_size=10,
        embed_dim=32,
        num_heads=4,
        scorer_hidden_layers=[64, 32],
        temperature=1.0
    ):
        super().__init__()

        self.temperature = temperature

        # ---------------------------------
        # Exit embedding
        # ---------------------------------
        self.exit_embedding = nn.Sequential(
            nn.Linear(exit_feature_size, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU()
        )

        # ---------------------------------
        # Stage 1: Exit attention
        # ---------------------------------
        self.exit_attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            batch_first=True
        )

        # ---------------------------------
        # Stage 2: Agent attention
        # ---------------------------------
        self.agent_attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            batch_first=True
        )

        # ---------------------------------
        # Stage 3: Flexible Exit Scorer
        # ---------------------------------
        scorer_layers = []
        input_dim = embed_dim * 2

        for hidden_dim in scorer_hidden_layers:
            scorer_layers.append(nn.Linear(input_dim, hidden_dim))
            scorer_layers.append(nn.ReLU())
            input_dim = hidden_dim

        scorer_layers.append(nn.Linear(input_dim, 1))

        self.scorer = nn.Sequential(*scorer_layers)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, exit_obs, mask):
        """
        exit_obs: [B, N, E, F]
            B = batch size
            N = number of agents
            E = number of exits
            F = exit feature size

        mask: [B, N]
            1 = active agent
            0 = inactive agent

        returns:
            logits: [B, N, E]
        """

        # ---------------------------------
        # Initial shape
        # ---------------------------------
        B, N, E, F = exit_obs.shape
        # exit_obs: [B, N, E, F]

        # ---------------------------------
        # Mask inactive agents
        # ---------------------------------
        mask_expanded = mask.unsqueeze(-1).unsqueeze(-1)
        # mask:           [B, N]
        # after unsqueeze: [B, N, 1, 1]

        exit_obs = exit_obs * mask_expanded
        # exit_obs remains: [B, N, E, F]
        # but inactive agents are zeroed out

        # ---------------------------------
        # Stage 1: Exit attention (per agent)
        # ---------------------------------

        # Merge batch and agent dims so attention runs per-agent
        exit_obs = exit_obs.view(B * N, E, F)
        # exit_obs: [B*N, E, F]

        # Exit embedding MLP
        exit_embed = self.exit_embedding(exit_obs)
        # exit_embed: [B*N, E, H]
        # H = embed_dim

        # Self-attention over exits
        exit_embed, _ = self.exit_attention(
            exit_embed,  # query  [B*N, E, H]
            exit_embed,  # key    [B*N, E, H]
            exit_embed   # value  [B*N, E, H]
        )
        # exit_embed: [B*N, E, H]
        # (multi-head attention internally splits H into heads,
        # but output is projected back to H)

        # Restore batch and agent dimensions
        exit_embed = exit_embed.view(B, N, E, -1)
        # exit_embed: [B, N, E, H]

        # ---------------------------------
        # Pool exits → per-agent embedding
        # ---------------------------------

        agent_embed = exit_embed.mean(dim=2)
        # Mean over exits dimension (E)
        # agent_embed: [B, N, H]

        # ---------------------------------
        # Stage 2: Agent attention (global)
        # ---------------------------------

        agent_embed, _ = self.agent_attention(
            agent_embed,  # query  [B, N, H]
            agent_embed,  # key    [B, N, H]
            agent_embed   # value  [B, N, H]
        )
        # agent_embed: [B, N, H]
        # Agents attend to other agents globally

        # ---------------------------------
        # Broadcast global context back to exits
        # ---------------------------------

        global_context = agent_embed.unsqueeze(2)
        # [B, N, 1, H]

        global_context = global_context.expand(-1, -1, E, -1)
        # [B, N, E, H]
        # Now each exit for an agent gets that agent's global context

        # ---------------------------------
        # Concatenate exit + global context
        # ---------------------------------

        combined = torch.cat([exit_embed, global_context], dim=-1)
        # exit_embed:     [B, N, E, H]
        # global_context: [B, N, E, H]
        # combined:       [B, N, E, 2H]

        # ---------------------------------
        # Score exits
        # ---------------------------------

        logits = self.scorer(combined)
        # scorer input:  [B, N, E, 2H]
        # scorer output: [B, N, E, 1]

        logits = logits.squeeze(-1)
        # logits: [B, N, E]

        logits = logits / self.temperature
        # temperature scaling (no shape change)

        return logits


class ExitScoringCritic(nn.Module):
    def __init__(
        self,
        exit_feature_size=10,
        embed_dim=32,
        num_heads=4,
        value_layers=[64, 32]
    ):
        super().__init__()

        # ---------------------------------
        # Exit embedding
        # ---------------------------------
        self.exit_embedding = nn.Sequential(
            nn.Linear(exit_feature_size, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU()
        )

        # ---------------------------------
        # Stage 1: Exit-level attention
        # ---------------------------------
        self.exit_attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            batch_first=True
        )

        # ---------------------------------
        # Stage 2: Agent-level attention
        # ---------------------------------
        self.agent_attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            batch_first=True
        )

        # ---------------------------------
        # Value head
        # ---------------------------------
        value_modules = []
        in_dim = embed_dim

        for hidden_dim in value_layers:
            value_modules.append(nn.Linear(in_dim, hidden_dim))
            value_modules.append(nn.ReLU())
            in_dim = hidden_dim

        value_modules.append(nn.Linear(in_dim, 1))
        self.value_head = nn.Sequential(*value_modules)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, exit_obs: torch.Tensor, mask: torch.Tensor):
        """
        exit_obs: [B, N, E, F]
        mask:     [B, N]
        returns:  state_value [B, N]
        """

        if exit_obs.dim() == 3:
            exit_obs = exit_obs.unsqueeze(0)
            mask = mask.unsqueeze(0)

        B, N, E, F = exit_obs.shape

        # ---------------------------------
        # Mask inactive agents
        # ---------------------------------
        mask_expanded = mask.unsqueeze(-1).unsqueeze(-1)
        exit_obs = exit_obs * mask_expanded

        # ---------------------------------
        # Stage 1: Exit-level attention
        # ---------------------------------
        exit_obs = exit_obs.view(B * N, E, F)

        exit_embed = self.exit_embedding(exit_obs)   # [B*N, E, H]

        exit_embed, _ = self.exit_attention(
            exit_embed, exit_embed, exit_embed
        )

        exit_embed = exit_embed.view(B, N, E, -1)    # [B, N, E, H]

        # ---------------------------------
        # Pool exits → per-agent embedding
        # ---------------------------------
        agent_embed = exit_embed.mean(dim=2)         # [B, N, H]

        # ---------------------------------
        # Stage 2: Agent-level global attention
        # ---------------------------------
        agent_embed, _ = self.agent_attention(
            agent_embed, agent_embed, agent_embed
        )                                            # [B, N, H]

        # ---------------------------------
        # Predict per-agent values
        # ---------------------------------
        value = self.value_head(agent_embed).squeeze(-1)  # [B, N]

        # Mask inactive agents to zero
        value = value * mask

        return value
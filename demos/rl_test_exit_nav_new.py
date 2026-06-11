
# stop torch RL warnings
import warnings

from crowd_gym.env.entity.agent_journeys import AgentJourneys
warnings.filterwarnings("ignore", module="torchrl")
warnings.filterwarnings("ignore", category=FutureWarning)

import copy
from enum import Enum
import json
import os
import random
import statistics
import time
import numpy as np

from crowd_gym.render.renderer import RendererDefault
from tensordict import TensorDict
import torch
from torchrl.objectives import A2CLoss
from torchrl.data import ReplayBuffer, LazyTensorStorage, SamplerWithoutReplacement
from tensordict.nn import TensorDictModule
from torchrl.modules import ProbabilisticActor

from crowd_gym.env.entity.agent_controller import AgentController
from crowd_gym.env.entity.agent_type import AgentType
from crowd_gym.env.entity.spawner import Spawner
from crowd_gym.env.map.zone_and_point import ExitPoint, ExitZone
from crowd_gym.learning import rl_helper
from crowd_gym.learning.observations import ObservationBuilder
from crowd_gym.learning.rewards import RewardBuilder
from crowd_gym.saving.saving import RunSaver
from rl_test_exit_nav_new_helper import AgentJourneyDirectorExtended, ExitScoringCritic, ExitScoringModel, RewardExitChoiceSwitchModule, RewardExitModule, extract_exits
from rl_test_exit_nav_new_helper import CrowdGymEnvExtended, ExitObsModule
from scene_create_helper import make_plane_with_4_exits_new

# =======================================================
# Main function
# =======================================================

# enum to handle what this training script is doing
class Stages(Enum):
    BRUTE = 0
    TRAIN = 1
    TEST = 2

def main():
    
    # make paths to save
    SIM_REPLAY_PATH = "model_checkpoints/rl_test_exit_nav_new_sim.sqlite"
    BRUTE_REPLAY_PATH = "model_checkpoints/rl_test_exit_nav_new_brute.sqlite"
    MODEL_DIR = "model_checkpoints"

    # ==============================================================================
    # Init const and env
    # ==============================================================================

    MAX_AGENT_COUNT = 1000      # max agent count to spawn for training
    ROLLOUT_STEPS = 4000        # max iters per epoch for training
    SIM_MAX_STEPS = 4000        # max iters for simulating with the model
    SAVE_EVERY = 1              # save after X epochs
    UPDATES_PER_SECOND = 25     # determines step delta time

    COMBINE_LR = 1e-4           # learning rate of actor and critic

    INITIAL_ENTROPY = 0.2
    FINAL_ENTROPY = 0.01
    DECAY_EPOCHS = 1000

    CRITIC_COEFF = 0.5
    BUFFER_SIZE = 300_000       # space allocated to store the step data
    GAMMA = 0.99

    random_seed = None
    rng = random.Random(random_seed)

    # ------------------------
    STAGE: Stages = Stages.TEST    # modify for train / sim / brute force

    LOCK_TO_FIRST_TRAIN = False    # whether to lock to first exit
    LOCK_TO_FIRST_TEST = False     # whether to lock to first exit
    LOCK_TO_FIRST_FOR_TRAIN = -1   # how many epochs to lock to the first exit, -1 to disable
    
    LOCK_EXIT_TRAIN = True         # whether to lock exit for training
    LOCK_EXIT_TEST = True          # whether to lock exit for test

    LOCK_COOLDOWN = 90             # how long of a cooldown between unlock (model deciding exit choice)
    # ------------------------

    is_random_agent_count = False
    default_agent_count = 40
    RANDOM_AGENT_COUNT_RANGE = [default_agent_count, MAX_AGENT_COUNT]
    
    is_random_door_sizes = True
    RANDOM_DOOR_SIZE_RANGE = [1.0 + 0.2 * i for i in range(6)]
    default_door_sizes = [1, 1.2, 1.5, 2.0]

    is_random_exit_count = False
    DEFAULT_EXIT_COUNT = 4
    RANDOM_EXIT_COUNT_RANGE = [3, 4]

    # create spawner
    spawner = Spawner()

    # create environment
    env = CrowdGymEnvExtended(
        env_name="rl_test_exit_nav_new",
        rng_seed=42,
        pathing_batch_size=100,
        agent_journey_director=AgentJourneyDirectorExtended(    # just for the class function to update waypoint
            journeys=AgentJourneys()
        ),
        spawner=spawner
    )
    # set env FPS (delta time per step)
    env.set_updates_per_second(UPDATES_PER_SECOND)
    # set multiprocessing
    env.set_number_of_pathing_workers(2)

    # helper to make the 
    def create_plane():
        # make plane
        env.clear_planes()

        if is_random_agent_count:
            agent_count = rng.randint(*RANDOM_AGENT_COUNT_RANGE)
        else:
            agent_count = default_agent_count
        
        if is_random_exit_count:
            num_exits = rng.uniform(*RANDOM_EXIT_COUNT_RANGE)
        else:
            num_exits = DEFAULT_EXIT_COUNT

        if is_random_door_sizes:
            exit_sizes = [rng.choice(RANDOM_DOOR_SIZE_RANGE) for _ in range(4)]
        else:
            exit_sizes = default_door_sizes

        plane0 = make_plane_with_4_exits_new(env, spawner, AgentJourneys(), "plane0", agent_count, door_sizes=exit_sizes, num_exits=num_exits)

        return plane0
    
    # ==============================================================================
    # Agent types
    # ==============================================================================

    # add spawn type
    spawner.add_agent_type(
        agent_type=AgentType(), # Default
    )

    # ==============================================================================
    # Helpers
    # ==============================================================================

    def reset_env():
        '''Helper to reset and set the seed'''
        if random_seed is None:
            seed = rng.randint(0, int(1e9))
            print(f"Seed: {seed}")
            return env.reset(seed=seed)
        print(f"Set constant seed of: {random_seed}")
        return env.reset(seed=random_seed)

    def mark_exit_use(
        agent_cont: AgentController, 
        exit_objs: list[ExitPoint | ExitZone], 
        exit_used_count: list[int],
        exit_used_times: list[list[int]]
    ):
        '''
        Helper to mark which exit is used for each agent.
        '''
        cur_iter = env.get_current_iter()
        for agent in agent_cont.get_agents_just_despawned():
            closest_dist = 1e9
            closest_idx = 0
            for exit_idx, exit_obj in enumerate(exit_objs):
                dist = np.linalg.norm(agent.pos - exit_obj.get_center_point())
                if dist < closest_dist:
                    closest_dist = dist
                    closest_idx = exit_idx
            exit_used_count[closest_idx] += 1
            exit_used_times[closest_idx].append(cur_iter)

    def print_exit_use(exit_used_count: list[int], exit_sizes: list[float], exit_used_times: list[list[int]]):
        '''Helper to print the exit use split.'''
        print("Exit Usage: ", exit_used_count)
        print("Exit Sizes: ", exit_sizes)
        for i, times in enumerate(exit_used_times):
            
            if len(times) == 0:
                print(f"Exit {i} not used")
                continue

            data = np.array(times)
            mean = data.mean()
            std = data.std()
            minimum = data.min()
            maximum = data.max()

            print(f"Exit {i} -> mean={mean:.2f}, std={std:.2f}, min={minimum:.2f}, max={maximum:.2f}, count={len(times)}")
            # print(times)

    def get_time_stats(times_per_exit: list[list[int]]):
        '''Helper to print the max and mean time step for all agents to exit.'''
        all_times = [t for times in times_per_exit for t in times]
        return {
            "max_time": max(all_times) if all_times else None,
            "mean_time": statistics.mean(all_times) if all_times else None,
        }

    # ==============================================================================
    # create builders
    # ==============================================================================

    # create observation builder
    obs_builder = ObservationBuilder()
    obs_exit_plugin = ExitObsModule()
    obs_builder.add_module(obs_exit_plugin)

    # create reward builder
    reward_builder = RewardBuilder()

    reward_exit_module = RewardExitModule(
        max_iter=ROLLOUT_STEPS,
        get_iter_callback=env.get_current_iter
    )
    reward_builder.add_module(reward_exit_module)

    reward_exit_choice_switch_module = RewardExitChoiceSwitchModule(
        max_iter=ROLLOUT_STEPS,
        get_iter_callback=env.get_current_iter
    )
    reward_builder.add_module(reward_exit_choice_switch_module)

    # add to env
    env.set_rl_observation_builder(obs_builder)
    env.set_rl_reward_builder(reward_builder)

    # ==============================================================================
    # Training loop - Init Model
    # ==============================================================================

    model = ExitScoringModel()
    critic = ExitScoringCritic()

    model_td = TensorDictModule(
        model,
        in_keys=["exit_obs", "mask"],
        out_keys=["logits"]
    )

    model_pa = ProbabilisticActor(
        module=model_td,
        in_keys=["logits"],
        out_keys=["action"],
        distribution_class=torch.distributions.Categorical,
        return_log_prob=True,
    )

    critic_td = TensorDictModule(
        module=critic,
        in_keys=["exit_obs", "mask"],
        out_keys=["state_value"],
    )

    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(critic.parameters()),
        lr=COMBINE_LR,
    )

    cur_epoch = rl_helper.load_latest_checkpoint_a2c(
        model,
        critic,
        optimizer,
        checkpoint_dir=MODEL_DIR
    )

    progress = min(cur_epoch / DECAY_EPOCHS, 1.0)
    entropy_coeff = INITIAL_ENTROPY + progress * (FINAL_ENTROPY - INITIAL_ENTROPY)

    a2c_loss = A2CLoss(
        actor_network=model_pa,
        critic_network=critic_td,
        entropy_bonus=True,
        entropy_coeff=entropy_coeff,
        critic_coeff=CRITIC_COEFF
    )
    a2c_loss.make_value_estimator(gamma=GAMMA)

    # ======================================

    def train_step(
        buffer: ReplayBuffer
    ) -> None:
        """
        Helper to do the training / back propogation

        Args:
            buffer (ReplayBuffer): The replay buffer is just to simple store the data, not for PPO.
        """        
        # get batch
        batch = buffer.sample(len(buffer))
        print("buffer len", len(buffer))

        # compute advantages first
        with torch.no_grad():
            a2c_loss.value_estimator(batch, time_dim=None)

            batch.set(
                "advantage",
                batch["advantage"].unsqueeze(-1)
            )

        # normalize advantage
        adv = batch["advantage"]
        batch["advantage"] = (adv - adv.mean()) / (adv.std() + 1e-8)

        # ============================================
        # Get losses + backprop
        # ============================================    

        loss_td = a2c_loss(batch)
        actor_loss = loss_td["loss_objective"]
        critic_loss = loss_td["loss_critic"]
        entropy = loss_td.get("loss_entropy", 0.0)

        total_loss = actor_loss + critic_loss

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        return {
            "actor_loss": actor_loss.item(),
            "critic_loss": critic_loss.item(),
            "entropy": entropy.item() if isinstance(entropy, torch.Tensor) else entropy
        }
        
    # ============================================================
    # Train Function
    # ============================================================

    def train():
        actual_epoch_num = cur_epoch
        print(f"\n\nEpoch: {actual_epoch_num}")

        # -------------------------------
        # Setup environment
        # -------------------------------
        plane = create_plane()
        exit_objs, exit_sizes = extract_exits(plane)
        obs_exit_plugin.set_exit_objs(exit_objs, exit_sizes)

        cur_obs: dict = reset_env()
        assert isinstance(cur_obs, dict)
        agent_cont = env.get_agent_controller()
        MAX_AGENTS = agent_cont.get_spawned_agent_count()

        cur_done = torch.zeros(MAX_AGENTS, dtype=torch.bool)
        replay_buffer = ReplayBuffer(
            storage=LazyTensorStorage(BUFFER_SIZE),
            sampler=SamplerWithoutReplacement(shuffle=False)
        )

        save_this_epoch = actual_epoch_num % SAVE_EVERY == 0
        exit_used_count = [0 for _ in range(4)]
        exit_used_times = [[] for _ in range(4)]
        sim_start_time = time.time()

        # -------------------------------
        # Macro buffers (per-agent reward accumulation)
        # -------------------------------
        macro_reward = torch.zeros(MAX_AGENTS)
        macro_length = torch.zeros(MAX_AGENTS)
        macro_active = torch.zeros(MAX_AGENTS, dtype=torch.bool)
        macro_action = torch.zeros(MAX_AGENTS, dtype=torch.int)

        # -------------------------------
        # Transition saving helper (centralized)
        # -------------------------------
        def save_transition(
            cur_obs: dict[str, torch.Tensor], 
            rewards: torch.Tensor, 
            cur_done: torch.Tensor, 
            next_obs: dict[str, torch.Tensor], 
            next_done: torch.Tensor
        ):
            
            # nromalize rewards
            rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-6)

            data = {
                "exit_obs": cur_obs["exit_obs"].clone(),    # [N, E, F]
                "mask": cur_obs["mask"].clone(),            # [N]
                "done": cur_done.clone(),
                "action": cur_obs["action"].clone(),        # [N]
                "action_log_prob": cur_obs["action_log_prob"].clone(),  # [N]
                "next": {
                    "exit_obs": next_obs["exit_obs"].clone(),
                    "mask": next_obs["mask"].clone(),
                    "reward": rewards.clone(),              # [N]
                    "done": next_done.clone(),              # [N]
                }
            }
            step_td = TensorDict(data, batch_size=[])
            replay_buffer.add(step_td)

        # -------------------------------
        # Simulation loop
        # -------------------------------
        print("Training Simulation...")
        print(f"Number of rollout steps: {ROLLOUT_STEPS}")

        for i in range(ROLLOUT_STEPS):

            assert env.get_current_iter() == i, "iter count desynced"

            # -------------------------------
            # Determine decision step
            # -------------------------------
            if not LOCK_EXIT_TRAIN:
                is_decision_step = True

            elif LOCK_TO_FIRST_TRAIN or cur_epoch < LOCK_TO_FIRST_FOR_TRAIN:
                # forced to first step
                is_decision_step = (i == 0)

            else:
                # cooldown logic
                is_decision_step = (i % LOCK_COOLDOWN == 0)

            # -------------------------------
            # Forward pass only if needed
            # -------------------------------
            if is_decision_step:
                N = cur_obs["exit_obs"].shape[0]

                # build TensorDict for centralized batch
                cur_obs_td = TensorDict({
                    "exit_obs": cur_obs["exit_obs"].unsqueeze(0),  # [1, N, E, F]
                    "mask": cur_obs["mask"].unsqueeze(0)           # [1, N]
                }, batch_size=[1])

                td_out = model_pa(cur_obs_td)

                # squeeze batch dim: [1, N] -> [N]
                action = td_out["action"].squeeze(0)
                log_prob = td_out["action_log_prob"].squeeze(0)

                # update obs dict for environment step
                cur_obs["action"] = action
                cur_obs["action_log_prob"] = log_prob

                # save actions
                macro_action = action.clone()

            else:
                # -------------------------------
                # Lock previous macro action
                # -------------------------------
                action = macro_action.clone()         # reuse previous macro action
                cur_obs["action"] = action
                if "action_log_prob" not in cur_obs:
                    cur_obs["action_log_prob"] = torch.zeros_like(action, dtype=torch.float)

            # -------------------------------
            # Environment step
            # -------------------------------
            next_obs, rewards, terminated_agents, truncated_agents, info = env.step(action)
            done = terminated_agents | truncated_agents

            # -------------------------------
            # Accumulate per-agent discounted rewards
            # -------------------------------
            for agent in agent_cont.get_agents():
                idx = agent.get_id()
                if not done[idx]:  # only active agents
                    macro_reward[idx] += (GAMMA ** macro_length[idx]) * rewards[idx]
                    macro_length[idx] += 1.0
                    macro_active[idx] = True

            # -------------------------------
            # Save centralized transition if decision step or env termination
            # -------------------------------
            if is_decision_step or info["env_terminated"] or info["env_truncated"]:
                save_transition(cur_obs, macro_reward, cur_done, next_obs, done)

                # reset macro rewards after saving
                macro_reward[:] = 0.0
                macro_length[:] = 0.0
                macro_active[:] = False

            # -------------------------------
            # Update state
            # -------------------------------
            cur_obs = next_obs
            cur_done = done

            # track exit usage
            mark_exit_use(agent_cont, exit_objs, exit_used_count, exit_used_times)

            if info["env_terminated"] or info["env_truncated"]:
                print(f"Epoch {actual_epoch_num} Done at step {i+1}")
                break

        # -------------------------------
        # End-of-episode: flush remaining macro rewards
        # -------------------------------
        if macro_active.any():
            # ensure cur_obs has action/log_prob
            if "action" not in cur_obs:
                cur_obs["action"] = torch.zeros(MAX_AGENTS, dtype=torch.long, device=cur_obs["exit_obs"].device)
            if "action_log_prob" not in cur_obs:
                cur_obs["action_log_prob"] = torch.zeros(MAX_AGENTS, dtype=torch.float, device=cur_obs["exit_obs"].device)

            save_transition(cur_obs, macro_reward, cur_done, cur_obs, cur_done)

        sim_time_taken = time.time() - sim_start_time
        print(f"Simulation took: {sim_time_taken}s")
        print(f"Num agents still in env: {agent_cont.get_cur_agent_count()} / {MAX_AGENTS}")
        print_exit_use(exit_used_count, exit_sizes, exit_used_times)

        # -------------------------------
        # Train centralized A2C
        # -------------------------------
        info = train_step(buffer=replay_buffer)
        info["time_taken"] = sim_time_taken
        print(f"A2C update: {info}")

        time_stats = get_time_stats(exit_used_times)
        info["max_time"] = time_stats["max_time"]
        info["mean_time"] = time_stats["mean_time"]
        print("Stats: ", time_stats)

        # -------------------------------
        # Save checkpoint
        # -------------------------------
        if save_this_epoch:
            rl_helper.save_checkpoint_ac2(
                actual_epoch_num,
                model, critic,
                optimizer,
                info,
                checkpoint_dir=MODEL_DIR
            )

        # cleanup
        del replay_buffer

    # ======================================
    # Test
    # ======================================

    def test():

        # create plane + add spawn count
        plane = create_plane()

        # set exit obs
        exit_objs, exit_sizes = extract_exits(plane)
        obs_exit_plugin.set_exit_objs(exit_objs, exit_sizes)

        # reset env
        cur_obs: dict = reset_env()
        assert isinstance(cur_obs, dict)

        # start saver
        saver = RunSaver(env, SIM_REPLAY_PATH)
        saver.start("Attention model")   # start replay saver

        # get agent controller
        agent_cont = env.get_agent_controller()

        # init structures
        exit_used_count = [0 for _ in range(4)]
        exit_used_times = [[] for _ in range(4)]
        macro_action = torch.zeros(agent_cont.get_spawned_agent_count(), dtype=torch.int)

        # start timer
        sim_start_time = time.time()

        # ==========================================
        # Simulate
        # ==========================================

        print("Simulating for test...")
        for i in range(SIM_MAX_STEPS):

            # -------------------------------
            # Determine decision step
            # -------------------------------
            if not LOCK_EXIT_TEST:
                is_decision_step = True

            elif LOCK_TO_FIRST_TEST:
                # forced to first step
                is_decision_step = (i == 0)

            else:
                # cooldown logic
                is_decision_step = (i % LOCK_COOLDOWN == 0)

            # -------------------------------
            # Forward pass only if needed
            # -------------------------------
            if is_decision_step:
                N = cur_obs["exit_obs"].shape[0]

                # build TensorDict for centralized batch
                cur_obs_td = TensorDict({
                    "exit_obs": cur_obs["exit_obs"].unsqueeze(0),  # [1, N, E, F]
                    "mask": cur_obs["mask"].unsqueeze(0)           # [1, N]
                }, batch_size=[1])

                td_out = model_pa(cur_obs_td)

                # squeeze batch dim: [1, N] -> [N]
                action = td_out["action"].squeeze(0)
                log_prob = td_out["action_log_prob"].squeeze(0)

                # update obs dict for environment step
                cur_obs["action"] = action
                cur_obs["action_log_prob"] = log_prob

                # save actions
                macro_action = action.clone()

            else:
                # -------------------------------
                # Lock previous macro action
                # -------------------------------
                action = macro_action.clone()         # reuse previous macro action
                cur_obs["action"] = action
                if "action_log_prob" not in cur_obs:
                    cur_obs["action_log_prob"] = torch.zeros_like(action, dtype=torch.float)

            # -------------------------------
            # Environment step
            # -------------------------------
            next_obs, rewards, terminated_agents, truncated_agents, info = env.step(action)

            # save to replay file
            saver.log()

            # update obs
            cur_obs = next_obs

            # mark exit use count
            mark_exit_use(
                agent_cont=agent_cont,
                exit_objs=exit_objs,
                exit_used_count=exit_used_count,
                exit_used_times=exit_used_times
            )

            # check if done
            if info["env_terminated"] or info["env_truncated"]:
                break

        # print time taken to make all actions
        action_loop_time_taken = time.time() - sim_start_time
        print(f"Action Loop time: {action_loop_time_taken}s")
        print(f"Num agents still in env: {env.get_agent_controller().get_cur_agent_count()} / {env.get_agent_controller().get_spawned_agent_count()}")

        # save / close saver
        saver.stop()

        # print exit usage
        print_exit_use(exit_used_count, exit_sizes, exit_used_times)

    # ==============================================================================
    # Brute force / systematic analysis
    # ==============================================================================

    def brute_force():
        def load_completed_splits(path):
            completed = set()
            if not os.path.exists(path):
                return completed

            with open(path, "r") as f:
                for line in f:
                    record = json.loads(line)
                    completed.add(tuple(record["split"]))
            return completed

        def append_result(path, result):
            with open(path, "a") as f:
                f.write(json.dumps(result))
                f.write("\n")
                f.flush()
                os.fsync(f.fileno())  # ensure it's on disk

        def assign_into_slots(total, num_exits):
            if num_exits == 1:
                yield [total,]
                return
            for i in range(total + 1):
                for rest in assign_into_slots(total - i, num_exits - 1):
                    yield [i,] + rest

        RESULTS_FILE = "bruteforce_results.jsonl"
                
        print(f"Brute forcing on seed {random_seed}")

        env.set_number_of_pathing_workers(1)

        # create plane + add spawn count
        plane = create_plane()

        # set exit obs
        exit_objs, exit_sizes = extract_exits(plane)
        obs_exit_plugin.set_exit_objs(exit_objs, exit_sizes)

        # find where to start from
        completed_splits = load_completed_splits(RESULTS_FILE)
        print(f"Resuming with {len(completed_splits)} splits already done")

        # brute force
        for num_for_each_exit in assign_into_slots(default_agent_count, DEFAULT_EXIT_COUNT):

            split_key = tuple(num_for_each_exit)
            if split_key in completed_splits:
                continue

            num_for_each_exit_counter = copy.deepcopy(num_for_each_exit)

            # reset env
            env.reset(random_seed)
            agent_cont = env.get_agent_controller()

            action = np.zeros(default_agent_count, dtype=int)
            exit_used_count = [0 for _ in range(4)]
            exit_used_times = [[] for _ in range(4)]

            agents_seen = list()
            agent_distances = []

            for exit_idx, exit_obj in enumerate(exit_objs):
                for agent in agent_cont.get_agents():
                    dist = np.linalg.norm(agent.pos - exit_obj.get_center_point())
                    agent_distances.append((dist, exit_idx, agent.get_id()))

            agent_distances.sort(key=lambda x: x[0])

            for dist, exit_idx, agent_id in agent_distances:
                if agent_id in agents_seen:
                    continue
                if num_for_each_exit_counter[exit_idx] == 0:
                    continue
                agents_seen.append(agent_id)
                num_for_each_exit_counter[exit_idx] -= 1
                action[agent_id] = exit_idx

            # Simulate
            while True:
                next_obs, rewards, terminated_agents, truncated_agents, info = env.step(action)

                mark_exit_use(
                    agent_cont=agent_cont,
                    exit_objs=exit_objs,
                    exit_used_count=exit_used_count,
                    exit_used_times=exit_used_times
                )

                if info["env_terminated"] or info["env_truncated"]:
                    print(f"Split {num_for_each_exit} done by step {env.get_current_iter()}")
                    break

            time_stats = get_time_stats(exit_used_times)

            result = {
                "split": num_for_each_exit,
                "exit_used_count": num_for_each_exit,
                "exit_used_times": exit_used_times,
                "max_time": time_stats["max_time"],
                "mean_time": time_stats["mean_time"],
                "exit_sizes": exit_sizes,
                "model": str(env.get_sim_model().__class__.__name__)
            }

            append_result(RESULTS_FILE, result)
            completed_splits.add(split_key)

        # print results
        results = []
        with open(RESULTS_FILE) as f:
            for line in f:
                results.append(json.loads(line))
        
        LOOK_AT_TOP_N = 10

        # sort and display
        print(f"Exit sizes: {exit_sizes}")
        print(f"Top {LOOK_AT_TOP_N} by lowest max time taken")
        results.sort(key=lambda x: x["max_time"])
        for r in results[:LOOK_AT_TOP_N]:
            print(r)
        print("")

        print(f"Top {LOOK_AT_TOP_N} by mean time taken")
        results.sort(key=lambda x: x["mean_time"])
        for r in results[:LOOK_AT_TOP_N]:
            print(r)
        print("")

        # -----------------------------------------------------
        # Run best split one final time
        # -----------------------------------------------------      
        print("\nRunning final simulation with best split...")

        # Pick best by max_time (change to mean_time if desired)
        best_result = min(results, key=lambda x: x["max_time"])
        best_split = best_result["split"]

        print(f"Best split: {best_split}")
        print(f"Best max_time: {best_result['max_time']}")
        print(f"Best mean_time: {best_result['mean_time']}")

        # Reset environment
        env.reset(random_seed)
        agent_cont = env.get_agent_controller()

        action = np.zeros(default_agent_count, dtype=int)
        num_for_each_exit_counter = copy.deepcopy(best_split)

        agents_seen = []
        agent_distances = []

        for exit_idx, exit_obj in enumerate(exit_objs):
            for agent in agent_cont.get_agents():
                dist = np.linalg.norm(agent.pos - exit_obj.get_center_point())
                agent_distances.append((dist, exit_idx, agent.get_id()))

        agent_distances.sort(key=lambda x: x[0])

        for dist, exit_idx, agent_id in agent_distances:
            if agent_id in agents_seen:
                continue
            if num_for_each_exit_counter[exit_idx] == 0:
                continue
            agents_seen.append(agent_id)
            num_for_each_exit_counter[exit_idx] -= 1
            action[agent_id] = exit_idx

        exit_used_count = [0 for _ in range(DEFAULT_EXIT_COUNT)]
        exit_used_times = [[] for _ in range(DEFAULT_EXIT_COUNT)]

        # start saver
        saver = RunSaver(env, BRUTE_REPLAY_PATH)
        saver.start("Bruteforce CFS")

        # Simulate
        while True:
            next_obs, rewards, terminated_agents, truncated_agents, info = env.step(action)

            # save
            saver.log()

            mark_exit_use(
                agent_cont=agent_cont,
                exit_objs=exit_objs,
                exit_used_count=exit_used_count,
                exit_used_times=exit_used_times
            )

            if info["env_terminated"] or info["env_truncated"]:
                print(f"Final run finished at step {env.get_current_iter()}")
                break

        # close saver
        saver.stop()

        final_stats = get_time_stats(exit_used_times)

        print("\nFinal run stats:")
        print("Max time:", final_stats["max_time"])
        print("Mean time:", final_stats["mean_time"])

    # ==============================================================================
    # Stage call
    # ==============================================================================

    # train or simulate call
    if STAGE == Stages.TRAIN:
        train()

    else:
        # set standard params to have both brute force and sim/test to be on the same scenario
        random_seed = 42
        rng = random.Random(random_seed)
        is_random_agent_count = False
        default_agent_count = 20
        is_random_door_sizes = False
        default_door_sizes = [1.7, 2.0, 1.3, 1.0]
        is_random_exit_count = False

        # lower randomness
        model.temperature = 0.25

        if STAGE == Stages.TEST:
            test()
            RendererDefault.replay(SIM_REPLAY_PATH)
            RendererDefault.wait_replay()

        elif STAGE == Stages.BRUTE:
            brute_force()
            RendererDefault.replay(BRUTE_REPLAY_PATH)
            RendererDefault.wait_replay()

# ===============================================================

if __name__ == "__main__":
    main()

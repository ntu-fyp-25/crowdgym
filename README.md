# About
CrowdGym was built as a pedestrian simulator for both simulation models and multi-agent reinforcement learning (MARL), implmented from the Gymnasium interface.
The focus was on usability and extensibility, where performance is expected to be handled through adaptors (pybind11) to low-level languages such as C++ by the user based on needs.
This was done in stead of a C++ core as using C++ would require understanding of the overall structure to extend the various components, while having a Python core would provide a layer of abstraction that improves readability, usability and extensibility, where key components can be made in C++ when needed. 


## Install
Install as a editable module.
- `cd CrowdGym`
- `pip install -e .`
- `pip show crowd_gym`

## Uninstall
- `pip uninstall crowd_gym`
- `pip show crowd_gym`

## Run Unit Tests
- `python -m unittest discover -s .\CrowdGym\unittests`

## Notes
- Although it uses the gymnasium interface, it is currently configured for multi-agent instead of singular agent.
- This design choice is to allow for the possibility to convert to a singular agent setup if required, which is harder to from a singular agent setup to a multi-agent setup.
- The current render() implementation for the env uses matplotlib to plot the various planes for the current step.
- To render in a video format use the RendererDefault class object to render while simulating or to play a replay file.
- To create a replay file use the RunSaver class. 

## AdditionaL Notes
- Only run scripts outside CrowdGym folder.
- When running the `rl_test_exit_nav_new.py` file, run using `keep_running.py` as there is currently a stack problem with RTree index.

## How to use CrowdGym Environment

### For normal simulations
```python
    # import
    from crowd_gym import *

    # =================
    # create scenario
    # =================
    plane = BasePlane(30, 30)
    # spawn zone
    spawn_zone = SpawnZone(
        name=f"spawn_zone",
        poly=BasePolygon([(0, 0),(0, 1),(1, 1),(1, 0)])
    )
    plane.add_zone(spawn_zone)
    # exit zone
    exit_zone = ExitZone(
        name=f"exit_zone",
        poly=BasePolygon([(20, 21),(20, 21),(21, 21),(21, 20)])
    )
    plane.add_zone(exit_zone)
    # add obstacles
    plane.add_obstacle(
        BaseObstacle(
            BasePolygon([(4, 22),(5, 22),(5, 26),(4, 26)])
        )
    )

    # =================
    # create spawner
    # =================
    spawner = Spawner()

    # set agent type
    spawner.add_agent_type(
        agent_type=AgentType()
    )
    # set spawn count
    spawner.set_spawn_count("spawn_zone", 50)

    # =================
    # create director object
    # =================
    journeys = AgentJourneys()
    director = AgentJourneyDirector(journeys)

    # create a journey
    journey = Journey("spawn_zone", "exit_zone")
    journeys.add_journey(journey)
    journey.add_waypoint("spawn_zone", "exit_zone")

    # =================
    # create environment
    # =================
    env = CrowdSimEnv(
        env_name="example_env",
        rng_seed=42,
        spawner=spawner,
        agent_journey_director=director
    )

    # add scenario to env
    env.append_plane(plane)

    # set the simulation model
    env.set_sim_model(SocialForce_SimulationModel())

    # reset 
    env.reset()

    # =================
    # simulate
    # =================
    while True:
        done = env.sim_step()
        if done:
            break
        env.post_sim_step()
```

### For reinforcement learning
```python
    # import
    from crowd_gym import *

    # =================
    # create scenario
    # =================
    plane = BasePlane(30, 30)
    # spawn zone
    spawn_zone = SpawnZone(
        name=f"spawn_zone",
        poly=BasePolygon([(0, 0),(0, 1),(1, 1),(1, 0)])
    )
    plane.add_zone(spawn_zone)
    # exit zone
    exit_zone = ExitZone(
        name=f"exit_zone",
        poly=BasePolygon([(20, 21),(20, 21),(21, 21),(21, 20)])
    )
    plane.add_zone(exit_zone)
    # add obstacles
    plane.add_obstacle(
        BaseObstacle(
            BasePolygon([(4, 22),(5, 22),(5, 26),(4, 26)])
        )
    )

    # =================
    # create spawner
    # =================
    spawner = Spawner()

    # set agent type
    spawner.add_agent_type(
        agent_type=AgentType()
    )
    # set spawn count
    spawner.set_spawn_count("spawn_zone", 50)

    # =================
    # create director object
    # =================
    journeys = AgentJourneys()
    director = AgentJourneyDirector(journeys)

    # =================
    # create environment
    # =================
    env = CrowdSimEnv(
        env_name="example_env",
        rng_seed=42,
        spawner=spawner,
        agent_journey_director=director
    )

    # add scenario to env
    env.append_plane(plane)

    # set observation builder
    obs_builder = ObservationBuilder()
    obs_exit_plugin = ExitObsModule()           # user created
    obs_builder.add_module(obs_exit_plugin)
    env.set_rl_observation_builder(obs_builder)

    reward_builder = RewardBuilder_SpawnAgents()
    reward_exit_module = RewardExitModule()     # user created
    reward_builder.add_module(reward_exit_module)
    env.set_rl_reward_builder(reward_builder)

    # =================
    # simulate
    # =================
    # reset
    cur_obs_dict = env.reset()

    while True:
        # get action from model
        action = model(cur_obs_dict)    # assuming model takes a dict

        # step env
        next_obs_dict, rewards, terminated_agents, truncated_agents, info = env.step(action)

        # check done
        if info["env_terminated"] or info["env_truncated"]:
            break
        
        # update observation
        cur_obs_dict = next_obs_dict
```


## How to use Renderer to Visualize
### Visualizing Scenario
```python
    renderer = RendererDefault()
    renderer.visualize(env, journeys)   # add the journeys to see journey lines
```

### Simulation with visualization
```python
    # reset
    env.reset()

    # create sim step wrapper for renderer
    def wrapper():
        done = env.sim_step()

        if done:
            renderer.close_window()

        env.post_sim_step()

    # start rendering
    renderer = RendererDefault()
    renderer.start(env, wrapper)
```

### Visualizing Replay File
```python
    save_path = Path(...)
    RendererDefault.replay(save_path, is_jupedsim=False)    # if it is a JuPedSim file
    RendererDefault.wait_replay()                           # wait for replay subprocess to close
```


## How to save runs
### Without Renderer
```python
    # create save path
    save_path = Path("./")

    # create the saver
    saver = RunSaver(env, save_path)
    saver.start("simulation model or step name")

    # simulate
    while True:
        done = env.sim_step()
        if done:
            break
        env.post_sim_step()

        # log current state
        saver.log()

    # close saver
    saver.close()
```

### With renderer
```python
    # create save path
    save_path = Path("./")

    # create the saver
    saver = RunSaver(env, save_path)
    saver.start("simulation model or step name")

    # reset
    env.reset()

    # create sim step wrapper for renderer
    def wrapper():
        done = env.sim_step()

        if done:
            renderer.close_window()

        env.post_sim_step()

    # start rendering with saver log
    renderer = RendererDefault()
    renderer.start(env, wrapper, saver.log)

    # close saver
    saver.close()
```


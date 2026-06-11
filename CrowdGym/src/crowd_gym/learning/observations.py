from crowd_gym.learning.observation_interface import ObsModuleInterface, ObservationBuilderInterface

# ================================================================
# Observation builder
# ================================================================

class ObservationBuilder(ObservationBuilderInterface):
    '''
    A default implementation for the observation builder.
    '''
    def __init__(self):
        super().__init__()
        self.modules: list[ObsModuleInterface] = []

    def add_module(self, module: ObsModuleInterface):
        assert isinstance(module, ObsModuleInterface)
        self.modules.append(module)
        return self

    def clear_modules(self):
        self.modules.clear()

    def build(
        self, 
        env     # CrowdSimEnv
    ):
        
        merged = dict()

        for module in self.modules:
            obs_dict = module.compute(env)
            merged.update(obs_dict)

        return merged


# ====================================================================

# # Generate rays
# num_rays = 16
# ray_dirs = make_fixed_rays(num_rays)

# # Plot
# plt.figure(figsize=(5, 5))
# plt.quiver(
#     np.zeros(num_rays), np.zeros(num_rays),  # origins
#     ray_dirs[:, 0], ray_dirs[:, 1],          # directions
#     angles='xy', scale_units='xy', scale=1,
#     color='tab:blue'
# )

# plt.axhline(0, color='gray', linewidth=0.5)
# plt.axvline(0, color='gray', linewidth=0.5)
# plt.gca().set_aspect('equal')
# plt.xlim(-1.2, 1.2)
# plt.ylim(-1.2, 1.2)
# plt.title("Fixed Ray Directions (16 Rays)")
# plt.xlabel("x")
# plt.ylabel("y")
# plt.grid(True)
# plt.show()




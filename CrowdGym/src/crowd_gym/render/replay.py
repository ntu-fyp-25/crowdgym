import argparse
from crowd_gym.render.renderer import RendererDefault


if __name__ == "__main__":
    try:
        parser = argparse.ArgumentParser()
        parser.add_argument("file_path", type=str)
        parser.add_argument("is_jupedsim", type=int, choices=[0, 1])
        parser.add_argument("default_radius", type=float)
        parser.add_argument("window_width", type=int)
        parser.add_argument("window_height", type=int)

        args = parser.parse_args()

        renderer = RendererDefault(
            window_width=args.window_width,
            window_height=args.window_height
        )
        renderer._replay(
            file_path=args.file_path,
            is_jupedsim=bool(args.is_jupedsim),
            default_radius=args.default_radius
        )
    except Exception as e:
        print({
            "args.window_width": args.window_width,
            "args.window_height": args.window_height,
            "args.file_path": args.file_path,
            "args.is_jupedsim": args.is_jupedsim,
            "args.default_radius": args.default_radius
        })
        raise e


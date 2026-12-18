"""Quick terminal preview of your 2D geometric domains.

Run after implementing Box2D, Disk, and Difference:
    python examples/preview_geometry.py
"""

from phi.geometry import Box2D, Disk, render_ascii


def main() -> None:
    print("=== Box2D ===")
    box = Box2D((0.0, 2.0), (0.0, 1.0))
    print(render_ascii(box, width=50, height=16))

    print("\n=== Disk ===")
    disk = Disk((0.0, 0.0), radius=1.0)
    print(render_ascii(disk, width=40, height=20))

    print("\n=== Flow Past a Cylinder: Box2D - Disk ===")
    channel = Box2D((0.0, 4.0), (0.0, 1.0)) - Disk((1.2, 0.5), radius=0.2)
    print(render_ascii(channel, width=64, height=18))


if __name__ == "__main__":
    main()

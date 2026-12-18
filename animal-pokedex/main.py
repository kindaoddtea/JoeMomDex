"""
Usage:
    python main.py inputs/my_animal.jpg
    python main.py inputs/*.jpg       # batch (shell-expanded)
"""
import sys

# Print immediately so user sees feedback during the ~30s import phase
print("⏳ Loading libraries...", flush=True, end=" ")

from src.pipeline import PokedexPipeline  # noqa: E402

print("done.\n")


def main():
    if len(sys.argv) < 2:
        print("Usage: python main.py <image_path> [image_path2 ...]")
        print("       python server.py    ← persistent mode (no reload cost)")
        sys.exit(1)

    pipeline = PokedexPipeline()

    for image_path in sys.argv[1:]:
        print(f"\n{'='*60}")
        print(f"Processing: {image_path}")
        print("=" * 60)
        try:
            pipeline.run(image_path)
        except FileNotFoundError:
            print(f"  ✗ File not found: {image_path}")
        except Exception as e:
            print(f"  ✗ ERROR processing {image_path}: {e}")
            raise


if __name__ == "__main__":
    main()

"""Replay the historical manually annotated specimen experiment."""
import argparse
from pathlib import Path

from rig.specimen import SpecimenMotion
from tools.replay_vision import replay as replay_take


def replay(take):
    return replay_take(take, lambda rig, frames: SpecimenMotion(rig), 'specimen')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('take',type=Path)
    print('Measured / total:', replay(parser.parse_args().take))
